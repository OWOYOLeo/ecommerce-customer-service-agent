"""
知识库向量模型评测。

  cmteb：C-MTEB EcomRetrieval（来自 Multi-CPR 电商领域，10 万条商品标题、1000 条查询），用于初筛候选模型
  kb：   自建知识库（evaluation/datasets/kb_corpus.json）+ 标注查询集，给出最终指标

检索用 numpy 暴力计算余弦相似度（向量已归一化），与线上 Chroma 的 cosine 空间排序一致。
kb 子命令加 --pipeline 时，额外跑完整检索链路：MCPToolManager.search_with_rewrite（LLM 查询改写 + 并行召回 + LLM 重排）。
kb 子命令的模型名还可以是 BM25 关键词检索基线：bm25-jieba（jieba 分词）、bm25-bigram（汉字二元组，不依赖分词库）。

用法（在 Commerce Support Agent 目录下）：
  .venv/bin/python -m evaluation.retrieval_eval cmteb --models chroma-default,bge-small-zh-v1.5,bge-base-zh-v1.5
  .venv/bin/python -m evaluation.retrieval_eval kb --split test --models chroma-default,bge-small-zh-v1.5 --pipeline
  .venv/bin/python -m evaluation.retrieval_eval kb --split test --models bm25-jieba,bm25-bigram,bge-small-zh-v1.5
"""
import argparse
import asyncio
import collections
import json
import logging
import math
import pathlib
import re
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.common import REPORT_DIR, display_path, files_hash, provider_config, write_report  # noqa: E402
from evaluation.datasets.build_kb_queries import load_chunks, normalize  # noqa: E402
from mcp.embeddings import CHROMA_DEFAULT, load_embedder, model_dir  # noqa: E402

DATASETS = _ROOT / "evaluation" / "datasets"
CMTEB_DIR = _ROOT / "data" / "eval" / "cmteb"
DEFAULT_MODELS = f"{CHROMA_DEFAULT},bge-small-zh-v1.5,bge-base-zh-v1.5"
K_VALUES = (1, 3, 5, 10)


# ── 指标（二元相关性）──────────────────────────────────────────────────────────

def recall_at_k(ranked: Sequence[str], relevant: set, k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def mrr_at_k(ranked: Sequence[str], relevant: set, k: int = 10) -> float:
    for index, item in enumerate(ranked[:k]):
        if item in relevant:
            return 1.0 / (index + 1)
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set, k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(index + 2) for index, item in enumerate(ranked[:k]) if item in relevant)
    ideal = sum(1.0 / math.log2(index + 2) for index in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def query_metrics(ranked: Sequence[str], relevant: set) -> Dict[str, float]:
    ranked = list(dict.fromkeys(ranked))  # 同一切块重复出现只算第一次，否则 nDCG 会超过 1
    metrics = {f"recall@{k}": recall_at_k(ranked, relevant, k) for k in K_VALUES}
    metrics["mrr@10"] = mrr_at_k(ranked, relevant, 10)
    metrics["ndcg@10"] = ndcg_at_k(ranked, relevant, 10)
    return metrics


def mean_metrics(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    return {key: round(statistics.mean(row[key] for row in rows), 4) for key in rows[0]}


# ── 向量索引 ──────────────────────────────────────────────────────────────────

class VectorIndex:
    """内存向量索引：文档向量矩阵 + 暴力检索。"""

    def __init__(self, embedder: Any, ids: Sequence[str], texts: Sequence[str], cache: Optional[pathlib.Path] = None):
        self.embedder = embedder
        self.ids = list(ids)
        t0 = time.monotonic()
        if cache is not None and cache.exists():
            self.matrix = np.load(cache)
        else:
            texts = list(texts)
            parts, step = [], 5000
            for start in range(0, len(texts), step):
                parts.append(np.asarray(embedder.embed_documents(texts[start:start + step]), dtype=np.float32))
                if len(texts) > step:
                    done = min(start + step, len(texts))
                    print(f"    向量化 {done}/{len(texts)}（{time.monotonic() - t0:.0f}s）", flush=True)
            self.matrix = np.vstack(parts)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, self.matrix)
        self.build_seconds = round(time.monotonic() - t0, 2)

    def search(self, query: str, k: int = 10) -> List[tuple]:
        vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        return self.search_vectors(vector[None, :], k)[0]

    def search_vectors(self, vectors: np.ndarray, k: int = 10, batch: int = 256) -> List[List[tuple]]:
        results: List[List[tuple]] = []
        for start in range(0, len(vectors), batch):
            scores = vectors[start:start + batch] @ self.matrix.T
            top = np.argsort(-scores, axis=1)[:, :k]
            for row, indices in zip(scores, top):
                results.append([(self.ids[i], float(row[i])) for i in indices])
        return results


# ── BM25 关键词检索基线 ───────────────────────────────────────────────────────

_WORD_RE = re.compile(r"[a-z0-9]+|[一-鿿]+")


def bigram_tokens(text: str) -> List[str]:
    """汉字连续片段切成二元组（单字保留），字母数字整段保留；Lucene CJKAnalyzer 的做法。"""
    tokens: List[str] = []
    for run in _WORD_RE.findall(text.lower()):
        if run.isascii() or len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def jieba_tokens(text: str) -> List[str]:
    """jieba 搜索引擎模式分词，去掉标点和空白。"""
    import jieba

    jieba.setLogLevel(logging.WARNING)
    return [word for word in jieba.lcut_for_search(text.lower()) if _WORD_RE.search(word)]


BM25_TOKENIZERS: Dict[str, Callable[[str], List[str]]] = {
    "bm25-jieba": jieba_tokens,
    "bm25-bigram": bigram_tokens,
}


class BM25Index:
    """Okapi BM25（k1=1.5, b=0.75），接口与 VectorIndex.search 相同。"""

    def __init__(self, tokenizer: Callable[[str], List[str]], ids: Sequence[str], texts: Sequence[str],
                 k1: float = 1.5, b: float = 0.75):
        t0 = time.monotonic()
        self.ids = list(ids)
        self.tokenize = tokenizer
        docs = [tokenizer(text) for text in texts]
        lengths = np.asarray([len(doc) for doc in docs], dtype=np.float32)
        # 预先算好每个词在每篇文档上的 BM25 分量，查询时按词累加
        self.norm = k1 * (1 - b + b * lengths / max(float(lengths.mean()), 1.0))
        self.k1 = k1
        self.postings: Dict[str, List[tuple]] = collections.defaultdict(list)
        for index, doc in enumerate(docs):
            for term, tf in collections.Counter(doc).items():
                self.postings[term].append((index, tf))
        n = len(docs)
        self.idf = {term: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for term, p in self.postings.items()}
        self.build_seconds = round(time.monotonic() - t0, 2)

    def search(self, query: str, k: int = 10) -> List[tuple]:
        scores = np.zeros(len(self.ids), dtype=np.float32)
        for term in set(self.tokenize(query)):
            for index, tf in self.postings.get(term, ()):
                scores[index] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm[index])
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.ids[i], float(scores[i])) for i in top]


def build_index(name: str, chunks: Sequence[Dict[str, str]], use_instruction: Optional[bool]) -> Any:
    ids, texts = [c["id"] for c in chunks], [c["text"] for c in chunks]
    if name in BM25_TOKENIZERS:
        return BM25Index(BM25_TOKENIZERS[name], ids, texts)
    return VectorIndex(load_embedder(name, use_query_instruction=use_instruction), ids, texts)


def model_size_mb(name: str) -> Optional[float]:
    if name in BM25_TOKENIZERS:
        return None
    if name == CHROMA_DEFAULT:
        path = pathlib.Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx" / "model.onnx"
    else:
        path = model_dir() / name / "onnx" / "model.onnx"
    return round(path.stat().st_size / 1e6, 1) if path.exists() else None


# ── C-MTEB EcomRetrieval ─────────────────────────────────────────────────────

def _read_parquet(pattern: str) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    paths = sorted(CMTEB_DIR.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"找不到 {CMTEB_DIR / pattern}，先下载 C-MTEB/EcomRetrieval 和 EcomRetrieval-qrels")
    return [row for path in paths for row in pq.read_table(path).to_pylist()]


def run_cmteb(models: Sequence[str], use_instruction: Optional[bool]) -> Dict[str, Any]:
    corpus = _read_parquet("EcomRetrieval/data/corpus-*.parquet")
    queries = _read_parquet("EcomRetrieval/data/queries-*.parquet")
    qrels: Dict[str, set] = {}
    for row in _read_parquet("EcomRetrieval-qrels/data/*.parquet"):
        if row["score"] > 0:
            qrels.setdefault(str(row["qid"]), set()).add(str(row["pid"]))
    queries = [q for q in queries if str(q["id"]) in qrels]

    results = {}
    for name in models:
        embedder = load_embedder(name, use_query_instruction=use_instruction)
        print(f"[cmteb] {name}: 向量化 {len(corpus)} 条语料…", flush=True)
        index = VectorIndex(
            embedder,
            [str(row["id"]) for row in corpus],
            [row["text"] for row in corpus],
            cache=CMTEB_DIR / "cache" / f"{name}.npy",
        )
        t0 = time.monotonic()
        query_vectors = np.asarray([embedder.embed_query(q["text"]) for q in queries], dtype=np.float32)
        hits = index.search_vectors(query_vectors, k=10)
        query_seconds = time.monotonic() - t0
        rows = [query_metrics([pid for pid, _ in hit], qrels[str(q["id"])]) for q, hit in zip(queries, hits)]
        results[name] = {
            "metrics": mean_metrics(rows),
            "index_seconds": index.build_seconds,
            "avg_query_ms": round(query_seconds / len(queries) * 1000, 2),
            "model_size_mb": model_size_mb(name),
        }
        print(f"[cmteb] {name}: {results[name]['metrics']}", flush=True)
    return {"dataset": "C-MTEB/EcomRetrieval", "corpus_size": len(corpus), "queries": len(queries), "results": results}


# ── 自建知识库 ────────────────────────────────────────────────────────────────

def load_queries(split: str) -> List[Dict[str, Any]]:
    splits = ("dev", "test") if split == "all" else (split,)
    rows = []
    for name in splits:
        path = DATASETS / f"kb_queries_{name}.jsonl"
        rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return rows


def relevant_chunks(query: Dict[str, Any], chunks: Sequence[Dict[str, str]]) -> set:
    needles = [normalize(answer) for answer in query.get("answers") or []]
    return {chunk["id"] for chunk in chunks if any(needle in normalize(chunk["text"]) for needle in needles)}


def summarize_kb(details: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    answerable = [d for d in details if d["relevant"]]
    by_type: Dict[str, List[Dict[str, float]]] = {}
    for d in answerable:
        by_type.setdefault(d["type"], []).append(d["metrics"])
    top1 = {
        kind: [d["top1_score"] for d in details if bool(d["relevant"]) == (kind == "answerable")]
        for kind in ("answerable", "unanswerable")
    }
    return {
        "metrics": mean_metrics([d["metrics"] for d in answerable]),
        "by_type": {qtype: mean_metrics(rows) for qtype, rows in sorted(by_type.items())},
        "top1_score": {
            kind: {"mean": round(statistics.mean(values), 4), "min": round(min(values), 4), "max": round(max(values), 4)}
            for kind, values in top1.items() if values
        },
    }


def run_kb_vector(name: str, chunks, queries, use_instruction: Optional[bool]) -> Dict[str, Any]:
    index = build_index(name, chunks, use_instruction)
    details, latencies = [], []
    for query in queries:
        t0 = time.monotonic()
        hits = index.search(query["query"], k=10)
        latencies.append((time.monotonic() - t0) * 1000)
        ranked = [chunk_id for chunk_id, _ in hits]
        relevant = relevant_chunks(query, chunks)
        details.append({
            "id": query["id"], "type": query["type"], "query": query["query"],
            "relevant": sorted(relevant), "top5": ranked[:5], "top1_score": round(hits[0][1], 4),
            "metrics": query_metrics(ranked, relevant) if relevant else {},
        })
    return {
        **summarize_kb(details),
        "mode": "bm25" if name in BM25_TOKENIZERS else "vector",
        "index_seconds": index.build_seconds,
        "avg_query_ms": round(statistics.mean(latencies), 2),
        "model_size_mb": model_size_mb(name),
        "details": details,
    }


def build_kb_tool_manager(index: Any, chunks: Sequence[Dict[str, str]], api_key: str, base_url: str, llm_model: str):
    """把评测语料的索引注册成线上同名的 knowledge_search 工具，查询走 search_with_rewrite 完整链路。"""
    from mcp.tool_manager import MCPToolManager, Tool

    by_id = {c["id"]: c for c in chunks}

    async def handler(params: Dict[str, Any], context: Any) -> List[Dict[str, Any]]:
        hits = await asyncio.to_thread(index.search, params["query"], int(params.get("top_k", 5)))
        return [
            {"chunk_id": cid, "title": by_id[cid]["title"], "content": by_id[cid]["text"], "score": round(score, 4)}
            for cid, score in hits
        ]

    manager = MCPToolManager(api_key=api_key, base_url=base_url, model=llm_model)
    manager.register(Tool(
        name="knowledge_search",
        description="评测用知识库检索",
        handler=handler,
        schema={"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                "required": ["query"]},
        supports_rerank=True,
    ))
    return manager


async def run_kb_pipeline(name: str, chunks, queries, use_instruction: Optional[bool], concurrency: int) -> Dict[str, Any]:
    """完整线上检索链路：LLM 查询改写 → 多路召回 → 合并去重 → LLM 重排。"""
    from core.llm_gate import configure_llm_gate, current_llm_gate, gate_from_env

    api_key, base_url, llm_model = provider_config()
    if not api_key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY，无法运行完整链路")
    configure_llm_gate(gate_from_env())
    manager = build_kb_tool_manager(build_index(name, chunks, use_instruction), chunks, api_key, base_url, llm_model)
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def one(query: Dict[str, Any]) -> Dict[str, Any]:
        async with semaphore:
            t0 = time.monotonic()
            result = await manager.search_with_rewrite("knowledge_search", query["query"], top_k=10)
            latency = (time.monotonic() - t0) * 1000
        items = result.data if result.success and isinstance(result.data, list) else []
        ranked = [item["chunk_id"] for item in items if isinstance(item, dict) and "chunk_id" in item]
        relevant = relevant_chunks(query, chunks)
        return {
            "id": query["id"], "type": query["type"], "query": query["query"],
            "relevant": sorted(relevant), "top5": ranked[:5],
            "top1_score": items[0].get("score", 0.0) if items else 0.0,
            "metrics": query_metrics(ranked, relevant) if relevant else {},
            "latency_ms": round(latency, 1),
        }

    details = list(await asyncio.gather(*(one(q) for q in queries)))
    # 改写、重排失败时链路会静默退回原始查询 / 原始顺序，结果看起来正常但不是完整链路，必须单独记账
    gate_stats = current_llm_gate().stats()
    llm_errors = sum(gate_stats["call_errors"].values())
    return {
        **summarize_kb(details),
        "mode": "pipeline",
        "llm_model": llm_model,
        "llm_calls": gate_stats["calls"],
        "llm_errors": llm_errors,
        "llm_error_types": gate_stats["call_errors"],
        "fallbacks": dict(manager.fallbacks),
        "valid": llm_errors == 0,
        "avg_query_ms": round(statistics.mean(d["latency_ms"] for d in details), 1),
        "details": details,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def print_table(title: str, results: Dict[str, Dict[str, Any]], keys: Sequence[str]) -> None:
    print(f"\n==================== {title} ====================")
    print(f"{'模型':34s}" + "".join(f"{key:>11s}" for key in keys) + f"{'查询ms':>9s}{'体积MB':>9s}")
    for name, result in results.items():
        metrics = result["metrics"]
        size = result.get("model_size_mb")
        print(f"{name:34s}" + "".join(f"{metrics.get(key, 0):>11.4f}" for key in keys)
              + f"{result.get('avg_query_ms', 0):>9.1f}{(size if size is not None else 0):>9.1f}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="知识库向量模型评测")
    parser.add_argument("task", choices=("cmteb", "kb"))
    parser.add_argument("--models", default=DEFAULT_MODELS, help="逗号分隔的模型名")
    parser.add_argument("--split", default="test", choices=("dev", "test", "all"), help="kb 查询集切分")
    parser.add_argument("--instruction", default="auto", choices=("auto", "on", "off"),
                        help="bge 查询是否加检索指令；auto 用模型默认（按 dev 集结果设定）")
    parser.add_argument("--pipeline", action="store_true", help="kb：额外跑 LLM 改写 + 重排的完整链路")
    parser.add_argument("--concurrency", type=int, default=4, help="完整链路的并发查询数")
    parser.add_argument("--report-dir", default=str(REPORT_DIR))
    args = parser.parse_args(argv)
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    use_instruction = {"auto": None, "on": True, "off": False}[args.instruction]

    if args.task == "cmteb":
        payload = run_cmteb(models, use_instruction)
        print_table("C-MTEB EcomRetrieval", payload["results"], ("ndcg@10", "recall@10", "mrr@10"))
        metadata = {"task": "cmteb", "models": models, "query_instruction": args.instruction,
                    "dataset_hash": files_hash(sorted(CMTEB_DIR.glob("EcomRetrieval*/data/*.parquet")))}
    else:
        chunks = load_chunks()
        queries = load_queries(args.split)
        results = {name: run_kb_vector(name, chunks, queries, use_instruction) for name in models}
        if args.pipeline:
            for name in models:
                results[f"{name} + 改写重排"] = asyncio.run(
                    run_kb_pipeline(name, chunks, queries, use_instruction, args.concurrency)
                )
        payload = {"chunks": len(chunks), "queries": len(queries),
                   "answerable": sum(1 for q in queries if q.get("answers")), "results": results}
        print_table(f"自建知识库（{args.split}）", results, ("recall@1", "recall@3", "recall@5", "mrr@10", "ndcg@10"))
        for name, result in results.items():
            if result.get("valid") is False:
                print(f"\n⚠ {name}：{result['llm_errors']}/{result['llm_calls']} 次 LLM 调用失败 "
                      f"{result['llm_error_types']}，改写/重排退回了原始结果，这一行不能当作完整链路的指标")
            if any(result.get("fallbacks", {}).values()):
                print(f"  {name}：改写退回原始查询 {result['fallbacks']['rewrite']} 次，"
                      f"重排退回原始顺序 {result['fallbacks']['rerank']} 次（共 {len(result['details'])} 条查询）")
        print("\n按问题类型的 Recall@5：")
        for name, result in results.items():
            print(f"  {name:34s}" + "  ".join(f"{t}={m.get('recall@5', 0):.3f}" for t, m in result["by_type"].items()))
        metadata = {
            "task": "kb", "split": args.split, "models": models, "query_instruction": args.instruction,
            "pipeline": args.pipeline,
            "dataset_hash": files_hash([DATASETS / "kb_corpus.json"]
                                       + [DATASETS / f"kb_queries_{s}.jsonl" for s in ("dev", "test")]),
        }
    out = write_report({"metadata": metadata, **payload}, pathlib.Path(args.report_dir), f"retrieval_{args.task}")
    print(f"\n报告：{display_path(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
