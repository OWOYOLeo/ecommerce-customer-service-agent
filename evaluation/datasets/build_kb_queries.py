"""
校验检索查询集并切分 dev / test。

输入：kb_queries_source.json（每条 id、type、query、answers，可选 source / source_id）
输出：kb_queries_dev.jsonl、kb_queries_test.jsonl

相关性按“答案片段”定义：切块文本（去空白后）包含某个答案片段即为相关，
因此改切块大小不用重新标注。校验规则：
  - 每个答案片段必须在语料中出现，且只能落在一篇文档里（否则金标准有歧义）
  - multi 类型至少两个答案片段，且分别来自不同文档；unanswerable 类型没有答案片段
切分：按类型分层、按 id 排序，每 5 条取第 1、4 条进 dev（约 40%），其余进 test。

用法：.venv/bin/python -m evaluation.datasets.build_kb_queries
"""
import json
import pathlib
import re
import sys
from typing import Dict, List

from mcp.knowledge_base import chunk_text

HERE = pathlib.Path(__file__).resolve().parent
TYPES = ("direct", "paraphrase", "colloquial", "multi", "unanswerable")


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def load_chunks(corpus_path: pathlib.Path = HERE / "kb_corpus.json") -> List[Dict[str, str]]:
    """语料按线上同样的规则切块，返回 [{id, title, text}]。"""
    chunks = []
    for doc in json.loads(corpus_path.read_text(encoding="utf-8")):
        for index, text in enumerate(chunk_text(doc["content"])):
            chunks.append({"id": f"{doc['title']}#{index}", "title": doc["title"], "text": text})
    return chunks


def docs_containing(answer: str, chunks: List[Dict[str, str]]) -> List[str]:
    needle = normalize(answer)
    return sorted({chunk["title"] for chunk in chunks if needle in normalize(chunk["text"])})


def validate(queries: List[Dict], chunks: List[Dict[str, str]]) -> List[str]:
    errors = []
    ids = [q["id"] for q in queries]
    if len(ids) != len(set(ids)):
        errors.append("id 重复")
    for q in queries:
        where = f"{q['id']}（{q['query']}）"
        if q.get("type") not in TYPES:
            errors.append(f"{where} 类型非法: {q.get('type')}")
            continue
        answers = q.get("answers") or []
        if q["type"] == "unanswerable":
            if answers:
                errors.append(f"{where} 无答案类型不应有答案片段")
            continue
        if not answers:
            errors.append(f"{where} 缺少答案片段")
        answer_docs = []
        for answer in answers:
            docs = docs_containing(answer, chunks)
            if not docs:
                errors.append(f"{where} 答案片段在语料中找不到: {answer}")
            elif len(docs) > 1:
                errors.append(f"{where} 答案片段出现在多篇文档 {docs}: {answer}")
            answer_docs.extend(docs)
        if q["type"] == "multi" and len(set(answer_docs)) < 2:
            errors.append(f"{where} multi 类型的答案片段需要来自至少两篇文档")
        q["relevant_docs"] = sorted(set(answer_docs))
    return errors


def split(queries: List[Dict]) -> Dict[str, List[Dict]]:
    result = {"dev": [], "test": []}
    for qtype in TYPES:
        group = sorted((q for q in queries if q["type"] == qtype), key=lambda q: q["id"])
        for index, q in enumerate(group):
            result["dev" if index % 5 in (0, 3) else "test"].append(q)
    return result


def main() -> int:
    queries = json.loads((HERE / "kb_queries_source.json").read_text(encoding="utf-8"))
    for q in queries:
        q.setdefault("source", "handwritten")
    errors = validate(queries, load_chunks())
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    for name, items in split(queries).items():
        path = HERE / f"kb_queries_{name}.jsonl"
        path.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in items), encoding="utf-8")
        counts = {t: sum(q["type"] == t for q in items) for t in TYPES}
        print(f"{path.name}: {len(items)} 条 {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
