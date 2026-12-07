"""
意图识别评测（数据：evaluation/datasets/intent_{dev,test}.jsonl，构建见 build_intent_dataset.py）。

指标：
  - Accuracy、Macro-F1（按金标准中出现的类别取平均）、每类 P/R/F1、主要混淆对、意图组准确率
  - CLINC150 风格：业务内准确率（金标准不是 other 的样本）、OOS 召回率 / 精确率（other = 不在支持范围）
  - 消融：只用 LLM、只用向量（字符 n-gram）、只用关键词、三路融合（线上实际结果）
  - LLM 调用失败次数（失败时融合结果退回向量 / 关键词，需要单独关注）

用法（在 Commerce Support Agent 目录下）：
  .venv/bin/python -m evaluation.intent_eval --split test
"""
import argparse
import asyncio
import collections
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.common import REPORT_DIR, display_path, files_hash, provider_config, write_report  # noqa: E402

DATASETS = _ROOT / "evaluation" / "datasets"
OOS = "other"
SOURCES = ("llm", "embedding", "pattern")


def load_split(split: str) -> List[Dict[str, Any]]:
    names = ("dev", "test") if split == "all" else (split,)
    rows = []
    for name in names:
        path = DATASETS / f"intent_{name}.jsonl"
        rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return rows


def classification_report(gold: Sequence[str], pred: Sequence[str]) -> Dict[str, Any]:
    labels = sorted(set(gold))
    per_class = {}
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, pred))
        fp = sum(g != label and p == label for g, p in zip(gold, pred))
        fn = sum(g == label and p != label for g, p in zip(gold, pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": round(precision, 4), "recall": round(recall, 4),
                            "f1": round(f1, 4), "support": tp + fn}
    n = len(gold)
    in_scope = [(g, p) for g, p in zip(gold, pred) if g != OOS]
    oos_pred = sum(p == OOS for p in pred)
    oos_gold = sum(g == OOS for g in gold)
    return {
        "n": n,
        "accuracy": round(sum(g == p for g, p in zip(gold, pred)) / n, 4) if n else 0.0,
        "macro_f1": round(sum(c["f1"] for c in per_class.values()) / len(per_class), 4) if per_class else 0.0,
        "in_scope_accuracy": round(sum(g == p for g, p in in_scope) / len(in_scope), 4) if in_scope else None,
        "oos_recall": round(sum(g == p == OOS for g, p in zip(gold, pred)) / oos_gold, 4) if oos_gold else None,
        "oos_precision": round(sum(g == p == OOS for g, p in zip(gold, pred)) / oos_pred, 4) if oos_pred else None,
        "per_class": per_class,
    }


def top_confusions(gold: Sequence[str], pred: Sequence[str], limit: int = 10) -> List[Dict[str, Any]]:
    pairs = collections.Counter((g, p) for g, p in zip(gold, pred) if g != p)
    return [{"gold": g, "pred": p, "count": n} for (g, p), n in pairs.most_common(limit)]


def group_accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    from core.intent_recognizer import IntentCategory, IntentRecognizer

    def group(label: str) -> str:
        return IntentRecognizer._intent_group(IntentCategory(label))

    return round(sum(group(g) == group(p) for g, p in zip(gold, pred)) / len(gold), 4) if gold else 0.0


async def predict(rows: Sequence[Dict[str, Any]], concurrency: int) -> List[Dict[str, Any]]:
    from core.intent_recognizer import IntentRecognizer
    from core.llm_gate import configure_llm_gate, gate_from_env

    api_key, base_url, model = provider_config()
    if not api_key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY")
    configure_llm_gate(gate_from_env())
    recognizer = IntentRecognizer(api_key=api_key, base_url=base_url, model=model)
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def one(row: Dict[str, Any]) -> Dict[str, Any]:
        async with semaphore:
            result = await recognizer.recognize(row["text"])
        return {
            "id": row["id"], "text": row["text"], "gold": row["label"],
            "pred": result.intent.value, "confidence": round(result.confidence, 4),
            "source_intents": result.source_intents, "llm_failed": result.llm_failed,
            "source": row.get("source"), "review": row.get("review"),
        }

    return list(await asyncio.gather(*(one(row) for row in rows)))


def evaluate(details: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    gold = [d["gold"] for d in details]
    fused = [d["pred"] for d in details]
    ablation = {}
    for source in SOURCES:
        preds = [d["source_intents"].get(source, OOS) for d in details]
        report = classification_report(gold, preds)
        ablation[source] = {k: report[k] for k in ("accuracy", "macro_f1", "in_scope_accuracy", "oos_recall")}
    fused_report = classification_report(gold, fused)
    ablation["fused"] = {k: fused_report[k] for k in ("accuracy", "macro_f1", "in_scope_accuracy", "oos_recall")}
    by_source = {}
    for source in sorted({d.get("source") for d in details if d.get("source")}):
        subset = [d for d in details if d.get("source") == source]
        by_source[source] = classification_report([d["gold"] for d in subset], [d["pred"] for d in subset])["accuracy"]
    return {
        **fused_report,
        "group_accuracy": group_accuracy(gold, fused),
        "top_confusions": top_confusions(gold, fused),
        "ablation": ablation,
        "accuracy_by_source": by_source,
        "llm_failures": sum(d["llm_failed"] for d in details),
    }


def print_summary(metrics: Dict[str, Any], meta: Dict[str, Any]) -> None:
    print("\n==================== 意图识别评测 ====================")
    print(f"模型 {meta['model']} | 切分 {meta['split']} | 数据 {meta['dataset_hash']} | git {meta['git']}")
    print(f"样本 {metrics['n']} 条，其中审核过 {meta['reviewed']} 条"
          + ("（标签待审核）" if meta["reviewed"] == 0 else ""))
    print(f"Accuracy={metrics['accuracy']:.4f}  Macro-F1={metrics['macro_f1']:.4f}  "
          f"意图组准确率={metrics['group_accuracy']:.4f}")
    print(f"业务内准确率={metrics['in_scope_accuracy']}  OOS 召回={metrics['oos_recall']}  "
          f"OOS 精确={metrics['oos_precision']}  LLM 失败={metrics['llm_failures']}")
    print("\n消融（Accuracy / Macro-F1 / OOS 召回）：")
    for name, row in metrics["ablation"].items():
        print(f"  {name:10s} {row['accuracy']:.4f} / {row['macro_f1']:.4f} / {row['oos_recall']}")
    print("\n最常见的混淆（金标准 → 预测）：")
    for row in metrics["top_confusions"][:8]:
        print(f"  {row['count']:>3d}  {row['gold']} → {row['pred']}")
    weak = sorted(metrics["per_class"].items(), key=lambda item: item[1]["f1"])[:5]
    print("\nF1 最低的 5 类：" + "，".join(f"{label} {row['f1']:.2f}" for label, row in weak))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="意图识别评测")
    parser.add_argument("--split", default="test", choices=("dev", "test", "all"))
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--report-dir", default=str(REPORT_DIR))
    args = parser.parse_args(argv)
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
    rows = load_split(args.split)
    t0 = time.monotonic()
    details = asyncio.run(predict(rows, args.concurrency))
    metrics = evaluate(details)
    _, _, model = provider_config()
    files = [DATASETS / f"intent_{name}.jsonl" for name in ("dev", "test")]
    meta = {
        "model": model,
        "split": args.split,
        "dataset_hash": files_hash(files),
        "reviewed": sum(d.get("review") in ("confirmed", "corrected") for d in details),
        "seconds": round(time.monotonic() - t0, 1),
    }
    out = write_report({"metadata": meta, "metrics": metrics, "details": details},
                       pathlib.Path(args.report_dir), f"intent_{args.split}")
    meta["git"] = json.loads(out.read_text(encoding="utf-8"))["metadata"]["git"]
    print_summary(metrics, meta)
    print(f"\n报告：{display_path(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
