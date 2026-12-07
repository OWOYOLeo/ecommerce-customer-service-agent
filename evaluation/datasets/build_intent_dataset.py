"""
构建意图评测集：校验 intent_items.py → 应用人工审核 → 切分 dev / test。

  - 标签必须是 IntentCategory 的取值；文本不能重复
  - 与 core/intent_recognizer.py 的 _TEMPLATES 字符 n-gram 余弦 ≥ 0.9 的条目视为泄漏，构建失败
  - 按标签分层、按 id 排序，每 5 条取第 1、4 条进 dev（约 40%），其余进 test（冻结，只用来出报告）

人工审核：
  - 首次运行（或加 --write-review）生成 intent_review.csv：全部“拿不准”的条目 + 每类抽样，
    共约 150 条；已存在时不覆盖，以免冲掉审核进度
  - 审核人在 reviewer_label 列填写自己认为正确的标签（同意就填同一个），可在 note 列写理由
  - 再次运行时：reviewer_label 覆盖原标签；报告审核条数、一致率和 Cohen's kappa，写入 intent_stats.json

用法：.venv/bin/python -m evaluation.datasets.build_intent_dataset
"""
import argparse
import collections
import csv
import json
import pathlib
import random
import sys
from typing import Dict, List

from core.intent_recognizer import IntentCategory, IntentRecognizer, _TEMPLATES, _cosine
from evaluation.datasets.intent_items import ITEMS

HERE = pathlib.Path(__file__).resolve().parent
REVIEW_PATH = HERE / "intent_review.csv"
LABELS = [c.value for c in IntentCategory]
LEAK_THRESHOLD = 0.9
REVIEW_PER_LABEL = 6


def load_items() -> List[Dict]:
    counters: Dict[str, int] = collections.Counter()
    items = []
    for label, text, source_id, uncertain in ITEMS:
        counters[label] += 1
        items.append({
            "id": f"{label}-{counters[label]:02d}",
            "text": text,
            "label": label,
            "annotator_label": label,
            "source": "ecommerce_corpus" if source_id else "handwritten",
            "source_id": source_id,
            "uncertain": bool(uncertain),
        })
    return items


def validate(items: List[Dict]) -> List[str]:
    errors = []
    texts = collections.Counter(item["text"] for item in items)
    errors += [f"文本重复: {text}" for text, n in texts.items() if n > 1]
    errors += [f"{item['id']} 标签非法: {item['label']}" for item in items if item["label"] not in LABELS]
    templates = [(cat.value, t, IntentRecognizer._local_embedding(t)) for cat, ts in _TEMPLATES.items() for t in ts]
    for item in items:
        vector = IntentRecognizer._local_embedding(item["text"])
        for cat, template, tvec in templates:
            score = _cosine(vector, tvec)
            if score >= LEAK_THRESHOLD:
                errors.append(f"{item['id']}「{item['text']}」与模板「{template}」({cat}) 过于相似 {score:.2f}")
    return errors


def split(items: List[Dict]) -> Dict[str, List[Dict]]:
    result = {"dev": [], "test": []}
    for label in LABELS:
        group = sorted((i for i in items if i["label"] == label), key=lambda i: i["id"])
        for index, item in enumerate(group):
            result["dev" if index % 5 in (0, 3) else "test"].append(item)
    return result


def write_review_sheet(items: List[Dict], split_of: Dict[str, str], seed: int = 20260930) -> int:
    rng = random.Random(seed)
    chosen = [i for i in items if i["uncertain"]]
    for label in LABELS:
        pool = [i for i in items if i["annotator_label"] == label and not i["uncertain"]]
        chosen += rng.sample(pool, min(REVIEW_PER_LABEL, len(pool)))
    chosen.sort(key=lambda i: i["id"])
    with REVIEW_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "split", "text", "annotator_label", "uncertain", "reviewer_label", "note"])
        for item in chosen:
            writer.writerow([item["id"], split_of[item["id"]], item["text"], item["annotator_label"],
                             "是" if item["uncertain"] else "", "", ""])
    return len(chosen)


def read_reviews() -> Dict[str, Dict[str, str]]:
    if not REVIEW_PATH.exists():
        return {}
    with REVIEW_PATH.open(encoding="utf-8-sig", newline="") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def cohen_kappa(pairs: List[tuple]) -> float:
    if not pairs:
        return float("nan")
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    count_a = collections.Counter(a for a, _ in pairs)
    count_b = collections.Counter(b for _, b in pairs)
    expected = sum(count_a[label] * count_b[label] for label in set(count_a) | set(count_b)) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-review", action="store_true", help="重新生成审核表（会覆盖已有审核结果）")
    args = parser.parse_args()

    items = load_items()
    errors = validate(items)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1

    split_of = {item["id"]: name for name, group in split(items).items() for item in group}
    if args.write_review or not REVIEW_PATH.exists():
        print(f"已生成审核表 {REVIEW_PATH.name}：{write_review_sheet(items, split_of)} 条")

    reviews = read_reviews()
    pairs = []
    for item in items:
        row = reviews.get(item["id"])
        reviewer = (row or {}).get("reviewer_label", "").strip()
        if not reviewer:
            item["review"] = "pending" if row else "not_sampled"
            continue
        if reviewer not in LABELS:
            print(f"{item['id']} 的 reviewer_label 非法: {reviewer}", file=sys.stderr)
            return 1
        pairs.append((item["annotator_label"], reviewer))
        item["label"] = reviewer
        item["review"] = "confirmed" if reviewer == item["annotator_label"] else "corrected"

    groups = split(items)
    for name, group in groups.items():
        path = HERE / f"intent_{name}.jsonl"
        path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in group), encoding="utf-8")

    stats = {
        "total": len(items),
        "splits": {name: len(group) for name, group in groups.items()},
        "per_label": {label: sum(i["label"] == label for i in items) for label in LABELS},
        "sources": dict(collections.Counter(i["source"] for i in items)),
        "uncertain": sum(i["uncertain"] for i in items),
        "review": {
            "sheet_rows": len(reviews),
            "reviewed": len(pairs),
            "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4) if pairs else None,
            "cohen_kappa": round(cohen_kappa(pairs), 4) if pairs else None,
            "corrected": sum(a != b for a, b in pairs),
        },
    }
    (HERE / "intent_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
