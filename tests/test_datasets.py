import collections
import json
import pathlib

from core.intent_recognizer import IntentCategory
from evaluation.datasets import build_intent_dataset, build_kb_queries

DATASETS = pathlib.Path(__file__).resolve().parent.parent / "evaluation" / "datasets"


def read_jsonl(name):
    return [json.loads(line) for line in (DATASETS / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def test_intent_items_are_valid_and_do_not_leak_templates():
    items = build_intent_dataset.load_items()
    assert build_intent_dataset.validate(items) == []
    counts = collections.Counter(item["label"] for item in items)
    assert set(counts) == {c.value for c in IntentCategory}
    assert all(n >= 20 for n in counts.values())
    assert counts["other"] >= 50


def test_intent_splits_are_disjoint_and_cover_every_label():
    dev, test = read_jsonl("intent_dev.jsonl"), read_jsonl("intent_test.jsonl")
    assert not {r["id"] for r in dev} & {r["id"] for r in test}
    assert len(dev) + len(test) == len(build_intent_dataset.load_items())
    labels = {c.value for c in IntentCategory}
    assert {r["label"] for r in dev} == labels and {r["label"] for r in test} == labels


def test_kb_queries_are_valid_against_the_corpus():
    queries = json.loads((DATASETS / "kb_queries_source.json").read_text(encoding="utf-8"))
    assert build_kb_queries.validate(queries, build_kb_queries.load_chunks()) == []


def test_kb_query_splits_are_disjoint_and_complete():
    source = {q["id"] for q in json.loads((DATASETS / "kb_queries_source.json").read_text(encoding="utf-8"))}
    dev = {q["id"] for q in read_jsonl("kb_queries_dev.jsonl")}
    test = {q["id"] for q in read_jsonl("kb_queries_test.jsonl")}
    assert not dev & test
    assert dev | test == source


def test_cohen_kappa_matches_hand_computation():
    pairs = [("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")]
    # 观察一致 0.75；期望一致 = (2*1 + 2*3) / 16 = 0.5；kappa = (0.75 - 0.5) / 0.5 = 0.5
    assert build_intent_dataset.cohen_kappa(pairs) == 0.5
