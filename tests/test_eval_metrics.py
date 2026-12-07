import math

import pytest

from evaluation.intent_eval import classification_report, evaluate, top_confusions
from evaluation.retrieval_eval import VectorIndex, mrr_at_k, ndcg_at_k, recall_at_k, relevant_chunks
from test_embeddings import HashEmbedder


# ── 检索指标 ──────────────────────────────────────────────────────────────────

def test_retrieval_metrics_match_hand_computation():
    ranked = ["c", "a", "x", "b"]
    relevant = {"a", "b"}

    assert recall_at_k(ranked, relevant, 1) == 0.0
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 4) == 1.0
    assert mrr_at_k(ranked, relevant) == 0.5
    expected_ndcg = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(ranked, relevant) == pytest.approx(expected_ndcg)
    assert mrr_at_k(["x"], relevant) == 0.0


def test_relevance_is_defined_by_answer_snippets_ignoring_whitespace():
    chunks = [
        {"id": "退款#0", "text": "审核通过后，款项将在 5-7 个工作日内退回原支付账户。"},
        {"id": "配送#0", "text": "标准配送：3-5 个工作日送达。"},
    ]
    query = {"answers": ["款项将在5-7个工作日内退回"]}
    assert relevant_chunks(query, chunks) == {"退款#0"}
    assert relevant_chunks({"answers": []}, chunks) == set()


def test_vector_index_ranks_identical_text_first():
    index = VectorIndex(HashEmbedder(), ["a", "b", "c"], ["退款到账时间", "配送时效说明", "发票开具"])
    hits = index.search("退款到账时间", k=2)
    assert hits[0][0] == "a" and hits[0][1] == pytest.approx(1.0)
    assert len(hits) == 2


# ── 意图指标 ──────────────────────────────────────────────────────────────────

def test_classification_report_includes_clinc_style_oos_metrics():
    gold = ["refund", "refund", "other", "other", "invoice"]
    pred = ["refund", "invoice", "other", "query", "invoice"]

    report = classification_report(gold, pred)

    # 报告保留 4 位小数
    assert report["accuracy"] == pytest.approx(3 / 5, abs=1e-4)
    assert report["in_scope_accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert report["oos_recall"] == pytest.approx(1 / 2, abs=1e-4)
    assert report["oos_precision"] == 1.0
    assert report["per_class"]["refund"] == {"precision": 1.0, "recall": 0.5, "f1": pytest.approx(0.6667, abs=1e-4),
                                             "support": 2}
    assert top_confusions(gold, pred)[0]["count"] == 1


def test_evaluate_reports_ablation_per_source():
    details = [
        {"gold": "refund", "pred": "refund", "llm_failed": False, "source": "handwritten",
         "source_intents": {"llm": "refund", "embedding": "billing", "pattern": "refund"}},
        {"gold": "logistics", "pred": "order_status", "llm_failed": True, "source": "ecommerce_corpus",
         "source_intents": {"llm": "other", "embedding": "logistics", "pattern": "order_status"}},
    ]

    metrics = evaluate(details)

    assert metrics["accuracy"] == 0.5
    assert metrics["ablation"]["llm"]["accuracy"] == 0.5
    assert metrics["ablation"]["embedding"]["accuracy"] == 0.5
    assert metrics["ablation"]["pattern"]["accuracy"] == 0.5
    assert metrics["llm_failures"] == 1
    assert metrics["accuracy_by_source"] == {"ecommerce_corpus": 0.0, "handwritten": 1.0}


def test_duplicate_chunks_in_ranking_are_counted_once():
    from evaluation.retrieval_eval import query_metrics

    metrics = query_metrics(["a", "a", "b", "a"], {"a", "b"})
    assert metrics["ndcg@10"] == 1.0
    assert metrics["recall@3"] == 1.0
