import math

import pytest

from evaluation.retrieval_eval import BM25Index, bigram_tokens, build_index, jieba_tokens


def test_bigram_tokens_split_chinese_runs_and_keep_numbers_whole():
    assert bigram_tokens("登录报401错误！") == ["登录", "录报", "401", "错误"]
    assert bigram_tokens("能退吗") == ["能退", "退吗"]
    assert bigram_tokens("VIP 吗") == ["vip", "吗"]


def test_jieba_tokens_drop_punctuation():
    tokens = jieba_tokens("退款，多久到账？")
    assert "退款" in tokens
    assert not {"，", "？"} & set(tokens)


def test_bm25_score_matches_hand_computation():
    index = BM25Index(str.split, ["0", "1", "2"], ["a b", "a c c", "d"])

    hits = index.search("c", k=3)

    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    norm = 1.5 * (1 - 0.75 + 0.75 * 3 / 2)  # 文档长 3，平均长 2
    assert hits[0][0] == "1"
    assert hits[0][1] == pytest.approx(idf * 2 * 2.5 / (2 + norm))
    assert [score for _, score in hits[1:]] == [0.0, 0.0]


def test_bm25_rare_term_outweighs_common_term():
    index = BM25Index(str.split, ["common", "rare"], ["退款 规则", "退款 发票"])
    # “退款”两篇都有，“发票”只在一篇：同时出现两个词时，含稀有词的文档排第一
    assert index.search("退款 发票", k=1)[0][0] == "rare"


def test_build_index_uses_bm25_without_loading_an_embedder():
    chunks = [{"id": "退款#0", "text": "退款到账时间"}, {"id": "配送#0", "text": "配送时效"}]
    index = build_index("bm25-bigram", chunks, use_instruction=None)
    assert isinstance(index, BM25Index)
    assert index.search("退款多久到账", k=1)[0][0] == "退款#0"
