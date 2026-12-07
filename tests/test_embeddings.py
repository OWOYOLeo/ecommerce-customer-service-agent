import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from mcp.embeddings import BGE_ZH_QUERY_INSTRUCTION, OnnxEmbedder, load_embedder, pool


class FakeTokenizer:
    """每个字符一个 token，id 取字符编码；记录收到的文本。"""

    def __init__(self):
        self.batches = []

    def encode_batch(self, texts):
        self.batches.append(list(texts))
        width = max(len(t) for t in texts)
        return [
            SimpleNamespace(
                ids=[ord(c) for c in t] + [0] * (width - len(t)),
                attention_mask=[1] * len(t) + [0] * (width - len(t)),
                type_ids=[0] * width,
            )
            for t in texts
        ]


class FakeSession:
    """隐藏状态 = [token id, 1.0]；记录每次输入的字段名。"""

    def __init__(self, with_token_types=True):
        self.feeds = []
        names = ["input_ids", "attention_mask"] + (["token_type_ids"] if with_token_types else [])
        self._inputs = [SimpleNamespace(name=n) for n in names]

    def get_inputs(self):
        return self._inputs

    def run(self, _, feed):
        self.feeds.append(set(feed))
        ids = feed["input_ids"].astype(np.float32)
        return [np.stack([ids, np.ones_like(ids)], axis=-1)]


def make_embedder(**kwargs):
    tokenizer, session = FakeTokenizer(), FakeSession(kwargs.pop("with_token_types", True))
    embedder = OnnxEmbedder("fake", None, tokenizer=tokenizer, session=session, **kwargs)
    return embedder, tokenizer, session


def test_pooling_normalizes_and_ignores_padding():
    hidden = np.array([[[3.0, 4.0], [100.0, 0.0]], [[0.0, 2.0], [0.0, 0.0]]])
    mask = np.array([[1, 0], [1, 1]])

    cls = pool(hidden, mask, "cls")
    mean = pool(hidden, mask, "mean")

    assert np.allclose(cls[0], [0.6, 0.8])
    assert np.allclose(mean[0], [0.6, 0.8])  # 第二个 token 是 padding，不参与平均
    assert np.allclose(np.linalg.norm(mean, axis=1), 1.0)
    with pytest.raises(ValueError):
        pool(hidden, mask, "max")


def test_embedder_batches_and_prefixes_query_instruction():
    embedder, tokenizer, session = make_embedder(pooling="cls", query_instruction="检索：", batch_size=2)

    docs = embedder.embed_documents(["甲", "乙", "丙"])
    query = embedder.embed_query("退款")

    assert len(docs) == 3 and len(tokenizer.batches) == 3  # 3 条文档分 2 批 + 1 次查询
    assert tokenizer.batches[-1] == ["检索：退款"]
    assert np.allclose(np.linalg.norm(np.array(docs), axis=1), 1.0)
    assert len(query) == 2
    assert "token_type_ids" in session.feeds[0]


def test_embedder_skips_token_types_when_model_has_none():
    embedder, _, session = make_embedder(pooling="mean", with_token_types=False)
    embedder.embed_documents(["你好"])
    assert session.feeds[0] == {"input_ids", "attention_mask"}


def test_load_embedder_reports_unknown_or_missing_models(tmp_path):
    with pytest.raises(ValueError):
        load_embedder("no-such-model", root=tmp_path)
    with pytest.raises(FileNotFoundError, match="python -m mcp.embeddings download bge-small-zh-v1.5"):
        load_embedder("bge-small-zh-v1.5", root=tmp_path)


def test_bge_instruction_constant_matches_model_card():
    assert BGE_ZH_QUERY_INSTRUCTION == "为这个句子生成表示以用于检索相关文章："


class HashEmbedder:
    """测试用确定性向量器：字符哈希到 16 维并归一化；记录查询次数。"""

    name = "hash"

    def __init__(self, dim: int = 16):
        self.dim = dim
        self.query_calls = 0

    def _vector(self, text):
        vec = np.zeros(self.dim)
        for ch in text:
            vec[int(hashlib.md5(ch.encode()).hexdigest(), 16) % self.dim] += 1
        return (vec / (np.linalg.norm(vec) or 1)).tolist()

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        self.query_calls += 1
        return self._vector(text)
