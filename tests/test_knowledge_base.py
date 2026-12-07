import chromadb

from mcp.knowledge_base import KnowledgeBase, chunk_text
from test_embeddings import HashEmbedder

# 端口 1 连不上，KnowledgeBase 会退回到本地 PersistentClient（tmp_path）
UNREACHABLE = {"chroma_host": "127.0.0.1", "chroma_port": 1}
SETTINGS = chromadb.Settings(anonymized_telemetry=False)


def make_kb(tmp_path, **kwargs):
    return KnowledgeBase(chroma_path=str(tmp_path), **UNREACHABLE, **kwargs)


def test_new_model_uses_its_own_cosine_collection_and_query_embeddings(tmp_path):
    embedder = HashEmbedder()
    kb = make_kb(tmp_path, embedding_model="hash-model", embedder=embedder)

    assert kb._collection.name == "knowledge_base__hash-model"
    assert kb._collection.metadata["hnsw:space"] == "cosine"
    assert kb.doc_count == 6  # 没有旧数据时导入 6 篇默认文档
    results = kb.search("退款多久到账", top_k=3)
    assert embedder.query_calls == 1 and len(results) == 3
    assert all(-1.0 <= item["score"] <= 1.0 for item in results)


def test_first_start_migrates_chunks_from_legacy_collection(tmp_path):
    legacy_embedder = HashEmbedder(dim=8)
    legacy = chromadb.PersistentClient(path=str(tmp_path), settings=SETTINGS).create_collection(
        "knowledge_base", embedding_function=None,
    )
    docs = ["用户上传的退款补充说明", "用户上传的发票说明"]
    legacy.add(ids=["a", "b"], documents=docs, metadatas=[{"title": "退款"}, {"title": "发票"}],
               embeddings=legacy_embedder.embed_documents(docs))

    kb = make_kb(tmp_path, embedding_model="hash-model", embedder=HashEmbedder())

    migrated = kb._collection.get(include=["documents", "metadatas"])
    assert sorted(migrated["ids"]) == ["a", "b"]
    assert {m["title"] for m in migrated["metadatas"]} == {"退款", "发票"}
    assert legacy.count() == 2  # 旧 collection 保留，方便回滚


def test_rollback_and_missing_model_fall_back_to_legacy_collection(tmp_path):
    legacy = chromadb.PersistentClient(path=str(tmp_path), settings=SETTINGS).create_collection(
        "knowledge_base", embedding_function=None,
    )
    legacy.add(ids=["a"], documents=["已有内容"], embeddings=[[1.0, 0.0]])

    rolled_back = make_kb(tmp_path, embedding_model="chroma-default")
    missing = make_kb(tmp_path, embedding_model="no-such-model")

    for kb in (rolled_back, missing):
        assert kb.embedding_model == "chroma-default"
        assert kb._collection.name == "knowledge_base"
        assert kb.doc_count == 1


def test_chunk_text_keeps_short_text_and_splits_long_text_by_sentence():
    assert chunk_text("短文本") == ["短文本"]
    assert chunk_text("   ") == []
    long_text = "。".join(["这是一句比较长的测试句子"] * 60)
    chunks = chunk_text(long_text, chunk_size=100)
    assert len(chunks) > 1 and all(len(c) <= 100 for c in chunks)
