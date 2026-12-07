"""
RAG 知识库 —— 基于 ChromaDB 的真实检索实现。

功能：
  1. 文档导入：将文本切片后存入 ChromaDB（自动生成 Embedding）
  2. 语义检索：根据 query 从知识库中检索最相关的文档片段
  3. 与 MCP 工具框架集成：作为 knowledge_search 工具的真实 handler

ChromaDB 在这里的角色：
  - memory/ 中用于存储对话记忆（情景记忆 + 用户画像）
  - 这里用于存储知识库文档（RAG 检索）
  两者是不同的 collection，互不干扰。

向量模型（COMMERCEAGENT_EMBEDDING_MODEL，默认 bge-small-zh-v1.5，选型依据见 evaluation/retrieval_eval.py 的报告）：
  - 中文模型：collection 为 knowledge_base__<模型名>，cosine 空间；入库和检索都显式传向量
    （检索可以加查询指令），score = 余弦相似度
  - chroma-default：沿用旧的 knowledge_base collection 和 Chroma 默认的英文模型，用于回滚
  首次切换时，新 collection 为空会从旧 collection 复制全部切块并重新向量化；旧 collection 保留不删。
"""
import asyncio
import hashlib
import logging
import os
from typing import Any, Dict, List, Optional

import chromadb

from mcp.embeddings import CHROMA_DEFAULT, load_embedder

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "bge-small-zh-v1.5"


def chunk_text(text: str, chunk_size: int = 500) -> List[str]:
    """将长文本按 chunk_size 切片，保留语义完整性（按句号/换行切分）；线上入库和检索评测共用。"""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks = []
    current = ""
    # 按句子切分
    sentences = text.replace("\n", "。").split("。")
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(current) + len(sent) + 1 > chunk_size:
            if current:
                chunks.append(current)
            current = sent
        else:
            current = f"{current}。{sent}" if current else sent

    if current:
        chunks.append(current)

    return chunks


class KnowledgeBase:
    """
    基于 ChromaDB 的 RAG 知识库。

    向量在客户端计算（ONNX 推理），不需要调用外部 Embedding API。
    """

    COLLECTION_NAME = "knowledge_base"  # 旧 collection：Chroma 默认英文模型

    def __init__(
        self,
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        chroma_path: str = "./data/chroma",
        embedding_model: Optional[str] = None,
        embedder: Any = None,
    ):
        # 优先连接独立 ChromaDB 服务（服务端内置 embedding 模型，客户端无需下载）
        self._use_server = False
        try:
            # HttpClient 默认也会初始化 ChromaDB telemetry；显式关闭避免 posthog 兼容性错误日志。
            self._client = chromadb.HttpClient(
                host=chroma_host,
                port=chroma_port,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )
            self._client.heartbeat()
            self._use_server = True
            logger.info(f"知识库 ChromaDB 已连接: {chroma_host}:{chroma_port}")
        except Exception:
            logger.info(f"知识库 ChromaDB 服务不可用，使用本地模式: {chroma_path}")
            self._client = chromadb.PersistentClient(
                path=chroma_path,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )

        self.embedding_model, self._embedder = self._resolve_embedder(embedding_model, embedder)
        if self._embedder is None:
            # 回滚模式：旧 collection，Chroma 用默认英文模型自动向量化
            self._collection = self._client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"description": "Commerce Support Agent RAG 知识库"},
            )
        else:
            self._collection = self._client.get_or_create_collection(
                name=f"{self.COLLECTION_NAME}__{self.embedding_model}",
                metadata={
                    "description": "Commerce Support Agent RAG 知识库",
                    "embedding_model": self.embedding_model,
                    "hnsw:space": "cosine",
                },
                embedding_function=None,
            )
        logger.info(f"知识库向量模型: {self.embedding_model}（collection {self._collection.name}）")

        # 新 collection 为空时，优先从旧 collection 迁移；都没有内容才导入默认文档
        if self._collection.count() == 0 and not self._migrate_from_legacy():
            self._load_default_docs()

    @staticmethod
    def _resolve_embedder(name: Optional[str], embedder: Any) -> tuple:
        name = (name or os.getenv("COMMERCEAGENT_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()
        if name == CHROMA_DEFAULT:
            return CHROMA_DEFAULT, None
        if embedder is not None:
            return name, embedder
        try:
            return name, load_embedder(name)
        except Exception as ex:
            # 模型文件缺失时不阻塞服务启动，退回旧模型并大声告警
            logger.error(f"加载向量模型 {name} 失败，退回 {CHROMA_DEFAULT}: {ex}")
            return CHROMA_DEFAULT, None

    def _migrate_from_legacy(self) -> int:
        """把旧 collection 的全部切块复制到当前 collection 并重新向量化，返回迁移条数。"""
        if self._embedder is None:
            return 0
        try:
            legacy = self._client.get_collection(self.COLLECTION_NAME, embedding_function=None)
            data = legacy.get(include=["documents", "metadatas"])
        except Exception:
            return 0
        ids, docs = data.get("ids") or [], data.get("documents") or []
        if not ids:
            return 0
        metas = data.get("metadatas") or [{} for _ in ids]
        for start in range(0, len(ids), 256):
            batch = slice(start, start + 256)
            self._collection.add(
                ids=ids[batch],
                documents=docs[batch],
                metadatas=metas[batch],
                embeddings=self._embedder.embed_documents(docs[batch]),
            )
        logger.info(f"已从旧知识库迁移 {len(ids)} 个切块到 {self._collection.name}")
        return len(ids)

    # ── 文档管理 ──────────────────────────────────────────────────────────────

    def add_documents(self, documents: List[Dict[str, str]]) -> int:
        """
        批量导入文档到知识库。

        documents 格式: [{"title": "...", "content": "..."}, ...]
        长文档会自动切片（每片 500 字）。
        """
        ids, docs, metas = [], [], []

        for doc in documents:
            title   = doc.get("title", "")
            content = doc.get("content", "")
            chunks  = self._chunk_text(content, chunk_size=500)

            for i, chunk in enumerate(chunks):
                doc_id = hashlib.md5(f"{title}_{i}_{chunk[:50]}".encode()).hexdigest()
                ids.append(doc_id)
                docs.append(chunk)
                metas.append({"title": title, "chunk_index": i, "total_chunks": len(chunks)})

        if ids:
            if self._embedder is None:
                # 回滚模式：ChromaDB 用默认模型自动生成向量
                self._collection.add(ids=ids, documents=docs, metadatas=metas)
            else:
                self._collection.add(
                    ids=ids, documents=docs, metadatas=metas, embeddings=self._embedder.embed_documents(docs),
                )
            logger.info(f"知识库导入 {len(ids)} 个文档片段")

        return len(ids)

    async def add_documents_async(self, documents: List[Dict[str, str]]) -> int:
        """异步导入文档；ChromaDB 客户端为同步实现，因此放入线程池执行。"""
        return await asyncio.to_thread(self.add_documents, documents)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        语义检索：根据 query 返回最相关的文档片段。

        中文模型下 score 是余弦相似度；回滚模式下是 1 - L2 距离，仅供排序参考。
        """
        if self._embedder is None:
            results = self._collection.query(query_texts=[query], n_results=top_k)
        else:
            results = self._collection.query(query_embeddings=[self._embedder.embed_query(query)], n_results=top_k)

        items = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                items.append({
                    "title":    meta.get("title", ""),
                    "content":  doc,
                    "score":    round(1.0 - dist, 4),  # cosine 空间下 1 - 距离 = 余弦相似度
                    "chunk":    meta.get("chunk_index", 0),
                })

        return items

    async def search_async(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """异步检索；ChromaDB 客户端为同步实现，因此放入线程池执行。"""
        return await asyncio.to_thread(self.search, query, top_k)

    @property
    def doc_count(self) -> int:
        return self._collection.count()

    async def doc_count_async(self) -> int:
        """异步获取文档片段数量。"""
        return await asyncio.to_thread(self._collection.count)

    # ── MCP 工具 handler ─────────────────────────────────────────────────────

    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict]:
        """
        作为 MCP 工具的 handler 注册。

        MCPToolManager.register(Tool(
            name="knowledge_search",
            handler=kb.search_handler,
            ...
        ))
        """
        query = params.get("query", "")
        top_k = params.get("top_k", 5)
        return await self.search_async(query, top_k=top_k)

    # ── 内部方法 ──────────────────────────────────────────────────────────────

    def _chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        return chunk_text(text, chunk_size)

    def _load_default_docs(self) -> None:
        """导入默认知识库文档（客服场景常见问题）。"""
        default_docs = [
            {
                "title": "退款政策",
                "content": (
                    "退款政策说明。"
                    "用户在购买后 7 天内可以申请无理由退款。"
                    "退款申请提交后，系统会在 1-3 个工作日内审核。"
                    "审核通过后，款项将在 5-7 个工作日内退回原支付账户。"
                    "如果商品已发货，需要先完成退货流程才能退款。"
                    "退货运费由用户承担，除非是商品质量问题。"
                    "超过 7 天但未超过 30 天的订单，需要提供商品质量问题的证据才能退款。"
                ),
            },
            {
                "title": "订单查询",
                "content": (
                    "订单查询指南。"
                    "用户可以通过订单号查询订单状态。"
                    "订单状态包括：待支付、已支付、已发货、运输中、已签收、已完成。"
                    "如果订单显示已发货但超过 7 天未收到，可以联系客服申请查件。"
                    "物流信息通常在发货后 24 小时内更新。"
                    "如果订单显示异常，请提供订单号联系客服处理。"
                ),
            },
            {
                "title": "账户安全",
                "content": (
                    "账户安全说明。"
                    "建议用户定期修改密码，密码长度至少 8 位，包含字母和数字。"
                    "如果忘记密码，可以通过绑定的手机号或邮箱重置。"
                    "发现账户异常登录时，系统会自动锁定账户并发送通知。"
                    "用户可以在安全设置中开启两步验证，提高账户安全性。"
                    "不要将密码分享给他人，客服人员不会索要用户密码。"
                ),
            },
            {
                "title": "技术故障排查",
                "content": (
                    "常见技术问题排查。"
                    "应用崩溃：请尝试清除缓存后重启应用，如果问题持续请更新到最新版本。"
                    "登录失败 401 错误：表示认证失败，请检查用户名密码是否正确，或尝试重置密码。"
                    "页面加载慢：检查网络连接，尝试切换 WiFi 或移动数据。"
                    "支付失败：确认银行卡余额充足，检查是否开启了网上支付功能。"
                    "500 服务器错误：这是服务端问题，请稍后重试，如果持续出现请联系技术支持。"
                ),
            },
            {
                "title": "会员与积分",
                "content": (
                    "会员积分规则。"
                    "每消费 1 元累积 1 积分。"
                    "积分可以在下次购物时抵扣，100 积分 = 1 元。"
                    "会员等级分为：普通会员、银卡会员（累计消费 1000 元）、金卡会员（累计消费 5000 元）。"
                    "银卡会员享受 95 折优惠，金卡会员享受 9 折优惠。"
                    "积分有效期为 1 年，过期自动清零。"
                    "生日当月消费可获得双倍积分。"
                ),
            },
            {
                "title": "配送说明",
                "content": (
                    "配送服务说明。"
                    "标准配送：3-5 个工作日送达，免运费（订单满 99 元）。"
                    "加急配送：1-2 个工作日送达，运费 15 元。"
                    "同城配送：当日达或次日达，运费 10 元。"
                    "偏远地区可能需要额外 2-3 天。"
                    "配送时间为每天 9:00-18:00，节假日可能延迟。"
                    "如果需要修改收货地址，请在发货前联系客服。"
                ),
            },
        ]
        self.add_documents(default_docs)
        logger.info(f"已导入默认知识库: {len(default_docs)} 篇文档")


def _knowledge_fallback(params: Dict[str, Any], context: Optional[Dict[str, Any]], error: str) -> List[Dict[str, Any]]:
    """知识库不可用时返回可解释的降级结果，而不是把空错误直接交给 Agent。"""
    query = params.get("query", "")
    return [{
        "title": "知识库降级结果",
        "content": f"知识库暂时不可用，未能完成对“{query}”的语义检索。请稍后重试，或转人工客服确认。",
        "score": 0.0,
        "fallback": True,
        "error": error,
    }]


def knowledge_search_tool(kb: "KnowledgeBase") -> Any:
    """把知识库包装成 MCP 工具 knowledge_search；API 服务和离线评测共用同一份配置。"""
    from mcp.tool_manager import Tool

    return Tool(
        name="knowledge_search",
        description="搜索知识库（基于 ChromaDB 向量检索）",
        handler=kb.search_handler,
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer"},
            },
            "required": ["query"],
        },
        cache_ttl=300.0,
        supports_rerank=True,
        fallback=_knowledge_fallback,
    )
