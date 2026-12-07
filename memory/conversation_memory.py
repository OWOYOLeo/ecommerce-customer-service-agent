"""
亮点：多轮对话记忆管理

三级记忆架构，模拟人类记忆机制：
  1. 工作记忆（Redis）—— 当前会话的最近 N 条消息，毫秒级读写
  2. 情景记忆（ChromaDB）—— 每个会话一条滚动摘要，新会话按语义检索同一用户的其它会话
  3. 用户画像（ChromaDB）—— 从对话中提炼的长期偏好和实体

关键设计：
  - 上下文构建时三级记忆融合，按重要性 + 时效性排序
  - 工作记忆超过阈值时自动压缩（LLM 摘要），防止 context 爆炸
  - 每轮对话后用一次 LLM 调用同时更新用户画像和会话摘要
  - 匿名用户不读写长期记忆，避免不同访客之间串记忆
  - Embedding 由 ChromaDB 默认向量函数生成，不依赖外部 Embedding API
"""
import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional

import chromadb
import redis.asyncio as redis

from core.llm_gate import background_llm, create_llm_client
from core.llm_utils import extract_text_content

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    """读取可选浮点配置；错误配置不应阻塞服务启动。"""
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        logger.warning("忽略非法浮点配置 %s=%r", name, os.getenv(name))
        return default


class MsgRole(Enum):
    USER      = "user"
    ASSISTANT = "assistant"
    SYSTEM    = "system"


@dataclass
class Message:
    role:       MsgRole
    content:    str
    timestamp:  datetime = field(default_factory=datetime.now)
    metadata:   Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryContext:
    """传给 Agent 的完整上下文。"""
    recent_messages:  List[Message]   # 工作记忆：最近对话
    relevant_history: List[str]       # 情景记忆：同一用户其它会话的相关摘要
    user_profile:     Dict[str, Any]  # 用户画像：偏好、常用实体
    summary:          str             # 当前会话摘要（压缩后）

    @staticmethod
    def _clean(text: str) -> str:
        """移除 Unicode 代理字符，防止编码错误。"""
        return text.encode("utf-8", errors="ignore").decode("utf-8")

    def to_prompt_text(self) -> str:
        """将记忆上下文格式化为 LLM 可用的文本。"""
        parts = []
        if self.summary:
            parts.append(f"[会话摘要]\n{self._clean(self.summary)}")
        if self.relevant_history:
            parts.append("[历史会话摘要]\n" + "\n".join(f"- {self._clean(h)}" for h in self.relevant_history))
        if self.user_profile:
            parts.append(f"[用户画像]\n{self._clean(json.dumps(self.user_profile, ensure_ascii=False))}")
        if self.recent_messages:
            parts.append("[最近对话]")
            for m in self.recent_messages[-8:]:
                parts.append(f"{m.role.value}: {self._clean(m.content)}")
        return "\n\n".join(parts)


class MemoryManager:
    """
    三级记忆管理器。

    工作记忆存 Redis（TTL 24h），情景记忆和用户画像存 ChromaDB（持久化）。
    """

    WORKING_MAX   = 20    # 工作记忆最大条数，超过则触发压缩
    COMPRESS_AT   = 15    # 达到此条数时压缩，保留摘要 + 最近 5 条
    HISTORY_TOP_K = 3     # 情景记忆检索并注入 prompt 的条数（唯一控制点）
    SUMMARY_MAX_CHARS = 800
    # 画像规模上限：画像每轮都要整份重新输出，限制规模才能让输出长度有上界
    PROFILE_MAX_PREFERENCES = 5
    PROFILE_MAX_ENTITY_KINDS = 8
    PROFILE_MAX_ENTITY_ITEMS = 5
    LONG_TERM_MAX_TOKENS = 1024
    PROFILE_DOC_PREFIX = "user_profile:"
    EPISODE_DOC_PREFIX = "episode:"
    # 默认 collection 使用 l2 距离，向量已归一化：距离 = 2 - 2 * cos，1.6 约等于 cos >= 0.2。
    # 默认向量模型对中文区分度低，阈值偏宽松；可根据检索日志里的距离调整。
    EPISODIC_MAX_DISTANCE = _env_float("COMMERCEAGENT_EPISODIC_MAX_DISTANCE", 1.6)
    # 这些 user_id 会被多个访客共用，不能读写跨会话的长期记忆。
    SHARED_USER_IDS = frozenset({"", "anonymous"})

    def __init__(
        self,
        redis_url:    str = "redis://localhost:6379/0",
        chroma_host:  str = "localhost",
        chroma_port:  int = 8000,
        chroma_path:  str = "./data/chroma",
        api_key:      str = "",
        base_url:     Optional[str] = None,
        model:        str = "claude-3-5-sonnet-20241022",
    ):
        self._client = create_llm_client(api_key, base_url)
        self._model  = model

        self._redis = redis.from_url(redis_url, decode_responses=True)

        # ChromaDB：优先连接独立服务（docker compose 模式），连不上则降级为本地嵌入式
        try:
            # HttpClient 默认也会初始化 ChromaDB telemetry；显式关闭避免 posthog 兼容性错误日志。
            chroma = chromadb.HttpClient(
                host=chroma_host,
                port=chroma_port,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )
            chroma.heartbeat()  # 测试连接
            logger.info(f"ChromaDB 已连接: {chroma_host}:{chroma_port}")
        except Exception:
            logger.info(f"ChromaDB 服务不可用，使用本地嵌入式模式: {chroma_path}")
            chroma = chromadb.PersistentClient(
                path=chroma_path,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )

        # 情景记忆：每个会话一条滚动摘要，供新会话跨会话检索
        self._episodic = chroma.get_or_create_collection("episodic")
        # 用户画像：存储提炼出的偏好和实体
        self._profile  = chroma.get_or_create_collection("user_profile")

    # ── 写入 ──────────────────────────────────────────────────────────────────

    async def add_message(
        self,
        user_id: str,
        conv_id: str,
        role:    MsgRole,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """将一条消息写入工作记忆，超阈值时自动压缩。"""
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        clean_metadata = {
            self._safe_text(k): self._safe_metadata_value(v)
            for k, v in (metadata or {}).items()
        }
        msg = Message(role=role, content=self._safe_text(content), metadata=clean_metadata)
        key = self._wm_key(user_id, conv_id)

        # 追加到 Redis 列表（左推，最新在前）
        await self._redis.lpush(key, json.dumps({
            "role":      msg.role.value,
            "content":   msg.content,
            "ts":        msg.timestamp.isoformat(),
            "metadata":  msg.metadata,
        }))
        await self._redis.expire(key, 86400)  # 24h TTL

        # 超过压缩阈值时触发压缩
        if await self._redis.llen(key) >= self.COMPRESS_AT:
            await self._compress(user_id, conv_id)

    async def update_long_term_memory(self, user_id: str, conv_id: str) -> None:
        """
        每轮对话后在后台更新长期记忆，只调用一次 LLM，同时产出：
          1. 用户画像（偏好、关键实体）→ user_profile
          2. 当前会话的滚动摘要 → episodic（按 conv_id 覆盖写，每个会话一条）

        匿名用户不写长期记忆，避免不同访客之间共享画像和历史。
        """
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        if self._is_shared_identity(user_id):
            return
        messages = await self._get_working_memory(user_id, conv_id)
        if not messages:
            return

        current_profile = await self._get_profile(user_id)
        # 工作记忆压缩后，早期内容只保留在 Redis 摘要里；带上它，会话摘要才能覆盖整个会话。
        early_summary = await self._redis.get(self._summary_key(user_id, conv_id)) or ""

        text = self._safe_text("\n".join(f"{m.role.value}: {m.content}" for m in messages[-10:]))
        profile_ctx = json.dumps(current_profile, ensure_ascii=False) if current_profile else "{}"
        # 画像每轮都要整份重新输出，不限规模就会越积越长，最终超过 max_tokens 被截断
        prompt = f"""根据以下对话和已有用户画像完成两件事，返回 JSON：
1. 提炼或更新用户偏好和关键实体：合并意思相近的条目，偏好最多 {self.PROFILE_MAX_PREFERENCES} 条，实体最多 {self.PROFILE_MAX_ENTITY_KINDS} 类、每类最多 {self.PROFILE_MAX_ENTITY_ITEMS} 项，只保留最近、最有用的；
2. 用 1-3 句话总结本次会话：用户的问题、涉及的关键实体（订单号、金额、错误码等）、当前进展或待办。

早期对话摘要:
{early_summary or "无"}

最近对话:
{text}

已有画像:
{profile_ctx}

只输出一行紧凑 JSON，不要缩进、换行或代码块。格式: {{"preferences": ["..."], "entities": {{"产品": [], "问题类型": []}}, "session_summary": "..."}}"""
        prompt = self._safe_text(prompt)

        try:
            # 用户已经拿到回复了，这次调用是后台任务：只占后台名额，高峰时给前台对话让路
            with background_llm():
                resp = await self._client.messages.create(
                    model=self._model, max_tokens=self.LONG_TERM_MAX_TOKENS, temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                )
            if getattr(resp, "stop_reason", None) == "max_tokens":
                logger.warning(f"更新长期记忆失败: 输出超过 {self.LONG_TERM_MAX_TOKENS} tokens 被截断（{user_id}）")
                return
            raw = extract_text_content(resp.content)
            s, e = raw.find("{"), raw.rfind("}") + 1
            data = json.loads(raw[s:e])
        except Exception as ex:
            logger.warning(f"更新长期记忆失败: {ex}")
            return

        session_summary = self._safe_text(data.pop("session_summary", "")).strip()
        # 模型不一定严格遵守规模限制，写库前再截一次，画像不会无限膨胀
        data = self._clamp_profile(data)
        updated_at = datetime.now().isoformat()

        try:
            # 直接传 documents，由 ChromaDB 默认向量函数生成 embedding
            await asyncio.to_thread(
                self._profile.upsert,
                ids=[self._profile_doc_id(user_id)],
                documents=[self._safe_text(json.dumps(data, ensure_ascii=False))],
                metadatas=[{"user_id": user_id, "conv_id": conv_id, "updated_at": updated_at}],
            )
            logger.info(f"用户画像已更新: {user_id}")
        except Exception as ex:
            logger.warning(f"更新用户画像失败: {ex}")

        if session_summary:
            await self._upsert_episode(user_id, conv_id, session_summary, updated_at)

    # ── 读取 ──────────────────────────────────────────────────────────────────

    async def get_context(self, user_id: str, conv_id: str, query: str = "") -> MemoryContext:
        """
        构建完整的记忆上下文。

        query 用于从情景记忆中检索同一用户其它会话里语义相关的摘要。
        """
        # 1. 工作记忆（当前会话最近消息）
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        query = self._safe_text(query)

        recent = await self._get_working_memory(user_id, conv_id)

        # 2. 情景记忆（同一用户其它会话的摘要）
        history = await self._search_episodic(
            user_id,
            conv_id,
            query or (recent[-1].content if recent else ""),
        )

        # 3. 用户画像
        profile = await self._get_profile(user_id)

        # 4. 会话摘要（如果已压缩过）
        summary = await self._redis.get(self._summary_key(user_id, conv_id)) or ""

        return MemoryContext(
            recent_messages=recent,
            relevant_history=history,
            user_profile=profile,
            summary=summary,
        )

    # ── 压缩（防止 context 爆炸）─────────────────────────────────────────────

    async def _compress(self, user_id: str, conv_id: str) -> None:
        """
        工作记忆压缩：
          1. 用 LLM 对旧消息生成摘要
          2. 摘要合并后存 Redis（覆盖旧摘要）
          3. 工作记忆只保留最近 5 条

        跨会话检索用的会话摘要由 update_long_term_memory() 维护，它会读取这里的
        Redis 摘要，因此压缩后的早期内容不会丢，也不会在 episodic 里重复写入。
        """
        messages = await self._get_working_memory(user_id, conv_id)
        if len(messages) < self.COMPRESS_AT:
            return

        to_compress = messages[:-5]   # 保留最近 5 条
        keep        = messages[-5:]

        # LLM 摘要
        text = self._safe_text("\n".join(f"{m.role.value}: {m.content}" for m in to_compress))
        prompt = self._safe_text(f"用 2-3 句话总结以下对话的关键信息：\n{text}")
        try:
            resp = await self._client.messages.create(
                model=self._model, max_tokens=256, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            summary = self._safe_text(extract_text_content(resp.content)).strip()
        except Exception:
            summary = f"对话包含 {len(to_compress)} 条消息（摘要生成失败）"

        # 存摘要到 Redis
        skey = self._summary_key(user_id, conv_id)
        old_summary = await self._redis.get(skey) or ""
        new_summary = await self._merge_summary(old_summary, summary)
        await self._redis.setex(skey, 86400, new_summary)

        # 重置工作记忆为最近 5 条
        key = self._wm_key(user_id, conv_id)
        await self._redis.delete(key)
        for m in reversed(keep):
            await self._redis.lpush(key, json.dumps({
                "role": m.role.value, "content": m.content,
                "ts": m.timestamp.isoformat(), "metadata": m.metadata,
            }))
        await self._redis.expire(key, 86400)
        logger.info(f"工作记忆压缩完成: {user_id}/{conv_id}，摘要 {len(summary)} 字")

    # ── 内部辅助 ──────────────────────────────────────────────────────────────

    async def _get_working_memory(self, user_id: str, conv_id: str) -> List[Message]:
        key  = self._wm_key(user_id, conv_id)
        raws = await self._redis.lrange(key, 0, self.WORKING_MAX - 1)
        msgs = []
        for raw in reversed(raws):  # Redis lpush 最新在前，reversed 还原时序
            d = json.loads(raw)
            msgs.append(Message(
                role=MsgRole(d["role"]),
                content=d["content"],
                timestamp=datetime.fromisoformat(d["ts"]),
                metadata=d.get("metadata", {}),
            ))
        return msgs

    async def _search_episodic(self, user_id: str, conv_id: str, query: str) -> List[str]:
        """
        语义检索同一用户其它会话的摘要（跨会话记忆）。

        当前会话已由 Redis 工作记忆和会话摘要覆盖，这里只查其它会话；
        距离超过阈值的结果视为无关，不注入上下文。
        """
        user_id = self._safe_text(user_id)
        query_text = self._safe_text(query).strip()
        if not query_text or self._is_shared_identity(user_id):
            return []
        try:
            # ChromaDB 的 where 顶层只能有一个操作符，多个条件必须用 $and 组合。
            results = await self._query_episodic(
                query_text,
                n_results=self.HISTORY_TOP_K,
                where={"$and": [
                    {"user_id": {"$eq": user_id}},
                    {"conv_id": {"$ne": self._safe_text(conv_id)}},
                ]},
            )
        except Exception as ex:
            logger.warning(f"情景记忆检索失败: {ex}")
            return []

        candidates = self._episode_candidates(results)
        hits = [text for distance, text in candidates if distance <= self.EPISODIC_MAX_DISTANCE]
        logger.info(
            "情景记忆检索: user=%s 候选 %d 条，命中 %d 条（距离阈值 %.2f），候选距离=%s",
            user_id,
            len(candidates),
            len(hits),
            self.EPISODIC_MAX_DISTANCE,
            [round(distance, 3) for distance, _ in candidates],
        )
        return self._dedupe_texts(hits)[: self.HISTORY_TOP_K]

    async def _upsert_episode(self, user_id: str, conv_id: str, summary: str, updated_at: str) -> None:
        """写入或覆盖当前会话的滚动摘要，保证每个会话在 episodic 中只有一条。"""
        try:
            await asyncio.to_thread(
                self._episodic.upsert,
                ids=[self._episode_doc_id(user_id, conv_id)],
                documents=[self._safe_text(summary)[: self.SUMMARY_MAX_CHARS]],
                metadatas=[{
                    "user_id": user_id,
                    "conv_id": conv_id,
                    "ts": updated_at,
                    "kind": "session_summary",
                }],
            )
            logger.info(f"会话摘要已更新: {user_id}/{conv_id}")
        except Exception as ex:
            logger.warning(f"更新会话摘要失败: {ex}")

    async def _get_profile(self, user_id: str) -> Dict[str, Any]:
        """获取用户画像（取最新一条）；匿名用户没有画像。"""
        if self._is_shared_identity(user_id):
            return {}
        try:
            doc_id = self._profile_doc_id(user_id)
            direct = await asyncio.to_thread(self._profile.get, ids=[doc_id])
            if direct.get("documents"):
                return json.loads(direct["documents"][0])

            results = await asyncio.to_thread(self._profile.get, where={"user_id": user_id})
            return self._latest_profile_from_results(results)
        except Exception:
            pass
        return {}

    async def close(self) -> None:
        """关闭异步 Redis 连接。"""
        await self._redis.aclose()

    @staticmethod
    def _wm_key(user_id: str, conv_id: str) -> str:
        return f"wm:{user_id}:{conv_id}"

    @staticmethod
    def _summary_key(user_id: str, conv_id: str) -> str:
        return f"summary:{user_id}:{conv_id}"

    @classmethod
    def _clamp_profile(cls, data: Dict[str, Any]) -> Dict[str, Any]:
        """只保留 preferences / entities，去重并按上限截断；超出时保留最后（最新）的条目。"""

        def items(values: Any, limit: int) -> List[str]:
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, list):
                return []
            unique = list(dict.fromkeys(cls._safe_text(v).strip() for v in values))
            return [v for v in unique if v][-limit:]

        entities = data.get("entities") if isinstance(data.get("entities"), dict) else {}
        clamped_entities: Dict[str, List[str]] = {}
        for kind, values in entities.items():
            kept = items(values, cls.PROFILE_MAX_ENTITY_ITEMS)
            if kept:
                clamped_entities[cls._safe_text(kind)] = kept
        return {
            "preferences": items(data.get("preferences"), cls.PROFILE_MAX_PREFERENCES),
            "entities": dict(list(clamped_entities.items())[: cls.PROFILE_MAX_ENTITY_KINDS]),
        }

    @classmethod
    def _profile_doc_id(cls, user_id: str) -> str:
        return f"{cls.PROFILE_DOC_PREFIX}{user_id}"

    @classmethod
    def _episode_doc_id(cls, user_id: str, conv_id: str) -> str:
        return f"{cls.EPISODE_DOC_PREFIX}{user_id}:{conv_id}"

    @classmethod
    def _is_shared_identity(cls, user_id: str) -> bool:
        """匿名或空 user_id 会被多个访客共用，不能读写跨会话的长期记忆。"""
        return (user_id or "").strip().lower() in cls.SHARED_USER_IDS

    @staticmethod
    def _safe_text(value: Any) -> str:
        """转成 ChromaDB 可接受的普通 UTF-8 字符串。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    @classmethod
    def _safe_metadata_value(cls, value: Any) -> Any:
        """递归清洗 metadata，避免 Redis/ChromaDB 后续读写遇到非法 UTF-8。"""
        if isinstance(value, str):
            return cls._safe_text(value)
        if isinstance(value, dict):
            return {cls._safe_text(k): cls._safe_metadata_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._safe_metadata_value(v) for v in value]
        return value

    async def _query_episodic(
        self,
        query_text: str,
        n_results: int,
        where: Dict[str, Any],
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self._episodic.query,
            query_texts=[query_text],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    @staticmethod
    def _episode_candidates(results: Dict[str, Any]) -> List[tuple[float, str]]:
        """把 query 结果整理成按距离升序的 (距离, 带日期前缀的摘要)。"""
        def first_row(key: str) -> List[Any]:
            rows = results.get(key) or []
            return rows[0] if rows and isinstance(rows[0], list) else rows

        candidates: List[tuple[float, str]] = []
        for doc, metadata, distance in zip(
            first_row("documents"), first_row("metadatas"), first_row("distances")
        ):
            if not isinstance(doc, str) or not doc.strip() or distance is None:
                continue
            date = str((metadata or {}).get("ts", ""))[:10]
            text = f"[{date}] {doc.strip()}" if date else doc.strip()
            candidates.append((float(distance), text))
        return sorted(candidates, key=lambda item: item[0])

    @staticmethod
    def _dedupe_texts(values: List[str]) -> List[str]:
        seen = set()
        deduped: List[str] = []
        for value in values:
            text = value.strip()
            if not text or text in seen:
                continue
            seen.add(text)
            deduped.append(text)
        return deduped

    async def _merge_summary(self, old_summary: str, new_summary: str) -> str:
        old_summary = self._safe_text(old_summary).strip()
        new_summary = self._safe_text(new_summary).strip()
        if not old_summary:
            return new_summary[: self.SUMMARY_MAX_CHARS]
        if not new_summary:
            return old_summary[: self.SUMMARY_MAX_CHARS]

        prompt = self._safe_text(
            f"""你是对话摘要器。请把下面两段摘要合并为一段不超过 {self.SUMMARY_MAX_CHARS} 个中文字符的摘要。
保留：用户偏好、关键实体、待办事项、约束条件、未解决问题。
只输出摘要正文，不要编号，不要解释。

旧摘要:
{old_summary}

新增摘要:
{new_summary}
"""
        )
        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=256,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            merged = self._safe_text(extract_text_content(resp.content)).strip()
            if merged:
                return merged[: self.SUMMARY_MAX_CHARS]
        except Exception as ex:
            logger.warning(f"合并摘要失败，回退为截断拼接: {ex}")

        merged = self._safe_text(f"{old_summary}\n{new_summary}").strip()
        return merged[-self.SUMMARY_MAX_CHARS :]

    @staticmethod
    def _latest_profile_from_results(results: Dict[str, Any]) -> Dict[str, Any]:
        documents = results.get("documents") or []
        metadatas = results.get("metadatas") or []
        if not documents:
            return {}

        candidates: List[tuple[str, Dict[str, Any], str]] = []
        for idx, doc in enumerate(documents):
            if not doc:
                continue
            metadata = metadatas[idx] if idx < len(metadatas) and isinstance(metadatas[idx], dict) else {}
            ts = str(metadata.get("updated_at") or metadata.get("ts") or "")
            candidates.append((ts, metadata, doc))

        if not candidates:
            return {}

        candidates.sort(key=lambda item: item[0], reverse=True)
        latest_doc = candidates[0][2]
        try:
            return json.loads(latest_doc)
        except Exception:
            return {}
