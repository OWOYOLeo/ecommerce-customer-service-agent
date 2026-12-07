import asyncio
import json
import uuid

import chromadb

from memory.conversation_memory import MemoryContext, MemoryManager, MsgRole

# 用真实的内存版 ChromaDB，验证 where 过滤语法与当前 chromadb 版本兼容。
_CHROMA = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))

run = asyncio.run


class FakeRedis:
    def __init__(self):
        self.lists = {}
        self.values = {}

    async def lpush(self, key, value):
        self.lists.setdefault(key, []).insert(0, value)

    async def lrange(self, key, start, end):
        return self.lists.get(key, [])[start:end + 1]

    async def llen(self, key):
        return len(self.lists.get(key, []))

    async def expire(self, key, ttl):
        return True

    async def delete(self, key):
        self.lists.pop(key, None)
        self.values.pop(key, None)

    async def get(self, key):
        return self.values.get(key)

    async def setex(self, key, ttl, value):
        self.values[key] = value


class FakeLLM:
    """按顺序返回预设文本，并记录每次请求的 prompt。"""

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.prompts = []
        owner = self

        class Messages:
            async def create(inner, **kwargs):
                owner.prompts.append(kwargs["messages"][0]["content"])
                text = owner.replies.pop(0)
                return type("Response", (), {"content": [{"type": "text", "text": text}]})()

        self.messages = Messages()


class RecordingEpisodic:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def query(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


def make_manager(replies=()):
    manager = MemoryManager.__new__(MemoryManager)
    suffix = uuid.uuid4().hex[:8]
    manager._episodic = _CHROMA.create_collection(f"episodic_{suffix}")
    manager._profile = _CHROMA.create_collection(f"user_profile_{suffix}")
    manager._redis = FakeRedis()
    manager._client = FakeLLM(replies)
    manager._model = "test-model"
    return manager


def memory_reply(session_summary, preferences=(), entities=None):
    return json.dumps(
        {"preferences": list(preferences), "entities": entities or {}, "session_summary": session_summary},
        ensure_ascii=False,
    )


def test_new_session_retrieves_only_other_sessions_of_same_user():
    manager = make_manager()
    # 这里只验证过滤条件，不依赖默认向量模型对中文的区分度。
    manager.EPISODIC_MAX_DISTANCE = 4.0
    run(manager._upsert_episode("u1", "conv_a", "用户咨询订单 #A123 物流一直没有更新。", "2026-09-28T10:00:00"))
    run(manager._upsert_episode("u1", "conv_b", "用户询问如何开具电子发票。", "2026-09-29T09:00:00"))
    run(manager._upsert_episode("u2", "conv_x", "另一位用户申请退款。", "2026-09-29T09:30:00"))

    history = run(manager._search_episodic("u1", "conv_b", "我上次问的订单物流怎么样了"))

    assert history == ["[2026-09-28] 用户咨询订单 #A123 物流一直没有更新。"]


def test_get_context_in_new_session_includes_previous_session_summary():
    manager = make_manager([memory_reply("用户咨询订单 #A123 物流未更新。")])
    manager.EPISODIC_MAX_DISTANCE = 4.0
    run(manager.add_message("u1", "conv_a", MsgRole.USER, "我的订单 #A123 物流一直没更新"))
    run(manager.update_long_term_memory("u1", "conv_a"))

    context = run(manager.get_context("u1", "conv_b", query="上次那个订单怎么样了"))

    assert context.recent_messages == []
    assert len(context.relevant_history) == 1
    assert "#A123" in context.relevant_history[0]
    assert "#A123" in context.to_prompt_text()


def test_long_term_memory_keeps_one_rolling_summary_per_session():
    entities = {"订单": ["#A123"]}
    manager = make_manager([
        memory_reply("用户咨询订单 #A123 物流未更新。", ["简洁回答"], entities),
        memory_reply("用户咨询订单 #A123 物流未更新，已补充下单时间。", ["简洁回答"], entities),
    ])

    run(manager.add_message("u1", "conv_a", MsgRole.USER, "我的订单 #A123 物流一直没更新"))
    run(manager.update_long_term_memory("u1", "conv_a"))
    manager._redis.values[manager._summary_key("u1", "conv_a")] = "早期摘要：用户要求加急配送"
    run(manager.add_message("u1", "conv_a", MsgRole.USER, "昨天下的单"))
    run(manager.update_long_term_memory("u1", "conv_a"))

    episodes = manager._episodic.get(include=["documents", "metadatas"])
    assert episodes["ids"] == ["episode:u1:conv_a"]
    assert episodes["documents"] == ["用户咨询订单 #A123 物流未更新，已补充下单时间。"]
    assert episodes["metadatas"][0]["kind"] == "session_summary"
    # 压缩后的早期摘要要一起交给 LLM，会话摘要才能覆盖整个会话。
    assert "加急配送" in manager._client.prompts[1]
    # 画像里不应混入会话摘要。
    assert run(manager._get_profile("u1")) == {"preferences": ["简洁回答"], "entities": entities}


def test_anonymous_user_neither_writes_nor_reads_long_term_memory():
    manager = make_manager()
    manager.EPISODIC_MAX_DISTANCE = 4.0
    run(manager.add_message("anonymous", "conv_a", MsgRole.USER, "我要退款"))
    run(manager.update_long_term_memory("anonymous", "conv_a"))

    assert manager._client.prompts == []
    assert manager._episodic.count() == 0

    # 即使库里残留了匿名数据，也不能被其他匿名访客读到。
    run(manager._upsert_episode("anonymous", "conv_a", "别的访客的退款会话", "2026-09-28T10:00:00"))
    manager._profile.upsert(
        ids=["user_profile:anonymous"],
        documents=['{"preferences": ["别的访客的偏好"]}'],
        metadatas=[{"user_id": "anonymous"}],
    )
    assert run(manager._search_episodic("anonymous", "conv_b", "退款")) == []
    assert run(manager._get_profile("anonymous")) == {}


def test_episodes_beyond_distance_threshold_are_dropped():
    manager = make_manager()
    manager.EPISODIC_MAX_DISTANCE = 1.6
    manager._episodic = RecordingEpisodic({
        "documents": [["无关的历史", "相关的历史"]],
        "metadatas": [[{"ts": "2026-09-01T10:00:00"}, {"ts": "2026-09-28T10:00:00"}]],
        "distances": [[1.9, 0.4]],
    })

    history = run(manager._search_episodic("u1", "conv_b", "订单"))

    assert history == ["[2026-09-28] 相关的历史"]
    assert manager._episodic.calls[0]["where"] == {
        "$and": [{"user_id": {"$eq": "u1"}}, {"conv_id": {"$ne": "conv_b"}}]
    }


def test_history_top_k_alone_controls_retrieved_and_injected_count():
    manager = make_manager()
    manager.HISTORY_TOP_K = 4
    manager._episodic = RecordingEpisodic({
        "documents": [["会话一", "会话二", "会话三", "会话四"]],
        "metadatas": [[{"ts": f"2026-09-2{i}T10:00:00"} for i in range(1, 5)]],
        "distances": [[0.1, 0.2, 0.3, 0.4]],
    })

    history = run(manager._search_episodic("u1", "conv_b", "订单"))
    text = MemoryContext(recent_messages=[], relevant_history=history, user_profile={}, summary="").to_prompt_text()

    assert manager._episodic.calls[0]["n_results"] == 4
    assert len(history) == 4
    # to_prompt_text() 不再自行截断，注入条数只由 HISTORY_TOP_K 决定。
    assert "[2026-09-24] 会话四" in text


def test_compress_keeps_early_summary_in_redis_without_writing_episodic():
    manager = make_manager(["用户多次追问退款进度"])
    for i in range(MemoryManager.COMPRESS_AT):
        run(manager.add_message("u1", "conv_a", MsgRole.USER, f"第 {i} 条消息"))

    assert manager._redis.values[manager._summary_key("u1", "conv_a")] == "用户多次追问退款进度"
    assert len(run(manager._get_working_memory("u1", "conv_a"))) == 5
    assert manager._episodic.count() == 0


def test_prompt_text_shows_history_label_and_readable_chinese_profile():
    context = MemoryContext(
        recent_messages=[],
        relevant_history=["[2026-09-28] 用户咨询订单 #A123 物流未更新。"],
        user_profile={"preferences": ["简洁回答"]},
        summary="",
    )

    text = context.to_prompt_text()

    assert "[历史会话摘要]\n- [2026-09-28] 用户咨询订单 #A123 物流未更新。" in text
    assert "简洁回答" in text


def test_long_term_memory_clamps_an_oversized_profile():
    preferences = [f"偏好{i}" for i in range(10)] + ["偏好9"]
    entities = {f"类别{k}": [f"项{k}-{i}" for i in range(9)] for k in range(12)}
    entities["空类别"] = []
    manager = make_manager([memory_reply("用户咨询退款进度。", preferences, entities)])

    run(manager.add_message("u1", "conv_a", MsgRole.USER, "退款到哪一步了"))
    run(manager.update_long_term_memory("u1", "conv_a"))
    profile = run(manager._get_profile("u1"))

    assert profile["preferences"] == [f"偏好{i}" for i in range(5, 10)]
    assert len(profile["entities"]) == MemoryManager.PROFILE_MAX_ENTITY_KINDS
    assert "空类别" not in profile["entities"]
    assert profile["entities"]["类别0"] == [f"项0-{i}" for i in range(4, 9)]
    # 规模上限写进了提示词，模型输出本身就有上界
    assert "偏好最多 5 条" in manager._client.prompts[0]


def test_truncated_long_term_memory_reply_is_skipped(caplog):
    class TruncatedLLM:
        def __init__(self):
            async def create(**kwargs):
                return type("Response", (), {
                    "stop_reason": "max_tokens",
                    "content": [{"type": "text", "text": '{"preferences": ["简洁"], "entities": {"订单": ["#A1"'}],
                })()
            self.messages = type("Messages", (), {"create": staticmethod(create)})()

    manager = make_manager()
    manager._client = TruncatedLLM()
    run(manager.add_message("u1", "conv_a", MsgRole.USER, "我的订单 #A1"))

    with caplog.at_level("WARNING"):
        run(manager.update_long_term_memory("u1", "conv_a"))

    assert "被截断" in caplog.text
    assert run(manager._get_profile("u1")) == {}
    assert manager._episodic.count() == 0
