"""接口层测试共用的假对象：注入到 api.main，不连真实的 Redis / Chroma / LLM。"""
import asyncio

import fakeredis
from fastapi.testclient import TestClient

import api.main as main
from agents.agent_orchestrator import AgentOrchestrator, AgentType, OrchestratorResult
from core.auth import TokenService, UserStore
from core.intent_recognizer import IntentCategory, IntentResult, UrgencyLevel
from core.traffic import ConversationLocks, SlidingWindowRateLimiter
from memory.conversation_memory import MemoryContext, Message

SECRET = "test-secret-" + "x" * 32
PASSWORD = "correct horse"


class FakeMemory:
    """按 (user_id, conv_id) 真实保存消息，并按顺序记录每次读写。"""

    def __init__(self):
        self.user_ids = []
        self.calls = []
        self.messages = {}

    async def get_context(self, user_id, conv_id, query=""):
        self.user_ids.append(user_id)
        self.calls.append(("get_context", conv_id))
        recent = list(self.messages.get((user_id, conv_id), []))
        return MemoryContext(recent_messages=recent, relevant_history=[], user_profile={}, summary="")

    async def add_message(self, user_id, conv_id, role, content, metadata=None):
        self.user_ids.append(user_id)
        self.calls.append(("add_message", conv_id))
        self.messages.setdefault((user_id, conv_id), []).append(Message(role=role, content=content))

    async def update_long_term_memory(self, user_id, conv_id):
        self.user_ids.append(user_id)


class FakeOrchestrator:
    """意图识别和执行返回固定结果；trace 的存取复用真实编排器的实现。"""

    def __init__(self):
        self._real = AgentOrchestrator(api_key="test-key")
        self.requests = []

    async def recognize_intent(self, message, history=None):
        return IntentResult(
            intent=IntentCategory.QUERY,
            confidence=0.9,
            urgency=UrgencyLevel.LOW,
            intent_group="general",
            entities={},
            reasoning="",
            latency_ms=0.0,
        )

    async def run(self, req):
        self.requests.append(req)
        result = OrchestratorResult(
            request_id=req.request_id,
            response="好的，已收到。",
            agent_type=AgentType.GENERAL,
            intent=req.intent,
            agent_types=[AgentType.GENERAL],
            primary_agent=AgentType.GENERAL,
        )
        self._real._record_tool_trace(req, result)
        return result

    def get_tool_trace(self, request_id):
        return self._real.get_tool_trace(request_id)

    def get_recent_tool_traces(self, limit=20, user_id=None):
        return self._real.get_recent_tool_traces(limit=limit, user_id=user_id)


class FakeMonitor:
    def summary(self):
        return {"agent_stats": {}, "tool_stats": {}, "active_alerts": [], "suggestions": []}


def make_api(monkeypatch, *, orchestrator=None, rate_limit=1000, lock_wait_s=5.0, lock_ttl_s=5.0):
    """
    注入 fake 组件，返回 (TestClient, UserStore, FakeMemory, orchestrator)。

    账号、会话锁、限流共用一个 fakeredis（每次调用一个独立的 FakeServer）；
    TestClient 不用 with，不会触发 lifespan 去连真实服务。
    """
    redis_client = fakeredis.FakeAsyncRedis(server=fakeredis.FakeServer(), decode_responses=True)
    store = UserStore(redis_client)
    memory = FakeMemory()
    orchestrator = orchestrator or FakeOrchestrator()
    monkeypatch.setenv("COMMERCEAGENT_ALLOW_REGISTRATION", "true")
    monkeypatch.setattr(main, "_users", store)
    monkeypatch.setattr(main, "_tokens", TokenService(SECRET))
    monkeypatch.setattr(main, "_memory", memory)
    monkeypatch.setattr(main, "_orchestrator", orchestrator)
    monkeypatch.setattr(main, "_monitor", FakeMonitor())
    monkeypatch.setattr(main, "_conv_locks", ConversationLocks(redis_client, ttl_s=lock_ttl_s, wait_s=lock_wait_s, poll_s=0.02))
    monkeypatch.setattr(main, "_limiter", SlidingWindowRateLimiter(redis_client, limit=rate_limit))
    return TestClient(main.app), store, memory, orchestrator


def register(client, username, password=PASSWORD):
    resp = client.post("/auth/register", json={"username": username, "password": password})
    assert resp.status_code == 201, resp.text
    body = resp.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body["user"]


def login_admin(client, store):
    asyncio.run(store.ensure_admin("admin", "admin-pass-123"))
    resp = client.post("/auth/login", json={"username": "admin", "password": "admin-pass-123"})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}
