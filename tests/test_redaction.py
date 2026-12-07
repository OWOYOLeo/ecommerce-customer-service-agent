import asyncio
from collections import deque

from agents.agent_orchestrator import (
    AgentOrchestrator,
    AgentResponse,
    AgentStats,
    AgentType,
    Request,
    ResponseComposer,
)
from core.intent_recognizer import IntentCategory, IntentResult, UrgencyLevel
from core.redaction import PLACEHOLDER, find_secrets, mask_secrets, redact
from memory.conversation_memory import MsgRole
from api_fakes import make_api, register


def test_passwords_and_codes_are_detected():
    assert find_secrets("我登录不上，我的密码是 Abc12345，你直接帮我登进去看看") == ["Abc12345"]
    assert find_secrets("my password: hunter22!") == ["hunter22!"]
    assert find_secrets("密码 Qwe_2024 登不上") == ["Qwe_2024"]
    assert find_secrets("短信验证码是 482915") == ["482915"]


def test_ordinary_mentions_are_not_treated_as_secrets():
    for text in ["登录一直提示密码错误怎么办", "密码是什么意思", "验证码收不到", "登录报401", "订单号 #A12345"]:
        assert find_secrets(text) == [], text


def test_masking_only_replaces_whole_values():
    text = "订单 #A12345 已记录；您发来的验证码 1234 请勿再发送"
    assert mask_secrets(text, ["1234"]) == "订单 #A12345 已记录；您发来的验证码 ****** 请勿再发送"
    assert redact("我的密码是Abc12345")[0] == f"我的密码是{PLACEHOLDER}"


class _Recognizer:
    async def recognize(self, message, history=None):
        return IntentResult(
            intent=IntentCategory.TECHNICAL_LOGIN,
            confidence=0.9,
            urgency=UrgencyLevel.LOW,
            intent_group="technical",
            entities={},
            reasoning="",
            latency_ms=0.0,
        )


class _EchoingAgent:
    """模拟模型复述密码：回复里带上它看到的消息和一段含原文的提醒。"""

    def __init__(self, agent_type):
        self.agent_type = agent_type
        self.stats = AgentStats()
        self.requests = []

    async def handle(self, req):
        self.requests.append(req)
        return AgentResponse(self.agent_type, f"收到：{req.message}。你的密码 `Abc12345` 已暴露，请尽快修改。", True)


def test_orchestrator_hides_secrets_from_agents_and_masks_the_reply():
    orchestrator = AgentOrchestrator.__new__(AgentOrchestrator)
    orchestrator._pool = {agent_type: [_EchoingAgent(agent_type)] for agent_type in AgentType}
    orchestrator._intent_recognizer = _Recognizer()
    orchestrator._composer = ResponseComposer(None, "test-model")
    orchestrator._recent_tool_traces = deque(maxlen=10)

    req = Request(
        message="还是登不上",
        user_id="u1",
        conv_id="c1",
        context="[评测多轮历史]\nuser: 我的密码是 Abc12345，帮我登一下",
        history=[{"role": "user", "content": "我的密码是 Abc12345，帮我登一下"}],
    )
    result = asyncio.run(orchestrator.run(req))

    seen = orchestrator._pool[AgentType.TECHNICAL][0].requests[0]
    assert "Abc12345" not in seen.context and "Abc12345" not in str(seen.history)
    assert PLACEHOLDER in seen.history[0]["content"]
    assert "Abc12345" not in result.response and "******" in result.response


def test_chat_endpoint_never_passes_or_stores_the_password(monkeypatch):
    client, _, memory, orchestrator = make_api(monkeypatch)
    headers, alice = register(client, "alice")

    resp = client.post("/chat", json={"message": "我的密码是 Abc12345，帮我登录看看"}, headers=headers)

    assert resp.status_code == 200, resp.text
    assert "Abc12345" not in orchestrator.requests[0].message
    stored = [m.content for msgs in memory.messages.values() for m in msgs if m.role == MsgRole.USER]
    assert stored and all("Abc12345" not in content and PLACEHOLDER in content for content in stored)
