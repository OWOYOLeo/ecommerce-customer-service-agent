import asyncio
from collections import deque
from types import SimpleNamespace

from agents.agent_orchestrator import (
    AgentProfile,
    AgentResponse,
    AgentStats,
    AgentType,
    AgentOrchestrator,
    BillingAgent,
    EscalationAgent,
    GeneralAgent,
    Request,
    ResponseComposer,
    RoutingDecision,
    TechnicalAgent,
    build_shared_rag_tools,
)
from core.intent_recognizer import IntentCategory, IntentResult, UrgencyLevel


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

        class Messages:
            async def create(inner, **kwargs):
                self.calls.append(kwargs)
                if self.error:
                    raise self.error
                return self.response

        self.messages = Messages()


def make_request(**kwargs):
    values = {
        "message": "登录时报 401，同时这笔订单被重复扣款",
        "user_id": "u1",
        "conv_id": "c1",
        "intent": IntentCategory.TECHNICAL_LOGIN,
        "intent_group": "technical",
        "urgency": UrgencyLevel.HIGH,
        "intent_confidence": 0.92,
        "entities": {"error_code": ["401"], "amount": ["99 元"]},
    }
    values.update(kwargs)
    return Request(**values)


class ScriptedClient:
    """按顺序返回预设响应的假客户端，用于驱动 tool_use 多轮循环。"""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

        class Messages:
            async def create(inner, **kwargs):
                self.calls.append(kwargs)
                return self.responses.pop(0)

        self.messages = Messages()


def tool_use_response(tool_use_id="toolu_1"):
    block = SimpleNamespace(
        type="tool_use",
        id=tool_use_id,
        name="lookup_error_code",
        input={"error_code": "401"},
    )
    return SimpleNamespace(content=[block])


def text_response(text="已根据 401 错误码给出排查建议。"):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


def test_agent_profiles_have_distinct_contracts_and_generation_config():
    assert isinstance(GeneralAgent.profile, AgentProfile)
    assert GeneralAgent.profile.role != TechnicalAgent.profile.role
    assert TechnicalAgent.profile.workflow != BillingAgent.profile.workflow
    assert TechnicalAgent.profile.temperature < GeneralAgent.profile.temperature
    assert "search_knowledge_base" in GeneralAgent.profile.tool_scope
    assert "lookup_error_code" in TechnicalAgent.profile.tool_scope
    assert "check_billing_fields" in BillingAgent.profile.tool_scope


def test_domain_agents_build_different_role_packets():
    req = make_request()
    general_packet = GeneralAgent(FakeClient(), "test-model")._build_role_packet(req)
    technical_packet = TechnicalAgent(FakeClient(), "test-model")._build_role_packet(req)
    billing_packet = BillingAgent(FakeClient(), "test-model")._build_role_packet(req)

    assert "triage_targets" in general_packet
    assert "diagnostic_fields" in technical_packet
    assert "verification_fields" in billing_packet
    assert general_packet != technical_packet != billing_packet


def test_escalation_agent_is_a_real_non_llm_handoff_node():
    client = FakeClient()
    agent = EscalationAgent(client, "test-model")

    result = asyncio.run(agent.handle(make_request(
        intent=IntentCategory.HUMAN_HANDOFF,
        urgency=UrgencyLevel.CRITICAL,
    )))

    assert result.success is True
    assert result.escalate is True
    assert "人工升级" in result.content
    assert client.calls == []


def test_composer_fallback_preserves_primary_and_supporting_results():
    composer = ResponseComposer(FakeClient(error=RuntimeError("provider down")), "test-model")
    req = make_request()
    responses = [
        AgentResponse(AgentType.TECHNICAL, "先排查 Token 是否过期。", True),
        AgentResponse(AgentType.BILLING, "请提供两笔扣款的时间和金额。", True),
    ]

    content = asyncio.run(composer.compose(req, responses))

    assert content.startswith("先排查 Token 是否过期。")
    assert "补充说明" in content
    assert "两笔扣款" in content


def test_routing_decision_can_target_escalation_pool():
    # Keep this assertion close to the public data contract used by the API.
    decision = RoutingDecision(
        primary_agent=AgentType.ESCALATION,
        reason="critical request",
        confidence=1.0,
    )
    assert decision.agent_types == [AgentType.ESCALATION]
    assert not decision.multi_agent


def test_composite_request_routes_explicit_billing_signal_as_supporting_agent():
    orchestrator = AgentOrchestrator.__new__(AgentOrchestrator)
    orchestrator._pool = {
        AgentType.GENERAL: [SimpleNamespace(stats=AgentStats())],
        AgentType.TECHNICAL: [SimpleNamespace(stats=AgentStats())],
        AgentType.BILLING: [SimpleNamespace(stats=AgentStats())],
    }

    decision = orchestrator._route_decision(make_request())

    assert decision.primary_agent is AgentType.TECHNICAL
    assert decision.supporting_agents == [AgentType.BILLING]
    assert decision.multi_agent is True


def test_agent_tool_scopes_are_real_and_isolated():
    general_tools = set(GeneralAgent(FakeClient(), "test-model").get_tools())
    technical_tools = set(TechnicalAgent(FakeClient(), "test-model").get_tools())
    billing_tools = set(BillingAgent(FakeClient(), "test-model").get_tools())
    escalation_tools = set(EscalationAgent(FakeClient(), "test-model").get_tools())

    # 领域 Agent 都能显式转人工；除此之外各自的领域工具互不重叠
    assert general_tools == {"inspect_request_context", "suggest_required_fields", "handoff_to_human"}
    assert technical_tools == {"lookup_error_code", "build_diagnostic_plan", "handoff_to_human"}
    assert billing_tools == {"check_billing_fields", "compare_amounts", "handoff_to_human"}
    assert escalation_tools == {"create_handoff_summary"}
    assert not (general_tools & technical_tools) - {"handoff_to_human"}
    assert not (technical_tools & billing_tools) - {"handoff_to_human"}


def test_shared_rag_tool_is_available_to_all_agents():
    class RagManager:
        async def search_with_rewrite(self, tool_name, query, top_k=5):
            return type(
                "Result",
                (),
                {"success": True, "data": [{"title": "退款政策", "content": "7 天内可退款"}], "reranked": True},
            )()

    shared = build_shared_rag_tools(RagManager())

    general = GeneralAgent(FakeClient(), "test-model")
    technical = TechnicalAgent(FakeClient(), "test-model")
    billing = BillingAgent(FakeClient(), "test-model")
    escalation = EscalationAgent(FakeClient(), "test-model")

    for agent in (general, technical, billing, escalation):
        agent.set_shared_tools(shared)
        tools = agent.get_tools()
        assert "search_knowledge_base" in tools


def test_tool_input_validation_rejects_unknown_fields():
    agent = TechnicalAgent(FakeClient(), "test-model")
    spec = agent.get_tools()["lookup_error_code"]

    try:
        agent._validate_tool_input(spec, {"error_code": "401", "secret": "nope"})
    except ValueError as exc:
        assert "不允许的工具参数" in str(exc)
    else:
        raise AssertionError("unknown tool fields should be rejected")


def test_tool_use_round_trip_executes_only_whitelisted_tool():
    class ToolUseBlock:
        type = "tool_use"
        id = "toolu_1"
        name = "lookup_error_code"
        input = {"error_code": "401"}

    class TextBlock:
        type = "text"
        text = "已根据 401 错误码给出排查建议。"

    class ToolClient:
        def __init__(self):
            self.calls = []
            self.responses = [
                type("Response", (), {"content": [ToolUseBlock()]})(),
                type("Response", (), {"content": [TextBlock()]})(),
            ]

        class Messages:
            def __init__(self, owner):
                self.owner = owner

            async def create(self, **kwargs):
                self.owner.calls.append(kwargs)
                return self.owner.responses.pop(0)

        @property
        def messages(self):
            return self.Messages(self)

    client = ToolClient()
    agent = TechnicalAgent(client, "test-model")
    response = asyncio.run(agent.handle(make_request()))

    assert response.success is True
    assert response.tools_used == ["lookup_error_code"]
    assert len(client.calls) == 2
    assert {tool["name"] for tool in client.calls[0]["tools"]} == {
        "lookup_error_code",
        "build_diagnostic_plan",
        "handoff_to_human",
    }
    assert "tool_result" in str(client.calls[1]["messages"])


def test_successful_tool_round_trip_returns_tool_traces():
    client = ScriptedClient(tool_use_response(), text_response())
    agent = TechnicalAgent(client, "test-model")

    response = asyncio.run(agent.handle(make_request()))

    assert response.success is True
    assert len(response.tool_traces) == 1
    trace = response.tool_traces[0]
    assert trace["tool_name"] == "lookup_error_code"
    assert trace["success"] is True
    assert trace["tool_use_id"] == "toolu_1"
    assert trace["agent_type"] == "technical"


def test_tool_rounds_exceeded_keeps_traces_from_every_round():
    rounds = TechnicalAgent.max_tool_rounds
    client = ScriptedClient(*(tool_use_response(f"toolu_{i}") for i in range(rounds)))
    agent = TechnicalAgent(client, "test-model")

    response = asyncio.run(agent.handle(make_request()))

    assert response.success is False
    assert len(client.calls) == rounds
    assert response.tools_used == ["lookup_error_code"] * rounds
    assert [trace["tool_use_id"] for trace in response.tool_traces] == [f"toolu_{i}" for i in range(rounds)]
    assert all(trace["tool_name"] == "lookup_error_code" for trace in response.tool_traces)
    assert all(trace["success"] is True for trace in response.tool_traces)


def test_failed_request_does_not_pick_up_concurrent_request_traces():
    """Agent 在编排器里是单例：LLM 异常的请求不能读到并发请求刚写入的 trace。"""
    slow_message = "这条请求的 LLM 调用会超时"

    async def scenario():
        slow_started = asyncio.Event()
        release_slow = asyncio.Event()
        fast_responses = [tool_use_response(), text_response()]

        class Messages:
            async def create(self, **kwargs):
                if kwargs["messages"][-1]["content"] == slow_message:
                    slow_started.set()
                    await release_slow.wait()
                    raise TimeoutError("LLM timeout")
                return fast_responses.pop(0)

        agent = TechnicalAgent(SimpleNamespace(messages=Messages()), "test-model")
        slow = asyncio.create_task(agent.handle(make_request(message=slow_message)))
        await slow_started.wait()
        fast = await agent.handle(make_request())
        release_slow.set()
        return fast, await slow

    fast, slow = asyncio.run(scenario())

    assert fast.success is True
    assert [trace["tool_name"] for trace in fast.tool_traces] == ["lookup_error_code"]
    assert slow.success is False
    assert slow.tool_traces == []
    assert slow.tools_used == []


def make_routing_orchestrator():
    orchestrator = AgentOrchestrator.__new__(AgentOrchestrator)
    orchestrator._pool = {agent_type: [SimpleNamespace(stats=AgentStats())] for agent_type in AgentType}
    return orchestrator


def test_amount_containing_500_does_not_pull_in_technical_agent():
    decision = make_routing_orchestrator()._route_decision(make_request(
        message="这个月被多扣了500元，怎么退款",
        intent=IntentCategory.PAYMENT_ISSUE,
        intent_group="billing",
        urgency=UrgencyLevel.LOW,
        entities={"amount": ["500元"], "error_code": []},
    ))

    assert decision.primary_agent is AgentType.BILLING
    assert decision.supporting_agents == []


def test_error_code_entity_adds_technical_agent_to_billing_request():
    decision = make_routing_orchestrator()._route_decision(make_request(
        message="登录一直报401，还被重复扣款了",
        intent=IntentCategory.PAYMENT_ISSUE,
        intent_group="billing",
        urgency=UrgencyLevel.LOW,
        entities={"error_code": ["401"]},
    ))

    assert decision.primary_agent is AgentType.BILLING
    assert decision.supporting_agents == [AgentType.TECHNICAL]


def test_run_routes_with_entities_from_its_own_intent_recognition():
    """评测等调用方不预先识别意图时，编排器自己识别出的实体也要参与路由。"""

    class FakeRecognizer:
        async def recognize(self, message, history=None):
            return IntentResult(
                intent=IntentCategory.PAYMENT_ISSUE,
                confidence=0.9,
                urgency=UrgencyLevel.LOW,
                intent_group="billing",
                entities={"error_code": ["401"]},
                reasoning="",
                latency_ms=0.0,
            )

    class StubAgent:
        def __init__(self, agent_type):
            self.agent_type = agent_type
            self.stats = AgentStats()

        async def handle(self, req):
            return AgentResponse(self.agent_type, f"{self.agent_type.value} 的处理建议", True)

    orchestrator = make_routing_orchestrator()
    orchestrator._pool = {agent_type: [StubAgent(agent_type)] for agent_type in AgentType}
    orchestrator._intent_recognizer = FakeRecognizer()
    orchestrator._composer = ResponseComposer(FakeClient(error=RuntimeError("provider down")), "test-model")
    orchestrator._recent_tool_traces = deque(maxlen=10)

    req = Request(message="登录一直报401，还被重复扣款了", user_id="u1", conv_id="c1")
    result = asyncio.run(orchestrator.run(req))

    assert req.entities == {"error_code": ["401"]}
    assert result.primary_agent is AgentType.BILLING
    assert result.supporting_agents == [AgentType.TECHNICAL]


def test_mentioning_human_support_in_reply_is_not_an_escalation():
    """回复里说“必要时可转人工”只是说明，不能被当成已经升级。"""
    agent = BillingAgent(ScriptedClient(text_response("超过常规时间仍未到账，可转人工核实退款流水号。")), "test-model")

    response = asyncio.run(agent.handle(make_request(message="退款多久到账")))

    assert response.success is True
    assert response.escalate is False


def test_calling_handoff_tool_escalates_with_summary():
    handoff = SimpleNamespace(
        type="tool_use", id="toolu_h", name="handoff_to_human", input={"reason": "需要人工审核退款"},
    )
    client = ScriptedClient(SimpleNamespace(content=[handoff]), text_response("已为您转交人工客服。"))
    agent = BillingAgent(client, "test-model")

    response = asyncio.run(agent.handle(make_request(message="信息都给你了，帮我提交退款")))

    assert response.escalate is True
    assert response.tools_used == ["handoff_to_human"]
    assert response.tool_traces[0]["tool_name"] == "handoff_to_human"
    assert "需要人工审核退款" in str(client.calls[1]["messages"])


def test_system_prompt_tells_agent_to_ground_policy_answers_and_how_to_escalate():
    agent = BillingAgent(FakeClient(), "test-model")
    agent.set_shared_tools(build_shared_rag_tools(None))

    prompt = agent._build_system_prompt(make_request())

    assert "先调用 search_knowledge_base 检索" in prompt
    assert "handoff_to_human" in prompt
    assert "不算升级" in prompt


# ── 健康门：monitor_penalty 影响路由 ─────────────────────────────────────────

class RecordingAgent:
    """记录收到的请求、按预设成败返回的假 Agent。"""

    def __init__(self, agent_type, success=True):
        self.agent_type = agent_type
        self.success = success
        self.stats = AgentStats()
        self.requests = []

    async def handle(self, req):
        self.requests.append(req)
        return AgentResponse(self.agent_type, f"{self.agent_type.value} 的回复", self.success)


def make_health_orchestrator(technical_succeeds=True):
    orchestrator = make_routing_orchestrator()
    orchestrator._pool = {agent_type: [RecordingAgent(agent_type)] for agent_type in AgentType}
    orchestrator._pool[AgentType.TECHNICAL][0].success = technical_succeeds
    orchestrator._recent_tool_traces = deque(maxlen=10)
    return orchestrator


def technical_request(**kwargs):
    values = {"message": "登录一直报 401", "entities": {"error_code": ["401"]}}
    values.update(kwargs)
    return make_request(**values)


def test_penalized_specialist_requests_go_to_general_agent():
    orchestrator = make_health_orchestrator()
    technical = orchestrator._pool[AgentType.TECHNICAL][0]
    assert asyncio.run(orchestrator.run(technical_request())).agent_type is AgentType.TECHNICAL

    orchestrator.update_routing_penalties({"technical_0": 0.8})
    result = asyncio.run(orchestrator.run(technical_request()))

    assert result.agent_type is AgentType.GENERAL
    assert result.primary_agent is AgentType.GENERAL
    assert "technical 近期表现差" in result.routing_reason
    assert len(technical.requests) == 1  # 只有惩罚前的那一次


def test_successful_probe_clears_penalty_and_restores_routing():
    orchestrator = make_health_orchestrator()
    technical = orchestrator._pool[AgentType.TECHNICAL][0]
    orchestrator.update_routing_penalties({"technical_0": 0.8})
    technical.stats.next_probe_at = 0.0  # 探活间隔已到

    probe = asyncio.run(orchestrator.run(technical_request()))
    after = asyncio.run(orchestrator.run(technical_request()))

    assert probe.agent_type is AgentType.TECHNICAL
    assert "放行探活" in probe.routing_reason
    assert technical.stats.monitor_penalty == 0.0
    assert after.agent_type is AgentType.TECHNICAL
    assert "monitor_penalty" not in after.routing_reason


def test_failed_probe_keeps_specialist_degraded_until_next_interval():
    orchestrator = make_health_orchestrator(technical_succeeds=False)
    technical = orchestrator._pool[AgentType.TECHNICAL][0]
    orchestrator.update_routing_penalties({"technical_0": 0.8})
    technical.stats.next_probe_at = 0.0

    probe = asyncio.run(orchestrator.run(technical_request()))
    after = asyncio.run(orchestrator.run(technical_request()))

    assert probe.agent_type is AgentType.GENERAL  # 探活失败，本次照常兜底给 GeneralAgent
    assert technical.stats.monitor_penalty == 0.8
    assert after.agent_type is AgentType.GENERAL
    assert len(technical.requests) == 1  # 下一次探活前不再发给它


def test_degraded_supporting_agent_is_replaced_by_general_agent():
    orchestrator = make_health_orchestrator()
    orchestrator.update_routing_penalties({"billing_0": 0.8})

    decision = orchestrator._route_decision(make_request())

    assert decision.primary_agent is AgentType.TECHNICAL
    assert decision.supporting_agents == [AgentType.GENERAL]


def test_escalation_and_general_agents_are_never_degraded():
    orchestrator = make_health_orchestrator()
    orchestrator.update_routing_penalties({"escalation_0": 0.9, "general_0": 0.9})

    critical = orchestrator._route_decision(technical_request(urgency=UrgencyLevel.CRITICAL))
    greeting = orchestrator._route_decision(make_request(
        message="你好", intent=IntentCategory.GREETING, urgency=UrgencyLevel.LOW, entities={},
    ))

    assert critical.primary_agent is AgentType.ESCALATION
    assert greeting.primary_agent is AgentType.GENERAL


# ── 首轮强制检索 ─────────────────────────────────────────────────────────────

class KbManager:
    """假的检索链路：记录查询，返回一条知识库结果（或检索失败）。"""

    def __init__(self, success=True):
        self.success = success
        self.queries = []

    async def search_with_rewrite(self, tool_name, query, top_k=5):
        self.queries.append(query)
        return SimpleNamespace(
            success=self.success,
            data=[{"title": "退款政策", "content": "审核通过后，款项将在 5-7 个工作日内退回原支付账户"}],
            reranked=True,
            error="检索服务不可用",
        )


def make_kb_agent(agent_cls, client, manager, force=True):
    agent = agent_cls(client, "test-model")
    agent.set_shared_tools(build_shared_rag_tools(manager) if manager else {})
    agent.force_kb_search = force
    return agent


def test_forced_kb_search_runs_before_the_first_llm_call():
    manager = KbManager()
    client = ScriptedClient(text_response("审核通过后 5-7 个工作日退回。"))
    agent = make_kb_agent(BillingAgent, client, manager)

    response = asyncio.run(agent.handle(make_request(message="退款多久到账", intent=IntentCategory.REFUND)))

    assert manager.queries == ["退款多久到账"]
    assert len(client.calls) == 1
    sent = client.calls[0]["messages"]
    assert sent[-2]["role"] == "assistant" and sent[-2]["content"][0]["name"] == "search_knowledge_base"
    assert sent[-1]["content"][0]["type"] == "tool_result" and "5-7 个工作日" in sent[-1]["content"][0]["content"]
    assert response.tools_used == ["search_knowledge_base"]
    assert response.tool_traces[0]["forced"] is True


def test_forced_kb_search_only_for_business_intents_with_the_tool():
    cases = [
        (False, IntentCategory.REFUND, KbManager()),    # 开关关闭
        (True, IntentCategory.GREETING, KbManager()),   # 寒暄
        (True, IntentCategory.OTHER, KbManager()),      # 不在支持范围
        (True, IntentCategory.REFUND, None),            # 没有检索工具
    ]
    for force, intent, manager in cases:
        client = ScriptedClient(text_response("好的"))
        agent = make_kb_agent(BillingAgent, client, manager, force=force)

        response = asyncio.run(agent.handle(make_request(message="你好", intent=intent)))

        assert response.tools_used == [], (force, intent)
        assert manager is None or manager.queries == []


def test_failed_forced_search_still_lets_the_model_answer():
    client = ScriptedClient(text_response("知识库暂时查不到，需要进一步核实。"))
    agent = make_kb_agent(BillingAgent, client, KbManager(success=False))

    response = asyncio.run(agent.handle(make_request(message="退款多久到账", intent=IntentCategory.REFUND)))

    assert response.success is True
    assert response.tool_traces[0]["result_success"] is False
    assert len(client.calls) == 1


def test_forced_search_does_not_use_up_tool_rounds():
    rounds = TechnicalAgent.max_tool_rounds
    client = ScriptedClient(*[tool_use_response(f"toolu_{i}") for i in range(rounds - 1)], text_response())
    manager = KbManager()
    agent = make_kb_agent(TechnicalAgent, client, manager)

    response = asyncio.run(agent.handle(make_request(message="登录一直报 401", intent=IntentCategory.TECHNICAL_LOGIN)))

    assert response.success is True
    assert len(client.calls) == rounds
    assert response.tools_used == ["search_knowledge_base"] + ["lookup_error_code"] * (rounds - 1)


def test_orchestrator_switch_defaults_from_env(monkeypatch):
    monkeypatch.setenv("COMMERCEAGENT_FORCE_KB_SEARCH", "false")
    assert not any(a.force_kb_search for p in AgentOrchestrator(api_key="test-key")._pool.values() for a in p)

    monkeypatch.setenv("COMMERCEAGENT_FORCE_KB_SEARCH", "true")
    orchestrator = AgentOrchestrator(api_key="test-key")
    agents = [agent for pool in orchestrator._pool.values() for agent in pool]
    assert all(agent.force_kb_search for agent in agents)

    orchestrator.set_force_kb_search(False)
    assert not any(agent.force_kb_search for agent in agents)

    monkeypatch.delenv("COMMERCEAGENT_FORCE_KB_SEARCH")  # 未设置时默认开启
    assert all(a.force_kb_search for p in AgentOrchestrator(api_key="test-key")._pool.values() for a in p)
