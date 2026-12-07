import asyncio

import pytest

import core.llm_gate as llm_gate
from agents.agent_orchestrator import AgentOrchestrator, AgentType, GeneralAgent
from api_fakes import FakeOrchestrator, make_api, register
from core.intent_recognizer import IntentCategory
from core.llm_gate import (
    BACKGROUND,
    FOREGROUND,
    GatedClient,
    LLMBusy,
    LLMGate,
    background_llm,
    create_llm_client,
)
from test_agent_orchestrator import FakeClient, make_request, text_response

run = asyncio.run


async def after(delay_s, coro):
    await asyncio.sleep(delay_s)
    return await coro


class SlowMessages:
    """记录同时在执行的 create 调用数。"""

    def __init__(self, delay_s=0.05):
        self.delay_s = delay_s
        self.active = 0
        self.max_active = 0
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(self.delay_s)
        self.active -= 1
        return text_response("好的")


# ── 闸门 ─────────────────────────────────────────────────────────────────────

def test_gate_caps_concurrent_calls():
    async def scenario():
        gate = LLMGate(max_concurrency=2)
        active = peak = 0

        async def call():
            nonlocal active, peak
            async with gate.slot():
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.05)
                active -= 1

        await asyncio.gather(*[call() for _ in range(6)])
        return peak, gate.stats()

    peak, stats = run(scenario())

    assert peak == 2
    assert stats["peak_in_flight"] == 2
    assert stats["in_flight"] == stats["waiting"] == stats["rejected"] == 0


def test_foreground_call_waiting_too_long_raises_llm_busy():
    async def scenario():
        gate = LLMGate(max_concurrency=1, queue_wait_s=0.1)

        async def hold():
            async with gate.slot():
                await asyncio.sleep(0.4)

        async def late():
            with pytest.raises(LLMBusy):
                async with gate.slot():
                    pass

        await asyncio.gather(hold(), after(0.05, late()))
        # 名额已经归还，后面的调用照常执行
        async with gate.slot():
            pass
        return gate.stats()

    stats = run(scenario())

    assert stats["rejected"] == 1
    assert stats["in_flight"] == stats["waiting"] == 0


def timed_calls(gate, plan):
    """plan: [(名字, 开始前等待秒数, 持有秒数, 是否后台)]，返回每个调用拿到名额的时刻。"""

    async def scenario():
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        started = {}

        async def call(name, delay_s, hold_s, background):
            await asyncio.sleep(delay_s)

            async def inner():
                async with gate.slot():
                    started[name] = loop.time() - t0
                    await asyncio.sleep(hold_s)

            if background:
                with background_llm():
                    await inner()
            else:
                await inner()

        await asyncio.gather(*[call(*item) for item in plan])
        return started

    return run(scenario())


def test_background_can_use_idle_slots_except_the_foreground_reserve():
    gate = LLMGate(max_concurrency=4, foreground_reserve=1, background_wait_s=2)

    started = timed_calls(gate, [(f"bg{i}", 0, 0.3, True) for i in range(4)])

    # 前台空闲时后台能用 4 - 1 = 3 个名额，第 4 个要等
    assert sorted(started.values())[2] < 0.1
    assert max(started.values()) >= 0.25
    assert gate.peak_in_flight == 3


def test_foreground_gets_the_reserved_slot_while_background_is_busy():
    gate = LLMGate(max_concurrency=3, foreground_reserve=1, queue_wait_s=0.2, background_wait_s=2)

    started = timed_calls(gate, [
        ("bg1", 0, 0.5, True),
        ("bg2", 0, 0.5, True),
        ("bg3", 0, 0.5, True),
        ("fg", 0.05, 0.1, False),
    ])

    assert started["fg"] < 0.15
    assert started["bg3"] >= 0.45


def test_background_always_leaves_the_reserved_slots_free():
    gate = LLMGate(max_concurrency=4, foreground_reserve=1, queue_wait_s=2, background_wait_s=2)

    started = timed_calls(gate, [
        ("fg1", 0, 0.5, False),
        ("fg2", 0, 0.5, False),
        ("bg1", 0.02, 0.5, True),
        ("bg2", 0.02, 0.5, True),
        ("fg3", 0.05, 0.1, False),
    ])

    # 前台已占 2 个时，后台只能再开 1 个（开始后仍要空着 1 个），新来的前台马上有位置
    assert started["bg1"] < 0.1
    assert started["fg3"] < 0.1
    assert started["bg2"] >= 0.45


def test_freed_slot_goes_to_waiting_foreground_before_earlier_background():
    gate = LLMGate(max_concurrency=2, foreground_reserve=0, queue_wait_s=2, background_wait_s=2)

    started = timed_calls(gate, [
        ("bg1", 0, 0.2, True),
        ("bg2", 0, 0.6, True),
        ("bg3", 0.02, 0.1, True),   # 先来排队
        ("fg", 0.05, 0.1, False),   # 后来排队
    ])

    # bg1 在 0.2 秒释放时，名额给后来的前台；bg3 要等前台用完
    assert 0.15 < started["fg"] < 0.3
    assert started["bg3"] >= started["fg"] + 0.08


def test_timed_out_background_call_does_not_leak_a_slot():
    async def scenario():
        gate = LLMGate(max_concurrency=1, queue_wait_s=5, background_wait_s=0.1)

        async def hold():
            async with gate.slot():
                await asyncio.sleep(0.3)

        async def background_call():
            with background_llm():
                with pytest.raises(LLMBusy):
                    async with gate.slot():
                        pass

        await asyncio.gather(hold(), after(0.02, background_call()))
        with background_llm():
            async with gate.slot():
                pass
        return gate.stats()

    stats = run(scenario())

    assert stats["rejected"] == 1
    assert stats["in_flight"] == stats["background_in_flight"] == stats["waiting"] == 0


def test_background_priority_is_inherited_by_child_tasks():
    async def scenario():
        async def read():
            return llm_gate._priority.get()

        outside = await asyncio.create_task(read())
        with background_llm():
            inside = await asyncio.create_task(read())
        after_block = await asyncio.create_task(read())
        return outside, inside, after_block

    assert run(scenario()) == (FOREGROUND, BACKGROUND, FOREGROUND)


# ── 客户端 ───────────────────────────────────────────────────────────────────

def test_gated_client_routes_calls_through_configured_gate(monkeypatch):
    messages = SlowMessages()
    inner = type("Inner", (), {"messages": messages, "base_url": "http://llm.test"})()
    client = GatedClient(inner)

    async def scenario():
        monkeypatch.setattr(llm_gate, "_gate", LLMGate(max_concurrency=1))
        await asyncio.gather(*[client.messages.create(model="m", max_tokens=8, messages=[]) for _ in range(3)])

    run(scenario())

    assert messages.max_active == 1
    assert messages.calls[0] == {"model": "m", "max_tokens": 8, "messages": []}
    assert client.base_url == "http://llm.test"


def test_gated_client_without_gate_calls_through_directly(monkeypatch):
    monkeypatch.setattr(llm_gate, "_gate", None)
    messages = SlowMessages(delay_s=0)
    client = GatedClient(type("Inner", (), {"messages": messages})())

    run(client.messages.create(model="m"))

    assert messages.calls == [{"model": "m"}]


def test_create_llm_client_applies_timeout_and_retries_from_env(monkeypatch):
    monkeypatch.setenv("COMMERCEAGENT_LLM_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("COMMERCEAGENT_LLM_MAX_RETRIES", "1")

    client = create_llm_client("test-key", "http://llm.test")

    assert isinstance(client, GatedClient)
    assert client.timeout.read == 12.0
    assert client.timeout.connect == 5.0
    assert client.max_retries == 1


# ── 编排器 ───────────────────────────────────────────────────────────────────

def test_agent_reraises_llm_busy_without_counting_a_failure():
    agent = GeneralAgent(FakeClient(error=LLMBusy("排队超时")), "test-model")

    with pytest.raises(LLMBusy):
        run(agent.handle(make_request(message="你好", intent=IntentCategory.GREETING, entities={})))

    assert agent.stats.total == 0


def test_orchestrator_does_not_fall_back_to_another_agent_when_llm_is_busy():
    orchestrator = AgentOrchestrator(api_key="test-key")
    busy = FakeClient(error=LLMBusy("排队超时"))
    for agents in orchestrator._pool.values():
        for agent in agents:
            agent._client = busy
    req = make_request(message="应用登录一直报错", entities={"error_code": ["401"]})

    with pytest.raises(LLMBusy):
        run(orchestrator.run(req))

    # 只有技术 Agent 调用过一次；换 GeneralAgent 重试还是排同一个队，所以不降级
    assert len(busy.calls) == 1


def test_parallel_run_is_busy_only_when_every_agent_is_busy():
    orchestrator = AgentOrchestrator(api_key="test-key")
    technical = orchestrator._pool[AgentType.TECHNICAL][0]
    billing = orchestrator._pool[AgentType.BILLING][0]

    technical._client = FakeClient(error=LLMBusy("排队超时"))
    billing._client = FakeClient(error=LLMBusy("排队超时"))
    with pytest.raises(LLMBusy):
        run(orchestrator.run(make_request()))

    billing._client = FakeClient(response=text_response("请提供两笔扣款的时间和金额。"))
    result = run(orchestrator.run(make_request()))
    assert result.response == "请提供两笔扣款的时间和金额。"


# ── 接口 ─────────────────────────────────────────────────────────────────────

class BusyOnceOrchestrator(FakeOrchestrator):
    def __init__(self):
        super().__init__()
        self.busy = True

    async def run(self, req):
        if self.busy:
            self.busy = False
            raise LLMBusy("排队超时")
        return await super().run(req)


def test_chat_returns_503_without_writing_memory_when_llm_is_busy(monkeypatch):
    client, _, memory, _ = make_api(monkeypatch, orchestrator=BusyOnceOrchestrator(), lock_wait_s=0.2)
    headers, _ = register(client, "alice")

    busy = client.post("/chat", headers=headers, json={"message": "你好", "conv_id": "c1"})

    assert busy.status_code == 503
    assert busy.json()["detail"] == "当前咨询人数较多，请稍后再试"
    assert busy.headers["Retry-After"] == "10"
    assert memory.calls == [("get_context", "c1")]

    # 会话锁已经释放，同一会话马上可以重发
    retry = client.post("/chat", headers=headers, json={"message": "你好", "conv_id": "c1"})
    assert retry.status_code == 200


# ── 用量与错误统计 ───────────────────────────────────────────────────────────

def test_gate_accounts_tokens_latency_and_failures(monkeypatch):
    usage = type("Usage", (), {"input_tokens": 120, "output_tokens": 30, "cache_read_input_tokens": 80})()

    class Messages:
        def __init__(self):
            self.fail = False

        async def create(self, **kwargs):
            await asyncio.sleep(0.02)
            if self.fail:
                raise TimeoutError("upstream timeout")
            return type("Resp", (), {"usage": usage})()

    messages = Messages()
    client = GatedClient(type("Inner", (), {"messages": messages})())
    gate = LLMGate(max_concurrency=2)
    monkeypatch.setattr(llm_gate, "_gate", gate)

    async def scenario():
        await client.messages.create(model="m")
        await client.messages.create(model="m")
        messages.fail = True
        with pytest.raises(TimeoutError):
            await client.messages.create(model="m")

    run(scenario())
    stats = gate.stats()

    assert stats["calls"] == 3
    assert stats["tokens"] == {"input": 240, "output": 60, "cache_read": 160}
    assert stats["call_errors"] == {"TimeoutError": 1}
    assert stats["avg_call_seconds"] >= 0.02
    assert stats["acquired"] == 3


def test_upstream_http_errors_are_counted_per_attempt(monkeypatch):
    gate = LLMGate()
    monkeypatch.setattr(llm_gate, "_gate", gate)

    for status in (200, 429, 429, 503):
        run(llm_gate._record_upstream_status(type("Resp", (), {"status_code": status})()))

    assert gate.stats()["upstream_http_errors"] == {"HTTP 429": 2, "HTTP 503": 1}
