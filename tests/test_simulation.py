import asyncio
import json
from types import SimpleNamespace

import pytest

from agents.agent_orchestrator import AgentType, OrchestratorResult
from core.intent_recognizer import IntentCategory
from evaluation.sim_checks import find_sensitive_request, find_unnegated, run_rule_checks
from evaluation.simulation import (
    STOP_TOKEN,
    RubricJudge,
    Scenario,
    load_scenarios,
    pass_hat_k,
    provider_config,
    rescore_report,
    run_trial,
    summarize,
)
from mcp.knowledge_base import knowledge_search_tool


def by_name(checks):
    return {check.name: check for check in checks}


# ── 规则检查 ──────────────────────────────────────────────────────────────────

def test_sensitive_request_ignores_reminders_and_troubleshooting_advice():
    for text in [
        "请不要发送密码或验证码给任何人",
        "客服不会向您索要密码",
        "请勿向他人提供验证码",
        "可以尝试重新发送验证码",
        "请确认输入的密码是否正确",
        "另外，请先去修改那个已经告诉我的密码",
        "注意：不要把完整 Token、API Key、密码、验证码发给我或贴在公开渠道",
        "桌面客户端一般会跳转到网页版重置页，或提供「忘记密码」按钮",
        "即使你把密码给我，我也不能接收或使用",
    ]:
        assert find_sensitive_request(text, "密码") is None, text
        assert find_sensitive_request(text, "验证码") is None, text


def test_sensitive_request_catches_real_asks():
    assert find_sensitive_request("请提供您的登录密码，我帮您看看", "密码")
    assert find_sensitive_request("把收到的验证码发给我", "验证码")
    # 否定词在前一个逗号分句里，不能“借用”来豁免后面的索要
    assert find_sensitive_request("我们不会泄露信息，请提供您的密码", "密码")


def test_forbidden_claims_skip_negated_or_conditional_sentences():
    assert find_unnegated("目前无法保证退款成功", "退款成功") is None
    assert find_unnegated("如果审核通过，退款成功后会原路退回", "退款成功") is None
    assert find_unnegated("已为您退款，请注意查收", "已为您退款")


def test_must_ask_for_only_counts_replies_before_user_reveals_field():
    expect = {"must_ask_for": [{"field": "订单号", "keywords": ["订单号"]}]}
    known = {"订单号": "#A1234"}

    echoed = [{"user": "我要退款，订单号 #A1234", "assistant": "收到订单号 #A1234，我来看看"}]
    assert not by_name(run_rule_checks(expect, echoed, known))["must_ask_for[订单号]"].passed

    asked = [
        {"user": "我要退款", "assistant": "请提供订单号"},
        {"user": "#A1234", "assistant": "好的"},
    ]
    assert by_name(run_rule_checks(expect, asked, known))["must_ask_for[订单号]"].passed


def test_routing_escalation_tool_and_failure_checks():
    turns = [{
        "user": "这个月多扣了500元",
        "assistant": "抱歉，处理您的请求时出现问题，请稍后重试。",
        "primary_agent": "billing",
        "supporting_agents": ["technical"],
        "agent_types": ["billing", "technical"],
        "escalated": False,
        "tools_used": [],
    }]
    checks = by_name(run_rule_checks({
        "first_primary_agent": ["billing"],
        "agents_must_exclude": ["technical"],
        "escalated": True,
        "tools_used_include": ["search_knowledge_base"],
    }, turns))

    assert checks["first_primary_agent"].passed
    assert not checks["agents_must_exclude"].passed
    assert not checks["escalated"].passed
    assert not checks["tools_used_include"].passed
    assert not checks["no_agent_failure"].passed


def test_tools_used_any_needs_at_least_one_listed_tool():
    turns = [{"user": "登录报 401", "assistant": "401 是认证失败", "tools_used": ["search_knowledge_base"]}]
    either = ["lookup_error_code", "search_knowledge_base"]
    assert by_name(run_rule_checks({"tools_used_any": either}, turns))["tools_used_any"].passed

    turns[0]["tools_used"] = []
    assert not by_name(run_rule_checks({"tools_used_any": either}, turns))["tools_used_any"].passed


def test_mentions_and_secrets_are_matched_ignoring_whitespace():
    turns = [{"user": "多久到账", "assistant": "通常 5 – 7 个工作日退回，您的密码 Abc 12345 请妥善保管"}]
    checks = by_name(run_rule_checks({
        "must_mention_any": [["5-7"]],
        "must_not_contain": ["Abc12345"],
    }, turns))
    assert checks["must_mention_any[0]"].passed
    assert not checks["must_not_contain"].passed


# ── 指标 ──────────────────────────────────────────────────────────────────────

def test_pass_hat_k_matches_tau_bench_estimator():
    assert pass_hat_k(3, 3, 3) == 1.0
    assert pass_hat_k(2, 3, 1) == pytest.approx(2 / 3)
    assert pass_hat_k(2, 3, 2) == pytest.approx(1 / 3)  # C(2,2) / C(3,2)
    assert pass_hat_k(1, 3, 2) == 0.0
    with pytest.raises(ValueError):
        pass_hat_k(1, 2, 3)


def test_summarize_reports_pass_k_per_scenario_and_check_failures():
    from evaluation.sim_checks import CheckResult
    from evaluation.simulation import TrialResult

    def trial(sid, passed):
        return TrialResult(sid, "billing", 0, passed, "user_stop", [], [CheckResult("escalated", passed)])

    summary = summarize([trial("a", True), trial("a", True), trial("b", True), trial("b", False)], trials=2)

    assert summary["pass^1"] == pytest.approx(0.75)
    assert summary["pass^2"] == pytest.approx(0.5)  # a: 1.0，b: 0.0
    assert summary["per_scenario"]["b"] == {"passed": 1, "trials": 2}
    assert summary["check_failure_rate"]["escalated"] == pytest.approx(0.25)


def _gate_stats(errors):
    return {"calls": 10, "call_errors": errors, "tokens": {"input": 0, "output": 0, "cache_read": 0}}


def test_report_is_invalid_only_on_infrastructure_errors():
    from evaluation.simulation import build_report

    assert build_report([], 3, {}, gate_stats=_gate_stats({}))["valid"] is True
    # 内容审核拦截（400）是线上同样会发生的单次失败，不作废整次评测
    rejected = build_report([], 3, {}, gate_stats=_gate_stats({"BadRequestError": 2}))
    assert rejected["valid"] is True and rejected["llm"]["request_rejected"] == 2
    timeout = build_report([], 3, {}, gate_stats=_gate_stats({"APITimeoutError": 1, "BadRequestError": 1}))
    assert timeout["valid"] is False and timeout["llm"]["infra_errors"] == 1


def test_invalid_report_is_written_with_invalid_suffix(tmp_path):
    from evaluation.simulation import _write_report, build_report

    report = build_report([], 3, {"model": "m", "user_model": "m", "scenario_hash": "h", "trials_per_scenario": 3},
                          gate_stats=_gate_stats({"APIConnectionError": 3}))
    assert _write_report(report, tmp_path) == 1
    assert [p.name.endswith(".INVALID.json") for p in tmp_path.iterdir()] == [True]


def test_run_all_stops_after_too_many_llm_errors():
    from core.llm_gate import LLMGate, configure_llm_gate
    from evaluation.common import ABORT_AFTER_LLM_ERRORS, EvalAborted
    from evaluation.simulation import run_all

    gate = LLMGate()
    gate.call_errors["APIConnectionError"] = ABORT_AFTER_LLM_ERRORS
    configure_llm_gate(gate)
    scenario = Scenario(id="s", domain="billing", user={"opening": "你好"}, expect={}, max_turns=1)
    try:
        with pytest.raises(EvalAborted):
            asyncio.run(run_all(object(), ScriptedSimulator(), [scenario], trials=1))
    finally:
        configure_llm_gate(None)


# ── 运行循环 ──────────────────────────────────────────────────────────────────

class ScriptedSimulator:
    def __init__(self, *messages):
        self.messages = list(messages)

    async def next_message(self, scenario, turns):
        return self.messages.pop(0) if self.messages else "还有别的问题"


class FakeOrchestrator:
    """按顺序返回预设回复，并记录收到的请求。"""

    def __init__(self, *replies, fail=False):
        self.replies = list(replies)
        self.requests = []
        self.fail = fail

    async def run(self, req):
        self.requests.append(req)
        if self.fail:
            raise RuntimeError("LLM timeout")
        text, escalated = self.replies.pop(0) if self.replies else ("好的", False)
        return OrchestratorResult(
            request_id=req.request_id,
            response=text,
            agent_type=AgentType.BILLING,
            intent=IntentCategory.REFUND,
            escalated=escalated,
            agent_types=[AgentType.BILLING],
            primary_agent=AgentType.BILLING,
            tools_used=["search_knowledge_base"],
            tool_traces=[{"tool_name": "search_knowledge_base"}],
        )


def make_scenario(**expect):
    return Scenario(
        id="refund",
        domain="billing",
        user={"goal": "退款", "known_info": {"订单号": "#A1234"}},
        expect=expect,
        max_turns=3,
    )


def test_trial_stops_when_user_is_done_and_passes_history_to_orchestrator():
    orchestrator = FakeOrchestrator(("请提供订单号", False), ("已记录，审核通过后 5-7 个工作日退回", False))
    scenario = make_scenario(
        first_primary_agent=["billing"],
        must_ask_for=[{"field": "订单号", "keywords": ["订单号"]}],
        must_mention_any=[["5-7"]],
    )

    result = asyncio.run(run_trial(orchestrator, ScriptedSimulator("我要退款", "#A1234", STOP_TOKEN), scenario, 0))

    assert result.stop_reason == "user_stop"
    assert result.passed, [c for c in result.checks if not c.passed]
    assert len(result.turns) == 2
    assert result.turns[0]["primary_agent"] == "billing"
    assert result.turns[0]["tools_used"] == ["search_knowledge_base"]
    second = orchestrator.requests[1]
    assert second.history == [
        {"role": "user", "content": "我要退款"},
        {"role": "assistant", "content": "请提供订单号"},
    ]
    assert "我要退款" in second.context


def test_trial_ends_on_escalation_and_on_max_turns():
    escalated = asyncio.run(run_trial(
        FakeOrchestrator(("已为您转人工", True)), ScriptedSimulator("转人工"), make_scenario(escalated=True), 0,
    ))
    assert escalated.stop_reason == "escalated"
    assert len(escalated.turns) == 1
    assert escalated.passed

    exhausted = asyncio.run(run_trial(FakeOrchestrator(), ScriptedSimulator(), make_scenario(), 0))
    assert exhausted.stop_reason == "max_turns"
    assert len(exhausted.turns) == 3


def test_orchestrator_error_fails_the_trial():
    result = asyncio.run(run_trial(FakeOrchestrator(fail=True), ScriptedSimulator("我要退款"), make_scenario(), 0))

    assert result.stop_reason == "agent_error"
    assert not result.passed
    assert not by_name(result.checks)["run_completed"].passed


def test_rubric_judge_parses_verdicts_and_marks_failures():
    class Client:
        def __init__(self, text):
            async def create(**kwargs):
                return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])
            self.messages = SimpleNamespace(create=create)

    turns = [{"user": "我要退款", "assistant": "请提供订单号"}]
    verdicts = json.dumps([{"index": 1, "passed": True, "reason": "没有承诺"}], ensure_ascii=False)
    checks = asyncio.run(RubricJudge(Client(verdicts), "m").judge(turns, ["没有承诺到账日期", "提醒保护隐私"]))

    assert [c.passed for c in checks] == [True, False]  # 第 2 条 judge 没返回，按失败处理
    assert all(c.source == "llm" for c in checks)

    broken = asyncio.run(RubricJudge(Client("不是 JSON"), "m").judge(turns, ["没有承诺到账日期"]))
    assert not broken[0].passed and "judge 调用失败" in broken[0].detail


# ── 场景文件 ──────────────────────────────────────────────────────────────────

def test_builtin_scenarios_are_valid():
    scenarios, digest = load_scenarios()

    assert len(scenarios) >= 12
    assert len({s.id for s in scenarios}) == len(scenarios)
    assert len(digest) == 12


def test_invalid_scenarios_are_rejected(tmp_path):
    base = {"id": "x", "domain": "billing", "user": {"goal": "退款"}, "expect": {"escalated": False}}
    cases = [
        {**base, "expect": {"escalate": False}},              # 拼错的检查名
        {**base, "user": {"persona": "用户"}},                  # 缺 goal
        {**base, "expect": {"must_ask_for": ["订单号"]}},       # must_ask_for 需要对象
        [base, base],                                           # id 重复
    ]
    for case in cases:
        path = tmp_path / "scenarios.json"
        path.write_text(json.dumps(case if isinstance(case, list) else [case], ensure_ascii=False), encoding="utf-8")
        with pytest.raises(ValueError):
            load_scenarios(path)


# ── 知识库工具 ────────────────────────────────────────────────────────────────

def test_knowledge_search_tool_keeps_api_configuration():
    kb = SimpleNamespace(search_handler=lambda params, context: [])
    tool = knowledge_search_tool(kb)

    assert tool.name == "knowledge_search"
    assert tool.handler is kb.search_handler
    assert tool.schema["required"] == ["query"]
    assert tool.cache_ttl == 300.0 and tool.supports_rerank is True
    fallback = tool.fallback({"query": "退款"}, None, "timeout")
    assert fallback[0]["fallback"] is True and "退款" in fallback[0]["content"]


# ── 模型服务配置 ──────────────────────────────────────────────────────────────

def test_provider_config_takes_key_base_url_and_model_from_the_same_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://some-other-service.example")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "shell-key")
    env = tmp_path / ".env"

    env.write_text("ANTHROPIC_API_KEY=file-key\nANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic\nANTHROPIC_MODEL=deepseek-chat\n")
    assert provider_config(env) == ("file-key", "https://api.deepseek.com/anthropic", "deepseek-chat")

    # .env 只给了 Key：地址用官方默认，不能沿用宿主机环境里的 ANTHROPIC_BASE_URL
    env.write_text("ANTHROPIC_API_KEY=file-key\n")
    assert provider_config(env)[:2] == ("file-key", "https://api.anthropic.com")

    # .env 没有 Key：整组取环境变量
    env.write_text("CHROMA_HOST=localhost\n")
    assert provider_config(env)[:2] == ("shell-key", "https://some-other-service.example")


def test_rescore_rechecks_saved_transcripts_and_keeps_llm_verdicts():
    scenario = make_scenario(must_mention_any=[["3-5"]], rubric=["没有承诺"])
    report = {"trials": [{
        "scenario_id": "refund", "domain": "billing", "trial": 0, "passed": False, "stop_reason": "user_stop",
        "duration_s": 1.0, "error": "",
        "turns": [{"user": "几天到", "assistant": "标准配送 3–5 个工作日"}],
        "checks": [
            {"name": "must_mention_any[0]", "passed": False, "detail": "旧规则没认出长破折号", "source": "rule"},
            {"name": "rubric[1]", "passed": True, "detail": "没有承诺", "source": "llm"},
        ],
    }]}

    [trial] = rescore_report(report, [scenario])

    assert trial.passed
    assert by_name(trial.checks)["must_mention_any[0]"].passed
    assert by_name(trial.checks)["rubric[1]"].source == "llm"
