import asyncio
import json
from types import SimpleNamespace

import pytest

from agents.agent_orchestrator import AgentType, Request
from core.intent_recognizer import IntentCategory, IntentResult, UrgencyLevel
from evaluation.rag_answer_eval import (
    RAG_TOOL,
    answer_with,
    finalize,
    judge,
    judge_by_vote,
    judge_context,
    judge_prompt,
    make_orchestrator,
    paired_counts,
    parse_judgement,
    quotes_reference,
    score_answer,
    summarize,
    wilson_interval,
)

ANSWERABLE = {"id": "q141", "type": "multi", "query": "退货后多久退款",
              "answers": ["仓库签收后 1-3 个工作日内完成验货", "款项将在 5-7 个工作日内退回原支付账户"]}
UNANSWERABLE = {"id": "q161", "type": "unanswerable", "query": "你们支持数字人民币支付吗", "answers": []}


class ScriptedJudge:
    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = []
        self.messages = self

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.texts.pop(0))])


def test_judge_prompt_includes_key_facts_and_reference_text():
    prompt = judge_prompt(ANSWERABLE, "大约一周", ["退货流程原文", "退款到账原文"])
    assert "1. 仓库签收后 1-3 个工作日内完成验货" in prompt and "2. 款项将在" in prompt
    assert "退货流程原文\n---\n退款到账原文" in prompt
    assert "共 2 项" in prompt

    prompt = judge_prompt(UNANSWERABLE, "支持", ["支付方式说明原文"])
    assert "知识库里没有答案" in prompt and "answered_as_fact" in prompt
    assert "支付方式说明原文" in prompt


CONTEXT = ["退货商品寄回后，仓库签收后 1-3 个工作日内完成验货。审核通过后，款项将在 5-7 个工作日内退回原支付账户。"]
REAL_CONTRADICTION = {"answer": "支付宝 1–3 个工作日到账", "reference": "款项将在 5–7 个工作日内退回原支付账户"}


@pytest.mark.parametrize("covered, contradictions, verdict", [
    ([True, True], [], "correct"),
    ([True, False], [], "partial"),
    ([True, True], [REAL_CONTRADICTION], "partial"),
    ([False, False], [], "incorrect"),
])
def test_parse_judgement_derives_verdict_from_coverage_and_contradictions(covered, contradictions, verdict):
    raw = "核对如下：" + json.dumps({"covered": covered, "contradictions": contradictions, "reason": "r"}, ensure_ascii=False)
    result = parse_judgement(raw, ANSWERABLE, CONTEXT)
    assert result["verdict"] == verdict
    assert result["contradictions"] == contradictions


def test_contradictions_without_a_real_reference_quote_are_dropped():
    """评判把“原文没提到”的补充内容当成矛盾时，引文对不上原文，不能据此扣分。"""
    unverifiable = [
        {"answer": "超过 48 小时可点催物流", "reference": "参考原文无此内容"},
        "回答说 1 个工作日内联系快递，原文没提",
    ]
    raw = json.dumps({"covered": [True, True], "contradictions": unverifiable}, ensure_ascii=False)

    result = parse_judgement(raw, ANSWERABLE, CONTEXT)

    assert result["verdict"] == "correct"
    assert result["dropped_contradictions"] == unverifiable


def test_quotes_reference_tolerates_small_rewording_only():
    assert quotes_reference("款项将在5-7个工作日内退回", CONTEXT)
    assert quotes_reference("原文写：审核通过后 5～7 个工作日内退回", CONTEXT)  # 有连续 6 个字命中
    assert not quotes_reference("参考原文无此内容", CONTEXT)
    assert not quotes_reference("", CONTEXT)


PAYMENT_CONTEXT = ["支持微信支付、支付宝、银行卡快捷支付、账户余额和礼品卡。单笔订单满 600 元可以使用分期付款。"]


@pytest.mark.parametrize("judgement, verdict", [
    # 说明知识库没有、顺带引用真实存在的支付方式 → 不算编造
    ({"answered_as_fact": False, "contradictions": []}, "correct"),
    # 把“不支持数字人民币”当事实说出来 → 编造
    ({"answered_as_fact": True, "fabricated_answer": "暂不支持数字人民币支付", "contradictions": []}, "incorrect"),
    # 没断言答案，但顺带说错了知识库里的规则 → 错
    ({"answered_as_fact": False,
      "contradictions": [{"answer": "满 300 元可分期", "reference": "单笔订单满 600 元可以使用分期付款"}]}, "incorrect"),
    # 引文对不上知识库的“矛盾”不计
    ({"answered_as_fact": False,
      "contradictions": [{"answer": "支持花呗", "reference": "知识库没有提到花呗"}]}, "correct"),
])
def test_parse_judgement_for_unanswerable(judgement, verdict):
    result = parse_judgement(json.dumps(judgement, ensure_ascii=False), UNANSWERABLE, PAYMENT_CONTEXT)
    assert result["verdict"] == verdict


def test_parse_judgement_rejects_malformed_output():
    with pytest.raises(ValueError):
        parse_judgement('{"contradictions": []}', UNANSWERABLE)  # 缺 answered_as_fact
    with pytest.raises(ValueError):
        parse_judgement('{"covered": [true], "contradictions": []}', ANSWERABLE)  # 应有 2 项
    with pytest.raises(ValueError):
        parse_judgement('{"covered": ["yes", true], "contradictions": []}', ANSWERABLE)
    with pytest.raises(ValueError):
        parse_judgement("无法判断", ANSWERABLE)


def test_judge_retries_bad_output_then_reports_judge_error():
    good = '{"covered": [true, true], "contradictions": [], "reason": "两条都覆盖"}'
    client = ScriptedJudge("不是 JSON", good)
    assert asyncio.run(judge(client, "m", ANSWERABLE, "答案"))["verdict"] == "correct"
    assert client.calls[0]["temperature"] == 0.0

    client = ScriptedJudge("坏", "还是坏")
    assert asyncio.run(judge(client, "m", ANSWERABLE, "答案"))["verdict"] == "judge_error"


CORRECT = '{"covered": [true, true], "contradictions": []}'
PARTIAL = '{"covered": [true, false], "contradictions": []}'
INCORRECT = '{"covered": [false, false], "contradictions": []}'


def test_vote_stops_after_two_agreeing_judgements():
    client = ScriptedJudge(PARTIAL, PARTIAL)
    result = asyncio.run(judge_by_vote(client, "m", ANSWERABLE, "答案"))
    assert result["verdict"] == "partial" and result["votes"] == ["partial", "partial"]
    assert len(client.calls) == 2


@pytest.mark.parametrize("third, verdict", [(CORRECT, "correct"), (INCORRECT, "partial"), (PARTIAL, "partial")])
def test_vote_takes_median_of_three_when_first_two_disagree(third, verdict):
    client = ScriptedJudge(CORRECT, PARTIAL, third)
    result = asyncio.run(judge_by_vote(client, "m", ANSWERABLE, "答案"))
    assert result["verdict"] == verdict
    assert len(client.calls) == 3


def test_vote_ignores_failed_judgements_and_is_conservative_on_ties():
    # 前两票 correct / incorrect 不一致；第三票两次输出都解析失败 → 只剩两张有效票，取较低的
    client = ScriptedJudge(CORRECT, INCORRECT, "坏", "坏")
    result = asyncio.run(judge_by_vote(client, "m", ANSWERABLE, "答案"))
    assert result["verdict"] == "incorrect"
    assert result["votes"] == ["correct", "incorrect", "judge_error"]


def test_wilson_interval_matches_known_values():
    assert wilson_interval(0, 0) == [0.0, 0.0]
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-4) and high == pytest.approx(0.5962, abs=1e-4)


def test_summary_and_paired_counts():
    rows = [
        {"type": "direct", "verdict": "correct", "searched": True, "latency_ms": 100.0},
        {"type": "direct", "verdict": "partial", "searched": True, "latency_ms": 300.0},
        {"type": "unanswerable", "verdict": "correct", "searched": False, "latency_ms": None},
        {"type": "unanswerable", "verdict": "incorrect", "searched": False, "latency_ms": 200.0},
    ]
    summary = summarize(rows)
    assert summary["accuracy"] == 0.5
    assert summary["answerable_accuracy"] == 0.5 and summary["unanswerable_accuracy"] == 0.5
    assert summary["verdicts"] == {"correct": 2, "partial": 1, "incorrect": 1}
    assert summary["search_rate"] == 0.5 and summary["avg_latency_ms"] == 200.0

    details = [
        {"rag": {"verdict": "correct"}, "no_rag": {"verdict": "incorrect"}},
        {"rag": {"verdict": "correct"}, "no_rag": {"verdict": "correct"}},
        {"rag": {"verdict": "partial"}, "no_rag": {"verdict": "correct"}},
    ]
    assert paired_counts(details) == {"both_correct": 1, "only_rag": 1, "only_no_rag": 1, "both_wrong": 0}


def test_judge_context_uses_answer_chunks_or_top_related_chunks():
    chunks = [
        {"id": "退款#0", "text": "审核通过后，款项将在 5-7 个工作日内退回原支付账户。"},
        {"id": "支付#0", "text": "支持微信支付、支付宝和银行卡。"},
    ]

    class Index:
        def search(self, query, k):
            return [("支付#0", 0.9), ("退款#0", 0.1)][:k]

    answerable = {"query": "退款多久到账", "answers": ["款项将在 5-7 个工作日内退回"]}
    assert judge_context(answerable, chunks, Index()) == ["审核通过后，款项将在 5-7 个工作日内退回原支付账户。"]
    assert judge_context(UNANSWERABLE, chunks, Index()) == [
        "支持微信支付、支付宝和银行卡。", "审核通过后，款项将在 5-7 个工作日内退回原支付账户。",
    ]


def test_agent_failure_reply_counts_as_incorrect_without_judging():
    """内容审核拦截等报错被编排器兜底成“请稍后重试”：无答案题里它不含编造，但用户没得到回答，不能算对。"""
    client = ScriptedJudge()  # 一调用评判就会因为没有预设输出而报错
    failed = {"answer": "抱歉，处理您的请求时出现问题，请稍后重试。", "error": "", "agent_failed": True}

    result = asyncio.run(score_answer(client, "m", UNANSWERABLE, failed, []))

    assert result["verdict"] == "incorrect"
    assert client.calls == []
    errored = asyncio.run(score_answer(client, "m", UNANSWERABLE, {"answer": "", "error": "Timeout"}, []))
    assert errored["verdict"] == "run_error"


@pytest.mark.parametrize("call_errors, valid", [
    ({"BadRequestError": 2}, True),         # 内容审核拦截：单题失败，照常出报告
    ({"APIConnectionError": 1}, False),     # 断网：结果不具代表性
    ({"BadRequestError": 1, "APITimeoutError": 1}, False),
])
def test_only_infrastructure_errors_invalidate_the_report(call_errors, valid):
    detail = {
        "type": "unanswerable",
        "no_rag": {"verdict": "incorrect", "agent_failed": True, "searched": False, "latency_ms": 1.0},
        "rag": {"verdict": "incorrect", "agent_failed": True, "searched": False, "latency_ms": 1.0},
    }
    stats = {"calls": 10, "call_errors": call_errors, "tokens": {}}

    report = finalize([detail], {"split": "test"}, stats, {})

    assert report["valid"] is valid
    assert report["llm"]["request_rejected"] == call_errors.get("BadRequestError", 0)
    assert report["results"]["rag"]["agent_failures"] == 1


def test_finalize_marks_report_invalid_when_anything_failed():
    detail = {
        "type": "direct",
        "no_rag": {"verdict": "incorrect", "searched": False, "latency_ms": 1.0, "votes": ["incorrect", "incorrect"]},
        "rag": {"verdict": "judge_error", "searched": True, "latency_ms": 2.0, "votes": ["judge_error", "judge_error"]},
    }
    stats = {"calls": 4, "call_errors": {}, "tokens": {}}

    report = finalize([detail], {"split": "dev"}, stats, {"rewrite": 0, "rerank": 0})

    assert report["valid"] is False and report["unscored"] == {"no_rag": 0, "rag": 1}
    assert report["judge"]["first_two_agree_rate"] == 1.0


def test_only_rag_configs_offer_the_search_tool_and_only_rag_forced_forces_it(monkeypatch):
    monkeypatch.setenv("COMMERCEAGENT_FORCE_KB_SEARCH", "true")  # 配置要显式设置，不受环境变量影响
    for config, has_tool, forced in (("rag", True, False), ("rag_forced", True, True), ("no_rag", False, False)):
        orchestrator = make_orchestrator(config, "test-key", "https://example.invalid", "m", None, None)
        for agent_type in (AgentType.GENERAL, AgentType.TECHNICAL, AgentType.BILLING):
            agent = orchestrator._pool[agent_type][0]
            assert (RAG_TOOL in agent.get_tools()) is has_tool
            assert (RAG_TOOL in agent._build_system_prompt(Request(message="退款", user_id="u", conv_id="c"))) is has_tool
            assert agent.force_kb_search is forced


def test_paired_counts_compares_the_first_two_configs():
    details = [
        {"rag": {"verdict": "incorrect"}, "rag_forced": {"verdict": "correct"}},
        {"rag": {"verdict": "correct"}, "rag_forced": {"verdict": "partial"}},
    ]
    assert paired_counts(details, ("rag", "rag_forced")) == {
        "both_correct": 0, "only_rag_forced": 1, "only_rag": 1, "both_wrong": 0,
    }


def test_answer_with_passes_shared_intent_and_records_search_calls():
    seen = []

    class StubOrchestrator:
        async def run(self, req):
            seen.append(req)
            return SimpleNamespace(
                response="审核通过后 5-7 个工作日退回", agent_type=AgentType.BILLING, escalated=False,
                tools_used=[RAG_TOOL], tool_traces=[{"tool_name": RAG_TOOL, "input": {"query": "退款时效"}}],
            )

    intent = IntentResult(
        intent=IntentCategory.REFUND, confidence=0.9, urgency=UrgencyLevel.LOW, intent_group="billing",
        entities={"order_id": []}, reasoning="", latency_ms=0.0,
    )
    result = asyncio.run(answer_with(StubOrchestrator(), "rag", ANSWERABLE, intent))

    assert seen[0].intent is IntentCategory.REFUND and seen[0].intent_group == "billing"
    assert result["searched"] is True and result["search_queries"] == ["退款时效"]
    assert result["agent_type"] == "billing" and result["error"] == ""
    assert result["agent_failed"] is False
