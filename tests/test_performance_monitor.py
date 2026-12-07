import asyncio

from agents.agent_orchestrator import AgentOrchestrator, AgentType, Request
from core.intent_recognizer import IntentCategory, UrgencyLevel
from monitor.performance_monitor import PerformanceMonitor


class NoTools:
    def get_stats(self):
        return {}


def technical_request():
    return Request(
        message="登录一直报 401",
        user_id="u1",
        conv_id="c1",
        intent=IntentCategory.TECHNICAL_LOGIN,
        intent_group="technical",
        urgency=UrgencyLevel.MEDIUM,
        intent_confidence=0.9,
        entities={"error_code": ["401"]},
    )


def record(agent, *outcomes, ms=1000.0):
    for ok in outcomes:
        agent.stats.total += 1
        agent.stats.record_result(ok, ms)


def make_monitored_orchestrator():
    orchestrator = AgentOrchestrator(api_key="test-key")
    return orchestrator, orchestrator._pool[AgentType.TECHNICAL][0], PerformanceMonitor(orchestrator, NoTools())


def test_monitor_penalty_from_recent_failures_changes_routing():
    orchestrator, technical, monitor = make_monitored_orchestrator()
    assert orchestrator._route_decision(technical_request()).primary_agent is AgentType.TECHNICAL

    record(technical, True, False, False, True, False)
    asyncio.run(monitor._collect())

    assert orchestrator.get_stats()["technical_0"]["degraded"] is True
    assert orchestrator._route_decision(technical_request()).primary_agent is AgentType.GENERAL


def test_monitor_waits_for_enough_recent_samples_before_penalising():
    orchestrator, technical, monitor = make_monitored_orchestrator()

    record(technical, False, False)
    asyncio.run(monitor._collect())

    assert technical.stats.monitor_penalty == 0.0
    assert orchestrator._route_decision(technical_request()).primary_agent is AgentType.TECHNICAL


def test_penalty_follows_recent_requests_not_lifetime_totals():
    """历史上成功率只有 50%，但最近的请求都成功：不应再被惩罚。"""
    orchestrator, technical, monitor = make_monitored_orchestrator()
    technical.stats.total, technical.stats.success = 100, 50

    record(technical, *[True] * PerformanceMonitor.MIN_PENALTY_SAMPLES)
    asyncio.run(monitor._collect())

    assert technical.stats.success_rate < 0.6
    assert technical.stats.monitor_penalty == 0.0
    assert orchestrator._route_decision(technical_request()).primary_agent is AgentType.TECHNICAL
