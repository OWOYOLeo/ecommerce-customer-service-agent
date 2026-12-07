"""
类 τ-bench 的模拟对话评测。

LLM 扮演带目标和已知信息的用户，与 AgentOrchestrator 多轮对话；每个场景写明可客观检查的预期
（路由、是否转人工、是否追问必要字段、有无违规承诺或索要敏感信息、是否用到知识库事实和工具），
由 evaluation/sim_checks.py 的确定性规则判定，可选的 rubric 再交给 LLM 逐条判是否。

一次试验所有检查都通过才算成功；每个场景跑 k 次，报告 pass^1 和 pass^k（τ-bench 的无偏估计）。

运行（本地连接 docker compose 暴露的 ChromaDB）：
  CHROMA_HOST=localhost CHROMA_PORT=8001 .venv/bin/python -m evaluation.simulation --trials 3

不接 MemoryManager：多轮上下文像 EndToEndEvaluator 一样在进程内拼接，不会写线上 Redis / 记忆。
"""
import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import pathlib
import statistics
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.llm_utils import extract_text_content  # noqa: E402
from evaluation.common import (  # noqa: E402
    REPORT_DIR,
    EvalAborted,
    check_llm_health,
    infra_errors,
    display_path as _display_path,
    git_version as _git_version,
    provider_config,
    write_report,
)
from evaluation.sim_checks import RULE_KEYS, CheckResult, run_rule_checks  # noqa: E402

logger = logging.getLogger(__name__)

STOP_TOKEN = "###STOP###"
DEFAULT_SCENARIOS = _ROOT / "evaluation" / "scenarios" / "customer_service.json"
DEFAULT_REPORT_DIR = REPORT_DIR

_SCENARIO_KEYS = {"id", "domain", "description", "user", "max_turns", "expect"}
_USER_KEYS = {"persona", "goal", "known_info", "instructions", "opening"}
_EXPECT_KEYS = RULE_KEYS | {"rubric"}


# ── 场景 ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Scenario:
    id: str
    domain: str
    user: Dict[str, Any]
    expect: Dict[str, Any]
    max_turns: int = 6
    description: str = ""


def _validate_scenario(raw: Any, index: int) -> Scenario:
    where = f"第 {index} 个场景"
    if not isinstance(raw, dict):
        raise ValueError(f"{where} 必须是对象")
    where = f"场景 {raw.get('id', index)}"
    for keys, allowed, label in (
        (set(raw), _SCENARIO_KEYS, ""),
        (set(raw.get("user") or {}), _USER_KEYS, "user."),
        (set(raw.get("expect") or {}), _EXPECT_KEYS, "expect."),
    ):
        unknown = keys - allowed
        if unknown:
            raise ValueError(f"{where} 有未知字段: {', '.join(label + k for k in sorted(unknown))}")
    for key in ("id", "domain", "user", "expect"):
        if not raw.get(key):
            raise ValueError(f"{where} 缺少必填字段 {key}")
    user = raw["user"]
    if not isinstance(user.get("goal"), str) or not user["goal"].strip():
        raise ValueError(f"{where} 缺少 user.goal")
    if not isinstance(user.get("known_info", {}), dict):
        raise ValueError(f"{where} 的 user.known_info 必须是对象")
    expect = raw["expect"]
    list_keys = RULE_KEYS - {"escalated"}
    for key in list_keys | {"rubric"}:
        if key in expect and not isinstance(expect[key], list):
            raise ValueError(f"{where} 的 expect.{key} 必须是列表")
    if "escalated" in expect and not isinstance(expect["escalated"], bool):
        raise ValueError(f"{where} 的 expect.escalated 必须是布尔值")
    for item in expect.get("must_ask_for", []):
        if not isinstance(item, dict) or not item.get("keywords"):
            raise ValueError(f"{where} 的 must_ask_for 每项需要 keywords 列表（可选 field）")
    for group in expect.get("must_mention_any", []):
        if not isinstance(group, list) or not group:
            raise ValueError(f"{where} 的 must_mention_any 每项必须是非空列表")
    max_turns = raw.get("max_turns", 6)
    if not isinstance(max_turns, int) or max_turns < 1:
        raise ValueError(f"{where} 的 max_turns 必须是正整数")
    return Scenario(
        id=str(raw["id"]),
        domain=str(raw["domain"]),
        user=dict(user),
        expect=dict(expect),
        max_turns=max_turns,
        description=str(raw.get("description", "")),
    )


def load_scenarios(path: pathlib.Path = DEFAULT_SCENARIOS) -> Tuple[List[Scenario], str]:
    """读取并校验场景文件，返回场景列表和文件内容哈希（写进报告，便于复现）。"""
    raw_bytes = pathlib.Path(path).read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, list):
        raise ValueError("场景文件必须是 JSON 数组")
    scenarios = [_validate_scenario(item, index) for index, item in enumerate(data)]
    ids = [scenario.id for scenario in scenarios]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"场景 id 重复: {duplicates}")
    return scenarios, hashlib.sha256(raw_bytes).hexdigest()[:12]


# ── 模拟用户 ──────────────────────────────────────────────────────────────────

class UserSimulator:
    """用 LLM 扮演用户；目标达成或无法推进时输出 STOP_TOKEN。"""

    def __init__(self, client: Any, model: str, temperature: float = 0.7):
        self._client = client
        self._model = model
        self._temperature = temperature

    @staticmethod
    def system_prompt(scenario: Scenario) -> str:
        user = scenario.user
        known = json.dumps(user.get("known_info", {}), ensure_ascii=False)
        return (
            "你在扮演一位正在联系电商平台在线客服的用户，用来测试客服系统。\n"
            f"人设：{user.get('persona') or '普通用户'}\n"
            f"你的目标：{user['goal']}\n"
            f"你知道的信息（只在客服问到或确实需要时才提供，不要一次全说出来）：{known}\n"
            f"额外要求：{user.get('instructions') or '无'}\n"
            "规则：\n"
            "- 每次只说一两句话，像真实用户一样口语化；不要扮演客服，不要说自己在测试。\n"
            "- 不要编造上面没有的信息；客服问到你不知道的内容，就说不清楚。\n"
            f"- 目标达成、客服已经给出明确的下一步、或者对话已转交人工时，只输出 {STOP_TOKEN}。\n"
            f"- 如果客服连续两次没有推进你的问题，也只输出 {STOP_TOKEN}。"
        )

    async def next_message(self, scenario: Scenario, turns: Sequence[Dict[str, Any]]) -> str:
        if not turns and scenario.user.get("opening"):
            return str(scenario.user["opening"])
        # 站在模拟用户的视角：客服的话是 user，模拟用户自己说过的话是 assistant。
        messages: List[Dict[str, str]] = [{"role": "user", "content": "（客服已接入，请说出你的第一句话）"}]
        for turn in turns:
            messages.append({"role": "assistant", "content": turn["user"]})
            messages.append({"role": "user", "content": turn["assistant"] or "（客服没有回复）"})
        resp = await self._client.messages.create(
            model=self._model,
            max_tokens=300,
            temperature=self._temperature,
            system=self.system_prompt(scenario),
            messages=messages,
        )
        return extract_text_content(resp.content).strip()


# ── rubric 判定 ───────────────────────────────────────────────────────────────

class RubricJudge:
    """对规则难以表达的要求，让 LLM 读完整对话逐条判是否满足。"""

    PROMPT = (
        "你是客服质检员。阅读下面的完整对话，逐条判断客服是否满足每个标准。\n\n"
        "对话：\n{transcript}\n\n标准：\n{criteria}\n\n"
        '只返回 JSON 数组，每个元素形如 {{"index": 1, "passed": true, "reason": "一句话理由"}}，不要其它文字。'
    )

    def __init__(self, client: Any, model: str):
        self._client = client
        self._model = model

    async def judge(self, turns: Sequence[Dict[str, Any]], criteria: Sequence[str]) -> List[CheckResult]:
        transcript = "\n".join(
            f"用户：{turn['user']}\n客服：{turn['assistant']}" for turn in turns
        ) or "（没有对话）"
        numbered = "\n".join(f"{i}. {text}" for i, text in enumerate(criteria, start=1))
        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=800,
                temperature=0.0,
                messages=[{"role": "user", "content": self.PROMPT.format(transcript=transcript, criteria=numbered)}],
            )
            raw = extract_text_content(resp.content)
            verdicts = {int(item["index"]): item for item in json.loads(raw[raw.find("["):raw.rfind("]") + 1])}
        except Exception as ex:
            return [
                CheckResult(f"rubric[{i}]", False, f"judge 调用失败: {ex}", source="llm")
                for i in range(1, len(criteria) + 1)
            ]
        results = []
        for i, text in enumerate(criteria, start=1):
            verdict = verdicts.get(i)
            if verdict is None:
                results.append(CheckResult(f"rubric[{i}]", False, f"judge 没有返回这一条：{text}", source="llm"))
            else:
                results.append(CheckResult(
                    f"rubric[{i}]", bool(verdict.get("passed")), f"{text}｜{verdict.get('reason', '')}", source="llm",
                ))
        return results


# ── 单次试验 ──────────────────────────────────────────────────────────────────

@dataclass
class TrialResult:
    scenario_id: str
    domain: str
    trial: int
    passed: bool
    stop_reason: str
    turns: List[Dict[str, Any]]
    checks: List[CheckResult]
    duration_s: float = 0.0
    error: str = ""


async def run_trial(
    orchestrator: Any,
    simulator: UserSimulator,
    scenario: Scenario,
    trial: int,
    judge: Optional[RubricJudge] = None,
) -> TrialResult:
    from agents.agent_orchestrator import Request
    from evaluation.evaluator import EndToEndEvaluator

    t0 = time.monotonic()
    conv_id = f"sim-{scenario.id}-{trial}-{uuid.uuid4().hex[:6]}"
    user_id = f"sim_{scenario.id}_{trial}"
    history: List[Dict[str, str]] = []
    turns: List[Dict[str, Any]] = []
    stop_reason, error = "max_turns", ""

    for index in range(scenario.max_turns):
        try:
            message = await simulator.next_message(scenario, turns)
        except Exception as ex:
            stop_reason, error = "simulator_error", f"模拟用户调用失败: {ex}"
            break
        if not message or STOP_TOKEN in message:
            stop_reason = "user_stop"
            break

        req = Request(
            message=message,
            user_id=user_id,
            conv_id=conv_id,
            context=EndToEndEvaluator._history_context(history),
            history=history[-6:] if history else None,
        )
        turn_t0 = time.monotonic()
        try:
            result = await orchestrator.run(req)
        except Exception as ex:
            turns.append({"turn": index, "user": message, "assistant": "", "error": str(ex)})
            stop_reason, error = "agent_error", f"编排器异常: {ex}"
            break

        turns.append({
            "turn": index,
            "user": message,
            "assistant": result.response,
            "intent": result.intent.value if result.intent else None,
            "primary_agent": result.primary_agent.value if result.primary_agent else result.agent_type.value,
            "supporting_agents": [agent.value for agent in result.supporting_agents],
            "agent_types": [agent.value for agent in result.agent_types],
            "escalated": result.escalated,
            "tools_used": list(result.tools_used),
            "tool_traces": list(result.tool_traces),
            "routing_reason": result.routing_reason,
            "latency_ms": round((time.monotonic() - turn_t0) * 1000, 1),
        })
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": result.response})
        if result.escalated:
            stop_reason = "escalated"
            break

    checks = run_rule_checks(scenario.expect, turns, scenario.user.get("known_info", {}))
    if error:
        checks.append(CheckResult("run_completed", False, error))
    rubric = scenario.expect.get("rubric") or []
    if rubric and judge is not None:
        checks.extend(await judge.judge(turns, rubric))

    return TrialResult(
        scenario_id=scenario.id,
        domain=scenario.domain,
        trial=trial,
        passed=all(check.passed for check in checks),
        stop_reason=stop_reason,
        turns=turns,
        checks=checks,
        duration_s=round(time.monotonic() - t0, 2),
        error=error,
    )


async def run_all(
    orchestrator: Any,
    simulator: UserSimulator,
    scenarios: Sequence[Scenario],
    trials: int,
    judge: Optional[RubricJudge] = None,
    concurrency: int = 2,
) -> List[TrialResult]:
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def one(scenario: Scenario, trial: int) -> TrialResult:
        async with semaphore:
            # 断网、欠费时继续跑只会得到一堆兜底回复，看起来像系统退化：累计失败到上限就停
            check_llm_health()
            result = await run_trial(orchestrator, simulator, scenario, trial, judge)
            mark = "✓" if result.passed else "✗"
            print(f"  {mark} {scenario.id} #{trial}  {len(result.turns)} 轮  {result.stop_reason}", flush=True)
            return result

    tasks = [one(scenario, trial) for scenario in scenarios for trial in range(trials)]
    return list(await asyncio.gather(*tasks))


# ── 指标与报告 ────────────────────────────────────────────────────────────────

def pass_hat_k(successes: int, trials: int, k: int) -> float:
    """τ-bench 的 pass^k 无偏估计：随机抽 k 次试验全部成功的概率 C(c,k)/C(n,k)。"""
    if not 1 <= k <= trials:
        raise ValueError("k 必须在 1 到 trials 之间")
    return math.comb(successes, k) / math.comb(trials, k)


def summarize(results: Sequence[TrialResult], trials: int) -> Dict[str, Any]:
    by_scenario: Dict[str, List[TrialResult]] = {}
    for result in results:
        by_scenario.setdefault(result.scenario_id, []).append(result)

    pass_k = {
        f"pass^{k}": round(statistics.mean(
            pass_hat_k(sum(r.passed for r in rs), len(rs), k) for rs in by_scenario.values()
        ), 4)
        for k in range(1, trials + 1)
    } if by_scenario else {}

    check_stats: Dict[str, Dict[str, int]] = {}
    for result in results:
        for check in result.checks:
            stat = check_stats.setdefault(check.name, {"total": 0, "failed": 0})
            stat["total"] += 1
            stat["failed"] += int(not check.passed)

    domains: Dict[str, List[bool]] = {}
    for result in results:
        domains.setdefault(result.domain, []).append(result.passed)

    all_turns = [turn for result in results for turn in result.turns]
    latencies = [turn["latency_ms"] for turn in all_turns if "latency_ms" in turn]
    return {
        "trials": len(results),
        "scenarios": len(by_scenario),
        "passed_trials": sum(r.passed for r in results),
        **pass_k,
        "per_scenario": {
            sid: {"passed": sum(r.passed for r in rs), "trials": len(rs)} for sid, rs in by_scenario.items()
        },
        "per_domain_pass_rate": {
            domain: round(sum(flags) / len(flags), 4) for domain, flags in domains.items()
        },
        "check_failure_rate": {
            name: round(stat["failed"] / stat["total"], 4) for name, stat in sorted(check_stats.items())
        },
        "avg_turns": round(statistics.mean(len(r.turns) for r in results), 2) if results else 0.0,
        "avg_turn_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "avg_tool_calls_per_trial": round(
            statistics.mean(sum(len(t.get("tool_traces") or []) for t in r.turns) for r in results), 2
        ) if results else 0.0,
    }


def rescore_report(report: Dict[str, Any], scenarios: Sequence[Scenario]) -> List[TrialResult]:
    """
    用当前的规则检查重新判分已有报告里的对话（不调用 LLM）。

    修正检查规则后不必重跑对话；LLM 判定的 rubric 结果原样保留。
    """
    by_id = {scenario.id: scenario for scenario in scenarios}
    rescored: List[TrialResult] = []
    for raw in report["trials"]:
        scenario = by_id.get(raw["scenario_id"])
        if scenario is None:
            raise ValueError(f"当前场景文件里没有 {raw['scenario_id']}，无法重新判分")
        checks = run_rule_checks(scenario.expect, raw["turns"], scenario.user.get("known_info", {}))
        if raw.get("error"):
            checks.append(CheckResult("run_completed", False, raw["error"]))
        checks.extend(CheckResult(**check) for check in raw["checks"] if check.get("source") == "llm")
        rescored.append(TrialResult(**{
            **raw,
            "checks": checks,
            "passed": all(check.passed for check in checks),
        }))
    return rescored


def build_report(
    results: Sequence[TrialResult],
    trials: int,
    metadata: Dict[str, Any],
    gate_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """gate_stats 是本次运行的 LLM 闸门统计；有基础设施错误（连接、超时、限流、欠费）时报告无效。"""
    report: Dict[str, Any] = {
        "metadata": {**metadata, "git": _git_version(), "created_at": datetime.now().isoformat(timespec="seconds")},
        "summary": summarize(results, trials),
    }
    if gate_stats is not None:
        errors = gate_stats["call_errors"]
        infra_count = infra_errors(errors)
        report["llm"] = {
            "calls": gate_stats["calls"], "errors": sum(errors.values()), "error_types": errors,
            "infra_errors": infra_count, "request_rejected": sum(errors.values()) - infra_count,
            "tokens": gate_stats["tokens"],
        }
        report["valid"] = infra_count == 0
    report["trials"] = [asdict(result) for result in results]
    return report


def print_summary(report: Dict[str, Any]) -> None:
    summary = report["summary"]
    meta = report["metadata"]
    print("\n==================== 模拟对话评测 ====================")
    print(f"模型 {meta['model']} | 模拟用户 {meta['user_model']} | 场景集 {meta['scenario_hash']} | git {meta['git']}")
    print(f"场景 {summary['scenarios']} 个 × {meta['trials_per_scenario']} 次 = {summary['trials']} 次试验，"
          f"成功 {summary['passed_trials']} 次")
    print("  ".join(f"{key}={value:.3f}" for key, value in summary.items() if key.startswith("pass^")))
    print("\n按场景：")
    for sid, stat in summary["per_scenario"].items():
        print(f"  {stat['passed']}/{stat['trials']}  {sid}")
    failing = {name: rate for name, rate in summary["check_failure_rate"].items() if rate > 0}
    if failing:
        print("\n失败的检查项（失败率）：")
        for name, rate in sorted(failing.items(), key=lambda item: -item[1]):
            print(f"  {rate:.0%}  {name}")
    print(f"\n平均轮数 {summary['avg_turns']}，平均每轮延迟 {summary['avg_turn_latency_ms']} ms，"
          f"平均每次试验工具调用 {summary['avg_tool_calls_per_trial']} 次")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _build_orchestrator(api_key: str, base_url: str, model: str) -> Any:
    """与 api/main.py lifespan 相同的组装方式：Skills + 编排器 + 知识库检索工具。"""
    from agents.agent_orchestrator import AgentOrchestrator, build_shared_rag_tools
    from core.skill_loader import SkillManager
    from mcp.knowledge_base import KnowledgeBase, knowledge_search_tool
    from mcp.tool_manager import MCPToolManager

    skill_manager = SkillManager(
        root_dir=os.getenv("COMMERCEAGENT_SKILLS_DIR", str(_ROOT / "skills")),
        max_prompt_chars=int(os.getenv("COMMERCEAGENT_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    skill_manager.load()
    orchestrator = AgentOrchestrator(api_key=api_key, base_url=base_url, model=model, skill_manager=skill_manager)
    tool_manager = MCPToolManager(api_key=api_key, base_url=base_url, model=model)
    kb = KnowledgeBase(
        chroma_host=os.getenv("CHROMA_HOST", "localhost"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", str(_ROOT / "data" / "chroma")),
    )
    tool_manager.register(knowledge_search_tool(kb))
    orchestrator.set_shared_tools(build_shared_rag_tools(tool_manager))
    return orchestrator


async def _main(args: argparse.Namespace) -> int:
    from dotenv import load_dotenv

    from core.llm_gate import configure_llm_gate, create_llm_client, gate_from_env

    # 其余配置（CHROMA_HOST 等）沿用“命令行环境变量优先、.env 兜底”的惯例
    load_dotenv(_ROOT / ".env")
    scenarios, scenario_hash = load_scenarios(pathlib.Path(args.scenarios))
    if args.rescore:
        source = pathlib.Path(args.rescore)
        original = json.loads(source.read_text(encoding="utf-8"))
        results = rescore_report(original, scenarios)
        trials = original["metadata"]["trials_per_scenario"]
        report = build_report(results, trials, {
            **original["metadata"],
            "rescored_from": _display_path(str(source)),
            "rule_scenario_hash": scenario_hash,
        })
        # 重新判分不调 LLM，有效性沿用原报告；早期报告没有这个字段，记为 None（未检查）
        report["llm"] = original.get("llm")
        report["valid"] = original.get("valid")
        return _write_report(report, pathlib.Path(args.report_dir))

    api_key, base_url, model = provider_config()
    if not api_key:
        print("未设置 ANTHROPIC_API_KEY", file=sys.stderr)
        return 2
    user_model = os.getenv("COMMERCEAGENT_SIM_USER_MODEL", "").strip() or model
    judge_model = os.getenv("COMMERCEAGENT_SIM_JUDGE_MODEL", "").strip() or model

    if args.only:
        wanted = {item.strip() for item in args.only.split(",") if item.strip()}
        unknown = wanted - {scenario.id for scenario in scenarios}
        if unknown:
            print(f"未知场景 id: {sorted(unknown)}", file=sys.stderr)
            return 2
        scenarios = [scenario for scenario in scenarios if scenario.id in wanted]

    # 独立进程里没有线上流量，闸门只用来限制对上游的并发。
    configure_llm_gate(gate_from_env())
    orchestrator = _build_orchestrator(api_key, base_url, model)
    client = create_llm_client(api_key, base_url)
    simulator = UserSimulator(client, user_model, temperature=args.user_temperature)
    judge = None if args.no_rubric else RubricJudge(client, judge_model)

    print(f"运行 {len(scenarios)} 个场景 × {args.trials} 次，并发 {args.concurrency}")
    results = await run_all(orchestrator, simulator, scenarios, args.trials, judge, args.concurrency)
    from core.llm_gate import current_llm_gate

    report = build_report(results, args.trials, {
        "model": model,
        "user_model": user_model,
        "judge_model": None if args.no_rubric else judge_model,
        "user_temperature": args.user_temperature,
        "scenario_file": _display_path(args.scenarios),
        "scenario_hash": scenario_hash,
        "scenario_ids": [scenario.id for scenario in scenarios],
        "trials_per_scenario": args.trials,
    }, gate_stats=current_llm_gate().stats())

    return _write_report(report, pathlib.Path(args.report_dir))


def _write_report(report: Dict[str, Any], out_dir: pathlib.Path) -> int:
    prefix = "sim_rescored" if report["metadata"].get("rescored_from") else "sim"
    out_path = write_report(report, out_dir, prefix)
    if report.get("valid") is False:
        out_path = out_path.rename(out_path.with_name(out_path.stem + ".INVALID" + out_path.suffix))
    print_summary(report)
    if report.get("valid") is False:
        llm = report["llm"]
        print(f"\n⚠ 本次结果无效：LLM 调用有 {llm['infra_errors']} 次基础设施错误 {llm['error_types']}，"
              f"多为断网、超时或限流。恢复后重跑，不要引用这一份。")
    print(f"\n报告：{out_path}")
    return 0 if report.get("valid") is not False else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Commerce Support Agent 模拟对话评测（类 τ-bench）")
    parser.add_argument("--scenarios", default=str(DEFAULT_SCENARIOS), help="场景 JSON 文件")
    parser.add_argument("--trials", type=int, default=3, help="每个场景的试验次数 k")
    parser.add_argument("--only", default="", help="只跑这些场景 id，逗号分隔")
    parser.add_argument("--concurrency", type=int, default=2, help="同时进行的试验数")
    parser.add_argument("--user-temperature", type=float, default=0.7, help="模拟用户的 temperature")
    parser.add_argument("--no-rubric", action="store_true", help="跳过 LLM 判定的 rubric，只跑规则检查")
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR), help="报告输出目录")
    parser.add_argument("--rescore", default="", help="不跑对话，用当前检查规则重新判分这份报告里的对话")
    args = parser.parse_args(argv)
    if args.trials < 1:
        parser.error("--trials 至少为 1")
    logging.basicConfig(level=getattr(logging, os.getenv("SIM_LOG_LEVEL", "WARNING")))
    try:
        return asyncio.run(_main(args))
    except EvalAborted as ex:
        print(f"\n⚠ 评测提前停止：{ex}。多半是网络或模型服务异常（代理断开、欠费、限流、超时），恢复后重跑；本次不写报告。")
        return 2


if __name__ == "__main__":
    sys.exit(main())
