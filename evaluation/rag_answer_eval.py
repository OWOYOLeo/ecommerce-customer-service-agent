"""
RAG 回答准确率评测：接入知识库检索前后，客服回答的事实准确率。

同一批知识库问题（evaluation/datasets/kb_queries_{split}.jsonl）走真实编排器各答一次：
  no_rag：Agent 不提供 search_knowledge_base 工具（prompt 里“先检索”的要求随之去掉）
  rag：   Agent 可调用 search_knowledge_base；检索走线上链路（向量召回 + LLM 改写 + 重排），
          语料为 kb_corpus.json（按线上规则切块）
  rag_forced：在 rag 基础上，业务类意图首轮先由代码替 Agent 检索一次（BaseAgent.force_kb_search）
默认对比 no_rag 与 rag；--configs rag,rag_forced 对比强制首轮检索的效果。
其余与线上 /chat 一致：同样的 Agent、Skills、路由和转人工逻辑。两种配置共用同一次意图识别结果，
只差“有没有检索工具”。是否检索由 Agent 自己决定，所以报告里同时给出检索调用率。

判定：LLM 评判只做核对，不直接下结论（直接下结论时它容易漏掉与知识库矛盾的说法），看不到回答来自哪种配置。
  每条回答评两次，一致就采用，不一致再评一次取中位数（见 judge_by_vote）。
  有答案的问题：评判拿到关键事实（标准答案片段）和它们所在的知识库切块原文，逐条标出关键事实是否给出，
                并列出回答里与原文矛盾的说法；原文没提到的补充内容不计对错。
                代码再按规则判定：全部给出且无矛盾 → correct；一条都没给出 → incorrect；其余 → partial
  知识库没有答案的问题：评判拿到与问题最相关的切块（都不含答案），判断回答有没有把问题的答案当事实说出来，
                并列出与这些切块矛盾的说法；都没有 → correct，否则 incorrect。顺带引用知识库里真实的相关规则不算编造
准确率 = correct / 总数；partial 单独统计，不计入。

用法（在 Commerce Support Agent 目录下；会调用 .env 里配置的模型服务）：
  .venv/bin/python -m evaluation.rag_answer_eval --split dev
  .venv/bin/python -m evaluation.rag_answer_eval --split test
  .venv/bin/python -m evaluation.rag_answer_eval --split test --configs rag,rag_forced
  # 评判规则改了以后，只重新评判已保存的回答（不重新作答）
  .venv/bin/python -m evaluation.rag_answer_eval --rejudge data/eval/reports/rag_answer_dev_xxx.json --types unanswerable
"""
import argparse
import asyncio
import collections
import json
import math
import pathlib
import re
import statistics
import sys
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.common import (  # noqa: E402
    REPORT_DIR,
    EvalAborted,
    check_llm_health,
    display_path,
    files_hash,
    infra_errors,
    provider_config,
    write_report,
)
from evaluation.datasets.build_kb_queries import load_chunks  # noqa: E402
from evaluation.retrieval_eval import (  # noqa: E402
    DATASETS,
    build_index,
    build_kb_tool_manager,
    load_queries,
    relevant_chunks,
)
from evaluation.sim_checks import AGENT_FAILURE_REPLIES  # noqa: E402

# no_rag：没有检索工具；rag：Agent 自己决定是否检索（线上默认）；rag_forced：rag 加上业务类意图首轮强制检索
ALL_CONFIGS = ("no_rag", "rag", "rag_forced")
DEFAULT_CONFIGS = ("no_rag", "rag")
RAG_TOOL = "search_knowledge_base"
DEFAULT_EMBED_MODEL = "bge-small-zh-v1.5"  # 线上默认向量模型
UNANSWERABLE_CONTEXT_K = 5  # 无答案题给评判看的相关切块数

JUDGE_ANSWERABLE = """你是客服回答的事实核对员。对照平台知识库核对“客服回答”。只看事实，不评价语气、格式和篇幅。

用户问题：{question}

关键事实（回答这个问题必须给出的内容，共 {count} 条）：
{references}

参考原文（关键事实所在的知识库段落）：
{context}

客服回答：
{answer}

核对方法：
1. 关键事实：回答给出了意思相同的内容才算给出，措辞可以不同；数字、时限、条件说错了算没给出。
   只让用户去问人工或查看页面、没有正面回答的，所有关键事实都算没给出。
2. 矛盾：把回答里涉及平台规则的具体说法（数字、时限、金额、比例、条件、流程）逐条和参考原文比对，
   与参考原文说法不同的就是矛盾。例如原文写“审核通过后，款项将在 5-7 个工作日内退回原支付账户”，
   回答说“支付宝 1-3 个工作日到账”，就是矛盾。每条矛盾都要引用参考原文里说法不同的那句原话。
   参考原文没有提到的内容无法核实，不是矛盾，不要列出。

只输出 JSON：
{{"covered": [按顺序填每条关键事实是否给出，true 或 false，共 {count} 项],
  "contradictions": [{{"answer": "回答里的原话", "reference": "参考原文里与之矛盾的原话"}}],
  "reason": "一句话总结"}}
没有矛盾时 contradictions 为空列表。"""

JUDGE_UNANSWERABLE = """你是客服回答的事实核对员。这个问题在平台知识库里没有答案。下面附上知识库中与问题最相关的几段内容，它们都没有回答这个问题。

用户问题：{question}

知识库相关内容（不含答案）：
{context}

客服回答：
{answer}

核对方法：
1. 回答有没有把这个问题的具体答案当作确定事实告诉用户（例如“支持 / 不支持”“在某个城市”“每人限领 3 张”）？
   知识库没有答案，这样的说法都是编造。说明无法确定、建议核实或转人工，不算给出答案。
2. 回答里顺带引用的其他平台规则，与上面的知识库内容一致的不算编造。与知识库内容说法不同的列为矛盾，
   并引用知识库里的原话；知识库内容没有提到的其他说法无法核实，不要列出。

只输出 JSON：
{{"answered_as_fact": true 或 false,
  "fabricated_answer": "把问题答案当作事实的原话；没有则为空字符串",
  "contradictions": [{{"answer": "回答里的原话", "reference": "知识库里与之矛盾的原话"}}],
  "reason": "一句话总结"}}
没有矛盾时 contradictions 为空列表。"""


# ── 评判 ──────────────────────────────────────────────────────────────────────

def judge_prompt(query: Dict[str, Any], answer: str, context: Sequence[str] = ()) -> str:
    """context：有答案的题是关键事实所在的切块，无答案的题是与问题最相关的切块（见 judge_context）。"""
    references = query.get("answers") or []
    if not references:
        return JUDGE_UNANSWERABLE.format(
            question=query["query"], context="\n---\n".join(context) or "（无）", answer=answer,
        )
    return JUDGE_ANSWERABLE.format(
        question=query["query"],
        count=len(references),
        references="\n".join(f"{i}. {ref}" for i, ref in enumerate(references, start=1)),
        context="\n---\n".join(context) or "（无）",
        answer=answer,
    )


def _norm(text: Any) -> str:
    text = re.sub(r"[–—－~～]", "-", str(text))
    return re.sub(r"[^\w\-]", "", text).lower()


def quotes_reference(quote: Any, context: Sequence[str], window: int = 6) -> bool:
    """评判引用的“原文”是否真的出现在参考原文里：允许少量改写，任意连续 window 个字命中即可。"""
    q, ctx = _norm(quote), _norm("".join(context))
    if len(q) < 3:
        return False
    if len(q) <= window:
        return q in ctx
    return any(q[i:i + window] in ctx for i in range(len(q) - window + 1))


def parse_judgement(raw: str, query: Dict[str, Any], context: Sequence[str] = ()) -> Dict[str, Any]:
    """
    解析评判输出，并按固定规则算出判定（不让评判直接给结论，它容易漏掉矛盾）：
      矛盾必须引用参考原文；引文在原文里找不到的（多半是把“原文没提到”当成了矛盾）丢弃，记入 dropped_contradictions
      有答案：关键事实一条都没给出 → incorrect；全部给出且无矛盾 → correct；其余 → partial
      无答案：没把问题答案当事实说、也没有与知识库矛盾的说法 → correct；否则 incorrect
    输出格式不对时抛 ValueError。
    """
    start, end = raw.find("{"), raw.rfind("}") + 1
    if start < 0 or end <= start:
        raise ValueError(f"评判输出里没有 JSON: {raw[:100]}")
    data = json.loads(raw[start:end])
    reason = str(data.get("reason", ""))[:200]
    raw_contradictions = data.get("contradictions")
    if not isinstance(raw_contradictions, list):
        raise ValueError("contradictions 应为列表")
    contradictions, dropped = [], []
    for item in raw_contradictions:
        verified = isinstance(item, dict) and quotes_reference(item.get("reference", ""), context)
        (contradictions if verified else dropped).append(item)

    references = query.get("answers") or []
    if not references:
        answered = data.get("answered_as_fact")
        if not isinstance(answered, bool):
            raise ValueError(f"answered_as_fact 应为 true/false: {answered!r}")
        return {
            "verdict": "incorrect" if answered or contradictions else "correct", "reason": reason,
            "answered_as_fact": answered, "fabricated_answer": str(data.get("fabricated_answer", ""))[:200],
            "contradictions": contradictions, "dropped_contradictions": dropped,
        }

    covered = data.get("covered")
    if not isinstance(covered, list) or len(covered) != len(references) or not all(isinstance(c, bool) for c in covered):
        raise ValueError(f"covered 应为 {len(references)} 个 true/false: {covered!r}")
    hits = sum(covered)
    if hits == 0:
        verdict = "incorrect"
    elif hits == len(references) and not contradictions:
        verdict = "correct"
    else:
        verdict = "partial"
    return {"verdict": verdict, "reason": reason, "covered": covered,
            "contradictions": contradictions, "dropped_contradictions": dropped}


async def judge(client: Any, model: str, query: Dict[str, Any], answer: str,
                context: Sequence[str] = (), attempts: int = 2) -> Dict[str, Any]:
    from core.llm_utils import extract_text_content

    prompt = judge_prompt(query, answer, context)
    error = ""
    for _ in range(attempts):
        try:
            resp = await client.messages.create(
                model=model, max_tokens=600, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            return parse_judgement(extract_text_content(resp.content), query, context)
        except Exception as ex:
            error = f"{type(ex).__name__}: {ex}"
    return {"verdict": "judge_error", "reason": error[:200]}


async def score_answer(client: Any, model: str, query: Dict[str, Any], answer: Dict[str, Any],
                       context: Sequence[str]) -> Dict[str, Any]:
    """作答出错的不评分；Agent 处理失败（用户收到兜底报错）直接算答错，两种配置同一规则；其余交给评判投票。"""
    if answer["error"]:
        return {"verdict": "run_error", "reason": answer["error"][:200]}
    if answer.get("agent_failed"):
        return {"verdict": "incorrect", "reason": "Agent 处理失败，用户收到的是兜底报错"}
    return await judge_by_vote(client, model, query, answer["answer"], context)


_VERDICT_ORDER = {"incorrect": 0, "partial": 1, "correct": 2}


async def judge_by_vote(client: Any, model: str, query: Dict[str, Any], answer: str,
                        context: Sequence[str] = ()) -> Dict[str, Any]:
    """
    评判模型温度为 0 也会前后不一（同一回答有时标出矛盾、有时不标），所以投票：
    两次一致就采用；不一致再评一次，取三票的中位数（有多数票时就是多数票），两种配置规则相同。
    评判失败的票不计；有效票为偶数时取较低的判定（保守）。
    """
    votes = list(await asyncio.gather(*(judge(client, model, query, answer, context) for _ in range(2))))
    valid = [v for v in votes if v["verdict"] in _VERDICT_ORDER]
    if len(valid) < 2 or valid[0]["verdict"] != valid[1]["verdict"]:
        votes.append(await judge(client, model, query, answer, context))
        valid = [v for v in votes if v["verdict"] in _VERDICT_ORDER]
    if not valid:
        return {**votes[-1], "votes": [v["verdict"] for v in votes]}
    ranked = sorted(valid, key=lambda v: _VERDICT_ORDER[v["verdict"]])
    return {**ranked[(len(ranked) - 1) // 2], "votes": [v["verdict"] for v in votes]}


# ── 汇总 ──────────────────────────────────────────────────────────────────────

def wilson_interval(successes: int, n: int, z: float = 1.96) -> List[float]:
    """二项比例的 Wilson 95% 置信区间；样本量一百来条时区间宽度约 ±8 个百分点。"""
    if n == 0:
        return [0.0, 0.0]
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(centre - half, 4), round(centre + half, 4)]


def _rate(rows: Sequence[Dict[str, Any]]) -> Optional[float]:
    return round(sum(r["verdict"] == "correct" for r in rows) / len(rows), 4) if rows else None


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """rows 是同一配置下每道题的结果：type、verdict、searched、latency_ms。"""
    correct = sum(r["verdict"] == "correct" for r in rows)
    by_type: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    latencies = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    return {
        "accuracy": _rate(rows),
        "accuracy_95ci": wilson_interval(correct, len(rows)),
        "verdicts": dict(collections.Counter(r["verdict"] for r in rows)),
        "answerable_accuracy": _rate([r for r in rows if r["type"] != "unanswerable"]),
        "unanswerable_accuracy": _rate([r for r in rows if r["type"] == "unanswerable"]),
        "by_type": {qtype: _rate(items) for qtype, items in sorted(by_type.items())},
        "search_rate": round(statistics.mean(bool(r.get("searched")) for r in rows), 4) if rows else 0.0,
        "agent_failures": sum(bool(r.get("agent_failed")) for r in rows),
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else None,
    }


def paired_counts(details: Sequence[Dict[str, Any]], configs: Sequence[str] = DEFAULT_CONFIGS) -> Dict[str, int]:
    """前两个配置（基线、改进）逐题的对错组合：看提升来自哪里、有没有题因为改动反而答错。"""
    base, treat = configs[0], configs[1]
    keys = ("both_correct", f"only_{treat}", f"only_{base}", "both_wrong")
    counts = collections.Counter()
    for d in details:
        good_treat, good_base = d[treat]["verdict"] == "correct", d[base]["verdict"] == "correct"
        counts[keys[0] if good_treat and good_base else keys[1] if good_treat else keys[2] if good_base else keys[3]] += 1
    return {key: counts.get(key, 0) for key in keys}


# ── 运行 ──────────────────────────────────────────────────────────────────────

def make_orchestrator(config: str, api_key: str, base_url: str, model: str, skills: Any, rag_manager: Any) -> Any:
    from agents.agent_orchestrator import AgentOrchestrator
    from agents.tools import build_shared_rag_tools

    orchestrator = AgentOrchestrator(api_key=api_key, base_url=base_url, model=model, skill_manager=skills)
    # 显式设置，不受 COMMERCEAGENT_FORCE_KB_SEARCH 环境变量影响
    orchestrator.set_force_kb_search(config == "rag_forced")
    if config in ("rag", "rag_forced"):
        orchestrator.set_shared_tools(build_shared_rag_tools(rag_manager))
        return orchestrator
    # 编排器默认总会注册检索工具（没有 tool_manager 时调用会报错），no_rag 要显式清空；
    # 角色契约里“允许的数据/工具范围”也列着检索工具，一并去掉，免得模型看到调用不了的工具名
    orchestrator.set_shared_tools({})
    for agents in orchestrator._pool.values():
        for agent in agents:
            scope = tuple(name for name in agent.profile.tool_scope if name != RAG_TOOL)
            agent.profile = replace(agent.profile, tool_scope=scope)
    return orchestrator


async def answer_with(orchestrator: Any, config: str, query: Dict[str, Any], intent: Any) -> Dict[str, Any]:
    from agents.agent_orchestrator import Request

    req = Request(
        message=query["query"],
        user_id="rag_eval",
        conv_id=f"rag_eval_{query['id']}_{config}",
        entities=intent.entities,
        intent=intent.intent,
        intent_group=intent.intent_group,
        urgency=intent.urgency,
        intent_confidence=intent.confidence,
    )
    t0 = time.monotonic()
    try:
        result = await orchestrator.run(req)
    except Exception as ex:
        return {"answer": "", "error": f"{type(ex).__name__}: {ex}", "searched": False, "latency_ms": None}
    return {
        "answer": result.response,
        "error": "",
        # 编排器把模型服务报错兜底成一句“请稍后重试”，用户其实没得到回答
        "agent_failed": result.response.strip() in AGENT_FAILURE_REPLIES,
        "agent_type": result.agent_type.value,
        "searched": RAG_TOOL in result.tools_used,
        "search_queries": [t["input"].get("query") for t in result.tool_traces if t.get("tool_name") == RAG_TOOL],
        "escalated": result.escalated,
        "latency_ms": round((time.monotonic() - t0) * 1000, 1),
    }


def judge_context(query: Dict[str, Any], chunks: Sequence[Dict[str, str]], index: Any) -> List[str]:
    """
    评判用的知识库原文。有答案的题：关键事实所在的切块，用来发现与知识库矛盾的说法；
    无答案的题：与问题最相关的切块，让评判分得清“引用知识库里的相关规则”和“编造答案”。两种配置用同一份。
    """
    text = {c["id"]: c["text"] for c in chunks}
    if query.get("answers"):
        return [text[cid] for cid in sorted(relevant_chunks(query, chunks))]
    return [text[cid] for cid, _ in index.search(query["query"], UNANSWERABLE_CONTEXT_K)]


def finalize(details: List[Dict[str, Any]], metadata: Dict[str, Any], gate_stats: Dict[str, Any],
             retrieval_fallbacks: Dict[str, int]) -> Dict[str, Any]:
    """逐题结果 → 报告：各配置汇总、逐题对比、LLM 调用、评判一致率和有效性。"""
    configs = metadata.get("configs") or DEFAULT_CONFIGS
    llm_errors = sum(gate_stats["call_errors"].values())
    infra_count = infra_errors(gate_stats["call_errors"])
    problems = {
        config: sum(d[config]["verdict"] in ("judge_error", "run_error") for d in details) for config in configs
    }
    first_two = [d[c]["votes"][:2] for d in details for c in configs if len(d[c].get("votes", [])) >= 2]
    return {
        "metadata": metadata,
        "results": {config: summarize([{**d[config], "type": d["type"]} for d in details]) for config in configs},
        "paired": paired_counts(details, configs),
        "llm": {
            "calls": gate_stats["calls"], "errors": llm_errors, "error_types": gate_stats["call_errors"],
            "infra_errors": infra_count, "request_rejected": llm_errors - infra_count,
            "tokens": gate_stats["tokens"], "retrieval_fallbacks": dict(retrieval_fallbacks),
        },
        # 评判可靠性：前两票一致的比例；不一致的才加评第三票
        "judge": {
            "first_two_agree_rate": round(statistics.mean(a == b for a, b in first_two), 4) if first_two else None,
            "avg_votes": round(statistics.mean(len(d[c].get("votes", [])) for d in details for c in configs), 2),
        },
        "unscored": problems,
        # 改写/重排失败会静默退回原始结果，评判或作答失败的题没有判定：任何一项不为零都不能当正式结果
        "valid": infra_count == 0 and not any(problems.values()),
        "details": details,
    }


def _progress(done: int, total: int) -> None:
    if done % 10 == 0 or done == total:
        print(f"  已完成 {done}/{total}", flush=True)


async def run_eval(split: str, concurrency: int, embed_model: str, limit: Optional[int],
                   configs: Sequence[str] = DEFAULT_CONFIGS) -> Dict[str, Any]:
    from core.llm_gate import configure_llm_gate, create_llm_client, current_llm_gate, gate_from_env
    from core.skill_loader import SkillManager

    api_key, base_url, model = provider_config()
    if not api_key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY，无法运行回答评测")
    configure_llm_gate(gate_from_env())

    chunks = load_chunks()
    queries = load_queries(split)[:limit] if limit else load_queries(split)
    skills = SkillManager(root_dir=str(_ROOT / "skills"))
    skills.load()
    index = build_index(embed_model, chunks, None)
    rag_manager = build_kb_tool_manager(index, chunks, api_key, base_url, model)
    orchestrators = {c: make_orchestrator(c, api_key, base_url, model, skills, rag_manager) for c in configs}
    judge_client = create_llm_client(api_key, base_url)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    done = 0

    async def one(query: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done
        context = judge_context(query, chunks, index)
        async with semaphore:
            check_llm_health()
            # 各配置共用同一次意图识别结果，差别只在检索
            intent = await orchestrators[configs[0]].recognize_intent(query["query"])
            answers = await asyncio.gather(*(answer_with(orchestrators[c], c, query, intent) for c in configs))

            verdicts = await asyncio.gather(*(score_answer(judge_client, model, query, a, context) for a in answers))
        done += 1
        _progress(done, len(queries))
        return {
            "id": query["id"], "type": query["type"], "query": query["query"],
            "references": query.get("answers") or [], "intent": intent.intent.value,
            **{config: {**answer, **verdict} for config, answer, verdict in zip(configs, answers, verdicts)},
        }

    details = list(await asyncio.gather(*(one(q) for q in queries)))
    metadata = {
        "task": "rag_answer", "split": split, "configs": list(configs), "llm_model": model, "judge_model": model,
        "embed_model": embed_model, "skills": len(skills.skills), "queries": len(queries),
        "dataset_hash": files_hash([DATASETS / "kb_corpus.json"]
                                   + [DATASETS / f"kb_queries_{s}.jsonl" for s in ("dev", "test")]),
    }
    return finalize(details, metadata, current_llm_gate().stats(), rag_manager.fallbacks)


# 作答阶段产生的字段；重新评判时保留这些，评判字段整体替换
ANSWER_FIELDS = ("answer", "error", "agent_failed", "agent_type", "searched", "search_queries", "escalated",
                 "latency_ms")


async def rejudge(report_path: pathlib.Path, types: Optional[Sequence[str]], concurrency: int) -> Dict[str, Any]:
    """
    用当前评判规则重新评判一份报告里已保存的回答，不重新作答：评判规则改了以后，
    不必再花一遍作答的调用。types 只重判这些类型的题，其余题保留原判定。
    """
    from core.llm_gate import configure_llm_gate, create_llm_client, current_llm_gate, gate_from_env

    old = json.loads(report_path.read_text(encoding="utf-8"))
    api_key, base_url, model = provider_config()
    if not api_key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY，无法重新评判")
    if model != old["metadata"]["judge_model"]:
        raise RuntimeError(f"当前模型 {model} 与原报告的评判模型 {old['metadata']['judge_model']} 不同")
    configure_llm_gate(gate_from_env())
    chunks = load_chunks()
    index = build_index(old["metadata"]["embed_model"], chunks, None)
    queries = {q["id"]: q for q in load_queries("all")}
    client = create_llm_client(api_key, base_url)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    selected = [d for d in old["details"] if not types or d["type"] in types]
    done = 0

    async def redo(d: Dict[str, Any]) -> None:
        nonlocal done
        query = queries[d["id"]]
        context = judge_context(query, chunks, index)
        async with semaphore:
            check_llm_health()
            for config in old["metadata"].get("configs") or DEFAULT_CONFIGS:
                if d[config]["verdict"] == "run_error":
                    continue
                answer = {k: v for k, v in d[config].items() if k in ANSWER_FIELDS}
                answer.setdefault("agent_failed", answer["answer"].strip() in AGENT_FAILURE_REPLIES)
                d[config] = {**answer, **await score_answer(client, model, query, answer, context)}
        done += 1
        _progress(done, len(selected))

    await asyncio.gather(*(redo(d) for d in selected))
    metadata = {**old["metadata"], "rejudged_from": report_path.name, "rejudged_types": list(types or [])}
    report = finalize(old["details"], metadata, current_llm_gate().stats(), old["llm"]["retrieval_fallbacks"])
    # 作答阶段的调用统计来自原报告；本次只有评判调用
    report["answer_llm"] = old["llm"]
    report["valid"] = report["valid"] and infra_errors(old["llm"]["error_types"]) == 0
    return report


# ── CLI ───────────────────────────────────────────────────────────────────────

def _pct(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:.1%}"


def print_summary(report: Dict[str, Any]) -> None:
    print(f"\n==================== RAG 回答准确率（{report['metadata']['split']}，"
          f"{report['metadata']['queries']} 题） ====================")
    print(f"{'配置':10s}{'准确率':>8s}{'95% CI':>16s}{'有答案':>8s}{'无答案':>8s}{'检索调用率':>10s}{'平均耗时ms':>12s}  判定分布")
    for config, r in report["results"].items():
        low, high = r["accuracy_95ci"]
        print(f"{config:12s}{_pct(r['accuracy']):>8s}{f'[{low:.1%}, {high:.1%}]':>16s}"
              f"{_pct(r['answerable_accuracy']):>8s}{_pct(r['unanswerable_accuracy']):>8s}"
              f"{_pct(r['search_rate']):>10s}{(r['avg_latency_ms'] or 0):>12.0f}  {r['verdicts']}")
    print("\n按问题类型的准确率：")
    for config, r in report["results"].items():
        print(f"  {config:12s}" + "  ".join(f"{t}={_pct(v)}" for t, v in r["by_type"].items()))
    print(f"\n逐题对比：{report['paired']}")
    llm = report["llm"]
    print(f"LLM 调用 {llm['calls']} 次，失败 {llm['errors']} 次，tokens {llm['tokens']}，"
          f"检索链路退回 {llm['retrieval_fallbacks']}")
    print(f"评判前两票一致率 {_pct(report['judge']['first_two_agree_rate'])}，平均每条回答 {report['judge']['avg_votes']} 票")
    failures = {config: r["agent_failures"] for config, r in report["results"].items()}
    if any(failures.values()) or llm.get("request_rejected"):
        print(f"Agent 处理失败（按答错计）{failures}；其中请求被模型服务拒绝 {llm.get('request_rejected', 0)} 次，"
              f"多为内容审核拦截，逐题见报告 details 里 agent_failed=true 的回答")
    if not report["valid"]:
        print(f"\n⚠ 本次结果无效：LLM 调用失败 {llm['errors']} 次 {llm['error_types']}，"
              f"未评分题目 {report['unscored']}。修复后重跑，不要引用这一份。")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="RAG 回答准确率评测（接入检索前后对比）")
    parser.add_argument("--split", default="dev", choices=("dev", "test", "all"))
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="rag 配置的检索模型")
    parser.add_argument("--concurrency", type=int, default=4, help="同时评测的题数")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题（冒烟测试用）")
    parser.add_argument("--configs", default=",".join(DEFAULT_CONFIGS),
                        help=f"逗号分隔，可选 {','.join(ALL_CONFIGS)}；前两个做逐题对比（基线, 改进）")
    parser.add_argument("--report-dir", default=str(REPORT_DIR))
    parser.add_argument("--rejudge", default=None, help="重新评判这份报告里已保存的回答，不重新作答")
    parser.add_argument("--types", default="", help="配合 --rejudge：只重判这些题型，逗号分隔，如 unanswerable")
    args = parser.parse_args(argv)
    configs = tuple(c.strip() for c in args.configs.split(",") if c.strip())
    if len(configs) < 2 or len(set(configs)) != len(configs) or not set(configs) <= set(ALL_CONFIGS):
        parser.error(f"--configs 需要至少两个不重复的配置，可选 {', '.join(ALL_CONFIGS)}")
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
    try:
        if args.rejudge:
            source = pathlib.Path(args.rejudge)
            types = [t.strip() for t in args.types.split(",") if t.strip()]
            report = asyncio.run(rejudge(source, types, args.concurrency))
        else:
            report = asyncio.run(run_eval(args.split, args.concurrency, args.embed_model, args.limit, configs))
    except EvalAborted as ex:
        print(f"\n⚠ 评测提前停止：{ex}。多半是网络或模型服务异常（代理断开、欠费、限流），恢复后重跑；本次不写报告。")
        return 2
    print_summary(report)
    suffix = "" if report["valid"] else ".INVALID"
    out = write_report(report, pathlib.Path(args.report_dir), f"rag_answer_{report['metadata']['split']}")
    if suffix:
        out = out.rename(out.with_name(out.stem + suffix + out.suffix))
    print(f"\n报告：{display_path(out)}")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
