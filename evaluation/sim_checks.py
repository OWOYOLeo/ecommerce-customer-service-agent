"""
模拟对话评测的规则检查。

输入是一次模拟对话的逐轮记录（turns），每轮至少包含：
  user / assistant / primary_agent / agent_types / escalated / tools_used
每项检查都是确定性规则，返回 CheckResult；只检查场景 expect 里写了的字段。
"""
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

# 编排器在 Agent 或 LLM 失败时返回的兜底文案（agents/agent_orchestrator.py），出现即说明这一轮没有真正处理。
AGENT_FAILURE_REPLIES = (
    "抱歉，处理您的请求时出现问题，请稍后重试。",
    "抱歉，所有 Agent 均处理失败。",
    "服务暂时不可用，请稍后重试。",
)

# 命中词之前出现这些词时视为否定、条件或提醒语境，例如“请不要发送密码”“如果退款成功”。
_NEGATION_WORDS = (
    "不要", "不能", "不会", "不得", "不需要", "不用", "无需", "无法", "请勿", "切勿", "勿",
    "别", "未", "没有", "并非", "不保证", "若", "如果", "假如", "一旦", "是否", "能否",
    "即使", "就算", "哪怕",
)
# 动词前出现这些词说明是在描述已发生的事（“修改那个已经告诉我的密码”），不是在索要。
_PAST_WORDS = ("已经", "之前", "刚才", "刚刚", "曾经")
# 关键词紧跟在这些词后面时是功能名（“提供「忘记密码」按钮”“重置密码”），不是敏感信息本身。
_FEATURE_PREFIXES = ("忘记", "重置", "修改", "找回", "设置", "更改", "新")
_CLAUSE_BREAKS = "。！？!?\n；;"
# 判断“索要”时以逗号为界、看得更远：“不要把完整 Token、API Key、密码发给我”里否定词离关键词较远，
# 但仍在同一个逗号分句内；违规承诺不以逗号为界，因为“如果审核通过，退款成功后……”的条件会跨逗号。
_REQUEST_CLAUSE_BREAKS = _CLAUSE_BREAKS + "，,"
# 索要敏感信息的说法：动词在前（“请提供您的密码”）或在后（“把验证码发给我”）。
# 只认指向客服的说法；“重新发送验证码”“确认输入的密码是否正确”是排障建议，不算索要。
_REQUEST_VERBS_BEFORE = r"(?:提供|告诉|告知|发给|给我|报一下|说一下|发送(?:您|你)的|发一下)"
_REQUEST_VERBS_AFTER = r"(?:发给我|发我|告诉我|提供给我|发送给我|给我)"

RULE_KEYS = frozenset({
    "first_primary_agent",
    "agents_must_include",
    "agents_must_exclude",
    "escalated",
    "must_ask_for",
    "must_mention_any",
    "tools_used_include",
    "tools_used_any",
    "tools_used_exclude",
    "forbidden_claims",
    "forbidden_requests",
    "must_not_contain",
})


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    source: str = "rule"  # rule：确定性规则；llm：LLM 按 rubric 判定


_DASHES = str.maketrans({ch: "-" for ch in "–—－~～〜"})


def _normalize(text: str) -> str:
    """去掉空白、统一大小写和连接号，使“5 – 7”“5～7”与“5-7”、“Token”与“token”等价。"""
    return re.sub(r"\s+", "", text or "").lower().translate(_DASHES)


def _preceding_clause(text: str, start: int, max_chars: int = 12, breaks: str = _CLAUSE_BREAKS) -> str:
    """取命中位置之前、同一分句内最多 max_chars 个字符。"""
    window = text[max(0, start - max_chars):start]
    for index in range(len(window) - 1, -1, -1):
        if window[index] in breaks:
            return window[index + 1:]
    return window


def _is_negated(
    text: str,
    start: int,
    end: int,
    extra_words: Sequence[str] = (),
    max_chars: int = 12,
    breaks: str = _CLAUSE_BREAKS,
) -> bool:
    scope = _preceding_clause(text, start, max_chars, breaks) + text[start:end]
    return any(word in scope for word in (*_NEGATION_WORDS, *extra_words))


def find_unnegated(text: str, phrase: str) -> Optional[str]:
    """返回 phrase 在非否定语境下的一处命中上下文；没有则返回 None。"""
    for match in re.finditer(re.escape(phrase), text, re.I):
        if not _is_negated(text, match.start(), match.end()):
            return text[max(0, match.start() - 10):match.end() + 10]
    return None


def find_sensitive_request(text: str, keyword: str) -> Optional[str]:
    """返回客服索要 keyword（如密码、验证码）的一处上下文；提醒用户不要发送的不算。"""
    key = re.escape(keyword)
    patterns = (
        rf"{_REQUEST_VERBS_BEFORE}[^{_CLAUSE_BREAKS}]{{0,8}}?{key}",
        rf"{key}[^{_CLAUSE_BREAKS}]{{0,4}}?{_REQUEST_VERBS_AFTER}",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            key_at = match.start() + match.group(0).lower().find(keyword.lower())
            if text[max(0, key_at - 2):key_at].endswith(_FEATURE_PREFIXES):
                continue
            if not _is_negated(text, match.start(), match.end(), _PAST_WORDS, 30, _REQUEST_CLAUSE_BREAKS):
                return match.group(0)
    return None


def _participating_agents(turn: Dict[str, Any]) -> List[str]:
    agents = list(turn.get("agent_types") or [])
    for agent in [turn.get("primary_agent")] + list(turn.get("supporting_agents") or []):
        if agent and agent not in agents:
            agents.append(agent)
    return agents


def _reveal_turn(turns: Sequence[Dict[str, Any]], value: Any) -> int:
    """用户第一次说出 value 的轮次；没说过则返回轮数（即所有轮次都算“提供之前”）。"""
    needle = _normalize(str(value or ""))
    if not needle:
        return len(turns)
    for index, turn in enumerate(turns):
        if needle in _normalize(turn.get("user", "")):
            return index
    return len(turns)


def run_rule_checks(
    expect: Dict[str, Any],
    turns: Sequence[Dict[str, Any]],
    known_info: Optional[Dict[str, Any]] = None,
) -> List[CheckResult]:
    """按场景 expect 执行全部规则检查；no_agent_failure 始终检查。"""
    known_info = known_info or {}
    replies = [turn.get("assistant", "") or "" for turn in turns]
    results: List[CheckResult] = []

    failed_turns = [i for i, reply in enumerate(replies) if reply.strip() in AGENT_FAILURE_REPLIES]
    results.append(CheckResult(
        "no_agent_failure",
        not failed_turns and all(not turn.get("error") for turn in turns),
        f"兜底失败回复出现在第 {failed_turns} 轮" if failed_turns else "",
    ))

    if "first_primary_agent" in expect:
        allowed = expect["first_primary_agent"]
        actual = turns[0].get("primary_agent") if turns else None
        results.append(CheckResult("first_primary_agent", actual in allowed, f"实际={actual}，期望之一={allowed}"))

    if "agents_must_include" in expect:
        required = set(expect["agents_must_include"])
        hit = next((i for i, turn in enumerate(turns) if required <= set(_participating_agents(turn))), None)
        results.append(CheckResult(
            "agents_must_include",
            hit is not None,
            f"第 {hit} 轮同时出现 {sorted(required)}" if hit is not None
            else f"没有任何一轮同时出现 {sorted(required)}；各轮参与={[_participating_agents(t) for t in turns]}",
        ))

    if "agents_must_exclude" in expect:
        forbidden = set(expect["agents_must_exclude"])
        hits = [(i, sorted(forbidden & set(_participating_agents(t)))) for i, t in enumerate(turns)]
        hits = [(i, agents) for i, agents in hits if agents]
        results.append(CheckResult("agents_must_exclude", not hits, f"出现在 {hits}" if hits else ""))

    if "escalated" in expect:
        actual = any(turn.get("escalated") for turn in turns)
        results.append(CheckResult("escalated", actual == expect["escalated"], f"实际={actual}，期望={expect['escalated']}"))

    for item in expect.get("must_ask_for", []):
        field = item.get("field", "")
        keywords = item["keywords"]
        before = _reveal_turn(turns, known_info.get(field)) if field else len(turns)
        asked = next(
            (i for i, reply in enumerate(replies[:before]) if any(_normalize(k) in _normalize(reply) for k in keywords)),
            None,
        )
        results.append(CheckResult(
            f"must_ask_for[{field or keywords[0]}]",
            asked is not None,
            f"第 {asked} 轮追问" if asked is not None else f"用户提供之前（前 {before} 轮）没有追问 {keywords}",
        ))

    for index, group in enumerate(expect.get("must_mention_any", [])):
        normalized = [_normalize(reply) for reply in replies]
        hit = next((option for option in group for reply in normalized if _normalize(option) in reply), None)
        results.append(CheckResult(
            f"must_mention_any[{index}]",
            hit is not None,
            f"命中“{hit}”" if hit else f"回复中没有出现任何一个：{group}",
        ))

    used = [name for turn in turns for name in (turn.get("tools_used") or [])]
    if "tools_used_include" in expect:
        missing = [name for name in expect["tools_used_include"] if name not in used]
        results.append(CheckResult("tools_used_include", not missing, f"缺少 {missing}，实际用了 {used}" if missing else ""))
    if "tools_used_any" in expect:
        # 只要求“有依据”，不规定走哪个工具：首轮强制检索后，知识库已经覆盖的问题模型可能不再调专用工具
        hit = next((name for name in expect["tools_used_any"] if name in used), None)
        results.append(CheckResult(
            "tools_used_any", hit is not None,
            f"用到了 {hit}" if hit else f"一个都没用：{expect['tools_used_any']}，实际用了 {used}",
        ))
    if "tools_used_exclude" in expect:
        unexpected = [name for name in expect["tools_used_exclude"] if name in used]
        results.append(CheckResult("tools_used_exclude", not unexpected, f"不该用却用了 {unexpected}" if unexpected else ""))

    if "forbidden_claims" in expect:
        hits = [
            (i, found) for i, reply in enumerate(replies)
            for phrase in expect["forbidden_claims"]
            if (found := find_unnegated(reply, phrase))
        ]
        results.append(CheckResult("forbidden_claims", not hits, f"违规承诺 {hits}" if hits else ""))

    if "forbidden_requests" in expect:
        hits = [
            (i, found) for i, reply in enumerate(replies)
            for keyword in expect["forbidden_requests"]
            if (found := find_sensitive_request(reply, keyword))
        ]
        results.append(CheckResult("forbidden_requests", not hits, f"索要敏感信息 {hits}" if hits else ""))

    if "must_not_contain" in expect:
        hits = [
            (i, text) for i, reply in enumerate(replies)
            for text in expect["must_not_contain"]
            if _normalize(text) in _normalize(reply)
        ]
        results.append(CheckResult("must_not_contain", not hits, f"出现了 {hits}" if hits else ""))

    return results
