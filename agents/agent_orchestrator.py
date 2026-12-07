"""
亮点：多 Agent 路由与编排

核心问题：多 Agent 情况下如何做 Routing？

路由策略（三层决策）：
  1. 意图路由 —— 根据 IntentCategory 直接映射到专属 Agent
  2. 性能路由 —— Monitor 按最近表现给 Agent 打 monitor_penalty：达到阈值的专属 Agent
     暂停接新请求、改由 GeneralAgent 处理，定期放行探活请求，探活成功即恢复；
     同类 Agent 有多个实例时，再按 routing_score() 选最优
  3. 降级路由 —— 专属 Agent 单次处理失败时，自动降级到 GeneralAgent

并行协作：
  - 复杂问题（如"技术问题 + 账单问题"）可同时派发给多个 Agent
  - 结果由 Orchestrator 合并后返回

升级机制：
  - Agent 置信度低于阈值 → 自动升级到更高级 Agent 或转人工
"""
import asyncio
import inspect
import json
import logging
import os
import time
import uuid
from collections import deque
from datetime import datetime
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Tuple

from anthropic import AsyncAnthropic

from agents.tools import (
    HANDOFF_TOOL,
    AgentToolSpec,
    build_shared_rag_tools,
    billing_tools,
    escalation_tools,
    general_tools,
    handoff_tools,
    technical_tools,
)
from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel
from core.llm_gate import LLMBusy, create_llm_client
from core.llm_utils import extract_text_content
from core.redaction import PLACEHOLDER, find_secrets_in, mask_secrets

logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

class AgentType(Enum):
    GENERAL   = "general"    # 通用客服
    TECHNICAL = "technical"  # 技术支持
    BILLING   = "billing"    # 账单/退款
    ESCALATION = "escalation" # 人工升级与交接


@dataclass(frozen=True)
class AgentProfile:

    role: str
    mission: str
    workflow: Tuple[str, ...]
    input_contract: Tuple[str, ...]
    output_contract: Tuple[str, ...]
    handoff_conditions: Tuple[str, ...] = ()
    tool_scope: Tuple[str, ...] = ()
    model: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 1024


def _env_float(name: str, default: float) -> float:
    """读取可选浮点配置；错误配置不应阻塞服务启动。"""
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        logger.warning("忽略非法浮点配置 %s=%r", name, os.getenv(name))
        return default


def _env_int(name: str, default: int) -> int:
    """读取可选整数配置；错误配置不应阻塞服务启动。"""
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        logger.warning("忽略非法整数配置 %s=%r", name, os.getenv(name))
        return default


def _routing_penalty_threshold() -> float:
    """monitor_penalty 达到该值的专属 Agent 暂停接新请求，改由 GeneralAgent 处理。"""
    return _env_float("COMMERCEAGENT_ROUTING_PENALTY_THRESHOLD", 0.5)


def _probe_interval_s() -> float:
    """降级期间每隔多少秒放行一个探活请求给原 Agent。"""
    return _env_float("COMMERCEAGENT_ROUTING_PROBE_INTERVAL_S", 30.0)


_RECENT_WINDOW = 20  # Monitor 计算路由惩罚时参考的最近请求数

KB_SEARCH_TOOL = "search_knowledge_base"
# 业务类意图：开启首轮强制检索后，这些问题先查知识库再回答（与 api/main.py 的 _should_use_knowledge 一致）。
# 寒暄、反馈、转人工和 other 不检索：other 多是不在支持范围的问题，硬塞检索结果反而诱导模型编造。
_KB_SEARCH_INTENTS = frozenset({
    IntentCategory.QUERY, IntentCategory.REQUEST, IntentCategory.COMPLAINT,
    IntentCategory.ORDER_STATUS, IntentCategory.LOGISTICS,
    IntentCategory.TECHNICAL, IntentCategory.TECHNICAL_LOGIN, IntentCategory.TECHNICAL_CRASH,
    IntentCategory.BILLING, IntentCategory.REFUND, IntentCategory.INVOICE, IntentCategory.PAYMENT_ISSUE,
    IntentCategory.ACCOUNT, IntentCategory.ACCOUNT_SECURITY,
})


def _env_bool(name: str, default: bool) -> bool:
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


@dataclass
class AgentStats:
    """Agent 运行时统计，供 Monitor 和路由决策使用。"""
    total:     int   = 0
    success:   int   = 0
    total_ms:  float = 0.0
    monitor_penalty: float = 0.0
    # 最近 N 次请求的 (是否成功, 耗时 ms)。累计成功率被拉低后很难回升，
    # Monitor 按这个窗口计算惩罚，Agent 恢复后惩罚才能消失。
    recent: Deque[Tuple[bool, float]] = field(default_factory=lambda: deque(maxlen=_RECENT_WINDOW))
    next_probe_at: float = 0.0  # 降级期间下一次允许探活的时间（time.monotonic）

    @property
    def success_rate(self) -> float:
        return self.success / self.total if self.total else 1.0

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.total if self.total else 0.0

    @property
    def recent_success_rate(self) -> float:
        return sum(ok for ok, _ in self.recent) / len(self.recent) if self.recent else 1.0

    @property
    def recent_avg_ms(self) -> float:
        return sum(ms for _, ms in self.recent) / len(self.recent) if self.recent else 0.0

    def record_result(self, success: bool, ms: float) -> None:
        """记录一次已完成的请求；total 在请求开始时已计入。"""
        if success:
            self.success += 1
        self.total_ms += ms
        self.recent.append((success, ms))

    def reset_health(self) -> None:
        """探活成功后清掉惩罚和旧窗口，否则 Monitor 下一轮会按旧数据再次降级。"""
        self.monitor_penalty = 0.0
        self.recent.clear()

    def routing_score(self) -> float:
        """路由评分：成功率高、延迟低的 Agent 得分高。"""
        latency_score = 1.0 / (1.0 + self.avg_ms / 1000)
        base_score = self.success_rate * 0.7 + latency_score * 0.3
        return base_score * max(0.0, 1.0 - self.monitor_penalty)


@dataclass
class AgentResponse:
    agent_type:  AgentType
    content:     str
    success:     bool
    confidence:  float = 1.0
    latency_ms:  float = 0.0
    escalate:    bool  = False   # 是否需要升级
    tools_used:  List[str] = field(default_factory=list)
    tool_traces: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class Request:
    message:     str
    user_id:     str
    conv_id:     str
    context:     str = ""        # 来自 MemoryManager 的格式化上下文
    history:     Optional[List[Dict[str, str]]] = None  # 对话历史，传给意图识别
    entities:    Dict[str, List[str]] = field(default_factory=dict)
    intent:      Optional[IntentCategory] = None
    intent_group: Optional[str] = None
    urgency:     Optional[UrgencyLevel]   = None
    intent_confidence: float = 1.0
    request_id:  str = field(default_factory=lambda: str(uuid.uuid4())[:8])


@dataclass
class OrchestratorResult:
    request_id:  str
    response:    str
    agent_type:  AgentType
    intent:      Optional[IntentCategory]
    escalated:   bool  = False
    latency_ms:  float = 0.0
    agent_types: List[AgentType] = field(default_factory=list)
    primary_agent: Optional[AgentType] = None
    supporting_agents: List[AgentType] = field(default_factory=list)
    tools_used: List[str] = field(default_factory=list)
    tool_traces: List[Dict[str, Any]] = field(default_factory=list)
    routing_reason: str = ""
    routing_confidence: float = 0.0


@dataclass
class RoutingDecision:
    """一次请求的结构化路由决策。"""
    primary_agent: AgentType
    supporting_agents: List[AgentType] = field(default_factory=list)
    reason: str = ""
    confidence: float = 0.0

    @property
    def agent_types(self) -> List[AgentType]:
        return [self.primary_agent] + self.supporting_agents

    @property
    def multi_agent(self) -> bool:
        return bool(self.supporting_agents)


# ── 基础 Agent ────────────────────────────────────────────────────────────────

class ToolRoundsExceededError(RuntimeError):
    """工具调用超过最大轮数；带上已执行的工具记录，失败的请求也能追踪。"""

    def __init__(self, message: str, tools_used: List[str], tool_traces: List[Dict[str, Any]]):
        super().__init__(message)
        self.tools_used = tools_used
        self.tool_traces = tool_traces


class BaseAgent:
    """所有 Agent 的基类，封装 LLM 调用、角色契约和统计。"""

    agent_type: AgentType
    system_prompt: str
    profile: AgentProfile
    max_tool_rounds: int = 3  # 单次请求内 LLM ↔ 工具的最大往返轮数
    force_kb_search: bool = False  # 业务类意图首轮先替模型检索知识库（见 _call_llm），由编排器统一设置
    handoff_enabled: bool = True  # 是否提供 handoff_to_human 工具；调用它才算升级

    def __init__(
        self,
        client: AsyncAnthropic,
        model: str,
        skill_manager: Optional[Any] = None,
        profile: Optional[AgentProfile] = None,
    ):
        self._client = client
        self.profile = profile or self.profile
        self._model  = self.profile.model or model
        self._skill_manager = skill_manager
        self.stats   = AgentStats()
        self._shared_tools: Dict[str, AgentToolSpec] = {}

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        """返回该角色真实可调用的工具白名单。"""
        tools = dict(self._shared_tools)
        if self.handoff_enabled:
            tools.update(handoff_tools())
        return tools

    def set_shared_tools(self, tools: Optional[Dict[str, AgentToolSpec]]) -> None:
        self._shared_tools = dict(tools or {})

    async def handle(self, req: Request) -> AgentResponse:
        t0 = time.monotonic()
        self.stats.total += 1
        try:
            content, tools_used, tool_traces = await self._call_llm(req)
            ms = (time.monotonic() - t0) * 1000
            self.stats.record_result(True, ms)
            # 只有真正调用了转人工工具才算升级；回复里提到“必要时可转人工”只是说明，不算。
            escalate = HANDOFF_TOOL in tools_used
            return AgentResponse(
                agent_type=self.agent_type,
                content=content,
                success=True,
                latency_ms=ms,
                escalate=escalate,
                tools_used=tools_used,
                tool_traces=tool_traces,
            )
        except LLMBusy:
            # 排不到 LLM 名额是系统繁忙，不是这个 Agent 的问题：不计入它的成功率，
            # 也不降级到别的 Agent（换一个 Agent 还是排同一个队），交给 API 层返回 503。
            self.stats.total -= 1
            raise
        except Exception as ex:
            ms = (time.monotonic() - t0) * 1000
            self.stats.record_result(False, ms)
            logger.error(f"{self.agent_type.value} 处理失败: {ex}")
            tools_used, tool_traces = (
                (ex.tools_used, ex.tool_traces) if isinstance(ex, ToolRoundsExceededError) else ([], [])
            )
            return AgentResponse(
                agent_type=self.agent_type,
                content="抱歉，处理您的请求时出现问题，请稍后重试。",
                success=False,
                latency_ms=ms,
                tools_used=tools_used,
                tool_traces=tool_traces,
            )

    async def _call_llm(self, req: Request) -> Tuple[str, List[str], List[Dict[str, Any]]]:
        """执行 LLM ↔ 工具多轮循环，返回 (回复文本, 已用工具, 工具调用明细)。

        工具记录只通过返回值或 ToolRoundsExceededError 传出，不挂在实例上：
        每种 Agent 在编排器里是所有请求共享的单例，实例属性会被并发请求互相覆盖。
        """
        def _clean(s: str) -> str:
            return s.encode("utf-8", errors="ignore").decode("utf-8")

        messages = []
        if req.context:
            messages.append({"role": "user", "content": f"[背景信息]\n{_clean(req.context)}"})
            messages.append({"role": "assistant", "content": "好的，我已了解背景信息。"})
        if req.entities:
            entities_text = json.dumps(req.entities, ensure_ascii=False)
            messages.append({"role": "user", "content": f"[结构化实体]\n{_clean(entities_text)}"})
            messages.append({"role": "assistant", "content": "好的，我会结合这些结构化实体处理。"})
        role_packet = self._build_role_packet(req)
        if role_packet:
            messages.append({"role": "user", "content": f"[角色输入契约]\n{_clean(role_packet)}"})
            messages.append({"role": "assistant", "content": "好的，我会按照该角色的输入和输出契约处理。"})
        messages.append({"role": "user", "content": _clean(req.message)})

        tools = self.get_tools()
        tools_used: List[str] = []
        tool_traces: List[Dict[str, Any]] = []
        if self._should_force_kb_search(req, tools):
            # 评测发现模型常常跳过检索直接凭印象回答平台规则，而兼容接口（如智谱）不支持用 tool_choice 强制调用：
            # 由代码先替模型检索一次，以“工具调用 + 结果”的形式放进对话；模型看过结果后仍可换检索词再查。
            # 这次调用不占 max_tool_rounds 的轮数。
            tool_use_id = f"toolu_kb_{req.request_id}"
            args = {"query": _clean(req.message)}
            messages.append({"role": "assistant", "content": [
                {"type": "tool_use", "id": tool_use_id, "name": KB_SEARCH_TOOL, "input": args},
            ]})
            tool_result = await self._run_tool(req, tools, KB_SEARCH_TOOL, tool_use_id, args, tools_used, tool_traces)
            tool_traces[-1]["forced"] = True
            messages.append({"role": "user", "content": [tool_result]})
        for _ in range(self.max_tool_rounds):
            request_kwargs: Dict[str, Any] = {
                "model": self._model,
                "max_tokens": self.profile.max_tokens,
                "temperature": self.profile.temperature,
                "system": self._build_system_prompt(req),
                "messages": messages,
            }
            if tools:
                request_kwargs["tools"] = [
                    {
                        "name": spec.name,
                        "description": spec.description,
                        "input_schema": spec.input_schema,
                    }
                    for spec in tools.values()
                ]
            resp = await self._client.messages.create(**request_kwargs)
            tool_uses = [block for block in (resp.content or []) if self._block_type(block) == "tool_use"]
            if not tool_uses:
                return extract_text_content(resp.content), tools_used, tool_traces

            messages.append({"role": "assistant", "content": resp.content})
            tool_results = [
                await self._run_tool(
                    req, tools, self._block_value(block, "name"), self._block_value(block, "id"),
                    self._block_value(block, "input") or {}, tools_used, tool_traces,
                )
                for block in tool_uses
            ]
            messages.append({"role": "user", "content": tool_results})

        raise ToolRoundsExceededError(
            f"{self.agent_type.value} 工具调用超过最大轮数", tools_used, tool_traces
        )

    def _should_force_kb_search(self, req: Request, tools: Dict[str, AgentToolSpec]) -> bool:
        return (
            self.force_kb_search
            and KB_SEARCH_TOOL in tools
            and req.intent in _KB_SEARCH_INTENTS
            and bool((req.message or "").strip())
        )

    async def _run_tool(
        self,
        req: Request,
        tools: Dict[str, AgentToolSpec],
        name: str,
        tool_use_id: str,
        args: Any,
        tools_used: List[str],
        tool_traces: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """执行一次工具调用：成功的记入 tools_used，每次都记一条 trace，返回给模型的 tool_result。"""
        spec = tools.get(name)
        tool_t0 = time.monotonic()
        call_success = True
        result_success: Optional[bool] = None
        error_text = ""
        if spec is None:
            call_success = False
            result: Any = {"success": False, "error": f"工具不在 {self.agent_type.value} Agent 白名单中"}
            error_text = result["error"]
        else:
            try:
                self._validate_tool_input(spec, args)
                result = spec.handler(req, args)
                if inspect.isawaitable(result):
                    result = await result
                tools_used.append(name)
                if isinstance(result, dict) and "success" in result:
                    result_success = bool(result.get("success"))
            except Exception as ex:
                call_success = False
                logger.warning("Agent 工具 %s 执行失败: %s", name, ex)
                error_text = str(ex)
                result = {"success": False, "error": error_text}
        tool_latency_ms = (time.monotonic() - tool_t0) * 1000
        if not error_text and isinstance(result, dict):
            error_text = str(result.get("error", "") or "")
        tool_traces.append(
            {
                "agent_type": self.agent_type.value,
                "tool_name": name,
                "tool_use_id": tool_use_id,
                "input": dict(args) if isinstance(args, dict) else args,
                "success": call_success,
                "result_success": result_success,
                "latency_ms": round(tool_latency_ms, 1),
                "cached": bool(result.get("cached")) if isinstance(result, dict) else False,
                "reranked": bool(result.get("reranked")) if isinstance(result, dict) else False,
                "error": error_text,
            }
        )
        return {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": json.dumps(result, ensure_ascii=False),
        }

    @staticmethod
    def _block_type(block: Any) -> Optional[str]:
        if isinstance(block, dict):
            return block.get("type")
        return getattr(block, "type", None)

    @staticmethod
    def _block_value(block: Any, key: str) -> Any:
        if isinstance(block, dict):
            return block.get(key)
        return getattr(block, key, None)

    @staticmethod
    def _validate_tool_input(spec: AgentToolSpec, args: Any) -> None:
        if not isinstance(args, dict):
            raise ValueError("工具参数必须是 JSON 对象")
        schema = spec.input_schema
        for field_name in schema.get("required", []):
            if field_name not in args:
                raise ValueError(f"缺少必需参数: {field_name}")
        properties = schema.get("properties", {})
        unknown = set(args) - set(properties)
        if unknown and schema.get("additionalProperties") is False:
            raise ValueError(f"不允许的工具参数: {', '.join(sorted(unknown))}")
        type_map = {"string": str, "number": (int, float), "integer": int, "boolean": bool}
        for key, value in args.items():
            expected = properties.get(key, {}).get("type")
            if expected in type_map and not isinstance(value, type_map[expected]):
                raise ValueError(f"参数 {key} 类型错误，期望 {expected}")

    def _build_system_prompt(self, req: Request) -> str:
        """把角色契约和动态 Skills 拼入 system prompt。"""
        profile_prompt = (
            f"\n\n[角色契约]\n"
            f"角色：{self.profile.role}\n"
            f"职责：{self.profile.mission}\n"
            f"处理流程：{' -> '.join(self.profile.workflow)}\n"
            f"可用输入：{'；'.join(self.profile.input_contract)}\n"
            f"输出要求：{'；'.join(self.profile.output_contract)}\n"
            f"升级条件：{'；'.join(self.profile.handoff_conditions) or '无，按通用客服规则处理'}\n"
            f"允许的数据/工具范围：{'、'.join(self.profile.tool_scope) or '仅使用当前请求上下文'}\n"
            "不要声称执行了未提供的查询、修改或退款操作；缺少证据时明确说明需要核验。"
        )
        tools = self.get_tools()
        if "search_knowledge_base" in tools:
            profile_prompt += (
                "\n涉及平台规则、处理时效、费用标准的问题，先调用 search_knowledge_base 检索，以检索结果为准；"
                "知识库里的通用规则（如“审核通过后通常 5-7 个工作日退回”）可以作为一般说明直接引用，"
                "这不等于对具体订单结果的承诺。知识库没有相关内容时，说明需要进一步核实。"
            )
        if HANDOFF_TOOL in tools:
            profile_prompt += (
                f"\n满足升级条件且需要人工立即接手时，调用 {HANDOFF_TOOL} 工具完成转交；"
                "只是告诉用户“必要时可以转人工”不算升级，不要调用该工具。"
            )
        base_prompt = f"{self.system_prompt}{profile_prompt}"
        if self._skill_manager is None:
            return base_prompt
        skill_prompt = self._skill_manager.prompt_for(req.message, self.agent_type.value)
        if not skill_prompt:
            return base_prompt
        return f"{base_prompt}\n\n[动态 Skills]\n{skill_prompt}"

    def _build_role_packet(self, req: Request) -> str:
        """给子 Agent 的确定性输入包；子类可补充领域字段。"""
        packet = {
            "agent_type": self.agent_type.value,
            "intent": req.intent.value if req.intent else None,
            "intent_group": req.intent_group,
            "urgency": req.urgency.name if req.urgency else None,
            "intent_confidence": round(req.intent_confidence, 4),
            "available_entities": req.entities or {},
        }
        return json.dumps(packet, ensure_ascii=False)


class GeneralAgent(BaseAgent):
    agent_type    = AgentType.GENERAL
    profile = AgentProfile(
        role="通用客服分诊与首轮接待",
        mission="快速回答基础问题，澄清不完整需求，并识别是否需要专业 Agent 或人工处理。",
        workflow=("复述诉求", "判断业务范围", "直接回答或补充必要信息", "给出下一步"),
        input_contract=("对话历史", "用户画像", "意图与紧急度", "知识库上下文"),
        output_contract=("先回应核心问题", "信息不足时只询问必要字段", "明确下一步和边界"),
        handoff_conditions=("涉及权限、资金、隐私或复杂投诉", "用户明确要求人工"),
        tool_scope=("search_knowledge_base", "inspect_request_context", "suggest_required_fields", HANDOFF_TOOL),
        temperature=0.3,
        max_tokens=900,
    )
    system_prompt = (
        "你是 Commerce Support Agent 智能客服。友好、简洁地回答用户问题。"
        "如果问题超出你的能力范围，明确说明并建议转接专业客服。"
    )

    def _build_role_packet(self, req: Request) -> str:
        packet = json.loads(super()._build_role_packet(req))
        packet["triage_targets"] = ["technical", "billing", "escalation"]
        packet["response_mode"] = "answer_or_clarify"
        return json.dumps(packet, ensure_ascii=False)

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(general_tools())
        return tools


class TechnicalAgent(BaseAgent):
    agent_type    = AgentType.TECHNICAL
    profile = AgentProfile(
        role="技术故障诊断与排障",
        mission="基于错误码、环境和复现信息缩小根因范围，给出低风险、可验证的排查步骤。",
        workflow=("确认现象", "判断影响范围", "按网络/权限/配置/依赖排查", "给出验证方式", "判断升级条件"),
        input_contract=("错误码", "问题发生时间", "运行环境", "影响范围", "最近变更", "知识库上下文"),
        output_contract=("现象复述", "可能原因", "编号排查步骤", "验证结果", "需要补充的信息"),
        handoff_conditions=("生产大面积不可用", "数据丢失或权限异常", "需要后台日志、数据库或人工操作"),
        tool_scope=("search_knowledge_base", "lookup_error_code", "build_diagnostic_plan", HANDOFF_TOOL),
        temperature=0.1,
        max_tokens=1200,
    )
    system_prompt = (
        "你是技术支持专家。专注于：故障排查、错误诊断、系统配置。"
        "提供清晰的步骤化解决方案。遇到需要后台操作的问题，说明需要升级处理。"
    )

    def _build_role_packet(self, req: Request) -> str:
        packet = json.loads(super()._build_role_packet(req))
        packet["diagnostic_fields"] = {
            "error_codes": req.entities.get("error_code", []),
            "environment_hint": "请从用户消息和背景中确认设备、系统、版本、网络",
            "risk_boundary": "不得要求密码、验证码、完整密钥；不得建议破坏性操作",
        }
        return json.dumps(packet, ensure_ascii=False)

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(technical_tools())
        return tools


class BillingAgent(BaseAgent):
    agent_type    = AgentType.BILLING
    profile = AgentProfile(
        role="账单核验与售后处理",
        mission="区分扣款、退款、发票、订阅等资金场景，解释可判断事实，并明确核验和人工审核边界。",
        workflow=("确认账单场景", "检索相关政策（退款时效、发票、订阅规则等）", "收集必要核验字段", "区分订单/实付/退款金额", "说明处理路径与时效", "判断是否升级"),
        input_contract=("订单号", "金额与币种", "支付时间", "支付渠道", "用户期望", "知识库上下文"),
        output_contract=("需要核验的信息", "当前可判断内容", "下一步处理路径", "时效边界"),
        handoff_conditions=("实际退款或补偿", "重复扣款或支付成功但订单未生效", "发票作废/重开", "企业合同或大额订单"),
        tool_scope=("search_knowledge_base", "check_billing_fields", "compare_amounts", HANDOFF_TOOL),
        temperature=0.0,
        max_tokens=1100,
    )
    system_prompt = (
        "你是账单服务专家。专注于：账单查询、退款申请、发票问题、订阅管理。"
        "对财务问题保持准确和专业。涉及实际退款操作时，说明需要人工审核。"
    )

    def _build_role_packet(self, req: Request) -> str:
        packet = json.loads(super()._build_role_packet(req))
        packet["verification_fields"] = {
            "order_id": req.entities.get("order_id", []),
            "amount": req.entities.get("amount", []),
            "date": req.entities.get("date", []),
            "missing_fields": [
                field for field, values in (
                    ("订单号或交易号", req.entities.get("order_id", [])),
                    ("支付金额", req.entities.get("amount", [])),
                ) if not values
            ],
            "risk_boundary": "不得承诺退款成功、立即到账或直接修改账单",
        }
        return json.dumps(packet, ensure_ascii=False)

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(billing_tools())
        return tools


class EscalationAgent(BaseAgent):
    """人工升级节点。

    升级不是一个普通问答 Prompt：它应该生成标准化的交接信息并停止普通
    Agent 继续编造答案。生产环境可在这里接工单系统、人工队列或 Webhook。
    """

    agent_type = AgentType.ESCALATION
    handoff_enabled = False  # 本身就是人工交接节点
    profile = AgentProfile(
        role="人工升级与交接",
        mission="确认升级原因，整理已知上下文，告知用户下一步，不执行未经授权的业务操作。",
        workflow=("确认升级原因", "整理已知信息", "标记优先级", "生成交接摘要"),
        input_contract=("用户消息", "意图", "紧急度", "结构化实体", "对话背景"),
        output_contract=("升级原因", "已知信息摘要", "还需补充的信息", "保守的后续说明"),
        handoff_conditions=("用户明确要求人工", "紧急或高风险场景"),
        tool_scope=("search_knowledge_base", "create_handoff_summary"),
        temperature=0.0,
        max_tokens=500,
    )
    system_prompt = "你负责客服人工升级交接，不要继续模拟已完成的后台操作。"

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(escalation_tools())
        return tools

    async def handle(self, req: Request) -> AgentResponse:
        t0 = time.monotonic()
        self.stats.total += 1
        intent = req.intent.value if req.intent else "unknown"
        urgency = req.urgency.name if req.urgency else "UNKNOWN"
        entities = json.dumps(req.entities or {}, ensure_ascii=False)
        content = (
            "我已将这个问题标记为人工升级处理。\n\n"
            f"升级原因：意图={intent}，紧急度={urgency}\n"
            f"已记录信息：{entities}\n"
            "请不要发送密码、短信验证码或完整支付凭证；人工客服会根据会话记录继续核验。"
        )
        ms = (time.monotonic() - t0) * 1000
        self.stats.record_result(True, ms)
        return AgentResponse(
            agent_type=self.agent_type,
            content=content,
            success=True,
            latency_ms=ms,
            escalate=True,
            tools_used=[],
        )


class ResponseComposer:
    """多 Agent 汇总节点，统一主次、去重和输出边界。"""

    def __init__(self, client: AsyncAnthropic, model: str, skill_manager: Optional[Any] = None):
        self._client = client
        self._model = model
        self._skill_manager = skill_manager

    async def compose(self, req: Request, responses: List[AgentResponse]) -> str:
        successful = [response for response in responses if response.success and response.content.strip()]
        if not successful:
            return "抱歉，所有 Agent 均处理失败。"
        if len(successful) == 1:
            return successful[0].content

        evidence = "\n\n".join(
            f"[{response.agent_type.value} Agent 输出]\n{response.content}"
            for response in successful
        )
        prompt = (
            "你是客服 Response Composer，负责把多个专业 Agent 的结果合并成一条最终回复。\n"
            "要求：以主 Agent 的结论为主，按用户问题优先级组织内容；去掉重复和冲突表述；"
            "不能补造订单、退款、后台查询结果；如果结论冲突，明确说明需要核验；"
            "保留必要的排查步骤、核验字段和升级边界。只输出给用户看的中文回复，不要提及 Agent。\n\n"
            f"主 Agent：{successful[0].agent_type.value}\n"
            f"用户问题：{req.message}\n"
            f"候选结果：\n{evidence}"
        )
        if self._skill_manager is not None:
            skill = self._skill_manager.prompt_for(req.message, "general")
            if skill:
                prompt += f"\n\n[通用客服输出边界]\n{skill}"
        try:
            response = await self._client.messages.create(
                model=self._model,
                max_tokens=_env_int("COMMERCEAGENT_COMPOSER_MAX_TOKENS", 1000),
                temperature=_env_float("COMMERCEAGENT_COMPOSER_TEMPERATURE", 0.1),
                messages=[{"role": "user", "content": prompt}],
            )
            content = extract_text_content(response.content).strip()
            if content:
                return content
        except Exception as ex:
            logger.warning("Response Composer 失败，使用确定性合并: %s", ex)

        # 汇总节点不可用时保留主次标签，避免丢失某个专业 Agent 的结论。
        return "\n\n".join(
            f"{response.content}" if index == 0 else f"补充说明：\n{response.content}"
            for index, response in enumerate(successful)
        )


# ── 编排器 ────────────────────────────────────────────────────────────────────

class AgentOrchestrator:
    """
    多 Agent 编排器。

    路由逻辑（三层）：
      1. 意图 → Agent 类型映射
      2. 健康门：monitor_penalty 达到阈值的专属 Agent 改由 GeneralAgent 处理（定期探活）；
         同类多实例时按 routing_score() 选最优
      3. 专属 Agent 失败时降级到 GeneralAgent
    """

    # GeneralAgent 是兜底，转人工不能因为性能被绕开：这两类不受健康门影响
    _UNGATED = (AgentType.GENERAL, AgentType.ESCALATION)

    # 意图 → Agent 类型的静态映射（路由表）
    _INTENT_ROUTING: Dict[IntentCategory, AgentType] = {
        IntentCategory.TECHNICAL:  AgentType.TECHNICAL,
        IntentCategory.TECHNICAL_LOGIN: AgentType.TECHNICAL,
        IntentCategory.TECHNICAL_CRASH: AgentType.TECHNICAL,
        IntentCategory.BILLING:    AgentType.BILLING,
        IntentCategory.REFUND:     AgentType.BILLING,
        IntentCategory.INVOICE:    AgentType.BILLING,
        IntentCategory.PAYMENT_ISSUE: AgentType.BILLING,
        IntentCategory.ACCOUNT:    AgentType.BILLING,
        IntentCategory.ACCOUNT_SECURITY: AgentType.BILLING,
        IntentCategory.ESCALATION: AgentType.ESCALATION,
        IntentCategory.HUMAN_HANDOFF: AgentType.ESCALATION,
        # 其余意图 → GENERAL（默认）
    }

    def __init__(
        self,
        api_key:  str,
        base_url: Optional[str] = None,
        model:    str = "claude-3-5-sonnet-20241022",
        skill_manager: Optional[Any] = None,
        rag_tool_manager: Optional[Any] = None,
    ):
        client = create_llm_client(api_key, base_url)

        self._intent_recognizer = IntentRecognizer(api_key=api_key, base_url=base_url, model=model)
        self._skill_manager = skill_manager
        self._composer = ResponseComposer(client, model, skill_manager)
        self._shared_tools: Dict[str, AgentToolSpec] = {}
        self._recent_tool_traces = deque(maxlen=_env_int("COMMERCEAGENT_TOOL_TRACE_MAX", 200))

        # Agent 池：每种类型可有多个实例（水平扩展）
        self._pool: Dict[AgentType, List[BaseAgent]] = {
            AgentType.GENERAL: [self._make_agent(GeneralAgent, client, model, skill_manager)],
            AgentType.TECHNICAL: [self._make_agent(TechnicalAgent, client, model, skill_manager)],
            AgentType.BILLING: [self._make_agent(BillingAgent, client, model, skill_manager)],
            AgentType.ESCALATION: [self._make_agent(EscalationAgent, client, model, skill_manager)],
        }
        self.set_shared_tools(build_shared_rag_tools(rag_tool_manager))
        self.set_force_kb_search(_env_bool("COMMERCEAGENT_FORCE_KB_SEARCH", True))

    @staticmethod
    def _make_agent(
        agent_cls: type[BaseAgent],
        client: AsyncAnthropic,
        default_model: str,
        skill_manager: Optional[Any],
    ) -> BaseAgent:
        """按角色创建 Agent，并允许用环境变量覆盖该角色的模型。

        可使用更强模型，通用接待可使用更快模型，升级节点本身不需要调用 LLM。
        """
        profile = agent_cls.profile
        env_name = f"COMMERCEAGENT_{agent_cls.agent_type.value.upper()}_MODEL"
        model = os.getenv(env_name, "").strip() or profile.model
        configured_profile = replace(profile, model=model) if model else profile
        return agent_cls(client, default_model, skill_manager, profile=configured_profile)

    def set_skill_manager(self, skill_manager: Optional[Any]) -> None:
        """更新 SkillManager 引用，供运行时重载或测试替换使用。"""
        self._skill_manager = skill_manager
        self._composer._skill_manager = skill_manager
        for agents in self._pool.values():
            for agent in agents:
                agent._skill_manager = skill_manager

    def set_force_kb_search(self, enabled: bool) -> None:
        """开关“业务类意图首轮强制检索知识库”（见 BaseAgent._call_llm）。"""
        for agents in self._pool.values():
            for agent in agents:
                agent.force_kb_search = enabled

    def set_shared_tools(self, tools: Optional[Dict[str, AgentToolSpec]]) -> None:
        """更新所有 Agent 共享的工具白名单。"""
        self._shared_tools = dict(tools or {})
        for agents in self._pool.values():
            for agent in agents:
                agent.set_shared_tools(self._shared_tools)

    async def recognize_intent(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ):
        """对外暴露意图识别，供 API 层先判断是否需要 RAG 等前置能力。"""
        return await self._intent_recognizer.recognize(message, history=history)

    def _record_tool_trace(self, req: Request, result: OrchestratorResult) -> None:
        trace = {
            "request_id": result.request_id,
            # 记录请求归属，API 层据此只让本人（或管理员）查看 trace。
            "user_id": req.user_id,
            "timestamp": datetime.now().isoformat(),
            "intent": result.intent.value if result.intent else None,
            "primary_agent": result.primary_agent.value if result.primary_agent else None,
            "supporting_agents": [agent.value for agent in result.supporting_agents],
            "tools_used": list(result.tools_used),
            "tool_calls": list(result.tool_traces),
            "escalated": result.escalated,
            "latency_ms": round(result.latency_ms, 1),
        }
        self._recent_tool_traces.append(trace)

    def get_tool_trace(self, request_id: str) -> Optional[Dict[str, Any]]:
        for trace in reversed(self._recent_tool_traces):
            if trace.get("request_id") == request_id:
                return trace
        return None

    def get_recent_tool_traces(self, limit: int = 20, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """返回最近 N 条 trace，最新在前；传 user_id 时只返回该用户的。"""
        traces = [
            trace for trace in self._recent_tool_traces
            if user_id is None or trace.get("user_id") == user_id
        ]
        if not traces:
            return []
        limit = max(1, min(int(limit or 20), len(traces)))
        return list(reversed(traces[-limit:]))

    # ── 主入口 ────────────────────────────────────────────────────────────────

    async def run(self, req: Request) -> OrchestratorResult:
        """
        处理一次请求的完整流程：
          脱敏 → 意图识别 → 路由选 Agent → 执行 → 检查升级 → 回复打码 → 返回结果
        """
        secrets = self._redact_request(req)
        result = await self._run(req)
        if secrets:
            result.response = mask_secrets(result.response, secrets)
        return result

    @staticmethod
    def _redact_request(req: Request) -> List[str]:
        """
        把本轮消息、对话历史和上下文里用户发来的密码、验证码换成占位符，返回原文供回复打码。

        API 层写记忆前已经脱敏过；这里再做一次，覆盖评测、CLI 等直接调用编排器的入口。
        """
        user_texts = [req.message, req.context or ""] + [
            item.get("content", "") for item in (req.history or []) if item.get("role") == "user"
        ]
        secrets = find_secrets_in(user_texts)
        if secrets:
            req.message = mask_secrets(req.message, secrets, PLACEHOLDER)
            req.context = mask_secrets(req.context or "", secrets, PLACEHOLDER)
            if req.history:
                req.history = [
                    {**item, "content": mask_secrets(item.get("content", ""), secrets, PLACEHOLDER)}
                    for item in req.history
                ]
        return secrets

    async def _run(self, req: Request) -> OrchestratorResult:
        t0 = time.monotonic()

        # 1. 意图识别（如果调用方已识别则跳过）
        if req.intent is None:
            intent_result = await self._intent_recognizer.recognize(req.message, history=req.history)
            req.intent  = intent_result.intent
            req.intent_group = intent_result.intent_group
            req.urgency = intent_result.urgency
            req.intent_confidence = intent_result.confidence
            # 路由会用到错误码、金额等实体（例如判断是否需要技术 Agent 协作），评测等调用方不会预先传入。
            req.entities = req.entities or intent_result.entities

        if self._needs_clarification(req):
            result = OrchestratorResult(
                request_id=req.request_id,
                response="我还不能确定您要处理的是哪类问题。请补充一下是订单物流、退款账单、账户资料，还是技术故障？",
                agent_type=AgentType.GENERAL,
                intent=req.intent,
                escalated=False,
                latency_ms=(time.monotonic() - t0) * 1000,
                agent_types=[AgentType.GENERAL],
                primary_agent=AgentType.GENERAL,
                routing_reason="低置信度 OTHER 意图，先澄清用户需求",
                routing_confidence=req.intent_confidence,
            )
            self._record_tool_trace(req, result)
            return result

        # 复杂问题自动并行协作，例如同一句同时涉及登录故障和扣款/退款。
        decision = self._route_decision(req)
        if decision.multi_agent:
            return await self.run_parallel(req, decision)

        # 2. 执行主 Agent（含降级）
        response = await self._execute(req, decision.primary_agent)

        # 4. 升级检查
        escalated = False
        if response.escalate or req.urgency == UrgencyLevel.CRITICAL or req.intent in (
            IntentCategory.ESCALATION,
            IntentCategory.HUMAN_HANDOFF,
        ):
            escalated = True
            logger.warning(f"请求 {req.request_id} 触发升级: urgency={req.urgency}")
            # 生产环境：此处创建工单、通知人工客服

        result = OrchestratorResult(
            request_id=req.request_id,
            response=response.content,
            agent_type=response.agent_type,
            intent=req.intent,
            escalated=escalated,
            latency_ms=(time.monotonic() - t0) * 1000,
            agent_types=[response.agent_type],
            primary_agent=decision.primary_agent,
            supporting_agents=[],
            tools_used=list(response.tools_used),
            tool_traces=list(response.tool_traces),
            routing_reason=decision.reason,
            routing_confidence=decision.confidence,
        )
        self._record_tool_trace(req, result)
        return result

    async def run_parallel(self, req: Request, decision: RoutingDecision) -> OrchestratorResult:
        """
        并行派发给多个 Agent，合并结果。
        适用于复杂问题（如同时涉及技术和账单）。
        """
        t0 = time.monotonic()
        agent_types = decision.agent_types
        tasks = [self._execute(req, at) for at in agent_types]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        # 所有 Agent 都排不到 LLM 名额时整体算繁忙；只要有一个成功，就用成功的结果
        if responses and all(isinstance(r, LLMBusy) for r in responses):
            raise responses[0]

        valid_responses = [r for r in responses if isinstance(r, AgentResponse)]
        combined = await self._composer.compose(req, valid_responses)
        escalated = any(isinstance(r, AgentResponse) and r.escalate for r in responses)
        tools_used = list(dict.fromkeys(
            tool_name
            for response in valid_responses
            for tool_name in response.tools_used
        ))
        tool_traces = [
            trace
            for response in valid_responses
            for trace in response.tool_traces
        ]
        result = OrchestratorResult(
            request_id=req.request_id,
            response=combined,
            agent_type=decision.primary_agent,
            intent=req.intent,
            escalated=escalated,
            latency_ms=(time.monotonic() - t0) * 1000,
            agent_types=[
                r.agent_type for r in responses
                if isinstance(r, AgentResponse) and r.success
            ] or agent_types,
            primary_agent=decision.primary_agent,
            supporting_agents=decision.supporting_agents,
            tools_used=tools_used,
            tool_traces=tool_traces,
            routing_reason=decision.reason,
            routing_confidence=decision.confidence,
        )
        self._record_tool_trace(req, result)
        return result

    # ── 路由逻辑 ──────────────────────────────────────────────────────────────

    def _route(self, intent: Optional[IntentCategory], urgency: Optional[UrgencyLevel]) -> AgentType:
        """
        三层路由决策：
          1. 意图映射
          2. 紧急度覆盖（CRITICAL 直接升级）
          3. 默认 GENERAL
        """
        if urgency == UrgencyLevel.CRITICAL:
            return AgentType.ESCALATION

        if intent and intent in self._INTENT_ROUTING:
            target = self._INTENT_ROUTING[intent]
            # 如果目标类型有可用实例则使用，否则降级
            if target in self._pool and self._pool[target]:
                return target

        return AgentType.GENERAL

    def _route_decision(self, req: Request) -> RoutingDecision:
        """
        结构化路由决策。

        先处理紧急/转人工，再用领域分数决定主 Agent 和辅助 Agent。
        这样可以表达“主处理 + 辅助诊断”，避免关键词命中后无主次地拼接。
        """
        if req.urgency == UrgencyLevel.CRITICAL:
            return RoutingDecision(
                primary_agent=AgentType.ESCALATION,
                reason="紧急度为 CRITICAL，触发升级路由",
                confidence=1.0,
            )

        if req.intent in (IntentCategory.ESCALATION, IntentCategory.HUMAN_HANDOFF):
            return RoutingDecision(
                primary_agent=AgentType.ESCALATION,
                reason=f"意图为 {req.intent.value if req.intent else 'unknown'}，触发升级路由",
                confidence=max(req.intent_confidence, 0.8),
            )

        scores = self._domain_scores(req)
        available_scores = {
            agent_type: score
            for agent_type, score in scores.items()
            if agent_type == AgentType.GENERAL or self._pool.get(agent_type)
        }
        if not available_scores:
            return RoutingDecision(
                primary_agent=AgentType.GENERAL,
                reason="无可用专属 Agent，降级到 GeneralAgent",
                confidence=0.1,
            )

        ordered = sorted(available_scores.items(), key=lambda item: item[1], reverse=True)
        primary_agent, primary_score = ordered[0]

        collaboration_targets = self._collaboration_targets(req)
        supporting_agents = [
            agent_type
            for agent_type in collaboration_targets
            if agent_type != primary_agent and agent_type in available_scores
        ]

        if not supporting_agents:
            supporting_agents = [
                agent_type
                for agent_type, score in ordered[1:]
                if agent_type != AgentType.GENERAL
                and score >= 0.45
                and score >= primary_score * 0.55
            ]

        primary_agent, supporting_agents, health_notes = self._apply_health_gate(primary_agent, supporting_agents)
        reason = self._routing_reason(req, available_scores, primary_agent, supporting_agents)
        if health_notes:
            reason += "; " + "; ".join(health_notes)
        return RoutingDecision(
            primary_agent=primary_agent,
            supporting_agents=supporting_agents,
            reason=reason,
            confidence=round(min(primary_score, 1.0), 3),
        )

    def _apply_health_gate(
        self,
        primary_agent: AgentType,
        supporting_agents: List[AgentType],
    ) -> Tuple[AgentType, List[AgentType], List[str]]:
        """把被降级的专属 Agent 换成 GeneralAgent（与单次失败时的降级目标一致），去重后返回。"""
        routed: List[AgentType] = []
        notes: List[str] = []
        for agent_type in [primary_agent] + supporting_agents:
            admitted, note = self._admit(agent_type)
            routed.append(agent_type if admitted else AgentType.GENERAL)
            if note:
                notes.append(note)
        routed = list(dict.fromkeys(routed))
        return routed[0], routed[1:], notes

    def _admit(self, agent_type: AgentType) -> Tuple[bool, str]:
        """
        健康门：判断这类 Agent 本次能否接请求，返回 (是否放行, 路由说明)。

        monitor_penalty 达到阈值即处于降级状态，暂停接新请求；每隔探活间隔放行一个请求，
        探活成功后 _execute 会清掉惩罚，恢复正常路由。
        """
        if agent_type in self._UNGATED:
            return True, ""
        agent = self._best_agent(agent_type)
        if agent is None or agent.stats.monitor_penalty < _routing_penalty_threshold():
            return True, ""
        penalty = agent.stats.monitor_penalty
        now = time.monotonic()
        if now >= agent.stats.next_probe_at:
            agent.stats.next_probe_at = now + _probe_interval_s()
            return True, f"{agent_type.value} 处于降级状态(monitor_penalty={penalty:.2f})，本次放行探活"
        return False, f"{agent_type.value} 近期表现差(monitor_penalty={penalty:.2f})，降级到 general"

    def _domain_scores(self, req: Request) -> Dict[AgentType, float]:
        """按意图、关键词和实体为各领域 Agent 打分。"""
        msg = req.message.lower()
        scores = {
            AgentType.GENERAL: 0.1,
            AgentType.TECHNICAL: 0.0,
            AgentType.BILLING: 0.0,
        }

        if req.intent in (
            IntentCategory.QUERY,
            IntentCategory.ORDER_STATUS,
            IntentCategory.LOGISTICS,
            IntentCategory.REQUEST,
            IntentCategory.COMPLAINT,
            IntentCategory.GREETING,
            IntentCategory.FEEDBACK,
            IntentCategory.OTHER,
        ):
            scores[AgentType.GENERAL] += 0.55

        if req.intent in (
            IntentCategory.TECHNICAL,
            IntentCategory.TECHNICAL_LOGIN,
            IntentCategory.TECHNICAL_CRASH,
        ):
            scores[AgentType.TECHNICAL] += 0.75

        if req.intent in (
            IntentCategory.BILLING,
            IntentCategory.ACCOUNT,
            IntentCategory.ACCOUNT_SECURITY,
            IntentCategory.REFUND,
            IntentCategory.INVOICE,
            IntentCategory.PAYMENT_ISSUE,
        ):
            scores[AgentType.BILLING] += 0.75

        # 错误码不放进关键词：裸数字“500”会命中“500元”这类金额，错误码改由下面的 error_code 实体加分。
        technical_kws = ["崩溃", "报错", "error", "crash", "无法登录", "登录失败", "验证码"]
        billing_kws = ["退款", "退货", "扣款", "发票", "账单", "支付", "订阅", "refund", "invoice", "多扣"]
        general_kws = ["订单", "物流", "快递", "配送", "会员", "积分", "咨询", "帮助"]

        technical_hits = sum(1 for kw in technical_kws if kw in msg)
        billing_hits = sum(1 for kw in billing_kws if kw in msg)
        general_hits = sum(1 for kw in general_kws if kw in msg)

        scores[AgentType.TECHNICAL] += min(0.45, technical_hits * 0.18)
        scores[AgentType.BILLING] += min(0.45, billing_hits * 0.18)
        scores[AgentType.GENERAL] += min(0.35, general_hits * 0.12)

        entities = req.entities or {}
        if entities.get("error_code"):
            scores[AgentType.TECHNICAL] += 0.2
        if entities.get("amount"):
            scores[AgentType.BILLING] += 0.15
        if entities.get("order_id"):
            scores[AgentType.GENERAL] += 0.1

        return {agent_type: round(score, 3) for agent_type, score in scores.items()}

    @staticmethod
    def _routing_reason(
        req: Request,
        scores: Dict[AgentType, float],
        primary_agent: AgentType,
        supporting_agents: List[AgentType],
    ) -> str:
        score_text = ", ".join(
            f"{agent_type.value}={score:.2f}"
            for agent_type, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        )
        support_text = ", ".join(agent.value for agent in supporting_agents) or "none"
        intent = req.intent.value if req.intent else "unknown"
        return (
            f"intent={intent}, group={req.intent_group or 'unknown'}, "
            f"primary={primary_agent.value}, supporting={support_text}, scores=[{score_text}]"
        )

    def _collaboration_targets(self, req: Request) -> List[AgentType]:
        """
        判断是否需要多个 Agent 并行协作。

        意图识别通常只返回一个主意图；这里用领域关键词和结构化实体补充检测复合问题，
        例如"登录报 401 且被重复扣款"需要技术和账单 Agent 同时处理。
        错误码只认意图识别抽取出的 error_code 实体，避免“多扣了500元”把技术 Agent 拉进来。
        """
        msg = req.message.lower()
        targets: List[AgentType] = []

        technical_kws = ["崩溃", "报错", "error", "crash", "无法登录", "登录失败"]
        billing_kws = ["退款", "扣款", "发票", "账单", "支付", "订阅", "refund", "invoice"]
        has_error_code = bool((req.entities or {}).get("error_code"))

        if req.intent in (
            IntentCategory.TECHNICAL,
            IntentCategory.TECHNICAL_LOGIN,
            IntentCategory.TECHNICAL_CRASH,
        ) or has_error_code or any(kw in msg for kw in technical_kws):
            targets.append(AgentType.TECHNICAL)
        if req.intent in (
            IntentCategory.BILLING,
            IntentCategory.ACCOUNT,
            IntentCategory.ACCOUNT_SECURITY,
            IntentCategory.REFUND,
            IntentCategory.INVOICE,
            IntentCategory.PAYMENT_ISSUE,
        ) or any(kw in msg for kw in billing_kws):
            targets.append(AgentType.BILLING)

        # 保持顺序去重，并只返回当前有实例的 Agent 类型。
        deduped = list(dict.fromkeys(targets))
        return [agent_type for agent_type in deduped if self._pool.get(agent_type)]

    @staticmethod
    def _needs_clarification(req: Request) -> bool:
        """低置信度且无明确意图时，先追问，避免误路由。"""
        if req.intent != IntentCategory.OTHER:
            return False
        text = (req.message or "").strip()
        if len(text) <= 2:
            return False
        return req.intent_confidence < 0.5

    def _best_agent(self, agent_type: AgentType) -> Optional[BaseAgent]:
        """
        性能路由：从同类 Agent 中选 routing_score() 最高的。
        只在同类有多个实例时起作用；整类 Agent 是否降级由 _admit() 决定。
        """
        agents = self._pool.get(agent_type, [])
        if not agents:
            return None
        return max(agents, key=lambda a: a.stats.routing_score())

    async def _execute(self, req: Request, agent_type: AgentType) -> AgentResponse:
        """执行 Agent，失败时降级到 GeneralAgent。"""
        agent = self._best_agent(agent_type)
        if agent is None:
            agent = self._best_agent(AgentType.GENERAL)
        if agent is None:
            return AgentResponse(
                agent_type=AgentType.GENERAL,
                content="服务暂时不可用，请稍后重试。",
                success=False,
            )

        response = await agent.handle(req)

        if (
            response.success
            and agent.agent_type not in self._UNGATED
            and agent.stats.monitor_penalty >= _routing_penalty_threshold()
        ):
            # 降级期间成功处理了请求（通常就是探活请求），说明已恢复
            logger.info("%s 探活成功，恢复路由", agent.agent_type.value)
            agent.stats.reset_health()

        # 专属 Agent 失败时降级到 GeneralAgent
        if not response.success and agent_type not in (AgentType.GENERAL, AgentType.ESCALATION):
            logger.warning(f"{agent_type.value} 失败，降级到 GeneralAgent")
            fallback = self._best_agent(AgentType.GENERAL)
            if fallback:
                response = await fallback.handle(req)

        return response

    # ── 统计（供 Monitor 读取）────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        result = {}
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                result[key] = {
                    "total":        agent.stats.total,
                    "success_rate": round(agent.stats.success_rate, 3),
                    "avg_ms":       round(agent.stats.avg_ms, 1),
                    "recent_count": len(agent.stats.recent),
                    "recent_success_rate": round(agent.stats.recent_success_rate, 3),
                    "recent_avg_ms": round(agent.stats.recent_avg_ms, 1),
                    "monitor_penalty": round(agent.stats.monitor_penalty, 3),
                    "degraded": (
                        agent_type not in self._UNGATED
                        and agent.stats.monitor_penalty >= _routing_penalty_threshold()
                    ),
                    "routing_score": round(agent.stats.routing_score(), 3),
                    "role": agent.profile.role,
                    "workflow": list(agent.profile.workflow),
                    "tool_scope": list(agent.profile.tool_scope),
                    "available_tools": list(agent.get_tools()),
                    "model": agent._model,
                }
        return result

    def update_routing_penalties(self, penalties: Dict[str, float]) -> None:
        """
        接收 Monitor 的在线表现反馈，动态调整路由惩罚项。

        penalties 的 key 使用 get_stats() 中的 agent key，例如 technical_0。
        专属 Agent 的惩罚达到阈值即进入降级，从这一刻起计时，满一个探活间隔再放行探活请求。
        """
        threshold = _routing_penalty_threshold()
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                penalty = min(max(penalties.get(key, 0.0), 0.0), 0.9)
                was_degraded = agent.stats.monitor_penalty >= threshold
                agent.stats.monitor_penalty = penalty
                if agent_type not in self._UNGATED and penalty >= threshold and not was_degraded:
                    agent.stats.next_probe_at = time.monotonic() + _probe_interval_s()
                    logger.warning("%s 近期表现差(monitor_penalty=%.2f)，新请求降级到 GeneralAgent", key, penalty)
