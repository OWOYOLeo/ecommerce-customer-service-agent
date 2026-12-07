"""
Commerce Support Agent 智能客服系统 — FastAPI 入口

启动时打印小熊饼干图案。
所有核心组件在 lifespan 中初始化，通过环境变量配置。
"""
import asyncio
import logging
import os
import pathlib
import secrets
import sys
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional


_ROOT = str(pathlib.Path(__file__).parent.parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Response, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from core.auth import (
    PASSWORD_MAX_LENGTH,
    PASSWORD_MIN_LENGTH,
    USERNAME_PATTERN,
    AuthUser,
    InvalidToken,
    TokenService,
    UsernameTaken,
    UserStore,
)
from core.llm_gate import LLMBusy, configure_llm_gate, current_llm_gate, gate_from_env
from core.redaction import redact
from core.traffic import ConversationBusy, ConversationLocks, SlidingWindowRateLimiter

load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BANNER = r"""
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
   ╔══════════════════════╗
   ║   Commerce Support Agent  v2.0     ║
   ║   智能客服 AI 系统    ║
   ╚══════════════════════╝
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
"""

# ── 全局组件（lifespan 中初始化）─────────────────────────────────────────────
_orchestrator = None
_memory       = None
_tool_manager = None
_monitor      = None
_evaluator    = None
_skill_manager = None
_users        = None   # 账号存储（Redis）
_tokens       = None   # 登录 token 签发与校验
_redis        = None   # 账号、会话锁、限流共用的 Redis 客户端
_conv_locks   = None   # 同一会话串行
_limiter      = None   # 每用户限流

def _anthropic_cfg() -> Dict[str, Any]:
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY")
    cfg: Dict[str, Any] = {
        "api_key":  key,
        "model":    os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip(),
    }
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
    if base_url:
        cfg["base_url"] = base_url
    return cfg


def _jwt_secret() -> str:
    secret = os.getenv("COMMERCEAGENT_JWT_SECRET", "").strip()
    if not secret:
        logger.warning("未设置 COMMERCEAGENT_JWT_SECRET，已临时生成随机密钥：服务重启后所有登录都会失效")
        secret = secrets.token_urlsafe(32)
    return secret


def _registration_enabled() -> bool:
    return os.getenv("COMMERCEAGENT_ALLOW_REGISTRATION", "true").strip().lower() not in {"0", "false", "no", "off"}


# LLM 名额排队超时（503）时，建议客户端多少秒后重试
_BUSY_RETRY_AFTER_S = "10"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _orchestrator, _memory, _tool_manager, _monitor, _evaluator, _skill_manager, _users, _tokens
    global _redis, _conv_locks, _limiter

    print(BANNER, flush=True)

    from agents.agent_orchestrator import AgentOrchestrator, Request, build_shared_rag_tools
    from core.intent_recognizer import IntentRecognizer
    from evaluation.evaluator import EndToEndEvaluator
    from mcp.knowledge_base import KnowledgeBase, knowledge_search_tool
    from mcp.tool_manager import MCPToolManager
    from memory.conversation_memory import MemoryManager
    from monitor.performance_monitor import PerformanceMonitor
    from core.skill_loader import SkillManager

    cfg = _anthropic_cfg()
    logger.info(f"模型: {cfg['model']}  base_url: {cfg.get('base_url', '(官方)')}")

    # 全局 LLM 并发上限：之后创建的所有 LLM 客户端都经过这个闸门
    gate = gate_from_env()
    configure_llm_gate(gate)
    logger.info(f"LLM 并发上限: {gate.max_concurrency}（给前台预留 {gate.foreground_reserve}）")

    # 意图识别器（Orchestrator 内部也会创建，这里单独暴露给 Evaluator）
    recognizer = IntentRecognizer(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # Skills：启动时从目录加载业务能力说明，并在 Agent 调用 LLM 时动态注入。
    skills_dir = os.getenv("COMMERCEAGENT_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills"))
    _skill_manager = SkillManager(
        root_dir=skills_dir,
        max_prompt_chars=int(os.getenv("COMMERCEAGENT_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    _skill_manager.load()

    # Agent 编排器
    _orchestrator = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=_skill_manager,
    )

    # 记忆管理器（Redis 工作记忆 + ChromaDB 情景记忆/用户画像）
    _memory = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # 登录鉴权：账号存 Redis，每条消息的 user_id 取自 token，不信任请求体
    import redis.asyncio as redis_async
    _redis = redis_async.from_url(os.getenv("REDIS_URL", "redis://redis:6379/0"), decode_responses=True)
    _users = UserStore(_redis)
    _tokens = TokenService(_jwt_secret(), ttl_minutes=int(os.getenv("COMMERCEAGENT_TOKEN_TTL_MINUTES", "720")))

    # 流量控制：同一会话串行（排队等上一条处理完）+ 每用户限流，状态都在 Redis，多实例共享
    _conv_locks = ConversationLocks(
        _redis,
        ttl_s=float(os.getenv("COMMERCEAGENT_CONV_LOCK_TTL_SECONDS", "30")),
        wait_s=float(os.getenv("COMMERCEAGENT_CONV_LOCK_WAIT_SECONDS", "30")),
    )
    _limiter = SlidingWindowRateLimiter(
        _redis,
        limit=int(os.getenv("COMMERCEAGENT_RATE_LIMIT_PER_MINUTE", "20")),
        window_s=60.0,
    )
    admin_username = os.getenv("COMMERCEAGENT_ADMIN_USERNAME", "").strip()
    admin_password = os.getenv("COMMERCEAGENT_ADMIN_PASSWORD", "")
    if admin_username and admin_password:
        try:
            await _users.ensure_admin(admin_username, admin_password)
        except Exception as ex:
            logger.error(f"初始化管理员账号失败: {ex}")
    else:
        logger.warning("未配置 COMMERCEAGENT_ADMIN_USERNAME / COMMERCEAGENT_ADMIN_PASSWORD，管理接口暂时无人可用")

    # MCP 工具管理器 + RAG 知识库（基于 ChromaDB 的真实检索）
    _tool_manager = MCPToolManager(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )
    kb = KnowledgeBase(
        chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
    )
    logger.info(f"知识库已加载: {await kb.doc_count_async()} 个文档片段")

    _tool_manager.register(knowledge_search_tool(kb))
    if _orchestrator is not None:
        _orchestrator.set_shared_tools(build_shared_rag_tools(_tool_manager))

    # 性能监控（可选启动 Prometheus）
    prom_port = int(os.getenv("PROMETHEUS_PORT", "0")) or None
    _monitor = PerformanceMonitor(
        orchestrator=_orchestrator,
        tool_manager=_tool_manager,
        interval_s=float(os.getenv("MONITOR_INTERVAL", "10")),
        webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
        prometheus_port=prom_port,
    )
    await _monitor.start()

    # 评测器
    _evaluator = EndToEndEvaluator(
        orchestrator=_orchestrator,
        recognizer=recognizer,
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        baseline_path=os.getenv("EVAL_BASELINE_PATH", "/app/data/eval/baseline.json"),
    )

    logger.info("Commerce Support Agent 已就绪")
    yield

    await _monitor.stop()
    if _memory is not None:
        await _memory.close()
    if _redis is not None:
        await _redis.aclose()
    configure_llm_gate(None)
    logger.info("Commerce Support Agent 已关闭")


# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Commerce Support Agent 智能客服",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 请求/响应模型 ─────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    """user_id 取自登录 token；旧客户端在请求体里多传的 user_id 会被忽略。"""
    message:     str
    conv_id:     Optional[str] = None


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=USERNAME_PATTERN, description="字母、数字或 _ . -，不区分大小写")
    password: str = Field(min_length=PASSWORD_MIN_LENGTH, max_length=PASSWORD_MAX_LENGTH)


class LoginRequest(BaseModel):
    """登录只限制长度，格式不对的用户名自然查不到。"""
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=PASSWORD_MAX_LENGTH)


class UserInfo(BaseModel):
    user_id: str
    username: str
    role: str


class AuthResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    expires_in:   int   # 有效秒数
    user:         UserInfo


class ChatResponse(BaseModel):
    conv_id:     str
    request_id:  str = ""
    response:    str
    intent:      str
    intent_group: str = "other"
    agent_type:  str
    agent_types: List[str] = Field(default_factory=list)
    primary_agent: str = ""
    supporting_agents: List[str] = Field(default_factory=list)
    tools_used: List[str] = Field(default_factory=list)
    routing_reason: str = ""
    routing_confidence: float = 0.0
    escalated:   bool
    latency_ms:  float
    knowledge_used: bool = False
    entities: Dict[str, List[str]] = Field(default_factory=dict)
    intent_confidence: float = 0.0
    intent_source_scores: Dict[str, float] = Field(default_factory=dict)


class ToolTraceResponse(BaseModel):
    request_id: str
    found: bool
    trace: Dict[str, Any] = Field(default_factory=dict)


class RecentToolTracesResponse(BaseModel):
    items: List[Dict[str, Any]] = Field(default_factory=list)


# ── 鉴权 ──────────────────────────────────────────────────────────────────────
_bearer = HTTPBearer(auto_error=False, description="POST /auth/login 返回的 access_token")


async def current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> AuthUser:
    """从 Authorization: Bearer 解析当前用户。"""
    if _tokens is None:
        raise HTTPException(503, "服务未就绪")
    if credentials is None:
        raise HTTPException(401, "未登录", headers={"WWW-Authenticate": "Bearer"})
    try:
        return _tokens.verify(credentials.credentials)
    except InvalidToken:
        raise HTTPException(401, "登录已失效，请重新登录", headers={"WWW-Authenticate": "Bearer"})


async def admin_user(user: AuthUser = Depends(current_user)) -> AuthUser:
    if not user.is_admin:
        raise HTTPException(403, "需要管理员权限")
    return user


def rate_limited(scope: str):
    """每用户限流依赖：先鉴权再计数，scope 不同的接口各自计数。"""

    async def dependency(response: Response, user: AuthUser = Depends(current_user)) -> AuthUser:
        if _limiter is None:
            raise HTTPException(503, "服务未就绪")
        result = await _limiter.hit(f"{scope}:{user.user_id}")
        if not result.allowed:
            raise HTTPException(
                429,
                f"请求太频繁，请 {result.retry_after_s} 秒后再试",
                headers={
                    "Retry-After": str(result.retry_after_s),
                    "X-RateLimit-Limit": str(result.limit),
                    "X-RateLimit-Remaining": "0",
                },
            )
        response.headers["X-RateLimit-Limit"] = str(result.limit)
        response.headers["X-RateLimit-Remaining"] = str(result.remaining)
        return user

    return dependency


def _auth_response(user: AuthUser) -> AuthResponse:
    token, expires_in = _tokens.issue(user)
    return AuthResponse(
        access_token=token,
        expires_in=expires_in,
        user=UserInfo(user_id=user.user_id, username=user.username, role=user.role),
    )


@app.post("/auth/register", response_model=AuthResponse, status_code=201, tags=["鉴权"])
async def register(body: RegisterRequest):
    """注册普通用户并直接返回 token。"""
    if _users is None or _tokens is None:
        raise HTTPException(503, "服务未就绪")
    if not _registration_enabled():
        raise HTTPException(403, "当前不开放注册")
    try:
        user = await _users.create_user(body.username, body.password)
    except UsernameTaken:
        raise HTTPException(409, "用户名已被注册")
    return _auth_response(user)


@app.post("/auth/login", response_model=AuthResponse, tags=["鉴权"])
async def login(body: LoginRequest):
    """用户名不存在和密码错误返回同样的 401，不暴露用户名是否已注册。"""
    if _users is None or _tokens is None:
        raise HTTPException(503, "服务未就绪")
    user = await _users.authenticate(body.username, body.password)
    if user is None:
        raise HTTPException(401, "用户名或密码错误")
    return _auth_response(user)


@app.get("/auth/me", response_model=UserInfo, tags=["鉴权"])
async def me(user: AuthUser = Depends(current_user)):
    return UserInfo(user_id=user.user_id, username=user.username, role=user.role)


# ── 路由 ──────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    return {"status": "ok", "agents": _orchestrator.get_stats()}


@app.get("/skills", tags=["Skills"], dependencies=[Depends(current_user)])
async def skills_summary():
    """查看当前已加载的 Skills，便于确认热加载结果和排查解析错误。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    return _skill_manager.summary()


@app.post("/skills/reload", tags=["Skills"], dependencies=[Depends(admin_user)])
async def reload_skills():
    """运行时重新扫描 Skill 目录，不需要重启服务。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    _skill_manager.reload()
    if _orchestrator is not None:
        _orchestrator.set_skill_manager(_skill_manager)
    return _skill_manager.summary()


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, user: AuthUser = Depends(rate_limited("chat"))):
    """
    主对话接口。完整流程：
      限流 → 会话锁 → 记忆读取 → 意图识别 → Agent 路由 → 执行 → 记忆写入 → 释放锁

    user_id 只取自登录 token，记忆读写都按它分区，用户之间互不可见。
    同一会话的消息排队处理，不同会话之间并行。
    """
    if _orchestrator is None or _memory is None or _conv_locks is None:
        raise HTTPException(503, "服务未就绪")

    from agents.agent_orchestrator import Request as OrcReq
    from memory.conversation_memory import MsgRole

    user_id = user.user_id
    conv_id = req.conv_id or str(uuid.uuid4())
    # 用户主动发来的密码、验证码在进入任何 LLM 和记忆之前替换成占位符
    message, _ = redact(req.message)

    # 从读取到写回记忆是一次“读-改-写”：同一会话串行执行，下一条消息才能看到这一轮的上下文
    try:
        async with _conv_locks.hold(user_id, conv_id):
            # 1. 读取记忆上下文
            mem_ctx = await _memory.get_context(user_id, conv_id, query=message)

            # 2. 构建编排请求（含对话历史，用于意图识别上下文）
            history = [
                {"role": m.role.value, "content": m.content}
                for m in mem_ctx.recent_messages[-5:]
            ] if mem_ctx.recent_messages else None

            intent_result = await _orchestrator.recognize_intent(message, history=history)
            full_context = mem_ctx.to_prompt_text()

            orch_req = OrcReq(
                message=message,
                user_id=user_id,
                conv_id=conv_id,
                context=full_context,
                history=history,
                entities=intent_result.entities,
                intent=intent_result.intent,
                intent_group=intent_result.intent_group,
                urgency=intent_result.urgency,
                intent_confidence=intent_result.confidence,
            )

            # 3. 执行
            result = await _orchestrator.run(orch_req)

            # 4. 写入记忆
            await _memory.add_message(user_id, conv_id, MsgRole.USER, message)
            await _memory.add_message(user_id, conv_id, MsgRole.ASSISTANT, result.response)
    except ConversationBusy:
        raise HTTPException(409, "上一条消息还在处理中，请稍后再发")
    except LLMBusy:
        # 排不到 LLM 名额：这一轮不写记忆，让用户稍后重发
        raise HTTPException(503, "当前咨询人数较多，请稍后再试", headers={"Retry-After": _BUSY_RETRY_AFTER_S})

    # 5. 异步更新长期记忆：用户画像 + 会话摘要（不阻塞响应，也不占会话锁）
    asyncio.create_task(_memory.update_long_term_memory(user_id, conv_id))

    return ChatResponse(
        conv_id=conv_id,
        request_id=result.request_id,
        response=result.response,
        intent=result.intent.value if result.intent else "other",
        intent_group=intent_result.intent_group,
        agent_type=result.agent_type.value,
        agent_types=[agent_type.value for agent_type in result.agent_types],
        primary_agent=result.primary_agent.value if result.primary_agent else result.agent_type.value,
        supporting_agents=[agent_type.value for agent_type in result.supporting_agents],
        tools_used=result.tools_used,
        routing_reason=result.routing_reason,
        routing_confidence=result.routing_confidence,
        escalated=result.escalated,
        latency_ms=round(result.latency_ms, 1),
        knowledge_used="search_knowledge_base" in result.tools_used,
        entities=intent_result.entities,
        intent_confidence=round(intent_result.confidence, 4),
        intent_source_scores=intent_result.source_scores,
    )


async def _build_knowledge_context(message: str, intent=None, top_k: int = 3) -> tuple[str, bool]:
    """
    为 /chat 主链路构建 RAG 知识上下文。

    这里复用 MCPToolManager 的查询改写、并行召回、重排、fallback 能力。
    """
    if _tool_manager is None:
        return "", False
    if not _should_use_knowledge(message, intent=intent):
        return "", False
    try:
        result = await _tool_manager.search_with_rewrite("knowledge_search", message, top_k=top_k)
        if not result.success or not isinstance(result.data, list) or not result.data:
            return "", False

        parts = ["[知识库检索结果]"]
        used = False
        for i, item in enumerate(result.data[:top_k], start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "未命名文档"))
            content = str(item.get("content", "")).strip()
            score = item.get("score", "")
            if not content:
                continue
            used = True
            parts.append(f"{i}. 标题: {title}\n   相关度: {score}\n   内容: {content[:600]}")

        if not used:
            return "", False
        parts.append("请优先依据以上知识库内容回答；如果知识库内容不足，再结合通用客服能力说明。")
        return "\n".join(parts), True
    except Exception as ex:
        logger.warning(f"构建知识库上下文失败: {ex}")
        return "", False


def _should_use_knowledge(message: str, intent=None) -> bool:
    """跳过纯寒暄，业务类问题才检索知识库，避免无关 RAG 干扰回复。"""
    msg = (message or "").strip().lower()
    if not msg:
        return False
    intent_value = getattr(intent, "value", intent)
    if intent_value in {"greeting", "feedback", "escalation", "human_handoff", "other"}:
        return False
    if intent_value in {
        "query", "request", "technical", "billing", "account", "complaint",
        "order_status", "logistics", "refund", "invoice", "payment_issue",
        "account_security", "technical_login", "technical_crash",
    }:
        return True
    greetings = {"你好", "您好", "嗨", "hi", "hello", "hey", "早上好", "晚上好"}
    if msg in greetings:
        return False
    business_keywords = [
        "退款", "订单", "物流", "配送", "发票", "扣款", "支付", "账单", "订阅",
        "登录", "报错", "错误", "崩溃", "会员", "积分", "账户", "密码", "地址",
        "refund", "order", "invoice", "payment", "error", "login",
    ]
    return len(msg) >= 4 or any(kw in msg for kw in business_keywords)


@app.get("/monitor", dependencies=[Depends(admin_user)])
async def monitor_summary():
    """实时监控摘要：Agent 成功率、工具统计、告警、优化建议、LLM 并发与排队情况。"""
    if _monitor is None:
        raise HTTPException(503, "服务未就绪")
    summary = _monitor.summary()
    gate = current_llm_gate()
    if gate is not None:
        summary["llm_gate"] = gate.stats()
    return summary


@app.get("/trace/tool/{request_id}", response_model=ToolTraceResponse)
async def get_tool_trace(request_id: str, user: AuthUser = Depends(current_user)):
    """查看某次请求的工具调用明细。普通用户只能看自己的请求，别人的按不存在处理。"""
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    trace = _orchestrator.get_tool_trace(request_id)
    if trace is not None and not user.is_admin and trace.get("user_id") != user.user_id:
        trace = None
    return ToolTraceResponse(
        request_id=request_id,
        found=trace is not None,
        trace=trace or {},
    )


@app.get("/trace/tools", response_model=RecentToolTracesResponse)
async def list_recent_tool_traces(limit: int = 20, user: AuthUser = Depends(current_user)):
    """查看最近 N 次请求的工具调用明细。管理员看全部，普通用户只看自己的。"""
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    owner = None if user.is_admin else user.user_id
    return RecentToolTracesResponse(items=_orchestrator.get_recent_tool_traces(limit=limit, user_id=owner))


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus 指标入口。"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/search", dependencies=[Depends(rate_limited("search"))])
async def search(query: str, top_k: int = 5):
    """
    演示检索优化链路：查询改写 → 并行召回 → 重排 → Top-K。
    展示 MCP 工具调用的核心亮点。
    """
    if _tool_manager is None:
        raise HTTPException(503, "服务未就绪")
    result = await _tool_manager.search_with_rewrite("knowledge_search", query, top_k=top_k)
    return {"query": query, "results": result.data, "reranked": result.reranked}


class DocInput(BaseModel):
    """单篇文档输入。"""
    title:   str
    content: str


class BatchDocInput(BaseModel):
    """批量文档导入请求体。"""
    documents: List[DocInput]


class EvalIntentInput(BaseModel):
    """意图识别评测用例。"""
    message: str
    expected_intent: str
    context: Optional[Dict[str, Any]] = None


class EvalDialogInput(BaseModel):
    """对话质量评测用例。question 单轮，turns 多轮。"""
    question: Optional[str] = None
    turns: Optional[List[str]] = None
    user_id: Optional[str] = None
    conv_id: Optional[str] = None


class EvalRunInput(BaseModel):
    """评测请求。为空时使用内置默认用例。"""
    intent_cases: Optional[List[EvalIntentInput]] = None
    dialog_cases: Optional[List[EvalDialogInput]] = None


@app.post("/knowledge/add", tags=["知识库"], dependencies=[Depends(admin_user)])
async def add_knowledge(body: BatchDocInput):
    """
    批量导入文档到知识库。

    文档会自动切片（每片 500 字）并存入 ChromaDB，ChromaDB 内置 Embedding 模型自动向量化。

    示例请求体：
    ```json
    {
      "documents": [
        {"title": "退款政策", "content": "用户在购买后 7 天内可以申请无理由退款..."},
        {"title": "配送说明", "content": "标准配送 3-5 个工作日..."}
      ]
    }
    ```
    """
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__
    count = await kb.add_documents_async([{"title": d.title, "content": d.content} for d in body.documents])
    total = await kb.doc_count_async()
    return {"message": f"成功导入 {count} 个文档片段", "added_chunks": count, "total_chunks": total}


@app.post("/knowledge/upload", tags=["知识库"], dependencies=[Depends(admin_user)])
async def upload_knowledge(file: UploadFile = File(...)):
    """
    上传文件导入知识库。

    支持格式：
    - `.txt` / `.md`：整个文件作为一篇文档，文件名作为标题
    - `.json`：JSON 数组格式 `[{"title": "...", "content": "..."}, ...]`

    文件大小限制：10MB
    """
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__

    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "文件大小超过 10MB 限制")

    text = content.decode("utf-8", errors="ignore")
    filename = file.filename or "unknown"

    if filename.endswith(".json"):
        import json as _json
        try:
            docs = _json.loads(text)
            if not isinstance(docs, list):
                raise HTTPException(400, "JSON 文件应为数组格式: [{title, content}, ...]")
        except _json.JSONDecodeError as e:
            raise HTTPException(400, f"JSON 解析失败: {e}")
    else:
        # txt / md：整个文件作为一篇文档
        title = filename.rsplit(".", 1)[0] if "." in filename else filename
        docs = [{"title": title, "content": text}]

    count = await kb.add_documents_async(docs)
    total = await kb.doc_count_async()
    return {
        "message": f"文件 {filename} 导入成功",
        "added_chunks": count,
        "total_chunks": total,
    }


@app.get("/knowledge/stats", tags=["知识库"], dependencies=[Depends(current_user)])
async def knowledge_stats():
    """查看知识库统计信息（文档片段总数）。"""
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__
    return {"total_chunks": await kb.doc_count_async()}


@app.post("/eval/run", dependencies=[Depends(admin_user)])
async def run_eval(body: Optional[EvalRunInput] = None):
    """运行内置评测用例，返回评测报告。"""
    if _evaluator is None:
        raise HTTPException(503, "服务未就绪")
    from evaluation.evaluator import DEFAULT_DIALOG_CASES, DEFAULT_INTENT_CASES, IntentTestCase

    if body and body.intent_cases is not None:
        intent_cases = [
            IntentTestCase(
                message=c.message,
                expected_intent=c.expected_intent,
                context=c.context,
            )
            for c in body.intent_cases
        ]
    else:
        intent_cases = DEFAULT_INTENT_CASES

    if body and body.dialog_cases is not None:
        dialog_cases = [
            c.model_dump(exclude_none=True)
            for c in body.dialog_cases
        ]
    else:
        dialog_cases = DEFAULT_DIALOG_CASES

    try:
        report = await _evaluator.run(
            intent_cases=intent_cases,
            dialog_cases=dialog_cases,
        )
    except LLMBusy:
        raise HTTPException(503, "系统繁忙，请稍后再运行评测", headers={"Retry-After": _BUSY_RETRY_AFTER_S})
    return {
        "pass_rate":       report.pass_rate,
        "total":           report.total,
        "passed":          report.passed,
        "avg_scores":      report.avg_scores,
        "regressions":     report.regressions,
        "recommendations": report.recommendations,
        "results": [
            {
                "test_id": r.test_id,
                "passed": r.passed,
                "scores": r.scores,
                "detail": r.detail,
                "metadata": r.metadata,
            }
            for r in report.results
        ],
    }


# ── 交互式 CLI ────────────────────────────────────────────────────────────────
async def _cli():
    print(BANNER)
    print("Commerce Support Agent CLI — 输入 quit 退出\n")

    from agents.agent_orchestrator import AgentOrchestrator, Request
    from memory.conversation_memory import MemoryManager, MsgRole
    from core.skill_loader import SkillManager

    cfg = _anthropic_cfg()
    skill_manager = SkillManager(
        root_dir=os.getenv("COMMERCEAGENT_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills")),
        max_prompt_chars=int(os.getenv("COMMERCEAGENT_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    skill_manager.load()
    orch = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=skill_manager,
    )
    mem  = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST", "localhost"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/tmp/chroma"),
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    user_id, conv_id = "cli_user", str(uuid.uuid4())

    while True:
        try:
            msg = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见 ʕ•ᴥ•ʔ")
            break
        if not msg or msg.lower() in ("quit", "exit", "退出"):
            print("再见 ʕ•ᴥ•ʔ")
            break

        ctx = await mem.get_context(user_id, conv_id, query=msg)
        history = [
            {"role": m.role.value, "content": m.content}
            for m in ctx.recent_messages[-5:]
        ] if ctx.recent_messages else None
        req = Request(message=msg, user_id=user_id, conv_id=conv_id, context=ctx.to_prompt_text(), history=history)
        result = await orch.run(req)

        await mem.add_message(user_id, conv_id, MsgRole.USER, msg)
        await mem.add_message(user_id, conv_id, MsgRole.ASSISTANT, result.response)

        print(f"\nCommerce Support Agent [{result.agent_type.value}]: {result.response}\n")

        # CLI 的 input() 会阻塞事件循环，后台任务跑不起来，因此在回复打印后同步更新长期记忆。
        await mem.update_long_term_memory(user_id, conv_id)

    await mem.close()


if __name__ == "__main__":
    if "--cli" in sys.argv:
        asyncio.run(_cli())
    else:
        uvicorn.run(
            "api.main:app",
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("APP_ENV") == "development",
        )
