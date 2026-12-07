"""
全局 LLM 并发上限 + 调用超时。

所有 LLM 客户端都通过 create_llm_client() 创建，调用 messages.create 时先经过同一个闸门：
  - 同一时刻最多 max_concurrency 个调用在跑，多出来的排队
  - 给前台对话预留 foreground_reserve 个名额；后台任务（长期记忆更新、评测）可以用其余的空闲名额，
    但有前台在排队时，空出来的名额先给前台
  - 前台排队超过 queue_wait_s 抛 LLMBusy，由 API 层返回 503；后台可以排得更久
  - 每次调用的超时和重试次数在创建客户端时统一设置，不再用 SDK 默认的 600 秒

上限怎么定：同时在跑的调用数 = 每秒调用数 × 单次调用耗时（利特尔法则），
按服务商给的每分钟请求数 / token 额度换算后打七八折。
闸门按进程计数，多实例部署时每个实例按实例数分摊。
"""
import asyncio
import contextvars
import logging
import os
import time
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncIterator, Dict, Iterator, Optional

import httpx
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

logger = logging.getLogger(__name__)

FOREGROUND = "foreground"
BACKGROUND = "background"

# 当前代码块里的 LLM 调用属于前台还是后台；asyncio.create_task 会继承这个值。
_priority: contextvars.ContextVar[str] = contextvars.ContextVar("llm_priority", default=FOREGROUND)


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


class LLMBusy(Exception):
    """排队等 LLM 名额超时：系统繁忙。"""


@contextmanager
def background_llm() -> Iterator[None]:
    """把代码块里的 LLM 调用标记为后台任务：可以用空闲名额，但要给前台让路。"""
    token = _priority.set(BACKGROUND)
    try:
        yield
    finally:
        _priority.reset(token)


class LLMGate:
    """
    进程内的 LLM 调用闸门：给前台预留名额，而不是给后台封顶。

      - 前台（用户正在等的对话）：总数没满就能开始
      - 后台（画像更新、评测）：没有前台在排队，并且开始后仍空着至少
        foreground_reserve 个名额（在跑总数 < max_concurrency - foreground_reserve），才能开始
    所以前台空闲时后台可以用到 max_concurrency - foreground_reserve 个名额；
    后台每次开始时都给前台留着空位，空出来的名额也先给排队的前台。
    """

    def __init__(
        self,
        max_concurrency: int = 8,
        foreground_reserve: int = 2,
        queue_wait_s: float = 20.0,
        background_wait_s: float = 120.0,
    ):
        if max_concurrency < 1:
            raise ValueError("LLM 并发上限至少为 1")
        self.max_concurrency = max_concurrency
        # 至少留 1 个名额给后台，否则画像更新永远跑不了
        self.foreground_reserve = max(0, min(foreground_reserve, max_concurrency - 1))
        self._queue_wait_s = queue_wait_s
        self._background_wait_s = background_wait_s
        # 按排队先后唤醒：同一优先级之间先来先得（dict 保持插入顺序）
        self._waiters: Dict[asyncio.Future, None] = {}
        self._foreground_waiting = 0
        self.in_flight = 0
        self.background_in_flight = 0
        self.waiting = 0
        self.peak_in_flight = 0
        self.rejected = 0
        # 以下是累计值，用于算成本和调上限（压测脚本取两次快照的差值）
        self.acquired = 0
        self.total_wait_s = 0.0
        self.calls = 0
        self.total_call_s = 0.0
        self.tokens = {"input": 0, "output": 0, "cache_read": 0}
        self.call_errors: Dict[str, int] = {}          # 重试后仍失败的调用，按异常类型
        self.upstream_http_errors: Dict[str, int] = {}  # 每一次 HTTP 尝试的错误状态码（含被 SDK 重试掉的）

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        """拿到名额后执行代码块；排队超时抛 LLMBusy。"""
        background = _priority.get() == BACKGROUND
        await self._acquire(background)
        try:
            yield
        finally:
            self._release(background)

    def _can_start(self, background: bool) -> bool:
        if self.in_flight >= self.max_concurrency:
            return False
        if not background:
            return True
        # 后台开始后，至少还要空着 foreground_reserve 个名额：新来的用户总能马上开始，
        # 除非这些名额被前台自己用满
        return (
            self._foreground_waiting == 0
            and self.in_flight < self.max_concurrency - self.foreground_reserve
        )

    async def _acquire(self, background: bool) -> None:
        wait_s = self._background_wait_s if background else self._queue_wait_s
        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = started + wait_s
        if not background:
            self._foreground_waiting += 1
        self.waiting += 1
        try:
            # 检查和占用之间没有 await，不会有两个调用同时拿到最后一个名额
            while not self._can_start(background):
                remaining = deadline - loop.time()
                if remaining <= 0:
                    self.rejected += 1
                    raise LLMBusy(f"LLM 调用排队超过 {wait_s:g} 秒")
                waiter = loop.create_future()
                self._waiters[waiter] = None
                try:
                    await asyncio.wait_for(waiter, remaining)
                except TimeoutError:
                    pass  # 回到循环开头再判断一次，确实没名额才报繁忙
                finally:
                    self._waiters.pop(waiter, None)
        finally:
            self.waiting -= 1
            if not background:
                self._foreground_waiting -= 1
                if self._foreground_waiting == 0:
                    self._wake_all()  # 前台都不排队了，后台可以接着用空闲名额

        self.in_flight += 1
        if background:
            self.background_in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        self.acquired += 1
        self.total_wait_s += loop.time() - started

    def record_call(self, duration_s: float, usage: Any = None, error: Optional[str] = None) -> None:
        """记录一次 LLM 调用的耗时、token 用量（服务商返回的 usage）或最终失败原因。"""
        self.calls += 1
        self.total_call_s += duration_s
        if error:
            self.call_errors[error] = self.call_errors.get(error, 0) + 1
        if usage is not None:
            self.tokens["input"] += getattr(usage, "input_tokens", 0) or 0
            self.tokens["output"] += getattr(usage, "output_tokens", 0) or 0
            self.tokens["cache_read"] += getattr(usage, "cache_read_input_tokens", 0) or 0

    def record_upstream_status(self, status_code: int) -> None:
        key = f"HTTP {status_code}"
        self.upstream_http_errors[key] = self.upstream_http_errors.get(key, 0) + 1

    def _release(self, background: bool) -> None:
        # 同步释放：请求被取消时 finally 里也一定能还回名额
        self.in_flight -= 1
        if background:
            self.background_in_flight -= 1
        self._wake_all()

    def _wake_all(self) -> None:
        """唤醒所有排队者，各自重新判断能不能开始。"""
        for waiter in list(self._waiters):
            if not waiter.done():
                waiter.set_result(None)

    def stats(self) -> Dict[str, Any]:
        return {
            "max_concurrency": self.max_concurrency,
            "foreground_reserve": self.foreground_reserve,
            "queue_wait_limit_seconds": self._queue_wait_s,
            "in_flight": self.in_flight,
            "background_in_flight": self.background_in_flight,
            "waiting": self.waiting,
            "peak_in_flight": self.peak_in_flight,
            "rejected": self.rejected,
            "calls": self.calls,
            "avg_call_seconds": round(self.total_call_s / self.calls, 3) if self.calls else 0.0,
            "avg_wait_seconds": round(self.total_wait_s / self.acquired, 3) if self.acquired else 0.0,
            "total_call_seconds": round(self.total_call_s, 3),
            "total_wait_seconds": round(self.total_wait_s, 3),
            "acquired": self.acquired,
            "tokens": dict(self.tokens),
            "call_errors": dict(self.call_errors),
            "upstream_http_errors": dict(self.upstream_http_errors),
        }


# 服务启动时配置；没有配置时（单元测试、CLI）LLM 调用不受限。
_gate: Optional[LLMGate] = None


def configure_llm_gate(gate: Optional[LLMGate]) -> None:
    global _gate
    _gate = gate


def current_llm_gate() -> Optional[LLMGate]:
    return _gate


def gate_from_env() -> LLMGate:
    return LLMGate(
        max_concurrency=_env_int("COMMERCEAGENT_LLM_MAX_CONCURRENCY", 8),
        foreground_reserve=_env_int("COMMERCEAGENT_LLM_FOREGROUND_RESERVE", 2),
        queue_wait_s=_env_float("COMMERCEAGENT_LLM_QUEUE_WAIT_SECONDS", 20.0),
    )


class _GatedMessages:
    def __init__(self, messages: Any):
        self._messages = messages

    async def create(self, **kwargs: Any) -> Any:
        gate = _gate
        if gate is None:
            return await self._messages.create(**kwargs)
        async with gate.slot():
            started = time.monotonic()
            try:
                resp = await self._messages.create(**kwargs)
            except Exception as ex:
                gate.record_call(time.monotonic() - started, error=type(ex).__name__)
                raise
            gate.record_call(time.monotonic() - started, usage=getattr(resp, "usage", None))
            return resp

    def __getattr__(self, name: str) -> Any:
        return getattr(self._messages, name)


class GatedClient:
    """包一层 AsyncAnthropic：messages.create 先过全局闸门，其余属性原样透传。"""

    def __init__(self, client: Any):
        self._client = client
        self.messages = _GatedMessages(client.messages)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def create_llm_client(api_key: str, base_url: Optional[str] = None) -> GatedClient:
    """
    所有 LLM 客户端的统一入口：统一超时、重试次数，并接入全局并发闸门。

    超时按单次尝试计算；SDK 遇到超时、429、5xx 会按 max_retries 重试，
    重试期间一直占着闸门名额，所以不会放大对上游的并发。
    """
    kwargs: Dict[str, Any] = {
        "api_key": api_key,
        "timeout": httpx.Timeout(_env_float("COMMERCEAGENT_LLM_TIMEOUT_SECONDS", 60.0), connect=5.0),
        "max_retries": _env_int("COMMERCEAGENT_LLM_MAX_RETRIES", 2),
        # 在 HTTP 层记录每一次尝试的错误状态码：被 SDK 重试掉的 429 / 5xx 也能看到，
        # 这是判断"撞到服务商天花板"的关键信号
        "http_client": DefaultAsyncHttpxClient(event_hooks={"response": [_record_upstream_status]}),
    }
    if base_url:
        kwargs["base_url"] = base_url
    return GatedClient(AsyncAnthropic(**kwargs))


async def _record_upstream_status(response: httpx.Response) -> None:
    gate = _gate
    if gate is not None and response.status_code >= 400:
        gate.record_upstream_status(response.status_code)
