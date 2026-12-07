"""
流量控制：同一会话串行 + 每用户限流。

两者的状态都放在 Redis，多进程、多实例部署时依然有效：
  - ConversationLocks：同一会话的消息排队处理，不同会话之间并行
  - SlidingWindowRateLimiter：每个用户在滑动窗口内的请求数不超过上限
"""
import asyncio
import logging
import math
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

from redis.exceptions import LockError

logger = logging.getLogger(__name__)


class ConversationBusy(Exception):
    """同一会话的上一条消息迟迟没处理完，排队等待超时。"""


class ConversationLocks:
    """
    同一会话串行、不同会话并行。

    复用 redis-py 的分布式锁：SET NX PX 加锁，释放时用 Lua 核对 token，不会误删别人的锁。
    锁的过期时间较短，进程崩溃后很快自动释放；持锁期间由看门狗定期续期，
    处理时间再长也不会中途失效。
    """

    KEY_PREFIX = "lock:chat:"

    def __init__(self, redis_client: Any, ttl_s: float = 30.0, wait_s: float = 30.0, poll_s: float = 0.2):
        self._redis = redis_client
        self._ttl_s = ttl_s
        self._wait_s = wait_s
        self._poll_s = poll_s

    @asynccontextmanager
    async def hold(self, user_id: str, conv_id: str) -> AsyncIterator[None]:
        """持有会话锁期间执行代码块；排队超过 wait_s 秒抛 ConversationBusy。"""
        lock = self._redis.lock(
            f"{self.KEY_PREFIX}{user_id}:{conv_id}",
            timeout=self._ttl_s,
            sleep=self._poll_s,
            blocking_timeout=self._wait_s,
            thread_local=False,
        )
        if not await lock.acquire():
            raise ConversationBusy(conv_id)

        watchdog = asyncio.create_task(self._keep_alive(lock))
        try:
            yield
        finally:
            # 先停掉看门狗再释放，避免续期和释放交错。
            watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)
            try:
                await lock.release()
            except LockError:
                logger.warning(f"会话锁在释放前已失效: {user_id}/{conv_id}")

    async def _keep_alive(self, lock: Any) -> None:
        """每隔 1/3 过期时间，把锁的剩余时间重置回 ttl_s。"""
        while True:
            await asyncio.sleep(self._ttl_s / 3)
            try:
                await lock.reacquire()
            except LockError:
                logger.warning("会话锁续期失败，锁可能已经过期")
                return


# 滑动窗口计数，整段在 Redis 里原子执行。
#   KEYS[1]：限流 key
#   ARGV[1]：窗口毫秒数；ARGV[2]：上限；ARGV[3]：本次请求的唯一 id
# 返回 {是否放行, 剩余次数, 被拒时还需等待的毫秒数}
_SLIDING_WINDOW_LUA = """
local now = redis.call('TIME')
local now_ms = tonumber(now[1]) * 1000 + math.floor(tonumber(now[2]) / 1000)
local window_ms = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])

redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now_ms - window_ms)
local count = redis.call('ZCARD', KEYS[1])
if count < limit then
    redis.call('ZADD', KEYS[1], now_ms, ARGV[3])
    redis.call('PEXPIRE', KEYS[1], window_ms)
    return {1, limit - count - 1, 0}
end

local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
return {0, 0, tonumber(oldest[2]) + window_ms - now_ms}
"""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after_s: int  # 被拒时需要等待的秒数；放行时为 0


class SlidingWindowRateLimiter:
    """
    滑动窗口限流：任意 window_s 秒内，同一个 key 最多 limit 次。

    每个 key 一个 ZSET，成员是请求 id，分数是毫秒时间戳。清理过期记录、计数、写入
    都在同一段 Lua 里完成，多实例并发也不会多放；时间取 Redis 服务器时钟，
    不受各台机器时钟误差影响。
    """

    KEY_PREFIX = "ratelimit:"

    def __init__(self, redis_client: Any, limit: int = 20, window_s: float = 60.0):
        if limit < 1:
            raise ValueError("限流上限至少为 1")
        self.limit = limit
        self._window_ms = int(window_s * 1000)
        self._script = redis_client.register_script(_SLIDING_WINDOW_LUA)

    async def hit(self, key: str) -> RateLimitResult:
        """记一次请求并返回是否放行；被拒的请求不占用额度。"""
        allowed, remaining, retry_after_ms = await self._script(
            keys=[f"{self.KEY_PREFIX}{key}"],
            args=[self._window_ms, self.limit, uuid.uuid4().hex],
        )
        return RateLimitResult(
            allowed=bool(allowed),
            limit=self.limit,
            remaining=int(remaining),
            retry_after_s=0 if allowed else max(1, math.ceil(int(retry_after_ms) / 1000)),
        )
