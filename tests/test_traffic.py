import asyncio
from types import SimpleNamespace

import fakeredis
import httpx
import pytest

import api.main as main
from api_fakes import PASSWORD, FakeOrchestrator, make_api, register
from core.traffic import ConversationBusy, ConversationLocks, SlidingWindowRateLimiter

run = asyncio.run


def fake_redis():
    return fakeredis.FakeAsyncRedis(server=fakeredis.FakeServer(), decode_responses=True)


class SlowOrchestrator(FakeOrchestrator):
    """执行时停顿一会儿，记录同时在执行的请求数，以及每条消息看到的历史。"""

    def __init__(self, delay_s=0.3):
        super().__init__()
        self.delay_s = delay_s
        self.active = 0
        self.max_active = 0
        self.seen_history = {}

    async def run(self, req):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.seen_history[req.message] = [item["content"] for item in (req.history or [])]
        try:
            await asyncio.sleep(self.delay_s)
            return await super().run(req)
        finally:
            self.active -= 1


class FakeToolManager:
    async def search_with_rewrite(self, tool_name, query, top_k=5):
        return SimpleNamespace(data=[], reranked=False)


def async_client():
    """同一个事件循环里并发发请求；ASGITransport 不会触发 lifespan。"""
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test")


async def login(client, username):
    resp = await client.post("/auth/register", json={"username": username, "password": PASSWORD})
    assert resp.status_code == 201, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


async def after(delay_s, coro):
    """稍晚一点再发，保证前一个请求先拿到锁。"""
    await asyncio.sleep(delay_s)
    return await coro


# ── 限流 ─────────────────────────────────────────────────────────────────────

def test_rate_limiter_allows_up_to_limit_then_rejects():
    async def scenario():
        limiter = SlidingWindowRateLimiter(fake_redis(), limit=3, window_s=60)
        return [await limiter.hit("chat:u1") for _ in range(4)]

    results = run(scenario())

    assert [r.allowed for r in results] == [True, True, True, False]
    assert [r.remaining for r in results[:3]] == [2, 1, 0]
    assert 1 <= results[3].retry_after_s <= 60


def test_rate_limiter_counts_users_and_scopes_separately():
    async def scenario():
        limiter = SlidingWindowRateLimiter(fake_redis(), limit=1)
        return [
            (await limiter.hit(key)).allowed
            for key in ("chat:u1", "chat:u1", "chat:u2", "search:u1")
        ]

    assert run(scenario()) == [True, False, True, True]


def test_rate_limit_window_slides():
    async def scenario():
        limiter = SlidingWindowRateLimiter(fake_redis(), limit=1, window_s=0.5)
        first = (await limiter.hit("chat:u1")).allowed
        second = (await limiter.hit("chat:u1")).allowed
        await asyncio.sleep(0.6)
        third = (await limiter.hit("chat:u1")).allowed
        return first, second, third

    assert run(scenario()) == (True, False, True)


# ── 会话锁 ───────────────────────────────────────────────────────────────────

def test_same_conversation_waits_for_previous_holder():
    async def scenario():
        locks = ConversationLocks(fake_redis(), ttl_s=5, wait_s=5, poll_s=0.02)
        events = []

        async def turn(name):
            async with locks.hold("u1", "c1"):
                events.append(f"{name} start")
                await asyncio.sleep(0.2)
                events.append(f"{name} end")

        await asyncio.gather(turn("A"), turn("B"))
        return events

    events = run(scenario())

    # 不管谁先拿到锁，两段都不交叠
    assert events in (["A start", "A end", "B start", "B end"], ["B start", "B end", "A start", "A end"])


def test_different_conversations_hold_locks_at_the_same_time():
    async def scenario():
        locks = ConversationLocks(fake_redis(), ttl_s=5, wait_s=0.1, poll_s=0.02)
        both_inside = asyncio.Event()
        inside = 0

        async def turn(conv_id):
            nonlocal inside
            async with locks.hold("u1", conv_id):
                inside += 1
                if inside == 2:
                    both_inside.set()
                # 如果两个会话被串行，先进去的这里会等到超时
                await asyncio.wait_for(both_inside.wait(), timeout=1)

        await asyncio.gather(turn("c1"), turn("c2"))

    run(scenario())


def test_waiting_too_long_raises_conversation_busy():
    async def scenario():
        locks = ConversationLocks(fake_redis(), ttl_s=5, wait_s=0.1, poll_s=0.02)

        async def holder():
            async with locks.hold("u1", "c1"):
                await asyncio.sleep(0.4)

        async def contender():
            await asyncio.sleep(0.05)
            with pytest.raises(ConversationBusy):
                async with locks.hold("u1", "c1"):
                    pass

        await asyncio.gather(holder(), contender())

    run(scenario())


def test_lock_is_released_when_block_raises():
    async def scenario():
        locks = ConversationLocks(fake_redis(), ttl_s=5, wait_s=0.1, poll_s=0.02)
        with pytest.raises(RuntimeError):
            async with locks.hold("u1", "c1"):
                raise RuntimeError("LLM 调用失败")
        async with locks.hold("u1", "c1"):
            pass

    run(scenario())


def test_watchdog_keeps_lock_alive_beyond_ttl():
    async def scenario():
        locks = ConversationLocks(fake_redis(), ttl_s=0.3, wait_s=0.1, poll_s=0.02)

        async def holder():
            async with locks.hold("u1", "c1"):
                await asyncio.sleep(1.0)

        async def contender():
            # 0.6 秒时早已超过 0.3 秒的 TTL；没有续期的话，这里就能抢到锁
            await asyncio.sleep(0.6)
            with pytest.raises(ConversationBusy):
                async with locks.hold("u1", "c1"):
                    pass

        await asyncio.gather(holder(), contender())

    run(scenario())


# ── 接口 ─────────────────────────────────────────────────────────────────────

def test_chat_in_same_conversation_is_processed_one_at_a_time(monkeypatch):
    orchestrator = SlowOrchestrator(delay_s=0.3)
    make_api(monkeypatch, orchestrator=orchestrator)

    async def scenario():
        async with async_client() as client:
            headers = await login(client, "alice")
            return await asyncio.gather(
                client.post("/chat", headers=headers, json={"message": "我的订单号是 A1", "conv_id": "c1"}),
                after(0.05, client.post("/chat", headers=headers, json={"message": "我刚才说的订单号是多少", "conv_id": "c1"})),
            )

    first, second = run(scenario())

    assert first.status_code == second.status_code == 200
    assert orchestrator.max_active == 1
    # 第二条排队到第一条写完记忆后才读上下文，所以能看到第一轮的问答
    assert orchestrator.seen_history["我刚才说的订单号是多少"] == ["我的订单号是 A1", "好的，已收到。"]


def test_chat_in_different_conversations_runs_in_parallel(monkeypatch):
    orchestrator = SlowOrchestrator(delay_s=0.3)
    make_api(monkeypatch, orchestrator=orchestrator)

    async def scenario():
        async with async_client() as client:
            headers = await login(client, "alice")
            return await asyncio.gather(*[
                client.post("/chat", headers=headers, json={"message": f"问题 {conv_id}", "conv_id": conv_id})
                for conv_id in ("c1", "c2")
            ])

    responses = run(scenario())

    assert [r.status_code for r in responses] == [200, 200]
    assert orchestrator.max_active == 2


def test_chat_returns_409_when_previous_message_takes_too_long(monkeypatch):
    make_api(monkeypatch, orchestrator=SlowOrchestrator(delay_s=0.5), lock_wait_s=0.1)

    async def scenario():
        async with async_client() as client:
            headers = await login(client, "alice")
            return await asyncio.gather(
                client.post("/chat", headers=headers, json={"message": "第一条", "conv_id": "c1"}),
                after(0.05, client.post("/chat", headers=headers, json={"message": "第二条", "conv_id": "c1"})),
            )

    first, second = run(scenario())

    assert first.status_code == 200
    assert second.status_code == 409
    assert second.json()["detail"] == "上一条消息还在处理中，请稍后再发"


def test_chat_rate_limit_is_per_user(monkeypatch):
    client, *_ = make_api(monkeypatch, rate_limit=2)
    alice, _ = register(client, "alice")
    bob, _ = register(client, "bob")

    allowed = [client.post("/chat", headers=alice, json={"message": "你好"}) for _ in range(2)]
    limited = client.post("/chat", headers=alice, json={"message": "你好"})

    assert [r.status_code for r in allowed] == [200, 200]
    assert [r.headers["X-RateLimit-Remaining"] for r in allowed] == ["1", "0"]
    assert limited.status_code == 429
    assert 1 <= int(limited.headers["Retry-After"]) <= 60
    assert "请求太频繁" in limited.json()["detail"]
    assert client.post("/chat", headers=bob, json={"message": "你好"}).status_code == 200


def test_search_has_its_own_quota(monkeypatch):
    client, *_ = make_api(monkeypatch, rate_limit=1)
    monkeypatch.setattr(main, "_tool_manager", FakeToolManager())
    alice, _ = register(client, "alice")

    assert client.post("/chat", headers=alice, json={"message": "你好"}).status_code == 200
    assert client.post("/chat", headers=alice, json={"message": "你好"}).status_code == 429
    assert client.post("/search", headers=alice, params={"query": "退款"}).status_code == 200
    assert client.post("/search", headers=alice, params={"query": "退款"}).status_code == 429
