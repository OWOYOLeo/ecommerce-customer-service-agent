import asyncio
import base64
import json
import time

import jwt
import pytest

from api_fakes import PASSWORD, SECRET, login_admin, make_api, register
from core.auth import (
    AuthUser,
    InvalidToken,
    TokenService,
    UsernameTaken,
    UserStore,
    hash_password,
    verify_password,
)

run = asyncio.run


class FakeRedis:
    """UserStore 只用到 get / set(nx)。"""

    def __init__(self):
        self.values = {}

    async def get(self, key):
        return self.values.get(key)

    async def set(self, key, value, nx=False):
        if nx and key in self.values:
            return None
        self.values[key] = value
        return True


def forge(token, **changes):
    """保留原签名、改写 payload，模拟客户端自己把 role 改成 admin。"""
    header, payload, signature = token.split(".")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    claims.update(changes)
    forged = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"{header}.{forged}.{signature}"


# ── 密码与 token ─────────────────────────────────────────────────────────────

def test_password_hash_is_salted_and_verifiable():
    first, second = hash_password(PASSWORD), hash_password(PASSWORD)

    assert first != second
    assert verify_password(PASSWORD, first)
    assert not verify_password("wrong horse", first)
    assert not verify_password(PASSWORD, "not-a-hash")


def test_token_round_trip():
    tokens = TokenService(SECRET, ttl_minutes=5)
    token, expires_in = tokens.issue(AuthUser("u_1", "alice"))

    assert expires_in == 300
    assert tokens.verify(token) == AuthUser("u_1", "alice", "user")


def test_token_rejects_forged_expired_and_foreign_tokens():
    tokens = TokenService(SECRET)
    token, _ = tokens.issue(AuthUser("u_1", "alice"))
    now = int(time.time())
    candidates = [
        forge(token, role="admin"),
        forge(token, sub="u_victim"),
        TokenService("another-secret-" + "y" * 32).issue(AuthUser("u_1", "alice"))[0],
        jwt.encode(
            {"sub": "u_1", "name": "alice", "role": "user", "iat": now - 120, "exp": now - 60, "iss": "commerceagent"},
            SECRET, algorithm="HS256",
        ),
        jwt.encode(
            {"sub": "u_1", "name": "alice", "role": "root", "iat": now, "exp": now + 60, "iss": "commerceagent"},
            SECRET, algorithm="HS256",
        ),
        "not-a-token",
    ]

    for candidate in candidates:
        with pytest.raises(InvalidToken):
            tokens.verify(candidate)


# ── 账号存储 ─────────────────────────────────────────────────────────────────

def test_user_store_registers_and_authenticates_case_insensitively():
    store = UserStore(FakeRedis())
    alice = run(store.create_user("Alice", PASSWORD))

    assert alice.user_id.startswith("u_") and alice.username == "Alice" and alice.role == "user"
    with pytest.raises(UsernameTaken):
        run(store.create_user("alice", "another password"))
    assert run(store.authenticate("ALICE", PASSWORD)) == alice
    assert run(store.authenticate("alice", "wrong password")) is None
    assert run(store.authenticate("nobody", PASSWORD)) is None


def test_admin_bootstrap_never_promotes_squatted_username():
    store = UserStore(FakeRedis())
    run(store.create_user("admin", "squatter-pass"))

    assert run(store.ensure_admin("admin", "the-real-admin-pass")) is None
    assert run(store.authenticate("admin", "squatter-pass")).role == "user"


def test_admin_bootstrap_creates_admin_or_promotes_matching_account():
    store = UserStore(FakeRedis())
    created = run(store.ensure_admin("admin", "admin-pass-123"))
    assert created.is_admin
    assert run(store.ensure_admin("admin", "admin-pass-123")) == created

    run(store.create_user("ops", "ops-pass-123"))
    assert run(store.ensure_admin("ops", "ops-pass-123")).is_admin
    assert run(store.authenticate("ops", "ops-pass-123")).is_admin


# ── 接口 ─────────────────────────────────────────────────────────────────────

def test_register_login_and_me(monkeypatch):
    client, *_ = make_api(monkeypatch)
    _, alice = register(client, "Alice")

    assert client.post("/auth/register", json={"username": "alice", "password": "another pass"}).status_code == 409
    assert client.post("/auth/register", json={"username": "bob", "password": "short"}).status_code == 422
    assert client.post("/auth/register", json={"username": "bob smith", "password": PASSWORD}).status_code == 422
    wrong_password = client.post("/auth/login", json={"username": "alice", "password": "wrong password"})
    unknown_user = client.post("/auth/login", json={"username": "nobody", "password": PASSWORD})
    assert wrong_password.status_code == unknown_user.status_code == 401
    assert wrong_password.json() == unknown_user.json()

    resp = client.post("/auth/login", json={"username": "alice", "password": PASSWORD})
    assert resp.status_code == 200
    me = client.get("/auth/me", headers={"Authorization": f"Bearer {resp.json()['access_token']}"})
    assert me.json() == alice


def test_registration_can_be_disabled(monkeypatch):
    client, *_ = make_api(monkeypatch)
    monkeypatch.setenv("COMMERCEAGENT_ALLOW_REGISTRATION", "false")

    assert client.post("/auth/register", json={"username": "alice", "password": PASSWORD}).status_code == 403


def test_chat_requires_login(monkeypatch):
    client, *_ = make_api(monkeypatch)

    missing = client.post("/chat", json={"message": "你好", "user_id": "u1001"})
    invalid = client.post("/chat", json={"message": "你好"}, headers={"Authorization": "Bearer not-a-token"})

    assert missing.status_code == invalid.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"


def test_chat_takes_user_id_from_token_not_request_body(monkeypatch):
    client, _, memory, orchestrator = make_api(monkeypatch)
    headers, alice = register(client, "alice")

    resp = client.post("/chat", json={"message": "查一下我的订单", "user_id": "victim"}, headers=headers)

    assert resp.status_code == 200, resp.text
    assert orchestrator.requests[0].user_id == alice["user_id"]
    assert memory.user_ids and set(memory.user_ids) == {alice["user_id"]}


def test_admin_endpoints_reject_normal_users(monkeypatch):
    client, store, *_ = make_api(monkeypatch)
    headers, _ = register(client, "alice")
    admin_only = [
        ("post", "/knowledge/add"),
        ("post", "/knowledge/upload"),
        ("post", "/skills/reload"),
        ("post", "/eval/run"),
        ("get", "/monitor"),
    ]

    for method, path in admin_only:
        assert getattr(client, method)(path).status_code == 401, path
        assert getattr(client, method)(path, headers=headers).status_code == 403, path
    assert client.get("/monitor", headers=login_admin(client, store)).status_code == 200


def test_trace_is_visible_only_to_owner_or_admin(monkeypatch):
    client, store, *_ = make_api(monkeypatch)
    alice_headers, alice = register(client, "alice")
    bob_headers, _ = register(client, "bob")
    request_id = client.post("/chat", json={"message": "查一下我的订单"}, headers=alice_headers).json()["request_id"]

    assert client.get(f"/trace/tool/{request_id}", headers=alice_headers).json()["found"] is True
    assert client.get(f"/trace/tool/{request_id}", headers=bob_headers).json() == {
        "request_id": request_id,
        "found": False,
        "trace": {},
    }
    assert client.get("/trace/tools", headers=bob_headers).json()["items"] == []
    assert len(client.get("/trace/tools", headers=alice_headers).json()["items"]) == 1

    admin_headers = login_admin(client, store)
    assert client.get(f"/trace/tool/{request_id}", headers=admin_headers).json()["trace"]["user_id"] == alice["user_id"]
    assert len(client.get("/trace/tools", headers=admin_headers).json()["items"]) == 1
