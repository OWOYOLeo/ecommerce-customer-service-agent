"""
登录鉴权：账号存储、密码哈希和访问令牌。

/chat 等接口的 user_id 只能来自服务端校验过的 token，不能由请求体自报：
  - 账号存 Redis，key 为 auth:user:{用户名小写}，注册用 SET NX 保证用户名唯一
  - user_id 在注册时生成，与用户名分离；记忆、trace 都按它分区
  - 密码用标准库 scrypt 加盐哈希，计算放进线程池，避免阻塞其它用户的请求
  - token 为 HS256 JWT，只校验签名和过期时间，不查库
"""
import asyncio
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import jwt

logger = logging.getLogger(__name__)

ROLE_USER = "user"
ROLE_ADMIN = "admin"
ROLES = frozenset({ROLE_USER, ROLE_ADMIN})

USERNAME_PATTERN = r"^[A-Za-z0-9_.-]{3,32}$"
PASSWORD_MIN_LENGTH = 8
PASSWORD_MAX_LENGTH = 128

# n=2^14、r=8 约占 16MB 内存、耗时几十毫秒；参数写进哈希串，以后调高不影响旧密码校验。
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2 ** 14, 8, 1
_SALT_BYTES = 16
_KEY_BYTES = 32


class InvalidToken(Exception):
    """token 签名错误、已过期或内容不合法。"""


class UsernameTaken(Exception):
    """注册时用户名已存在（不区分大小写）。"""


@dataclass(frozen=True)
class AuthUser:
    """通过认证的调用方身份。"""
    user_id: str
    username: str
    role: str = ROLE_USER

    @property
    def is_admin(self) -> bool:
        return self.role == ROLE_ADMIN


def is_valid_username(username: str) -> bool:
    return bool(re.fullmatch(USERNAME_PATTERN, username or ""))


def hash_password(password: str) -> str:
    """scrypt 加盐哈希，返回 scrypt$n$r$p$salt$hash（salt 和 hash 为 hex）。"""
    salt = secrets.token_bytes(_SALT_BYTES)
    key = hashlib.scrypt(
        password.encode("utf-8", "surrogatepass"),
        salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_KEY_BYTES,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${key.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """按哈希串里记录的参数重新计算，常量时间比较；哈希串格式不对一律返回 False。"""
    try:
        scheme, n, r, p, salt_hex, key_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = bytes.fromhex(key_hex)
        key = hashlib.scrypt(
            password.encode("utf-8", "surrogatepass"),
            salt=bytes.fromhex(salt_hex), n=int(n), r=int(r), p=int(p), dklen=len(expected),
        )
    except (AttributeError, TypeError, ValueError):
        return False
    return hmac.compare_digest(key, expected)


class UserStore:
    """
    账号存储。

    redis_client 需要 decode_responses=True，并提供 get / set(nx=...)；
    客户端由调用方创建和关闭（API 层与会话锁、限流共用同一个）。
    """

    KEY_PREFIX = "auth:user:"

    def __init__(self, redis_client: Any):
        self._redis = redis_client
        # 用户不存在时也做一次同成本的校验，避免通过响应耗时判断用户名是否已注册。
        self._dummy_hash = hash_password(secrets.token_hex(16))

    async def create_user(self, username: str, password: str, role: str = ROLE_USER) -> AuthUser:
        if role not in ROLES:
            raise ValueError(f"未知角色: {role}")
        user = AuthUser(user_id=f"u_{uuid.uuid4().hex}", username=username.strip(), role=role)
        record = {
            "user_id": user.user_id,
            "username": user.username,
            "password_hash": await asyncio.to_thread(hash_password, password),
            "role": user.role,
            "created_at": datetime.now().isoformat(),
        }
        created = await self._redis.set(self._key(username), json.dumps(record, ensure_ascii=False), nx=True)
        if not created:
            raise UsernameTaken(username)
        logger.info(f"新用户注册: {user.username} ({user.user_id})")
        return user

    async def authenticate(self, username: str, password: str) -> Optional[AuthUser]:
        """用户名或密码不对都返回 None，调用方不应区分这两种情况。"""
        record = await self._get_record(username)
        stored = record.get("password_hash", "") if record else self._dummy_hash
        matched = await asyncio.to_thread(verify_password, password, stored)
        if record is None or not matched:
            return None
        return self._to_user(record)

    async def ensure_admin(self, username: str, password: str) -> Optional[AuthUser]:
        """
        按配置引导管理员账号：
          - 用户名不存在：创建为管理员
          - 已存在且密码匹配：确保角色是管理员
          - 已存在但密码不匹配：不提升权限，防止有人抢先注册管理员用户名
        """
        username = username.strip()
        if not is_valid_username(username) or not PASSWORD_MIN_LENGTH <= len(password) <= PASSWORD_MAX_LENGTH:
            logger.error(
                "管理员账号配置不合法：用户名需匹配 %s，密码长度 %d-%d，未创建管理员",
                USERNAME_PATTERN, PASSWORD_MIN_LENGTH, PASSWORD_MAX_LENGTH,
            )
            return None
        try:
            user = await self.create_user(username, password, role=ROLE_ADMIN)
            logger.info(f"已创建管理员账号: {username}")
            return user
        except UsernameTaken:
            pass

        record = await self._get_record(username)
        if record is None or not await asyncio.to_thread(verify_password, password, record.get("password_hash", "")):
            logger.error(f"管理员用户名 {username} 已被占用且密码不匹配，未授予管理员权限")
            return None
        if record.get("role") != ROLE_ADMIN:
            record["role"] = ROLE_ADMIN
            await self._redis.set(self._key(username), json.dumps(record, ensure_ascii=False))
            logger.info(f"已将 {username} 设为管理员")
        return self._to_user(record)

    async def _get_record(self, username: str) -> Optional[Dict[str, Any]]:
        raw = await self._redis.get(self._key(username))
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(f"账号记录损坏: {username}")
            return None

    @classmethod
    def _key(cls, username: str) -> str:
        return f"{cls.KEY_PREFIX}{username.strip().lower()}"

    @staticmethod
    def _to_user(record: Dict[str, Any]) -> AuthUser:
        return AuthUser(
            user_id=record["user_id"],
            username=record["username"],
            role=record.get("role", ROLE_USER),
        )


class TokenService:
    """签发和校验 HS256 JWT：sub 为 user_id，name / role 供前端展示和权限判断。"""

    ALGORITHM = "HS256"
    ISSUER = "commerceagent"

    def __init__(self, secret: str, ttl_minutes: int = 720):
        if not secret:
            raise ValueError("JWT 密钥不能为空")
        self._secret = secret
        self._ttl_s = max(1, int(ttl_minutes)) * 60

    def issue(self, user: AuthUser) -> Tuple[str, int]:
        """返回 (token, 有效秒数)。"""
        now = int(time.time())
        claims = {
            "sub": user.user_id,
            "name": user.username,
            "role": user.role,
            "iat": now,
            "exp": now + self._ttl_s,
            "iss": self.ISSUER,
        }
        return jwt.encode(claims, self._secret, algorithm=self.ALGORITHM), self._ttl_s

    def verify(self, token: str) -> AuthUser:
        try:
            claims = jwt.decode(
                token,
                self._secret,
                algorithms=[self.ALGORITHM],
                issuer=self.ISSUER,
                options={"require": ["sub", "exp", "iat", "iss"]},
            )
        except jwt.PyJWTError as ex:
            raise InvalidToken(str(ex)) from ex

        user_id, username, role = claims.get("sub"), claims.get("name"), claims.get("role", ROLE_USER)
        if not isinstance(user_id, str) or not user_id or not isinstance(username, str) or role not in ROLES:
            raise InvalidToken("token 内容不合法")
        return AuthUser(user_id=user_id, username=username, role=role)
