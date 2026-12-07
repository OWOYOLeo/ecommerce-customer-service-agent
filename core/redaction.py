"""
用户消息里的密码、短信验证码脱敏。

客服永远不需要用户的密码或验证码。用户主动发来时：
  - 输入侧：交给任何 LLM、写入记忆之前替换成占位符，模型看不到原文，也就不会复述；
  - 输出侧：兜底，把回复里出现的这些原文打码。

识别刻意保守：密码只认紧跟在“是 / 为 / : / =”或空格之后的 ASCII 串，
避免把“密码错误怎么办”“密码是什么意思”误当成密码；验证码只认 4-8 位数字。
"""
import re
from typing import Iterable, List, Sequence, Tuple

PLACEHOLDER = "[已隐藏]"
MASK = "******"

_PASSWORD_VALUE = r"([A-Za-z0-9!@#$%^&*()_+\-=.~]{4,64})"
_SECRET_PATTERNS = (
    re.compile(r"(?:密码|口令|password|passwd|pwd)\s*(?:是|为|:|：|=|is)\s*" + _PASSWORD_VALUE, re.I),
    re.compile(r"(?:密码|口令|password|passwd|pwd)\s+" + _PASSWORD_VALUE, re.I),
    re.compile(r"(?:验证码|校验码|动态码|短信码)\s*(?:是|为|:|：)?\s*(\d{4,8})(?!\d)"),
)


def find_secrets(text: str) -> List[str]:
    """按出现顺序返回文本里的密码、验证码原文（去重）。"""
    found: List[str] = []
    for pattern in _SECRET_PATTERNS:
        for match in pattern.finditer(text or ""):
            value = match.group(1).rstrip(".")
            if len(value) >= 4 and value not in found:
                found.append(value)
    return found


def find_secrets_in(texts: Iterable[str]) -> List[str]:
    found: List[str] = []
    for text in texts:
        for value in find_secrets(text):
            if value not in found:
                found.append(value)
    return found


def mask_secrets(text: str, secrets: Sequence[str], replacement: str = MASK) -> str:
    """把 text 中出现的 secrets 原文替换掉；只替换完整的一段，不会误伤订单号里的同样数字。"""
    if not text or not secrets:
        return text
    for secret in sorted(secrets, key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(secret)}(?![A-Za-z0-9])", replacement, text)
    return text


def redact(text: str) -> Tuple[str, List[str]]:
    """输入侧脱敏：返回 (替换成占位符后的文本, 识别出的原文)。"""
    secrets = find_secrets(text)
    return mask_secrets(text, secrets, PLACEHOLDER), secrets
