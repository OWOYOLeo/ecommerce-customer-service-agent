"""
离线评测脚本共用的工具：模型服务配置、代码版本、路径显示、报告落盘。

evaluation/simulation.py、intent_eval.py、retrieval_eval.py 都从这里取，
保证每份报告的元数据（模型、git 版本、数据集哈希）口径一致。
"""
import hashlib
import json
import os
import pathlib
import subprocess
from datetime import datetime
from typing import Any, Dict, Iterable, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "data" / "eval" / "reports"
OFFICIAL_BASE_URL = "https://api.anthropic.com"


def provider_config(env_path: pathlib.Path = ROOT / ".env") -> Tuple[str, str, str]:
    """
    读取模型服务的 (api_key, base_url, model)，三者必须来自同一处。

    .env 配置了 ANTHROPIC_API_KEY 时整组以 .env 为准：宿主机环境里可能残留别的工具设置的
    ANTHROPIC_BASE_URL，若与 .env 的 Key 混用，会把 Key 发到另一个服务。
    base_url 始终显式返回（缺省为官方地址），避免 SDK 自己去读环境变量。
    """
    from dotenv import dotenv_values

    file_values = dotenv_values(env_path) if pathlib.Path(env_path).exists() else {}
    source = file_values if (file_values.get("ANTHROPIC_API_KEY") or "").strip() else os.environ
    api_key = (source.get("ANTHROPIC_API_KEY") or "").strip()
    base_url = (source.get("ANTHROPIC_BASE_URL") or "").strip() or OFFICIAL_BASE_URL
    model = (source.get("ANTHROPIC_MODEL") or "claude-3-5-sonnet-20241022").strip()
    return api_key, base_url, model


def git_version() -> str:
    """当前代码版本：短 commit，有未提交改动时加 +dirty；取不到时返回 unknown。"""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return f"{commit}{'+dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def display_path(path: Any) -> str:
    resolved = pathlib.Path(path).resolve()
    return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)


def files_hash(paths: Iterable[Any]) -> str:
    """数据文件内容的短哈希，写进报告，用于确认两次评测用的是同一份数据。"""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(pathlib.Path(path).read_bytes())
    return digest.hexdigest()[:12]


def write_report(report: Dict[str, Any], out_dir: pathlib.Path, prefix: str) -> pathlib.Path:
    """报告写到 out_dir/<prefix>_<时间>.json，metadata 自动补上 git 版本和生成时间。"""
    report.setdefault("metadata", {})
    report["metadata"].setdefault("git", git_version())
    report["metadata"].setdefault("created_at", datetime.now().isoformat(timespec="seconds"))
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


# ── LLM 调用失败的判定（RAG 回答评测、模拟对话评测共用）──────────────────────────
# 有任何基础设施错误，结果就不能引用；累计失败到这个数（多半是断网或服务欠费）就提前停止，别再空耗调用
ABORT_AFTER_LLM_ERRORS = 20
# 请求被模型服务拒绝（400，例如内容审核拦截）是线上同样会发生的单次失败：按失败计入、单独报告，不作废整次评测。
# 连接、超时、限流、鉴权、欠费等基础设施错误会让结果失去代表性，出现即作废。
REQUEST_REJECTED_ERRORS = ("BadRequestError",)


class EvalAborted(RuntimeError):
    """LLM 调用持续失败，评测提前停止。"""


def infra_errors(error_types: Dict[str, int]) -> int:
    """LLM 闸门按异常类型统计的失败次数里，属于基础设施错误的部分。"""
    return sum(n for name, n in error_types.items() if name not in REQUEST_REJECTED_ERRORS)


def check_llm_health() -> None:
    """累计失败达到上限就抛 EvalAborted；在每道题 / 每次试验开始前调用。"""
    from core.llm_gate import current_llm_gate

    errors = current_llm_gate().stats()["call_errors"]
    if sum(errors.values()) >= ABORT_AFTER_LLM_ERRORS:
        raise EvalAborted(f"LLM 调用已失败 {sum(errors.values())} 次 {errors}")
