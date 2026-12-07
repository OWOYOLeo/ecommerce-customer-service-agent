"""
Commerce Support Agent 压测：逐级增加同时在线的虚拟用户，校准全局 LLM 并发上限。

每个虚拟用户是一个独立账号，按真实节奏聊天：多轮对话、每条消息之间停顿（默认 10~30 秒）。
每一档记录吞吐、延迟分位数、503/429 比例，以及服务端 /monitor 里 LLM 闸门的数据：
调用耗时、排队时间、名额占用率、服务商返回的错误状态码、token 用量和费用。

读结果：
  - 服务商从不报错、LLM 单次耗时稳定，但请求在排队或出现 503：瓶颈是我们自己设的上限，可以调高
  - 服务商开始返回 429 / 5xx，或单次耗时明显变长：到了上游天花板，取此时并发的七八折作为上限
  - 用 COMMERCEAGENT_LLM_MAX_CONCURRENCY 换几个上限（比如 4、8、16）各跑一轮，就能看出拐点

费用按服务商返回的 token 用量实时计算，达到预算的 90% 就停止发新请求。
价格：DeepSeek Anthropic 兼容接口把不认识的模型名（例如 deepseek-chat）映射到 deepseek-flash
（DeepSeek-V4.1-Flash），下面按 Flash 价格计算（元 / 百万 tokens，2026-09-30 查询自
https://api-docs.deepseek.com/zh-cn/quick_start/pricing）。input_tokens 按缓存未命中计价，
如果服务商把缓存命中也计入 input_tokens，这里的估算会偏高，不会偏低。

用法（在 Commerce Support Agent/ 目录下，服务已启动）：
  .venv/bin/python scripts/loadtest.py
  .venv/bin/python scripts/loadtest.py --stages 10,30,60 --stage-seconds 60 --budget-cny 5
报告写到 data/loadtest/ 下（Markdown + 原始 JSON）。管理员账号从 .env 读取，用于读取 /monitor。
"""
import argparse
import asyncio
import json
import random
import secrets
import signal
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
BEIJING = timezone(timedelta(hours=8))
STOP_RATIO = 0.9  # 花到预算的 90% 就停止发新请求，给在途请求和后台任务留余量

PRICES = {
    "offpeak": {"input": 1.0, "cache_read": 0.02, "output": 4.0},
    "peak": {"input": 2.0, "cache_read": 0.04, "output": 8.0},
}

# 真实客服场景的多轮对话；{order} / {amount} 每次随机，避免命中意图识别缓存
SCENARIOS = [
    ["我的订单 {order} 三天了还没发货，能帮我看看吗？", "下单时间是前天晚上，用的微信支付", "那大概什么时候能发出？"],
    ["我想申请退款，订单号 {order}，尺码买错了", "商品还没拆封，退款多久能到账？"],
    ["登录的时候一直提示错误码 401，怎么办？", "密码已经重置过了，还是不行"],
    ["发票怎么开？订单号 {order}", "我需要增值税专用发票，要提供哪些信息？"],
    ["这个月会员费被扣了两次，每次 {amount} 元", "我只订阅了一个月，多扣的钱能退吗？"],
    ["App 一打开就闪退，iPhone 15，系统是最新的", "卸载重装也试过了"],
    ["会员积分在哪里查看？", "积分可以抵现金吗？"],
    ["你好", "偏远地区能配送吗？运费怎么算？"],
]


def pricing_tier(now: datetime) -> str:
    """北京时间周一至周五 9:00-12:00、14:00-18:00 为高峰时段，其余为空闲时段。"""
    if now.weekday() >= 5:
        return "offpeak"
    return "peak" if 9 <= now.hour < 12 or 14 <= now.hour < 18 else "offpeak"


def token_cost(tokens: Dict[str, int], tier: str) -> float:
    price = PRICES[tier]
    return sum(tokens.get(kind, 0) * price[kind] for kind in price) / 1_000_000


def diff_counts(after: Dict[str, int], before: Dict[str, int]) -> Dict[str, int]:
    keys = set(after) | set(before)
    return {k: after.get(k, 0) - before.get(k, 0) for k in keys if after.get(k, 0) != before.get(k, 0)}


def percentile(values: List[float], pct: int) -> Optional[float]:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[pct - 1]


@dataclass
class Record:
    stage: int
    user: int
    status: int          # HTTP 状态码；0 表示网络错误
    latency_s: float
    started_s: float     # 相对压测开始的秒数
    detail: str = ""


@dataclass
class Run:
    args: argparse.Namespace
    client: httpx.AsyncClient
    admin_headers: Dict[str, str]
    started: float = field(default_factory=time.monotonic)
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    stop_reason: str = ""
    records: List[Record] = field(default_factory=list)
    samples: List[Dict[str, Any]] = field(default_factory=list)
    cost_cny: float = 0.0
    sent: int = 0
    stage: int = 0
    done: bool = False

    def halt(self, reason: str) -> None:
        if not self.stop.is_set():
            self.stop_reason = reason
            print(f"\n>>> 停止发新请求：{reason}")
            self.stop.set()

    async def gate(self) -> Dict[str, Any]:
        resp = await self.client.get(f"{self.args.base_url}/monitor", headers=self.admin_headers)
        resp.raise_for_status()
        gate = resp.json().get("llm_gate")
        if gate is None:
            raise SystemExit("/monitor 里没有 llm_gate 数据：服务端版本太旧，请先重建后端")
        return gate


async def login(client: httpx.AsyncClient, base_url: str, username: str, password: str) -> Dict[str, str]:
    resp = await client.post(f"{base_url}/auth/login", json={"username": username, "password": password})
    resp.raise_for_status()
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


async def register_users(run: Run, count: int) -> List[Dict[str, str]]:
    """每个虚拟用户一个新账号，密码只在内存里，用完即弃。"""
    tag = secrets.token_hex(2)

    async def one(i: int) -> Dict[str, str]:
        resp = await run.client.post(
            f"{run.args.base_url}/auth/register",
            json={"username": f"lt{tag}_{i:03d}", "password": secrets.token_urlsafe(12)},
        )
        resp.raise_for_status()
        return {"Authorization": f"Bearer {resp.json()['access_token']}"}

    headers: List[Dict[str, str]] = []
    for batch_start in range(0, count, 10):
        batch = range(batch_start, min(batch_start + 10, count))
        headers.extend(await asyncio.gather(*[one(i) for i in batch]))
    print(f"已注册 {count} 个压测账号（前缀 lt{tag}_）")
    return headers


async def virtual_user(run: Run, idx: int, headers: Dict[str, str], deadline: float, rng: random.Random) -> None:
    args = run.args
    await asyncio.sleep(rng.uniform(0, args.think_max))  # 错开起步，避免所有人同一秒发第一条
    while time.monotonic() < deadline and not run.stop.is_set():
        conv_id = f"lt-{idx}-{secrets.token_hex(4)}"
        fill = {"order": f"EM{rng.randint(10**7, 10**8 - 1)}", "amount": rng.choice([19, 39, 68, 128, 299])}
        for turn in rng.choice(SCENARIOS):
            if time.monotonic() >= deadline or run.stop.is_set():
                return
            if run.sent >= args.max_requests:
                run.halt(f"达到请求数上限 {args.max_requests}")
                return
            run.sent += 1
            started = time.monotonic()
            try:
                resp = await run.client.post(
                    f"{args.base_url}/chat",
                    headers=headers,
                    json={"message": turn.format(**fill), "conv_id": conv_id},
                )
                status, detail = resp.status_code, ("" if resp.status_code == 200 else resp.text[:200])
            except httpx.HTTPError as ex:
                status, detail = 0, type(ex).__name__
            run.records.append(Record(
                stage=run.stage,
                user=idx,
                status=status,
                latency_s=time.monotonic() - started,
                started_s=started - run.started,
                detail=detail,
            ))
            think = rng.uniform(args.think_min, args.think_max)
            await asyncio.sleep(min(think, max(0.0, deadline - time.monotonic())))


async def sample_monitor(run: Run) -> None:
    """每 2 秒读一次闸门：按当时的时段价格累计费用，记录名额占用和排队情况。"""
    prev = await run.gate()
    while not run.done:
        await asyncio.sleep(2)
        try:
            cur = await run.gate()
        except httpx.HTTPError:
            continue
        tier = run.args.pricing if run.args.pricing != "auto" else pricing_tier(datetime.now(BEIJING))
        run.cost_cny += token_cost(diff_counts(cur["tokens"], prev["tokens"]), tier)
        run.samples.append({
            "t": round(time.monotonic() - run.started, 1),
            "stage": run.stage,
            "in_flight": cur["in_flight"],
            "background_in_flight": cur["background_in_flight"],
            "waiting": cur["waiting"],
            "cost_cny": round(run.cost_cny, 4),
        })
        prev = cur
        if run.cost_cny >= run.args.budget_cny * STOP_RATIO:
            run.halt(f"费用达到预算的 {STOP_RATIO:.0%}（{run.cost_cny:.2f} / {run.args.budget_cny:.2f} 元）")


def summarize_stage(run: Run, users: int, elapsed: float, before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    records = [r for r in run.records if r.stage == users]
    ok = [r.latency_s for r in records if r.status == 200]
    counts: Dict[str, int] = {}
    for r in records:
        counts[str(r.status)] = counts.get(str(r.status), 0) + 1
    total = len(records)
    calls = after["calls"] - before["calls"]
    acquired = after["acquired"] - before["acquired"]
    call_seconds = after["total_call_seconds"] - before["total_call_seconds"]
    tier = run.args.pricing if run.args.pricing != "auto" else pricing_tier(datetime.now(BEIJING))
    stage_samples = [s for s in run.samples if s["stage"] == users]
    busy_rate = counts.get("503", 0) / total if total else 0.0
    upstream = diff_counts(after["upstream_http_errors"], before["upstream_http_errors"])
    avg_wait = (after["total_wait_seconds"] - before["total_wait_seconds"]) / acquired if acquired else 0.0

    if busy_rate >= 0.01 or upstream:
        verdict = "过载"
    elif avg_wait >= 1.0:
        verdict = "排队"
    else:
        verdict = "正常"

    return {
        "users": users,
        "elapsed_s": round(elapsed, 1),
        "requests": total,
        "status_counts": counts,
        "ok": len(ok),
        "busy_503_rate": round(busy_rate, 4),
        "rate_limited_429": counts.get("429", 0),
        "throughput_ok_per_min": round(len(ok) / elapsed * 60, 1) if elapsed else 0.0,
        "latency_p50_s": percentile(ok, 50),
        "latency_p95_s": percentile(ok, 95),
        "latency_p99_s": percentile(ok, 99),
        "llm_calls": calls,
        "llm_avg_call_s": round(call_seconds / calls, 2) if calls else 0.0,
        "llm_avg_wait_s": round(avg_wait, 2),
        # 利特尔法则：平均同时在跑的调用数 = 调用总耗时 / 时长
        "llm_utilization": round(call_seconds / elapsed / after["max_concurrency"], 3) if elapsed else 0.0,
        "peak_in_flight": max((s["in_flight"] for s in stage_samples), default=0),
        "peak_waiting": max((s["waiting"] for s in stage_samples), default=0),
        "gate_rejected": after["rejected"] - before["rejected"],
        "upstream_http_errors": upstream,
        "call_errors": diff_counts(after["call_errors"], before["call_errors"]),
        "tokens": diff_counts(after["tokens"], before["tokens"]),
        "cost_cny": round(token_cost(diff_counts(after["tokens"], before["tokens"]), tier), 3),
        "verdict": verdict,
    }


def fmt(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.1f}"


def render_report(meta: Dict[str, Any], stages: List[Dict[str, Any]]) -> str:
    lines = [
        f"# Commerce Support Agent 压测报告 {meta['started_at']}",
        "",
        f"- 服务：{meta['base_url']}，模型配置 `{meta['model']}`（DeepSeek 映射到 deepseek-flash / DeepSeek-V4.1-Flash）",
        f"- LLM 并发上限 {meta['max_concurrency']}，前台预留 {meta['foreground_reserve']}，排队上限 {meta['queue_wait_limit_seconds']:g} 秒",
        f"- 虚拟用户每条消息间隔 {meta['think']} 秒，每档 {meta['stage_seconds']} 秒；价格时段 {meta['pricing']}",
        f"- 共发出 {meta['requests']} 个请求，费用 {meta['cost_cny']:.2f} 元（预算 {meta['budget_cny']:.2f} 元）；{meta['stop_reason'] or '按计划跑完'}",
        "",
        "| 在线用户 | 请求 | 成功/分钟 | P50 | P95 | P99 | 503 率 | LLM 单次耗时 | 平均排队 | 名额占用率 | 峰值在跑/排队 | 上游错误 | 费用(元) | 判断 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for s in stages:
        upstream = ", ".join(f"{k}×{v}" for k, v in s["upstream_http_errors"].items()) or "无"
        lines.append(
            f"| {s['users']} | {s['requests']} | {s['throughput_ok_per_min']:.1f} | {fmt(s['latency_p50_s'])}s | "
            f"{fmt(s['latency_p95_s'])}s | {fmt(s['latency_p99_s'])}s | {s['busy_503_rate']:.1%} | "
            f"{s['llm_avg_call_s']:.2f}s | {s['llm_avg_wait_s']:.2f}s | {s['llm_utilization']:.0%} | "
            f"{s['peak_in_flight']}/{s['peak_waiting']} | {upstream} | {s['cost_cny']:.3f} | {s['verdict']} |"
        )

    stable = [s for s in stages if s["verdict"] != "过载" and s["latency_p95_s"] is not None
              and s["latency_p95_s"] <= meta["p95_limit"]]
    lines += ["", "## 结论", ""]
    if stable:
        best = max(stable, key=lambda s: s["users"])
        lines.append(
            f"在单实例、LLM 并发上限 {meta['max_concurrency']} 的配置下，稳定支撑 {best['users']} 个同时在线用户"
            f"（每人每 {meta['think']} 秒发一条消息），每分钟完成 {best['throughput_ok_per_min']:.0f} 次对话，"
            f"P95 延迟 {best['latency_p95_s']:.1f} 秒，503 率 {best['busy_503_rate']:.1%}。"
        )
    else:
        lines.append(f"没有一档同时满足“不过载且 P95 ≤ {meta['p95_limit']:g} 秒”，可以从更少的用户数开始测。")

    upstream_total = sum(sum(s["upstream_http_errors"].values()) for s in stages)
    top = stages[-1] if stages else None
    if top:
        lines += ["", "## 怎么调上限", ""]
        if upstream_total == 0 and (top["verdict"] != "正常"):
            lines.append("服务商全程没有返回错误，排队或 503 来自我们自己设的上限：可以调高 COMMERCEAGENT_LLM_MAX_CONCURRENCY 再测一轮。")
        elif upstream_total > 0:
            lines.append("出现了服务商错误状态码，说明接近上游天花板：上限应取出错前那一档的平均在跑数再打七八折。")
        else:
            lines.append("最高一档仍然正常，还没压到瓶颈：可以增加在线用户数继续测。")
        base = stages[0]["llm_avg_call_s"]
        if base and top["llm_avg_call_s"] > base * 1.5:
            lines.append(f"LLM 单次耗时从 {base:.2f}s 升到 {top['llm_avg_call_s']:.2f}s，上游在变慢。")
    return "\n".join(lines) + "\n"


async def main(args: argparse.Namespace) -> None:
    env = dotenv_values(ROOT / ".env")
    host = urlparse(args.base_url).hostname or ""
    stages = [int(x) for x in args.stages.split(",") if x.strip()]
    limits = httpx.Limits(max_connections=max(stages) + 20, max_keepalive_connections=max(stages) + 20)
    started_at = datetime.now(BEIJING)

    async with httpx.AsyncClient(
        timeout=180, limits=limits, trust_env=host not in {"localhost", "127.0.0.1"}
    ) as client:
        admin = await login(client, args.base_url, env["COMMERCEAGENT_ADMIN_USERNAME"], env["COMMERCEAGENT_ADMIN_PASSWORD"])
        run = Run(args=args, client=client, admin_headers=admin)
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGINT, run.halt, "手动中断（Ctrl-C）")

        health = (await client.get(f"{args.base_url}/health")).json()
        model = next(iter(health.get("agents", {}).values()), {}).get("model", "?")
        gate0 = await run.gate()
        users = await register_users(run, max(stages))
        print(f"LLM 并发上限 {gate0['max_concurrency']}，档位 {stages}，每档 {args.stage_seconds} 秒，预算 {args.budget_cny} 元\n")

        sampler = asyncio.create_task(sample_monitor(run))
        summaries: List[Dict[str, Any]] = []
        try:
            for n in stages:
                if run.stop.is_set():
                    break
                run.stage = n
                before = await run.gate()
                t0 = time.monotonic()
                deadline = t0 + args.stage_seconds
                await asyncio.gather(*[
                    virtual_user(run, i, users[i], deadline, random.Random(f"{n}-{i}"))
                    for i in range(n)
                ])
                summary = summarize_stage(run, n, time.monotonic() - t0, before, await run.gate())
                summaries.append(summary)
                print(
                    f"[{n:>3} 用户] 请求 {summary['requests']:>4}  成功/分钟 {summary['throughput_ok_per_min']:>6.1f}  "
                    f"P95 {fmt(summary['latency_p95_s'])}s  503 {summary['busy_503_rate']:.1%}  "
                    f"排队 {summary['llm_avg_wait_s']:.2f}s  占用 {summary['llm_utilization']:.0%}  "
                    f"累计 {run.cost_cny:.2f} 元  → {summary['verdict']}"
                )
        finally:
            run.done = True
            await sampler

    meta = {
        "started_at": started_at.strftime("%Y-%m-%d %H:%M"),
        "base_url": args.base_url,
        "model": model,
        "max_concurrency": gate0["max_concurrency"],
        "foreground_reserve": gate0["foreground_reserve"],
        "queue_wait_limit_seconds": gate0["queue_wait_limit_seconds"],
        "think": f"{args.think_min:g}~{args.think_max:g}",
        "stage_seconds": args.stage_seconds,
        "pricing": args.pricing if args.pricing != "auto" else f"自动（开始时为{'高峰' if pricing_tier(started_at) == 'peak' else '空闲'}）",
        "requests": run.sent,
        "cost_cny": run.cost_cny,
        "budget_cny": args.budget_cny,
        "stop_reason": run.stop_reason,
        "p95_limit": args.p95_limit,
    }
    report = render_report(meta, summaries)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"loadtest_{started_at.strftime('%Y%m%d_%H%M%S')}"
    (out_dir / f"{stem}.md").write_text(report, encoding="utf-8")
    (out_dir / f"{stem}.json").write_text(json.dumps({
        "meta": meta,
        "stages": summaries,
        "samples": run.samples,
        "records": [asdict(r) for r in run.records],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + report)
    print(f"报告：{out_dir / (stem + '.md')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Commerce Support Agent 分档压测，校准 LLM 并发上限")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--stages", default="5,10,20,40,60", help="每档同时在线的虚拟用户数，逗号分隔")
    parser.add_argument("--stage-seconds", type=float, default=90, help="每档持续秒数")
    parser.add_argument("--think-min", type=float, default=10, help="两条消息之间最少停顿秒数")
    parser.add_argument("--think-max", type=float, default=30, help="两条消息之间最多停顿秒数")
    parser.add_argument("--budget-cny", type=float, default=10, help="本轮费用预算（元），花到 90%% 停止发新请求")
    parser.add_argument("--max-requests", type=int, default=3000, help="本轮最多发出的 /chat 请求数")
    parser.add_argument("--pricing", choices=["auto", "peak", "offpeak"], default="auto", help="价格时段，auto 按北京时间判断")
    parser.add_argument("--p95-limit", type=float, default=15, help="结论里“稳定”要求的 P95 上限（秒）")
    parser.add_argument("--output-dir", default=str(ROOT / "data" / "loadtest"))
    return parser.parse_args()


if __name__ == "__main__":
    try:
        asyncio.run(main(parse_args()))
    except KeyboardInterrupt:
        sys.exit(130)
