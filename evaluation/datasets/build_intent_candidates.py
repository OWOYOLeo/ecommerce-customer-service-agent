"""
从淘宝电商对话语料（E-commerce Dialogue Corpus，COLING 2018）抽取买家原话，作为意图评测集的改写素材。

语料格式：每行 “label \\t 上下文各轮（\\t 分隔）\\t 候选回复”，文本已分词（空格分隔）。
会话从买家开始、买家与客服交替，因此取上下文中的第 1、3、5… 轮作为买家原话。

输出 data/eval/raw/intent_candidates.jsonl（不进 git）：
  {"source_id": "train:行号#轮次", "text": 去掉分词空格的原话, "bucket": 关键词粗分桶}
关键词分桶只是为了方便挑选素材，不是标签；标签在改写后按标注规范人工确定。

用法：.venv/bin/python -m evaluation.datasets.build_intent_candidates --per-bucket 60
"""
import argparse
import json
import pathlib
import random
import re
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
ZIP_PATH = ROOT / "data" / "eval" / "raw" / "E-commerce dataset.zip"
OUT_PATH = ROOT / "data" / "eval" / "raw" / "intent_candidates.jsonl"

BUCKETS = {
    "human_handoff": r"人工|真人|转接",
    "refund": r"退款|退货|退钱|退掉|退回",
    "invoice": r"发票|开票|抬头",
    "payment": r"付款|支付|扣款|扣了|付不了|付了钱|多付|货款",
    "logistics": r"快递|物流|发货|到货|几天到|单号|顺丰|圆通|中通|韵达|申通|送到",
    "order": r"订单|拍下|拍了|下单|付款了|改地址|地址",
    "complaint": r"太差|垃圾|太慢|骗|失望|生气|不满|怎么回事|什么情况",
    "feedback": r"好评|满意|谢谢|不错|好吃|喜欢|赞",
    "greeting": r"^(在吗|你好|您好|亲|hi|hello)",
    "request": r"帮我|麻烦|改一下|修改|备注|取消|能不能|可以.*吗",
    "account": r"账号|手机号|会员|积分|登录|密码",
    "query": r"有没有|多少钱|怎么|什么|几|吗",
}


def detokenize(text: str) -> str:
    """去掉分词空格：汉字之间的空格删除，英文或数字之间保留一个空格。"""
    text = re.sub(r"\s+", " ", text.strip())
    return re.sub(r"(?<=[^A-Za-z0-9]) | (?=[^A-Za-z0-9])", "", text)


def customer_utterances():
    with zipfile.ZipFile(ZIP_PATH) as archive:
        for split in ("train", "dev", "test"):
            with archive.open(f"E-commerce dataset/{split}.txt") as handle:
                for line_no, raw in enumerate(handle):
                    fields = raw.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                    if len(fields) < 3 or fields[0] != "1":
                        continue
                    for turn in range(0, len(fields) - 2, 2):  # 上下文 = fields[1:-1]，买家在偶数下标
                        yield f"{split}:{line_no}#{turn}", detokenize(fields[1 + turn])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-bucket", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20260930)
    args = parser.parse_args()

    seen, pools = set(), {name: [] for name in BUCKETS}
    for source_id, text in customer_utterances():
        if not 4 <= len(text) <= 60 or text in seen or re.fullmatch(r"[\d\W_]+", text):
            continue
        seen.add(text)
        for name, pattern in BUCKETS.items():
            if re.search(pattern, text, re.I):
                pools[name].append({"source_id": source_id, "text": text, "bucket": name})
                break

    rng = random.Random(args.seed)
    rows = []
    for name, pool in pools.items():
        rows.extend(rng.sample(pool, min(args.per_bucket, len(pool))))
    OUT_PATH.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"去重后买家原话 {len(seen)} 条；各桶可选数量：", {k: len(v) for k, v in pools.items()})
    print(f"已抽样 {len(rows)} 条 → {OUT_PATH}")


if __name__ == "__main__":
    main()
