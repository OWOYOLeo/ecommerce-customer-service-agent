"""
亮点：端到端意图识别

三路融合策略：
  1. LLM 语义理解（权重 70%）—— 主力，理解复杂语义和上下文
  2. Embedding 向量相似度（权重 20%）—— 快速匹配常见表达
  3. 关键词模式匹配（权重 10%）—— 零延迟兜底

三路结果通过加权投票合并，置信度低于阈值时降级为 OTHER。
LLM 和 Embedding 并行调用，不串行等待。
"""
import asyncio
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from core.llm_gate import create_llm_client
from core.llm_utils import extract_text_content

logger = logging.getLogger(__name__)


class IntentCategory(Enum):
    QUERY      = "query"       # 查询信息
    COMPLAINT  = "complaint"   # 投诉不满
    REQUEST    = "request"     # 请求操作
    GREETING   = "greeting"    # 问候
    ESCALATION = "escalation"  # 要求升级/转人工
    TECHNICAL  = "technical"   # 技术问题
    BILLING    = "billing"     # 账单/退款
    ACCOUNT    = "account"     # 账户管理
    FEEDBACK   = "feedback"    # 正面反馈
    ORDER_STATUS = "order_status"        # 订单状态
    LOGISTICS = "logistics"              # 物流配送
    REFUND = "refund"                    # 退款/退货
    INVOICE = "invoice"                  # 发票
    PAYMENT_ISSUE = "payment_issue"      # 支付/扣款异常
    ACCOUNT_SECURITY = "account_security" # 账户安全
    TECHNICAL_LOGIN = "technical_login"  # 登录认证故障
    TECHNICAL_CRASH = "technical_crash"  # 崩溃/错误码
    HUMAN_HANDOFF = "human_handoff"      # 转人工
    OTHER      = "other"


class UrgencyLevel(Enum):
    LOW      = 1
    MEDIUM   = 2
    HIGH     = 3
    CRITICAL = 4


@dataclass
class IntentResult:
    intent:     IntentCategory
    confidence: float
    urgency:    UrgencyLevel
    intent_group: str
    entities:   Dict[str, List[str]]   # 从消息中提取的实体
    reasoning:  str
    latency_ms: float
    source_scores: Dict[str, float] = field(default_factory=dict)
    # 三路各自的预测（llm / embedding / pattern），用于评测消融；llm_failed 表示 LLM 调用或解析失败
    source_intents: Dict[str, str] = field(default_factory=dict)
    llm_failed: bool = False


# ── Few-shot 模板（同时用于 LLM 示例和 Embedding 匹配）────────────────────────
# 每条模板的标签必须符合 evaluation/datasets/intent_labeling_guide.md，否则会把错误的边界教给模型；
# 模板不能照抄评测集句子（build_intent_dataset 会检查相似度）。
_TEMPLATES: Dict[IntentCategory, List[str]] = {
    IntentCategory.QUERY:      ["这两个型号有什么不同？", "积分能抵扣多少钱？", "店里的东西支持七天无理由吗？"],
    IntentCategory.COMPLAINT:  ["等了这么久都没人回，太失望了", "你们这服务也太差了", "每次买都出问题，真无语"],
    IntentCategory.REQUEST:    ["麻烦帮我把收货地址改一下", "帮我备注一下发顺丰", "订单能帮我取消吗"],
    IntentCategory.GREETING:   ["你好", "在吗？", "早上好"],
    IntentCategory.ESCALATION: ["我要投诉你们", "让你们主管来处理", "再不解决我就去平台投诉"],
    IntentCategory.TECHNICAL:  ["商品详情图片显示不出来", "购物车按钮点了没反应", "订单列表刷新不出来"],
    IntentCategory.BILLING:    ["为什么还收了运费？", "账单里这笔费用是什么？", "会员自动续费扣了多少？"],
    IntentCategory.ACCOUNT:    ["换了手机号怎么改绑？", "怎么修改邮箱？", "我的会员等级在哪看？"],
    IntentCategory.FEEDBACK:   ["东西很好，下次还来", "谢谢你的耐心解答", "已经给了五星好评"],
    IntentCategory.ORDER_STATUS: ["我的订单发货了吗？", "拍了三天了怎么还没发？", "能不能尽快帮我发货？"],
    IntentCategory.LOGISTICS: ["快递到哪了？", "物流好几天没更新了", "一般几天能送到？"],
    IntentCategory.REFUND: ["我要申请退款", "退货退款怎么处理？", "退款多久到账？"],
    IntentCategory.INVOICE: ["帮我开发票", "发票抬头怎么改？", "电子发票在哪里？"],
    IntentCategory.PAYMENT_ISSUE: ["为什么重复扣款？", "支付失败怎么办？", "这个月多扣了钱"],
    IntentCategory.ACCOUNT_SECURITY: ["账户被盗了", "发现异常登录", "我要重置密码"],
    IntentCategory.TECHNICAL_LOGIN: ["登录一直报401", "验证码收不到", "无法登录账号"],
    IntentCategory.TECHNICAL_CRASH: ["应用一直崩溃", "页面报500错误", "系统闪退"],
    IntentCategory.HUMAN_HANDOFF: ["转人工客服", "我要找人工", "别让机器人回答，我要真人"],
    IntentCategory.OTHER: ["推荐一只能涨的股票", "今晚的球赛谁会赢？", "帮我翻译一段英文"],
}

# 各意图的定义和边界，与标注规范一致；只有类名时模型分不清 order_status / logistics、
# complaint / escalation 这类相近意图。
_INTENT_GUIDE = """意图定义：
- query：一般信息咨询（商品区别、活动规则、店铺政策），不涉及"我的"具体订单或账户
- order_status：某个订单的处理进度，还没发出：是否发货、何时发货、催发货
- logistics：已经发出后的运输配送：快递公司、运到哪、几天到、物流不更新、派送签收
- request：请客服执行操作：改地址、改备注、换货、取消订单、议价、指定快递（退款退货归 refund，开发票归 invoice）
- complaint：表达不满或抱怨，但没有要求投诉、找上级
- escalation：明确要投诉、找主管或负责人、威胁向平台投诉或曝光
- human_handoff：明确要求人工或真人客服
- greeting：纯问候或确认有没有人在，不含业务内容
- feedback：表扬、致谢、正面评价
- billing：费用账单：运费、价格或优惠没减、会员续费扣费、账单明细（退款、发票、支付异常除外）
- refund：退款退货：申请、进度、到账时间、流程
- invoice：发票：开票、抬头税号、专票、补开寄送
- payment_issue：支付或扣款异常：付款失败、付了显示未付款、重复扣款、多扣钱
- account：账户资料和设置：换绑手机、改邮箱、注销、查自己的会员或积分
- account_security：账户安全：被盗、异常登录、修改或重置密码、两步验证
- technical：一般技术问题：页面打不开、功能不能用、加载失败（登录故障和闪退、错误码除外）
- technical_login：登录认证故障：登不上、401、收不到验证码、反复要求重新登录
- technical_crash：崩溃、闪退、5xx 等报错
- other：与购物和平台服务无关（闲聊、百科、写作、投资、医疗法律等）、商家推销或合作、刷单广告、看不懂的内容

判断规则：
1. 看用户想要什么，不看出现了什么词。
2. 有细粒度意图时不用宽泛意图。
3. 一句话有多个诉求时按优先级取主意图：human_handoff > escalation > account_security > payment_issue > refund > invoice > 技术类 > order_status / logistics > 其它。
4. 问候加业务问题，按业务问题判断。"""

_SPECIFIC_INTENTS = {
    IntentCategory.ORDER_STATUS,
    IntentCategory.LOGISTICS,
    IntentCategory.REFUND,
    IntentCategory.INVOICE,
    IntentCategory.PAYMENT_ISSUE,
    IntentCategory.ACCOUNT_SECURITY,
    IntentCategory.TECHNICAL_LOGIN,
    IntentCategory.TECHNICAL_CRASH,
    IntentCategory.HUMAN_HANDOFF,
}

_GENERIC_INTENTS = {
    IntentCategory.QUERY,
    IntentCategory.BILLING,
    IntentCategory.TECHNICAL,
    IntentCategory.ACCOUNT,
    IntentCategory.ESCALATION,
}

# 复合诉求的优先级（与标注规范一致，数字越大越优先）。关键词细化只能改成同级或更高优先级的意图：
# “我要投诉这个快递员”是投诉，不能因为出现“快递”被细化成 logistics。
_PRIORITY: Dict[IntentCategory, int] = {
    IntentCategory.HUMAN_HANDOFF: 9,
    IntentCategory.ESCALATION: 8,
    IntentCategory.ACCOUNT_SECURITY: 7,
    IntentCategory.PAYMENT_ISSUE: 6,
    IntentCategory.REFUND: 5,
    IntentCategory.INVOICE: 4,
    IntentCategory.TECHNICAL: 3,
    IntentCategory.TECHNICAL_LOGIN: 3,
    IntentCategory.TECHNICAL_CRASH: 3,
    IntentCategory.ORDER_STATUS: 2,
    IntentCategory.LOGISTICS: 2,
}

_INTENT_GROUPS: Dict[IntentCategory, IntentCategory] = {
    IntentCategory.ORDER_STATUS: IntentCategory.QUERY,
    IntentCategory.LOGISTICS: IntentCategory.QUERY,
    IntentCategory.REFUND: IntentCategory.BILLING,
    IntentCategory.INVOICE: IntentCategory.BILLING,
    IntentCategory.PAYMENT_ISSUE: IntentCategory.BILLING,
    IntentCategory.ACCOUNT_SECURITY: IntentCategory.ACCOUNT,
    IntentCategory.TECHNICAL_LOGIN: IntentCategory.TECHNICAL,
    IntentCategory.TECHNICAL_CRASH: IntentCategory.TECHNICAL,
    IntentCategory.HUMAN_HANDOFF: IntentCategory.ESCALATION,
}

# 紧急关键词。紧急度反映风险而不是语气：“立刻/紧急/asap”只是催促，归为 HIGH；
# CRITICAL 会让编排器直接转人工、不再回答，只留给账号被盗、数据丢失这类高风险信号。
_URGENCY_KEYWORDS = {
    UrgencyLevel.CRITICAL: ["被盗", "盗刷", "盗号", "数据丢失", "大面积", "起诉"],
    UrgencyLevel.HIGH:     ["紧急", "emergency", "urgent", "asap", "立刻", "今天", "马上", "尽快", "hurry", "now"],
    UrgencyLevel.MEDIUM:   ["这周", "soon", "快点"],
}

_AMOUNT_RE = re.compile(r"(?:¥|￥)\s*\d+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?\s*(?:元|块|rmb|cny|usd|美元)", re.I)
# 错误码必须紧挨着上下文词出现（“报401”“HTTP 500”“500错误”）。裸的三位数可能是金额、
# 数量或订单号的一部分，不当作错误码；中文紧挨数字时 \b 不生效，所以不用 \b 判断边界。
_ERROR_CODE_RES = (
    re.compile(r"(?:error|(?:status\s*)?code|错误码|错误|状态码|http|报错|报)\s*[:：#]?\s*([45]\d{2})(?!\d)", re.I),
    re.compile(r"(?<![0-9A-Za-z])([45]\d{2})\s*(?:错误|报错|error|异常|unauthorized|forbidden|not\s*found)", re.I),
)
# 401/403 属于登录认证类故障，其余 4xx/5xx 归为报错类故障。
_AUTH_ERROR_CODES = {"401", "403"}


def _cosine(a: List[float], b: List[float]) -> float:
    """纯 Python 余弦相似度，不依赖 numpy。"""
    dot = sum(x * y for x, y in zip(a, b))
    na  = sum(x * x for x in a) ** 0.5
    nb  = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


class IntentRecognizer:
    """
    端到端意图识别器。

    初始化时不加载任何本地模型，所有 AI 能力通过 Anthropic API 调用。
    模板 Embedding 在首次请求时懒加载并缓存，后续复用。
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        confidence_threshold: float = 0.5,
    ):
        self.client    = create_llm_client(api_key, base_url)
        self.model     = model
        self.threshold = confidence_threshold
        # 本地字符 n-gram 向量始终可用；如果未来客户端暴露 embeddings 资源，
        # _embed_text 会优先尝试远端向量，否则自动回退本地向量。
        self._embedding_enabled = True

        self._tpl_embeddings: Dict[IntentCategory, List[List[float]]] = {}
        self._cache: Dict[str, IntentResult] = {}
        self.cache_hits   = 0
        self.cache_misses = 0

    # ── 公开接口 ──────────────────────────────────────────────────────────────

    async def recognize(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> IntentResult:
        """
        识别用户意图。

        history 格式：[{"role": "user"/"assistant", "content": "..."}]
        """
        key = self._cache_key(message, history)
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        self.cache_misses += 1

        t0 = time.monotonic()

        # LLM 和 Embedding 并行（Embedding 不可用时跳过）
        llm_task = asyncio.create_task(self._llm_recognize(message, history))
        emb_task = asyncio.create_task(self._embedding_recognize(message)) if self._embedding_enabled else None
        pat      = self._pattern_recognize(message)

        if emb_task:
            llm, emb = await asyncio.gather(llm_task, emb_task)
        else:
            llm = await llm_task
            emb = {"intent": IntentCategory.OTHER, "confidence": 0.0}

        intent, confidence, source_scores = self._vote(llm, emb, pat)
        entities = self._extract_entities(message)
        urgency  = self._urgency(message, intent)

        result = IntentResult(
            intent=intent,
            confidence=confidence,
            urgency=urgency,
            intent_group=self._intent_group(intent),
            entities=entities,
            reasoning=llm.get("reasoning", ""),
            latency_ms=(time.monotonic() - t0) * 1000,
            source_scores=source_scores,
            source_intents={
                "llm": llm.get("intent", IntentCategory.OTHER).value,
                "embedding": emb.get("intent", IntentCategory.OTHER).value,
                "pattern": pat.get("intent", IntentCategory.OTHER).value,
            },
            llm_failed=bool(llm.get("failed")),
        )

        # LRU 缓存
        if len(self._cache) >= 1000:
            for k in list(self._cache)[:500]:
                del self._cache[k]
        self._cache[key] = result
        return result

    def learn(self, message: str, correct: IntentCategory) -> None:
        """在线学习：将纠正样本加入模板，清除对应 Embedding 缓存。"""
        tpls = _TEMPLATES.setdefault(correct, [])
        if message not in tpls:
            tpls.append(message)
            self._tpl_embeddings.pop(correct, None)  # 下次重新计算
            self._cache.clear()  # 模板更新后旧缓存可能对应过时结果
            logger.info(f"学习新样本 → {correct.value}: {message[:40]}")

    # ── 三路识别策略 ──────────────────────────────────────────────────────────

    async def _llm_recognize(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]],
    ) -> Dict[str, Any]:
        """策略 1：LLM 语义理解（Few-shot + 上下文）。"""
        message = self._clean_text(message)
        # 构建 Few-shot 示例
        examples = "\n".join(
            f'  消息: "{t}" → 意图: {cat.value}'
            for cat, tpls in _TEMPLATES.items()
            for t in tpls[:2]  # 每类取 2 条，控制 prompt 长度
        )
        # 最近 3 轮对话上下文
        ctx = ""
        if history:
            ctx = "\n最近对话:\n" + "\n".join(
                f"  {self._clean_text(m.get('role', 'user'))}: {self._clean_text(m.get('content', ''))}"
                for m in history[-3:]
            )

        prompt = f"""你是电商客服的意图分类器。判断用户消息的主要诉求，返回 JSON。

{_INTENT_GUIDE}

示例:
{examples}
{ctx}
用户消息: "{message}"

返回格式（仅 JSON，不要其他文字）:
{{"intent": "<意图值>", "confidence": <0-1>, "reasoning": "<一句话说明>"}}

可选意图: {", ".join(c.value for c in IntentCategory)}"""
        prompt = self._clean_text(prompt)

        try:
            resp = await self.client.messages.create(
                model=self.model,
                max_tokens=256,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("{"), raw.rfind("}") + 1
            data = json.loads(raw[s:e])
            try:
                data["intent"] = IntentCategory(data["intent"])
            except ValueError:
                data["intent"] = IntentCategory.OTHER
            return data
        except Exception as ex:
            logger.warning(f"LLM 识别失败: {ex}")
            return {"intent": IntentCategory.OTHER, "confidence": 0.0, "reasoning": "LLM 失败", "failed": True}

    async def _embedding_recognize(self, message: str) -> Dict[str, Any]:
        """策略 2：Embedding 向量相似度匹配。"""
        try:
            await self._load_template_embeddings()
            msg_vec = await self._embed_text(message)

            best_cat, best_score = IntentCategory.OTHER, 0.0
            for cat, vecs in self._tpl_embeddings.items():
                score = max(_cosine(msg_vec, v) for v in vecs)
                if score > best_score:
                    best_score, best_cat = score, cat

            return {"intent": best_cat, "confidence": best_score}
        except Exception as ex:
            logger.warning(f"Embedding 识别失败: {ex}")
            return {"intent": IntentCategory.OTHER, "confidence": 0.0}

    def _pattern_recognize(self, message: str) -> Dict[str, Any]:
        """策略 3：关键词模式匹配（同步，零延迟兜底）。"""
        msg = message.lower()
        specific_patterns = {
            IntentCategory.HUMAN_HANDOFF: ["转人工", "人工客服", "找人工"],
            IntentCategory.ORDER_STATUS: ["订单状态", "发货了吗", "处理到哪", "order status"],
            IntentCategory.LOGISTICS: ["物流", "快递", "配送", "运单", "delivery", "shipping"],
            IntentCategory.REFUND: ["退款", "退货", "refund", "return"],
            IntentCategory.INVOICE: ["发票", "抬头", "税号", "invoice"],
            IntentCategory.PAYMENT_ISSUE: ["重复扣款", "多扣", "支付失败", "扣费", "payment failed"],
            IntentCategory.ACCOUNT_SECURITY: ["被盗", "异常登录", "重置密码", "两步验证", "安全"],
            IntentCategory.TECHNICAL_LOGIN: ["无法登录", "登录失败", "验证码"],
            IntentCategory.TECHNICAL_CRASH: ["崩溃", "闪退", "报错", "crash"],
        }
        # 错误码按结构化规则识别后计入命中数，“500元”这类金额不会被当成技术故障。
        codes = self._extract_error_codes(message)
        code_hits = {
            IntentCategory.TECHNICAL_LOGIN: sum(1 for code in codes if code in _AUTH_ERROR_CODES),
            IntentCategory.TECHNICAL_CRASH: sum(1 for code in codes if code not in _AUTH_ERROR_CODES),
        }
        generic_patterns = {
            IntentCategory.ESCALATION: ["投诉", "经理", "supervisor"],
            IntentCategory.COMPLAINT:  ["太差", "糟糕", "horrible", "等了很久"],
            IntentCategory.QUERY:      ["?", "？", "怎么", "什么", "status"],
            IntentCategory.REQUEST:    ["帮我", "需要", "please", "help"],
            IntentCategory.GREETING:   ["你好", "嗨", "hello", "hi"],
            IntentCategory.BILLING:    ["退款", "扣款", "发票", "refund"],
            IntentCategory.TECHNICAL:  ["崩溃", "报错", "error", "crash"],
            IntentCategory.ACCOUNT:    ["密码", "邮箱", "账户", "password"],
        }

        best_cat, best_score = self._best_pattern_match(msg, specific_patterns, extra_hits=code_hits)
        if best_cat != IntentCategory.OTHER:
            return {"intent": best_cat, "confidence": best_score}

        best_cat, best_score = self._best_pattern_match(msg, generic_patterns)
        return {"intent": best_cat, "confidence": best_score}

    # ── 投票合并 ──────────────────────────────────────────────────────────────

    def _vote(self, llm: Dict, emb: Dict, pat: Dict) -> tuple[IntentCategory, float, Dict[str, float]]:
        """加权投票。返回最终意图、融合置信度和各路来源得分。"""
        source_scores = {
            "llm": float(llm.get("confidence", 0.0) or 0.0),
            "embedding": float(emb.get("confidence", 0.0) or 0.0),
            "pattern": float(pat.get("confidence", 0.0) or 0.0),
        }
        if llm.get("failed"):
            if emb.get("intent") != IntentCategory.OTHER and emb.get("confidence", 0.0) > 0:
                return emb["intent"], source_scores["embedding"], source_scores
            if pat.get("intent") != IntentCategory.OTHER and pat.get("confidence", 0.0) > 0:
                return pat["intent"], source_scores["pattern"], source_scores
            return IntentCategory.OTHER, 0.0, source_scores

        if self._embedding_enabled:
            weights = [(llm, 0.7), (emb, 0.2), (pat, 0.1)]
        else:
            weights = [(llm, 0.85), (pat, 0.15)]
        scores: Dict[IntentCategory, float] = {}
        for result, w in weights:
            cat  = result.get("intent", IntentCategory.OTHER)
            conf = result.get("confidence", 0.0)
            scores[cat] = scores.get(cat, 0.0) + w * conf

        best = max(scores, key=scores.get)  # type: ignore
        best_score = scores[best]
        pat_intent = pat.get("intent", IntentCategory.OTHER)
        pat_conf = float(pat.get("confidence", 0.0) or 0.0)
        if (best in _GENERIC_INTENTS and pat_intent in _SPECIFIC_INTENTS and pat_conf >= 0.5 and best_score < 0.8
                and _PRIORITY.get(pat_intent, 1) >= _PRIORITY.get(best, 1)):
            source_scores["refined_by_pattern"] = pat_conf
            return pat_intent, max(best_score, pat_conf), source_scores
        if best_score < self.threshold:
            return IntentCategory.OTHER, best_score, source_scores
        return best, best_score, source_scores

    # ── 实体提取 ──────────────────────────────────────────────────────────────

    def _extract_entities(self, message: str) -> Dict[str, List[str]]:
        """用规则提取高价值实体，避免每次识别都额外调用 LLM。"""
        message = self._clean_text(message)
        return {
            "order_id": self._unique(re.findall(r"(?:订单号?|order(?:_id)?|#)\s*[:：#]?\s*([A-Za-z0-9_-]{4,32})", message, re.I)),
            "product": [],
            "date": self._unique(re.findall(r"(今天|明天|昨天|本周|这周|下周|\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}日?)", message)),
            "amount": self._unique(_AMOUNT_RE.findall(message)),
            "error_code": self._extract_error_codes(message),
        }

    @classmethod
    def _extract_error_codes(cls, message: str) -> List[str]:
        """按出现顺序提取 HTTP 风格错误码；与金额重叠的数字不算。"""
        amount_spans = [match.span() for match in _AMOUNT_RE.finditer(message)]
        found: List[tuple[int, str]] = []
        for pattern in _ERROR_CODE_RES:
            for match in pattern.finditer(message):
                start, end = match.span(1)
                if any(start < amount_end and amount_start < end for amount_start, amount_end in amount_spans):
                    continue
                found.append((start, match.group(1)))
        return cls._unique([code for _, code in sorted(found)])

    # ── 辅助 ──────────────────────────────────────────────────────────────────

    async def _load_template_embeddings(self) -> None:
        """懒加载所有模板的 Embedding（只在首次调用时执行）。"""
        missing = [cat for cat in _TEMPLATES if cat not in self._tpl_embeddings]
        if not missing:
            return

        all_texts = [t for cat in missing for t in _TEMPLATES[cat]]
        vecs = [await self._embed_text(text) for text in all_texts]
        idx = 0
        for cat in missing:
            n = len(_TEMPLATES[cat])
            self._tpl_embeddings[cat] = vecs[idx: idx + n]
            idx += n

    async def _embed_text(self, text: str) -> List[float]:
        """
        生成文本向量。

        如果未来接入的官方/兼容客户端提供 embeddings.create，会优先使用远端向量；
        当前 Anthropic SDK 没有该资源时，退化为字符 n-gram 哈希向量。这样不会因为
        Embedding 服务缺失导致三路融合中断。
        """
        embeddings = getattr(self.client, "embeddings", None)
        if embeddings is not None:
            try:
                resp = await embeddings.create(model="voyage-3-lite", input=[text])
                return list(resp.data[0].embedding)
            except Exception as ex:
                logger.warning(f"远端 Embedding 失败，使用本地向量兜底: {ex}")

        return self._local_embedding(text)

    @staticmethod
    def _local_embedding(text: str, dims: int = 256) -> List[float]:
        """稳定的字符 n-gram 哈希向量，用于无远端 Embedding 时的语义近似匹配。"""
        normalized = text.lower().strip()
        vec = [0.0] * dims
        tokens = set()
        for n in (1, 2, 3):
            if len(normalized) >= n:
                tokens.update(normalized[i:i + n] for i in range(len(normalized) - n + 1))
        if not tokens:
            tokens.add(normalized)

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % dims
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        return vec

    def _urgency(self, message: str, intent: IntentCategory) -> UrgencyLevel:
        msg = message.lower()
        for level, kws in _URGENCY_KEYWORDS.items():
            if any(kw in msg for kw in kws):
                return level
        if intent in (IntentCategory.ESCALATION, IntentCategory.HUMAN_HANDOFF):
            return UrgencyLevel.HIGH
        if intent == IntentCategory.COMPLAINT:
            return UrgencyLevel.MEDIUM
        return UrgencyLevel.LOW

    def _cache_key(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        payload = {"message": self._clean_text(message)[:200]}
        if history:
            payload["history"] = [
                {
                    "role": self._clean_text(item.get("role", ""))[:20],
                    "content": self._clean_text(item.get("content", ""))[:160],
                }
                for item in history[-3:]
            ]
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _unique(values: List[str]) -> List[str]:
        return list(dict.fromkeys(value.strip() for value in values if value and value.strip()))

    @staticmethod
    def _best_pattern_match(
        message: str,
        patterns: Dict[IntentCategory, List[str]],
        extra_hits: Optional[Dict[IntentCategory, int]] = None,
    ) -> tuple[IntentCategory, float]:
        """extra_hits：关键词以外、由结构化规则（如错误码）得出的额外命中数。"""
        best_cat, best_score = IntentCategory.OTHER, 0.0
        for cat, kws in patterns.items():
            hits = sum(1 for kw in kws if kw in message) + (extra_hits or {}).get(cat, 0)
            if not hits:
                continue
            # 单个明确业务关键词就给可用置信度；多个关键词命中时提高置信度。
            score = min(1.0, 0.5 + 0.25 * (hits - 1))
            if score > best_score:
                best_score, best_cat = score, cat
        return best_cat, best_score

    @staticmethod
    def _intent_group(intent: IntentCategory) -> str:
        return _INTENT_GROUPS.get(intent, intent).value

    @staticmethod
    def _clean_text(value: Any) -> str:
        """移除 Unicode 代理字符，避免 HTTP 客户端编码 prompt 时崩溃。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    @property
    def cache_stats(self) -> Dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "size": len(self._cache),
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": self.cache_hits / total if total else 0.0,
        }
