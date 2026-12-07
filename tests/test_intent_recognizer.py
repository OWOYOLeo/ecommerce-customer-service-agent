from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel

# 只测规则部分（实体、紧急度、关键词层），不会发出 LLM 请求。
recognizer = IntentRecognizer(api_key="test")


def test_error_codes_are_extracted_next_to_technical_context():
    cases = {
        "登录一直报401": ["401"],
        "页面报500错误": ["500"],
        "HTTP 403 forbidden": ["403"],
        "error_code: 404": ["404"],
        "接口报错 502，重试也不行": ["502"],
    }
    for message, expected in cases.items():
        assert recognizer._extract_entities(message)["error_code"] == expected, message


def test_amounts_and_bare_numbers_are_not_error_codes():
    for message in ["这个月被多扣了500元", "多扣了 500 元", "￥401 的订单什么时候发货", "我充值了500", "报销500"]:
        assert recognizer._extract_entities(message)["error_code"] == [], message


def test_hurry_words_raise_urgency_to_high_not_critical():
    for message in ["麻烦立刻帮我查下退款进度", "紧急！物流一直没更新", "asap please check my order"]:
        assert recognizer._urgency(message, IntentCategory.QUERY) is UrgencyLevel.HIGH, message


def test_only_high_risk_signals_are_critical():
    assert recognizer._urgency("我的账号被盗了，余额被转走", IntentCategory.ACCOUNT_SECURITY) is UrgencyLevel.CRITICAL
    assert recognizer._urgency("我的订单什么时候发货", IntentCategory.QUERY) is UrgencyLevel.LOW


def test_pattern_layer_uses_error_codes_instead_of_bare_numbers():
    assert recognizer._pattern_recognize("我充值了500怎么没到账")["intent"] is not IntentCategory.TECHNICAL_CRASH
    assert recognizer._pattern_recognize("登录一直报401")["intent"] is IntentCategory.TECHNICAL_LOGIN
    assert recognizer._pattern_recognize("页面报500错误")["intent"] is IntentCategory.TECHNICAL_CRASH


def test_pattern_refinement_never_lowers_priority():
    from core.intent_recognizer import IntentCategory, IntentRecognizer

    recognizer = IntentRecognizer.__new__(IntentRecognizer)
    recognizer._embedding_enabled = False
    recognizer.threshold = 0.5
    llm = {"intent": IntentCategory.ESCALATION, "confidence": 0.8}
    pat = {"intent": IntentCategory.LOGISTICS, "confidence": 0.6}
    assert recognizer._vote(llm, {}, pat)[0] == IntentCategory.ESCALATION

    llm = {"intent": IntentCategory.QUERY, "confidence": 0.8}
    pat = {"intent": IntentCategory.INVOICE, "confidence": 0.6}
    assert recognizer._vote(llm, {}, pat)[0] == IntentCategory.INVOICE
