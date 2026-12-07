import asyncio

import pytest

from mcp.tool_manager import MCPToolManager, Tool

CHUNKS = {
    "退款多久到账": [("退款政策", "审核通过后 5-7 个工作日退回", 0.91), ("配送说明", "标准配送 3-5 天", 0.40)],
    "退款到账时间": [("退款政策", "审核通过后 5-7 个工作日退回", 0.87), ("发票", "电子发票随订单开具", 0.35)],
}


def test_search_with_rewrite_dedups_same_chunk_with_different_scores():
    manager = MCPToolManager(api_key="test-key", base_url="http://127.0.0.1:1")

    async def rewrite(query, n=3):
        return list(CHUNKS)

    async def handler(params, context):
        return [{"title": t, "content": c, "score": s, "chunk": 0} for t, c, s in CHUNKS[params["query"]]]

    manager.rewrite_query = rewrite
    manager.register(Tool(name="kb", description="kb", handler=handler,
                          schema={"type": "object", "properties": {"query": {"type": "string"}}}))

    # top_k 大于合并结果数，不会触发 LLM 重排
    result = asyncio.run(manager.search_with_rewrite("kb", "退款多久到账", top_k=10))

    titles = [item["title"] for item in result.data]
    assert sorted(titles) == ["发票", "退款政策", "配送说明"]


def test_rewrite_and_rerank_failures_are_counted():
    manager = MCPToolManager(api_key="test-key", base_url="http://127.0.0.1:1")

    class Broken:
        async def create(self, **kwargs):
            raise RuntimeError("upstream down")

    manager._client = type("Client", (), {"messages": Broken()})()
    items = [{"title": str(i), "content": str(i), "score": 0.1} for i in range(6)]

    assert asyncio.run(manager.rewrite_query("退款")) == ["退款"]
    assert asyncio.run(manager._rerank("退款", items, top_k=3)) == items[:3]
    assert manager.fallbacks == {"rewrite": 1, "rerank": 1}


def test_parse_rank_order_handles_model_output_variants():
    from mcp.tool_manager import _parse_rank_order

    assert _parse_rank_order("[2, 0, 1]", 3) == [2, 0, 1]
    assert _parse_rank_order('```json\n[1, 0]\n```\n以上是排序结果 [备注]', 3) == [1, 0]
    scored = '[{"index": 0, "score": 3}, {"index": 2, "score": 9}, {"index": 1, "score": 5}]'
    assert _parse_rank_order(scored, 3) == [2, 1, 0]
    assert _parse_rank_order('[5, 1, 1, "0"]', 3) == [1, 0]  # 越界、重复丢弃，数字字符串可用
    for bad in ("没有数组", "[]", '["a", 99]', '[{"index": 0, "score": 10}, {"inde'):
        with pytest.raises(ValueError):
            _parse_rank_order(bad, 3)


def test_rerank_fills_items_the_model_left_out():
    manager = MCPToolManager(api_key="test-key", base_url="http://127.0.0.1:1")

    class Partial:
        async def create(self, **kwargs):
            return type("Resp", (), {"content": [{"type": "text", "text": "[3, 1]"}]})()

    manager._client = type("Client", (), {"messages": Partial()})()
    items = [{"title": str(i)} for i in range(5)]

    reranked = asyncio.run(manager._rerank("退款", items, top_k=4))

    assert [item["title"] for item in reranked] == ["3", "1", "0", "2"]
    assert manager.fallbacks["rerank"] == 0
