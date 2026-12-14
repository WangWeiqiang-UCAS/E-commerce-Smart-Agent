from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from app.api.v1 import chat
from app.graph import nodes
from app.graph.storefront import product_reply, public_content, customer_message
from app.models.thread_assignment import ThreadAssignment, ThreadMode
from app.services.handoff import status_payload, utc_now


def test_product_selection_overrides_page_and_never_sums_conflicting_totals():
    detail = nodes.product_detail_projection({"product": {"id": 1, "stock": 500}, "skus": [
        {"id": 21, "stock": 91, "price": 2999, "attributes": '[{"value":"黑色"},{"value":"128G"}]'},
        {"id": 22, "stock": 0, "price": 3499, "attributes": '[{"value":"白色"},{"value":"256G"}]'},
    ]})
    answer, card = product_reply(detail, "这款多少钱", 21)
    assert "2,999.00" in answer and "91 件" in answer and "500" not in answer
    assert card["kind"] == "product"
    assert "售罄" in product_reply(detail, "白色256GB有货吗", 21)[0]
    assert "无法确认" in product_reply(detail, "这个有货吗", 999)[0]
    assert "无法确认" in product_reply(detail, "蓝色128GB多少钱", 21)[0]
    assert "请选择" in product_reply(detail, "这个有货吗", None)[0]
    detail["skus"][0]["stock"] = None
    assert "无法确认库存" in product_reply(detail, "这个有货吗", 21)[0]


def test_customer_history_keeps_user_text_and_drops_raw_evidence():
    raw = {"message": "**2999 元起**。\n\nSources:\n[tool name=get_product_detail; product_id=40]", "sources": ["private"]}
    assert public_content(raw, "agent") == {"message": "2999 元起。"}
    assert public_content(raw, "user")["message"] == raw["message"]
    assert "REDACTED" not in public_content({"message": "[ID_REDACTED]"}, "user")["message"]
    cite = "[citation source=售后政策; version=2; chunk_id=44]"
    assert customer_message({"answer": "七天" + cite, "context": ["政策\n" + cite]}) == {
        "message": "七天", "public_sources": ["售后政策（2）"]}


@pytest.mark.asyncio
async def test_sse_waits_for_safe_answer(monkeypatch):
    from app.graph import workflow
    from app.api.v1.schemas import ChatRequest

    async def stream(*args, **kwargs):
        for token in ["**结果**[to", "ol name=internal]"]:
            yield {"event": "on_chat_model_stream", "metadata": {"langgraph_node": "generate"},
                   "data": {"chunk": SimpleNamespace(content=token)}}

    graph = SimpleNamespace(astream_events=stream, aget_state=AsyncMock(return_value=SimpleNamespace(
        values={"answer": "**结果**[tool name=internal]"}, next=())))
    monkeypatch.setattr(workflow, "app_graph", graph)
    monkeypatch.setattr(chat, "_require_agent_owned_thread", AsyncMock())
    monkeypatch.setattr(chat, "check_rate_limit", AsyncMock())
    persist = AsyncMock()
    monkeypatch.setattr(chat, "_persist_message", persist)
    reply = await chat.chat(SimpleNamespace(state=SimpleNamespace(trace_id="test")), ChatRequest(question="查询"), 1, None, None)
    data = "".join([chunk async for chunk in reply.body_iterator])
    assert "internal" not in data and "**" not in data
    assert persist.await_args.args[2]["message"] == "结果"


@pytest.mark.asyncio
async def test_human_followup_preserves_deadline_and_rejects_stale_wait(monkeypatch):
    row = ThreadAssignment(thread_id="1_demo", mode=ThreadMode.PENDING_HUMAN, updated_at=utc_now())
    original = row.updated_at
    session = MagicMock()
    session.commit = AsyncMock()
    session.__aenter__.return_value = session
    monkeypatch.setattr(chat, "async_session_maker", lambda: session)
    monkeypatch.setattr(chat, "current_assignment", AsyncMock(return_value=row))
    monkeypatch.setattr(chat, "check_rate_limit", AsyncMock())
    req = chat.CustomerFollowup(thread_id="demo", message="电话 13812345678",
                                expires_at=datetime.fromisoformat(status_payload(row)["expires_at"]))
    await chat.customer_followup(req, 1)
    assert row.updated_at == original and "13812345678" not in session.add.call_args.args[0].content["message"]
    row.mode = ThreadMode.AGENT
    with pytest.raises(HTTPException) as error:
        await chat.customer_followup(req, 1)
    assert error.value.status_code == 409 and session.add.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["帮我退款", "取消退款申请", "颜色拍错了，退十一件", "退一件还是两件"])
async def test_incomplete_or_negative_request_does_not_start_refund(monkeypatch, question):
    commerce = SimpleNamespace(get_order=AsyncMock(return_value={
        "id": 1, "orderItemList": [{"id": 2, "productQuantity": 1}]}))
    monkeypatch.setattr(nodes, "_commerce_client", lambda: commerce)
    result = await nodes.handle_after_sale({"question": question, "page_context": {"kind": "order", "order_id": 1}})
    assert result["refund_flow_active"] is False


@pytest.mark.asyncio
async def test_exact_match_only_and_no_page_fallback(monkeypatch):
    from app.graph.order_reply import requested_reference
    from app.graph.safety import redact_pii

    question = "查询订单 202301100100000003，手机号 13812345678"
    reference = requested_reference(question)
    safe = redact_pii(question)
    assert reference and "202301" not in safe and "138123" not in safe
    assert "202301" not in redact_pii("订单 20230110010000000311")
    other = {"id": 3, "orderSn": "202201100100000003"}
    commerce = SimpleNamespace(get_orders=AsyncMock(return_value=[other]), get_order=AsyncMock())
    monkeypatch.setattr(nodes, "_commerce_client", lambda: commerce)
    state = {"question": safe, "page_context": {"kind": "order", "order_id": 3}, "order_reference_digest": reference}
    result = await nodes.query_order(state)
    assert "没有查到" in result["answer"]
    commerce.get_order.assert_not_awaited()
    mine = {"id": 68, "orderSn": "202301100100000003"}
    commerce.get_orders.return_value = [mine]
    assert await nodes._find_member_order(commerce, [other] * 50, reference) == mine
    commerce.get_orders.assert_awaited_with(page_num=2)


def test_card_facts_and_disabled_fallback(monkeypatch):
    from app.core.config import settings

    content = customer_message({"answer": "等待发货", "intent": "ORDER", "order_data": {
        "id": 68, "status": 1, "orderSn": "202301100100000003", "payAmount": "3899.00",
        "orderItemList": [{"productName": "P20", "productQuantity": 1}]}})
    assert content["card"]["amountMinor"] == 389900
    assert content["card"]["items"] == [{"name": "P20", "quantity": 1}]
    monkeypatch.setattr(settings, "SUPPORT_CARDS_ENABLED", False)
    assert public_content(content, "agent") == {"message": "等待发货"}
