"""Chat endpoints: SSE streaming, interrupt-aware confirmation, and history."""
import json
import logging
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlmodel import desc, select

from app.api.v1.schemas import ChatRequest
from app.core.agent_context import reset_request_context, set_request_context
from app.core.config import settings
from app.core.database import async_session_maker
from app.core.rate_limit import check_rate_limit
from app.core.security import get_commerce_member_id, require_bff_secret
from app.graph.storefront import customer_message, public_content
from app.graph.safety import redact_pii
from app.graph.order_reply import requested_reference
from app.models.message import MessageCard, MessageStatus, MessageType
from app.models.thread_assignment import ThreadAssignment, ThreadMode
from app.services.handoff import desk_presence, current_assignment, end_wait, record_event, status_payload, utc_now

router = APIRouter()
LOGGER = logging.getLogger(__name__)


class ResumeRequest(BaseModel):
    """Resume payload for a paused refund confirmation."""

    thread_id: str = Field(..., min_length=1, max_length=128)
    decision: Literal["confirmed", "cancelled"]
    confirmed_at: Optional[str] = Field(default=None, description="ISO-8601 user confirmation time")
    approver_id: Optional[int] = Field(default=None, description="Human approver id when applicable")
    idempotency_key: Optional[str] = Field(default=None, max_length=64)


class RequestHuman(BaseModel):
    thread_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    reason: str = Field(default="Customer requested a human support agent.", min_length=1, max_length=500)
    action: Literal["request", "cancel"] = "request"
    expires_at: Optional[datetime] = None


async def _persist_message(
    thread_id: str,
    message_type: MessageType,
    content: dict[str, Any],
    *,
    sender_type: str,
    sender_id: Optional[int] = None,
    receiver_id: Optional[int] = None,
) -> None:
    async with async_session_maker() as session:
        session.add(MessageCard(
            thread_id=thread_id,
            message_type=message_type,
            status=MessageStatus.SENT,
            content=content,
            sender_type=sender_type,
            sender_id=sender_id,
            receiver_id=receiver_id,
        ))
        await session.commit()


def _thread_key(user_id: int, thread_id: str) -> str:
    return f"{user_id}_{thread_id}"


async def _require_agent_owned_thread(thread_id: str) -> None:
    """Do not let the Agent answer while a human support owner is assigned."""
    async with async_session_maker() as session:
        assignment = await current_assignment(session, thread_id)
        await session.commit()
    if assignment and assignment.mode != ThreadMode.AGENT:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A human support agent is handling this conversation.",
        )


@router.post("/chat")
async def chat(
    http_request: Request,
    request: ChatRequest,
    current_user_id: int = Depends(get_commerce_member_id),
    _: None = Depends(require_bff_secret),
    commerce_access_token: str | None = Header(default=None, alias="X-Commerce-Access-Token"),
):
    """Chat endpoint: order, policy, guided selling, and confirmed after-sales."""
    await check_rate_limit(f"chat:{current_user_id}")
    from app.graph.workflow import app_graph

    if app_graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat service is not fully initialized. Please try again in a moment.",
        )

    thread_id = _thread_key(current_user_id, request.thread_id)
    await _require_agent_owned_thread(thread_id)
    safe_question = redact_pii(request.question)
    reference = requested_reference(request.question)
    if reference and not any(word in request.question.lower() for word in ("订单", "物流", "退款", "退货", "发货", "order", "sn")):
        if not request.question.strip().isdigit():
            reference = None

    async def event_generator():
        from app.graph.workflow import app_graph

        context_tokens = set_request_context(commerce_access_token, http_request.state.trace_id)
        config = {"configurable": {"thread_id": thread_id}}
        initial_state = {
            "question": safe_question,
            "user_id": current_user_id,
            "thread_id": thread_id,
            "page_context": request.context.model_dump() if request.context else None,
            "history": [],
            "context": [],
            "order_data": None,
            "order_reference_digest": reference,
            "order_sources": [],
            "order_detail_loaded": False,
            "logistics_data": None,
            "products": [],
            "product_detail": None,
            "product_card": None,
            "after_sale_data": None,
            "handoff": None,
            "answer": "",
        }
        await _persist_message(
            thread_id,
            MessageType.TEXT,
            {"message": safe_question, **({"order_query": True} if reference else {})},
            sender_type="user",
            sender_id=current_user_id,
            receiver_id=current_user_id,
        )
        try:
            # Buffer model output until its public projection is complete. A
            # provenance marker may span multiple model chunks.
            async for _event in app_graph.astream_events(initial_state, config, version="v2"):
                pass

            # LangGraph surfaces interrupts through checkpoint state: when the
            # graph pauses, ``snapshot.next`` names the pending node and the
            # pending tasks carry the structured interrupt payload.
            snapshot = await app_graph.aget_state(config)
            answer = getattr(snapshot, "values", {}).get("answer")
            if answer:
                content = customer_message(snapshot.values)
                if not settings.SUPPORT_CARDS_ENABLED:
                    content.pop("card", None)
                await _persist_message(
                    thread_id,
                    MessageType.TEXT,
                    content,
                    sender_type="agent",
                    receiver_id=current_user_id,
                )
                payload = {"token": content["message"], **{k: v for k, v in content.items() if k != "message"}}
                yield f"data: {json.dumps(payload)}\n\n"
            if snapshot.next:
                interrupt_payload = None
                for task in snapshot.tasks:
                    for pending in task.interrupts:
                        interrupt_payload = pending.value
                        break
                    if interrupt_payload:
                        break
                if interrupt_payload:
                    await _persist_message(
                        thread_id,
                        MessageType.AUDIT_CARD,
                        {"message": "退款草稿等待您确认。", "interrupt": interrupt_payload},
                        sender_type="agent",
                        receiver_id=current_user_id,
                    )
                    customer_draft = {key: interrupt_payload[key] for key in ("kind", "order_sn", "draft")
                                      if key in interrupt_payload}
                    yield f"data: {json.dumps({'interrupt': customer_draft}, ensure_ascii=False)}\n\n"

            yield "data: [DONE]\n\n"
        except Exception:  # pragma: no cover - defensive stream termination
            LOGGER.exception("Chat stream failed", extra={"trace_id": http_request.state.trace_id})
            error_msg = json.dumps(
                {"error": "The support assistant is temporarily unavailable. Please try again."},
                ensure_ascii=False,
            )
            yield f"data: {error_msg}\n\n"
        finally:
            reset_request_context(context_tokens)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/chat/resume")
async def resume_chat(
    http_request: Request,
    request: ResumeRequest,
    current_user_id: int = Depends(get_commerce_member_id),
    _: None = Depends(require_bff_secret),
    commerce_access_token: str | None = Header(default=None, alias="X-Commerce-Access-Token"),
):
    """Resume a paused refund confirmation with the user's explicit decision."""
    await check_rate_limit(f"chat:{current_user_id}")
    from app.graph.workflow import app_graph

    if app_graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat service is not fully initialized. Please try again in a moment.",
        )
    context_tokens = set_request_context(commerce_access_token, http_request.state.trace_id)
    try:
        thread_id = _thread_key(current_user_id, request.thread_id)
        await _require_agent_owned_thread(thread_id)
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await app_graph.aget_state(config)
        if not snapshot.next:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="No paused action exists for this thread.",
            )
        resume_payload = {
            "decision": request.decision,
            "confirmed_at": request.confirmed_at or datetime.now(timezone.utc).isoformat(),
            "approver_id": request.approver_id,
        }
        if request.idempotency_key:
            resume_payload["idempotency_key"] = request.idempotency_key
        result = await app_graph.ainvoke(Command(resume=resume_payload), config)
        answer = result.get("answer") or "已放弃本次退款草稿。"
        handoff = result.get("handoff")
        content: dict[str, Any] = {"message": answer}
        if handoff:
            content["handoff"] = handoff
        await _persist_message(
            thread_id,
            MessageType.REFUND_CARD if handoff else MessageType.TEXT,
            content,
            sender_type="agent",
            receiver_id=current_user_id,
        )
        return {"answer": answer, "handoff": handoff}
    finally:
        reset_request_context(context_tokens)


@router.get("/chat/history/{thread_id}")
async def chat_history(
    thread_id: str,
    current_user_id: int = Depends(get_commerce_member_id),
    _: None = Depends(require_bff_secret),
):
    """Persisted message history for the current user's thread (refresh-safe)."""
    scoped_thread_id = _thread_key(current_user_id, thread_id)
    async with async_session_maker() as session:
        rows = (await session.exec(
            select(MessageCard)
            .where(MessageCard.thread_id == scoped_thread_id)
            .where(MessageCard.sender_type != "internal")
            .order_by(desc(MessageCard.created_at))
            .limit(200)
        )).all()
    messages = []
    for row in reversed(rows):
        content = public_content(row.content, row.sender_type)
        if row.sender_type == "agent" and messages and messages[-1].get("_query"):
            card = row.content.get("card") or {}
            if card.get("kind") == "order" and card.get("orderLabel"):
                messages[-1]["content"]["message"] = f"查询订单（{card['orderLabel']}）"
        messages.append({
            "id": row.id,
            "message_type": row.message_type.value if hasattr(row.message_type, "value") else str(row.message_type),
            "sender_type": row.sender_type,
            "content": content,
            "created_at": row.created_at.replace(tzinfo=timezone.utc).isoformat(),
            "_query": row.sender_type == "user" and row.content.get("order_query"),
        })
    for msg in messages:
        msg.pop("_query")
    return messages


@router.get("/chat/handoff-status/{thread_id}")
async def handoff_status(
    thread_id: str,
    current_user_id: int = Depends(get_commerce_member_id),
    _: None = Depends(require_bff_secret),
):
    """Expose only whether this customer's conversation is human-handled."""
    scoped_thread_id = _thread_key(current_user_id, thread_id)
    async with async_session_maker() as session:
        assignment = await current_assignment(session, scoped_thread_id)
        await session.commit()
        return {**status_payload(assignment), "followups": settings.SUPPORT_FOLLOWUPS_ENABLED}


@router.post("/chat/request-human")
async def request_human(
    request: RequestHuman,
    current_user_id: int = Depends(get_commerce_member_id),
    _: None = Depends(require_bff_secret),
):
    """Queue a member-scoped conversation for human support takeover."""
    await check_rate_limit(f"human-handoff:{current_user_id}")
    thread_id = _thread_key(current_user_id, request.thread_id)
    async with async_session_maker() as session:
        assignment = await current_assignment(session, thread_id)
        if request.action == "cancel":
            state = status_payload(assignment)
            if (state["mode"] == ThreadMode.PENDING_HUMAN and request.expires_at is not None
                    and request.expires_at == datetime.fromisoformat(state["expires_at"])):
                end_wait(session, assignment, cancelled=True)
        elif assignment is None or assignment.mode == ThreadMode.AGENT:
            presence = await desk_presence()
            if presence == "offline":
                await session.commit()
                return {"mode": "agent", "availability": "offline"}
            if assignment is None:
                assignment = ThreadAssignment(thread_id=thread_id)
                session.add(assignment)
            assignment.mode = ThreadMode.PENDING_HUMAN
            assignment.reason = request.reason
            assignment.updated_at = utc_now()
            notice = {
                "busy": "在线坐席正在接待其他顾客，您可以继续补充问题。",
                "unknown": "暂时无法确认坐席是否在线，已发起转人工请求。您可以随时取消等待。",
            }.get(presence, "您已申请转人工客服。")
            record_event(session, thread_id, "handoff_requested", notice)
        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            assignment = await current_assignment(session, thread_id)
            if assignment is None:
                raise
            await session.commit()
        return {**status_payload(assignment), "followups": settings.SUPPORT_FOLLOWUPS_ENABLED}


class CustomerFollowup(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    message: str = Field(min_length=1, max_length=4000)
    expires_at: datetime | None = None


@router.post("/chat/human-message")
async def customer_followup(
    request: CustomerFollowup,
    current_user_id: int = Depends(get_commerce_member_id),
    _: None = Depends(require_bff_secret),
):
    """Append under the assignment lock without touching its wait deadline."""
    if not settings.SUPPORT_FOLLOWUPS_ENABLED:
        raise HTTPException(409, "Follow-ups disabled")
    await check_rate_limit(f"human-message:{current_user_id}")
    if not request.message.strip():
        raise HTTPException(422, "Empty message")
    thread_id = _thread_key(current_user_id, request.thread_id)
    async with async_session_maker() as session:
        assignment = await current_assignment(session, thread_id)
        state = status_payload(assignment)
        pending = state["mode"] == ThreadMode.PENDING_HUMAN
        if state["mode"] != ThreadMode.HUMAN and not (
            pending and request.expires_at == datetime.fromisoformat(state["expires_at"])
        ):
            await session.commit()
            raise HTTPException(409, "Conversation ownership changed")
        session.add(MessageCard(
            thread_id=thread_id, message_type=MessageType.TEXT, status=MessageStatus.SENT,
            sender_type="user", sender_id=current_user_id, receiver_id=current_user_id,
            content={"message": redact_pii(request.message.strip())},
        ))
        await session.commit()
        return {**state, "followups": settings.SUPPORT_FOLLOWUPS_ENABLED}
