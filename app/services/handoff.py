"""The database owns the waiting period across browsers and Agent workers."""
import asyncio
import logging
from datetime import datetime, timedelta, timezone

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.config import settings
from app.core.database import async_session_maker
from app.models.message import MessageCard, MessageStatus, MessageType
from app.models.thread_assignment import ThreadAssignment, ThreadMode


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def wait_duration() -> timedelta:
    return timedelta(seconds=settings.HUMAN_HANDOFF_TIMEOUT_SECONDS)


def status_payload(assignment: ThreadAssignment | None) -> dict[str, str]:
    if assignment and assignment.mode == ThreadMode.PENDING_HUMAN:
        deadline = assignment.updated_at + wait_duration()
        return {"mode": assignment.mode, "expires_at": deadline.replace(tzinfo=timezone.utc).isoformat()}
    return {"mode": assignment.mode if assignment else ThreadMode.AGENT}


def record_event(session: AsyncSession, thread_id: str, event: str, message: str) -> None:
    session.add(MessageCard(thread_id=thread_id, message_type=MessageType.SYSTEM,
                            status=MessageStatus.SENT, sender_type="system",
                            content={"event": event, "message": message}))


def end_wait(session: AsyncSession, assignment: ThreadAssignment, *, cancelled: bool = False) -> None:
    assignment.mode = ThreadMode.AGENT
    assignment.assigned_admin_id = None
    assignment.reason = None
    assignment.updated_at = utc_now()
    if cancelled:
        record_event(session, assignment.thread_id, "handoff_cancelled", "您已取消等待，可以继续咨询智能客服。")
    else:
        record_event(session, assignment.thread_id, "handoff_expired", "暂时没有人工客服接入，已为您切回智能客服。")


async def current_assignment(session: AsyncSession, thread_id: str) -> ThreadAssignment | None:
    assignment = (await session.exec(select(ThreadAssignment).where(
        ThreadAssignment.thread_id == thread_id
    ).with_for_update())).first()
    if assignment and assignment.mode == ThreadMode.PENDING_HUMAN and assignment.updated_at + wait_duration() <= utc_now():
        end_wait(session, assignment)
        # Keep the row locked until the caller finishes its transition.
        await session.flush()
    return assignment


async def expire_waiting_threads() -> None:
    while True:
        try:
            async with async_session_maker() as session:
                expired = (await session.exec(select(ThreadAssignment).where(
                    ThreadAssignment.mode == ThreadMode.PENDING_HUMAN,
                    ThreadAssignment.updated_at <= utc_now() - wait_duration(),
                ).order_by(ThreadAssignment.updated_at).limit(100).with_for_update(skip_locked=True))).all()
                for assignment in expired:
                    end_wait(session, assignment)
                await session.commit()
            if len(expired) == 100:
                continue
        except Exception:
            logging.getLogger(__name__).exception("Unable to expire pending human handoffs")
        await asyncio.sleep(5)
