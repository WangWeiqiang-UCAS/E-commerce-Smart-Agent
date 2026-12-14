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


async def desk_presence(operator_id: int | None = None, *, busy: bool = False) -> str:
    """A never-observed desk or an unavailable cache means unknown availability."""
    from redis.exceptions import RedisError
    from app.core.rate_limit import _redis

    try:
        store = _redis()
        # Track individual desks so a busy operator cannot mask a free one.
        now = datetime.now(timezone.utc).timestamp()
        async with store.pipeline() as pipe:
            if operator_id is not None:
                pipe.set("desk:seen", "1", ex=86400)
                pipe.zadd("desk:operators", {str(operator_id): now})
                if busy:
                    pipe.zrem("desk:available", str(operator_id))
                else:
                    pipe.zadd("desk:available", {str(operator_id): now})
            for key in ("desk:operators", "desk:available"):
                pipe.zremrangebyscore(key, "-inf", now - 30)
                pipe.expire(key, 60)
            pipe.zcard("desk:operators").zcard("desk:available").get("desk:seen")
            active, available, seen = (await pipe.execute())[-3:]
        if active:
            return "online" if available else "busy"
        return "offline" if seen else "unknown"
    except RedisError:
        return "unknown"
