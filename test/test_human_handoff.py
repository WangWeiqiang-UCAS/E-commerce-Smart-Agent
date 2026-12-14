import pytest
from datetime import timedelta
from unittest.mock import AsyncMock
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError

from app.api.v1 import chat
from app.models.support_operator import SupportOperator
from app.models.thread_assignment import ThreadAssignment, ThreadMode


class _Result:
    def __init__(self, value):
        self.value = value

    def first(self):
        return self.value


class _Session:
    def __init__(self, value):
        self.value = value

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def exec(self, _):
        return _Result(self.value)

    async def commit(self):
        pass


def _session_factory(value):
    return lambda: _Session(value)


@pytest.mark.asyncio
async def test_human_owned_thread_rejects_agent_reply(monkeypatch):
    monkeypatch.setattr(
        chat,
        "async_session_maker",
        _session_factory(ThreadAssignment(thread_id="1_customer", mode=ThreadMode.HUMAN, assigned_admin_id=9)),
    )

    with pytest.raises(HTTPException) as error:
        await chat._require_agent_owned_thread("1_customer")

    assert error.value.status_code == 409


@pytest.mark.asyncio
async def test_agent_owned_thread_allows_agent_reply(monkeypatch):
    monkeypatch.setattr(
        chat,
        "async_session_maker",
        _session_factory(ThreadAssignment(thread_id="1_customer", mode=ThreadMode.AGENT)),
    )

    await chat._require_agent_owned_thread("1_customer")


@pytest.mark.asyncio
async def test_concurrent_takeover_is_reported_as_conflict(monkeypatch):
    from app.api.v1 import admin

    class ConflictingSession(_Session):
        def add(self, _item):
            return None

        async def commit(self):
            raise IntegrityError("INSERT thread_assignments", {}, RuntimeError("duplicate"))

        async def rollback(self):
            return None

    monkeypatch.setattr(admin, "async_session_maker", lambda: ConflictingSession(None))

    with pytest.raises(HTTPException) as error:
        await admin.takeover_thread("1_customer", admin.TakeoverRequest(), 9)

    assert error.value.status_code == 409


@pytest.mark.asyncio
async def test_human_owner_can_transfer_to_active_administrator_with_audit_event(monkeypatch):
    from app.api.v1 import admin

    assignment = ThreadAssignment(thread_id="1_customer", mode=ThreadMode.HUMAN, assigned_admin_id=9)
    target = SupportOperator(id=10, username="second", password_hash="x", email="second@example.test",
                             full_name="Second Operator", is_admin=True, is_active=True)

    class TransferSession(_Session):
        def __init__(self):
            super().__init__(None)
            self.responses = [assignment, target]
            self.added = []

        async def exec(self, _):
            return _Result(self.responses.pop(0))

        def add(self, item):
            self.added.append(item)

        async def commit(self):
            return None

        async def refresh(self, _):
            return None

    transfer_session = TransferSession()
    monkeypatch.setattr(admin, "async_session_maker", lambda: transfer_session)

    response = await admin.transfer_thread("1_customer", admin.TransferRequest(target_admin_id=10, reason="specialist"), 9)

    assert response.assigned_admin_id == 10
    assert assignment.reason == "specialist"
    assert transfer_session.added[-1].content["event"] == "human_transfer"


@pytest.mark.asyncio
@pytest.mark.parametrize("operator, owns", [(9, True), (10, False)])
async def test_queue_flags_only_current_owner_and_hides_note_preview(monkeypatch, operator, owns):
    from types import SimpleNamespace
    from app.api.v1 import admin
    from app.services import handoff

    row = ThreadAssignment(thread_id="1_demo", mode=ThreadMode.HUMAN, assigned_admin_id=9)
    now = handoff.utc_now()
    note = SimpleNamespace(sender_type="internal", content={"message": "internal only"})
    session = _Session(None)
    session.exec = AsyncMock(side_effect=[
        SimpleNamespace(all=lambda: [("1_demo", 1, now)]),
        SimpleNamespace(all=lambda: [row]),
        _Result(note),
    ])
    monkeypatch.setattr(admin, "async_session_maker", lambda: session)
    monkeypatch.setattr(handoff, "desk_presence", AsyncMock())
    summary, = await admin.list_threads(operator)
    assert summary.assigned_to_me is owns
    assert summary.last_content is None
    assert summary.last_message_at.endswith("+00:00")


def test_customer_history_excludes_internal_notes():
    source = (chat.__file__ and open(chat.__file__, encoding="utf-8").read())

    assert '.where(MessageCard.sender_type != "internal")' in source


@pytest.mark.asyncio
async def test_wait_lifecycle_and_stale_actions(monkeypatch):
    from app.api.v1 import admin
    from app.services import handoff

    assignment = ThreadAssignment(thread_id="1_demo", mode=ThreadMode.AGENT)
    session = _Session(assignment)
    events = []
    session.add = events.append
    session.flush = AsyncMock()
    monkeypatch.setattr(chat, "async_session_maker", lambda: session)
    monkeypatch.setattr(admin, "async_session_maker", lambda: session)
    monkeypatch.setattr(chat, "check_rate_limit", AsyncMock())
    request = chat.RequestHuman(thread_id="demo")
    monkeypatch.setattr(chat, "desk_presence", AsyncMock(return_value="busy"))
    first = await chat.request_human(request, 1)
    assert "正在接待" in events[-1].content["message"]
    assert first == await chat.request_human(request, 1) == await chat.handoff_status("demo", 1)
    cancel = chat.RequestHuman(thread_id="demo", action="cancel", expires_at=first["expires_at"])
    assert (await chat.request_human(cancel, 1))["mode"] == "agent"
    monkeypatch.setattr(chat, "desk_presence", AsyncMock(return_value="unknown"))
    second = await chat.request_human(request, 1)
    assert "暂时无法确认" in events[-1].content["message"]
    assert second == await chat.request_human(cancel, 1)
    future = assignment.updated_at + handoff.wait_duration() + timedelta(seconds=1)
    monkeypatch.setattr(handoff, "utc_now", lambda: future)
    with pytest.raises(HTTPException) as error:
        await admin.takeover_thread("1_demo", admin.TakeoverRequest(expires_at=second["expires_at"]), 9)
    assert error.value.status_code == 409
    await chat._require_agent_owned_thread("1_demo")
    assert [e.content["event"] for e in events] == [
        "handoff_requested", "handoff_cancelled", "handoff_requested", "handoff_expired"
    ]
    assignment.mode = ThreadMode.HUMAN
    assignment.assigned_admin_id = 9
    assert (await chat.request_human(cancel, 1))["mode"] == "human"
    assert (await chat.handoff_status("demo", 1))["mode"] == "human"
    assert assignment.assigned_admin_id == 9


def test_internal_note_ciphertext_is_authenticated_and_not_plaintext():
    from app.core.field_encryption import decrypt_internal_note, encrypt_internal_note

    ciphertext = encrypt_internal_note("customer address: private")
    assert ciphertext != "customer address: private"
    assert decrypt_internal_note(ciphertext) == "customer address: private"
