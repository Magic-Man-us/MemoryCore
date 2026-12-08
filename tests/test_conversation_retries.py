"""Replay capture through the worker and verify persisted memory, not only jobs."""

from __future__ import annotations

import asyncio
import time

import pytest
from sqlalchemy import text

from memory_core import Database, MemoryCore, MemoryService
from memory_core.integrations import (
    CapturePolicy,
    ConversationMemory,
    Exchange,
    SegmentOutcome,
)
from memory_core.memory.models import (
    AttachEvidence,
    FieldDefinition,
    FieldType,
    RegisterFieldRequest,
    TaskContext,
)
from memory_core.runtime import RetentionPolicy, TaskOutcome
from memory_core.runtime.models import CompleteTaskRequest, RecordFindingRequest
from tests import test_conversation_memory as fixtures
from tests.test_conversation_memory import (
    CONTEXT,
    SPINNAKER,
    UV,
    Gate,
    conversation,
    drain,
    jobs,
    recall,
)

memory = fixtures.memory


async def test_replay_after_capture_worker_completed_creates_one_memory(memory):
    exchange = Exchange(user_text=UV)
    chat = conversation(memory, Gate(default=(1, 1)))
    first = await chat.capture(CONTEXT, exchange)
    await drain(memory)

    # Reopen the database with an independent service and runtime, as after restart.
    reopened = MemoryCore(
        MemoryService(
            Database(memory.service.store.db.engine.url.database),
            embedding_spec=memory.service.spec,
            embedder=memory.service.embedder,
        ),
        maintenance=memory.policy,
    )
    try:
        restarted = conversation(reopened, Gate(default=(1, 1)))
        second = await restarted.capture(
            CONTEXT, Exchange.model_validate_json(exchange.model_dump_json())
        )
        await drain(reopened)

        assert first.error is second.error is None
        assert first.job_ids == second.job_ids
        assert len(await jobs(reopened)) == 1
        hits = await recall(reopened, UV, limit=10)
        assert len(hits) == 1
        assert hits[0].memory.summary == UV
    finally:
        reopened.service.store.db.dispose()


async def test_retry_after_successful_record_with_lost_response(memory, monkeypatch):
    exchange = Exchange(user_text=UV)
    chat = conversation(memory, Gate(default=(1, 1)))
    original = memory.record_finding
    lose_response = True

    async def unreliable(request, **kwargs):
        nonlocal lose_response
        response = await original(request, **kwargs)
        if lose_response:
            lose_response = False
            raise ConnectionError("record succeeded but its response was lost")
        return response

    monkeypatch.setattr(memory, "record_finding", unreliable)
    first = await chat.capture(CONTEXT, exchange)
    assert first.error == "ConnectionError"
    assert [item.outcome for item in first.segments] == [SegmentOutcome.FAILED]
    # The write may complete before the caller retries after a network failure.
    await drain(memory)
    second = await chat.capture(CONTEXT, exchange)
    await drain(memory)

    assert second.error is None
    assert len(second.job_ids) == len(await jobs(memory)) == 1
    assert len(await recall(memory, UV, limit=10)) == 1


async def test_concurrent_replay_creates_one_memory(memory):
    exchange = Exchange(user_text=UV)
    reports = await asyncio.gather(
        *(
            conversation(memory, Gate(default=(1, 1))).capture(CONTEXT, exchange)
            for _ in range(3)
        )
    )
    await drain(memory)

    assert all(report.error is None for report in reports)
    assert all(report.job_ids == reports[0].job_ids for report in reports)
    assert len(await jobs(memory)) == 1
    assert len(await recall(memory, UV, limit=10)) == 1


@pytest.mark.parametrize("change", ["project", "attributes", "objective"])
async def test_reused_task_rejects_changed_initialization(memory, change):
    chat = conversation(memory, Gate(default=(1, 1)))
    context = TaskContext(task_id="chat", project_id="app")
    assert (await chat.capture(context, Exchange(user_text=UV))).error is None
    if change == "project":
        context = TaskContext(task_id="chat", project_id="other")
    elif change == "attributes":
        # Frozen models still contain mutable dicts; preserve the original cache key.
        context.attributes["changed"] = "value"
    else:
        chat.objective = "A different conversation"

    result = await chat.capture(context, Exchange(user_text="Another useful fact."))
    await drain(memory)

    assert result.error == "ConflictError"
    assert [item.outcome for item in result.segments] == [SegmentOutcome.FAILED]
    assert len(await jobs(memory)) == 1
    assert len(await recall(memory, UV, limit=10)) == 1


async def test_replay_reuses_selection_when_gate_would_choose_another_fact(memory):
    exchange = Exchange(user_text=f"{UV}\n\nWe deploy with Spinnaker.")
    first = await conversation(memory, Gate({"uv": (1, 1)})).capture(CONTEXT, exchange)
    await drain(memory)
    different_gate = Gate({"Spinnaker": (1, 1)})
    replay = await conversation(memory, different_gate).capture(CONTEXT, exchange)
    await drain(memory)

    assert first.error is replay.error is None
    assert first.segments == replay.segments
    assert different_gate.requests == []
    assert len(await jobs(memory)) == 1
    assert len(await recall(memory, UV, limit=10)) == 1
    assert await recall(memory, "Spinnaker") == []


async def test_partial_capture_replays_original_selection(memory, monkeypatch):
    exchange = Exchange(user_text=f"{UV}\n\nWe deploy with Spinnaker.")
    original = memory.record_finding
    attempts = 0

    async def interrupted(request, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise ConnectionError("interrupted between selected segments")
        return await original(request, **kwargs)

    monkeypatch.setattr(memory, "record_finding", interrupted)
    first = await conversation(memory, Gate(default=(1, 1))).capture(CONTEXT, exchange)
    await drain(memory)
    assert first.error == "ConnectionError"
    replay = await conversation(memory, Gate()).capture(CONTEXT, exchange)
    await drain(memory)

    assert replay.error is None
    assert len(replay.job_ids) == len(await jobs(memory)) == 2
    assert len(await recall(memory, UV, limit=10)) == 2


async def test_reused_turn_with_changed_text_is_rejected_before_gate(memory):
    exchange = Exchange(user_text=UV)
    assert (
        await conversation(memory, Gate(default=(1, 1))).capture(CONTEXT, exchange)
    ).error is None
    gate = Gate(default=(1, 1))
    changed = exchange.model_copy(update={"user_text": "A different fact."})
    replay = await conversation(memory, gate).capture(CONTEXT, changed)
    await drain(memory)

    assert replay.error == "ConflictError"
    assert gate.requests == []
    assert len(await jobs(memory)) == 1
    assert len(await recall(memory, UV, limit=10)) == 1


async def test_concurrent_different_gate_results_reuse_first_selection(memory):
    exchange = Exchange(user_text=f"{UV}\n\nWe deploy with Spinnaker.")
    ready = asyncio.Event()
    entered = 0

    def make_gate(marker):
        async def gate(request):
            nonlocal entered
            entered += 1
            if entered == 2:
                ready.set()
            await ready.wait()
            return await Gate({marker: (1, 1)})(request)

        return gate

    first, second = await asyncio.gather(
        conversation(memory, make_gate("uv")).capture(CONTEXT, exchange),
        conversation(memory, make_gate("Spinnaker")).capture(CONTEXT, exchange),
    )
    await drain(memory)

    assert first.error is second.error is None
    assert first.segments == second.segments
    assert len(first.job_ids) == len(await jobs(memory)) == 1
    assert len(await recall(memory, f"{UV} Spinnaker", limit=10)) == 1


async def test_expired_selection_keeps_tombstone_and_refuses_replay(memory):
    exchange = Exchange(user_text=UV)
    chat = conversation(memory, Gate(default=(1, 1)))
    await chat.capture(CONTEXT, exchange)
    await memory.call(
        CompleteTaskRequest(
            task_id=CONTEXT.task_id,
            outcome=TaskOutcome(status="cancelled", summary="Conversation closed"),
        ),
        owner_id="alice",
    )
    await drain(memory)
    before = len(await jobs(memory))
    old = time.time() - 3 * 86400
    with memory.queue.transaction("alice") as session:
        session.execute(
            text("UPDATE memory_job_retention SET completed_at=:old"), {"old": old}
        )
        session.execute(
            text("UPDATE memory_conversation_selections SET created_at=:old"),
            {"old": old},
        )
    memory.retention = RetentionPolicy(enabled=True, event_replay_days=1)
    await memory.maintain(owner_id="alice")
    with memory.queue.transaction("alice") as session:
        identity, verdicts = session.execute(
            text("SELECT identity,verdicts FROM memory_conversation_selections")
        ).one()
    assert len(identity) == 64 and verdicts is None
    gate = Gate(default=(1, 1))
    replay = await conversation(memory, gate).capture(CONTEXT, exchange)
    assert replay.error == "ConflictError"
    assert gate.requests == []
    assert len(await jobs(memory)) == before


async def test_irrelevant_turns_are_compacted_without_a_runtime_task(memory):
    exchange = Exchange(user_text="Hello there.")
    chat = conversation(memory, Gate())
    assert (await chat.capture(CONTEXT, exchange)).error is None
    with memory.queue.transaction("alice") as session:
        assert session.execute(text("SELECT COUNT(*) FROM memory_tasks")).scalar() == 0
        session.execute(
            text("UPDATE memory_conversation_selections SET created_at=:old"),
            {"old": time.time() - 3 * 86400},
        )
    memory.retention = RetentionPolicy(enabled=True, event_replay_days=1)
    await memory.maintain(owner_id="alice")
    with memory.queue.transaction("alice") as session:
        assert (
            session.execute(
                text("SELECT verdicts FROM memory_conversation_selections")
            ).scalar_one()
            is None
        )
    assert (await chat.capture(CONTEXT, exchange)).error == "ConflictError"
    assert await jobs(memory) == {}


async def test_irrelevant_turn_still_rejects_changed_context(memory):
    exchange = Exchange(user_text="Hello there.")
    chat = conversation(memory, Gate())
    assert (await chat.capture(CONTEXT, exchange)).error is None
    changed = TaskContext(task_id=CONTEXT.task_id, project_id="another")
    assert (await chat.capture(changed, exchange)).error == "ConflictError"
    assert await jobs(memory) == {}


async def test_blank_turn_identity_cannot_be_reused_for_new_content(memory):
    exchange = Exchange(user_text=" ")
    gate = Gate(default=(1, 1))
    chat = conversation(memory, gate)
    assert (await chat.capture(CONTEXT, exchange)).error is None
    replay = await chat.capture(CONTEXT, exchange.model_copy(update={"user_text": UV}))
    assert replay.error == "ConflictError"
    assert gate.requests == []
    assert await jobs(memory) == {}


@pytest.mark.parametrize("immediate", [False, True])
async def test_capture_snapshots_context_before_awaiting_gate(memory, immediate):
    """Host mutations during provider latency must not change persisted input."""
    await memory.call(
        RegisterFieldRequest(
            definition=FieldDefinition(name="environment", type=FieldType.KEYWORD)
        ),
        owner_id="alice",
    )
    context = TaskContext(
        task_id="chat", project_id="app", attributes={"environment": "original"}
    )
    original_context = TaskContext.model_validate_json(context.model_dump_json())
    exchange = Exchange(user_text=UV)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def delayed_gate(request):
        entered.set()
        await release.wait()
        return await Gate(default=(1, 1))(request)

    chat = conversation(memory, delayed_gate)
    if immediate:
        chat.policy = CapturePolicy()
    pending = asyncio.create_task(chat.capture(context, exchange))
    await entered.wait()
    context.attributes["environment"] = "changed"
    release.set()
    report = await pending
    await drain(memory)

    assert report.error is None
    (hit,) = await recall(memory, UV, limit=10)
    assert hit.memory.metadata["environment"] == "original"
    replay = await chat.capture(original_context, exchange)
    assert replay.error is None
    assert replay.job_ids == report.job_ids


def immediate(memory, gate, **policy):
    return ConversationMemory(
        memory,
        owner_id="alice",
        gate=gate,
        count_tokens=len,
        policy=CapturePolicy(**policy),
    )


async def selection_verdicts(memory):
    with memory.queue.transaction("alice") as session:
        rows = session.execute(
            text("SELECT turn_id,verdicts FROM memory_conversation_selections")
        ).all()
    return {turn: verdicts is not None for turn, verdicts in rows}


def age(memory, seconds=3 * 86400):
    old = time.time() - seconds
    with memory.queue.transaction("alice") as session:
        session.execute(
            text("UPDATE memory_job_retention SET completed_at=:old"), {"old": old}
        )
        session.execute(
            text("UPDATE memory_conversation_selections SET created_at=:old"),
            {"old": old},
        )


async def test_open_conversation_expires_each_turn_after_its_own_jobs(memory):
    chat = conversation(memory, Gate(default=(1, 1)))
    finished = Exchange(turn_id="t1", user_text=UV)
    await chat.capture(CONTEXT, finished)
    await drain(memory)
    # A later turn of the same open task still has a pending job.
    await chat.capture(CONTEXT, Exchange(turn_id="t10", user_text=SPINNAKER))
    age(memory)
    memory.retention = RetentionPolicy(enabled=True, event_replay_days=1)
    await memory.maintain(owner_id="alice")
    assert await selection_verdicts(memory) == {"t1": False, "t10": True}

    gate = Gate(default=(1, 1))
    replay = await conversation(memory, gate).capture(CONTEXT, finished)
    assert (replay.error, gate.requests) == ("ConflictError", [])
    assert len(await recall(memory, UV, limit=10)) == 1

    await drain(memory)
    age(memory)
    await memory.maintain(owner_id="alice")
    assert await selection_verdicts(memory) == {"t1": False, "t10": False}


async def test_concurrent_turns_with_the_same_text_save_one_memory(memory):
    first, second = await asyncio.gather(
        immediate(memory, Gate(default=(1, 1))).capture(
            CONTEXT, Exchange(turn_id="a", user_text=UV)
        ),
        immediate(memory, Gate(default=(1, 1))).capture(
            CONTEXT, Exchange(turn_id="b", user_text=UV)
        ),
    )
    assert first.error is second.error is None
    outcomes = sorted(
        item.outcome for report in (first, second) for item in report.segments
    )
    assert outcomes == [SegmentOutcome.DUPLICATE, SegmentOutcome.SAVED]
    assert len(await recall(memory, UV, limit=10)) == 1


async def test_concurrent_immediate_replay_reports_the_same_saved_memory(memory):
    exchange = Exchange(user_text=UV)
    first, second = await asyncio.gather(
        immediate(memory, Gate(default=(1, 1))).capture(CONTEXT, exchange),
        immediate(memory, Gate(default=(1, 1))).capture(CONTEXT, exchange),
    )
    assert first.error is second.error is None
    assert first.segments == second.segments
    assert first.segments[0].outcome is SegmentOutcome.SAVED
    assert len(first.saved) == len(await jobs(memory)) == 1
    assert len(await recall(memory, UV, limit=10)) == 1


async def test_immediate_capture_reports_a_change_held_for_review(memory):
    chat = immediate(memory, Gate(default=(1, 1)))
    await chat.capture(CONTEXT, Exchange(user_text=UV))

    async def reconciler(incoming, neighbors):
        return AttachEvidence(
            target_id=neighbors[0].memory.id,
            expected_revision=neighbors[0].memory.revision,
        )

    memory.service.reconciler = reconciler
    report = await chat.capture(CONTEXT, Exchange(user_text=SPINNAKER))
    (segment,) = report.segments
    assert (report.error, report.saved) == (None, [])
    assert segment.outcome is SegmentOutcome.PROPOSED
    assert (await jobs(memory))[segment.job_id].status == "proposed"


async def test_both_policies_store_speaker_and_importance(memory):
    queued = conversation(memory, Gate({"uv": (1, 0.8)}))
    await queued.capture(CONTEXT, Exchange(user_text=UV))
    await drain(memory)
    direct = immediate(memory, Gate({"Spinnaker": (1, 0.4)}), max_known=3)
    assert direct.policy.max_known == 3
    await direct.capture(CONTEXT, Exchange(assistant_text=SPINNAKER))
    stored = {
        hit.memory.summary: hit.memory.metadata
        for hit in await recall(memory, f"{UV} Spinnaker", limit=10)
    }
    assert stored == {
        UV: {"speaker": "user", "importance": 0.8},
        SPINNAKER: {"speaker": "assistant", "importance": 0.4},
    }


async def test_record_finding_with_metadata_requires_an_owner(memory):
    request = RecordFindingRequest(
        task_id="chat",
        event_id="e1",
        finding={
            "statement": UV,
            "evidence": [{"id": "e1", "uri": "conversation:t:user:0", "excerpt": UV}],
        },
    )
    with pytest.raises(ValueError, match="owner"):
        await memory.record_finding(request, owner_id="", metadata={})
