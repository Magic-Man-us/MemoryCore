"""Targeted capture processing preserves queue isolation and durable job states."""

import asyncio
import time

import pytest
from sqlalchemy import text

from memory_core.memory.errors import ConflictError
from memory_core.memory.models import AttachEvidence, RecallRequest
from memory_core.runtime.models import JobKind
from tests.test_task_runtime import begin, capture, finding, runtime_at, status


@pytest.fixture
def runtime(tmp_path):
    return runtime_at(tmp_path / "capture-worker.db")


async def run(runtime, job_id, owner="alice"):
    return await runtime.worker.run_capture(owner_id=owner, job_id=job_id)


async def test_named_capture_skips_backlog_and_other_owners(runtime):
    await begin(runtime)
    older = (await capture(runtime, event_id="older")).job_ids[0]
    target = (await capture(runtime, finding("Target observation"))).job_ids[0]
    await begin(runtime, owner="bob")
    foreign = (await capture(runtime, owner="bob")).job_ids[0]
    result = await run(runtime, target)
    assert result.id == target and result.status == "done"
    assert runtime.queue.capture_job("alice", older).attempts == 0
    assert runtime.queue.capture_job("bob", foreign).attempts == 0
    assert (await run(runtime, target)).attempts == 1
    recalled = await runtime.call(
        RecallRequest(query="Target", embedding=[1, 0], project_id="project"),
        owner_id="alice",
    )
    assert [hit.memory.id for hit in recalled.hits] == [target]


async def test_capture_rejects_foreign_unknown_and_dream_jobs(runtime):
    await begin(runtime)
    target = (await capture(runtime)).job_ids[0]
    with runtime.queue.transaction("alice") as session:
        dream = runtime.queue.enqueue(session, "alice", JobKind.DREAM, {})
    for job_id, owner in [(target, "bob"), ("missing", "alice"), (dream, "alice")]:
        with pytest.raises(ConflictError, match="unknown capture job"):
            await run(runtime, job_id, owner)
    assert all(job.attempts == 0 for job in await status(runtime))


async def test_concurrent_capture_calls_share_one_lease(runtime):
    await begin(runtime)
    target = (await capture(runtime)).job_ids[0]
    entered, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def reconcile(memory, neighbors):
        nonlocal calls
        from memory_core.memory.models import Create

        calls += 1
        entered.set()
        await release.wait()
        return Create()

    runtime.service.reconciler = reconcile
    first = asyncio.create_task(run(runtime, target))
    await entered.wait()
    second = asyncio.create_task(run(runtime, target))
    await asyncio.sleep(0.05)
    release.set()
    results = await asyncio.gather(first, second)
    assert calls == 1
    assert all(job.status == "done" and job.attempts == 1 for job in results)


async def test_wait_for_existing_lease_is_bounded_and_truthful(runtime):
    await begin(runtime)
    target = (await capture(runtime)).job_ids[0]
    claim = runtime.queue.claim("alice", job_id=target)
    runtime.worker.policy = runtime.policy.model_copy(
        update={"job_timeout_seconds": 0.05}
    )
    started = time.monotonic()
    result = await asyncio.wait_for(run(runtime, target), timeout=1)
    assert time.monotonic() - started >= 0.04
    assert result.status == "running" and result.attempts == 1
    runtime.queue.fail(claim, OSError())


async def test_expired_capture_lease_is_reclaimed_without_touching_backlog(runtime):
    await begin(runtime)
    target = (await capture(runtime)).job_ids[0]
    other = (await capture(runtime, event_id="other")).job_ids[0]
    runtime.queue.claim("alice", job_id=target)
    with runtime.queue.transaction("alice") as session:
        session.execute(
            text("UPDATE memory_jobs SET lease_until=0 WHERE owner='alice'"),
        )
    result = await run(runtime, target)
    assert result.status == "done" and result.attempts == 2
    assert runtime.queue.capture_job("alice", other).attempts == 0


async def test_capture_failure_returns_pending_retry_without_retrying(runtime):
    await begin(runtime)
    target = (await capture(runtime)).job_ids[0]
    runtime.queue.policy = runtime.policy.model_copy(update={"retry_seconds": 10})

    class Broken:
        async def embed(self, texts):
            raise OSError("offline")

    runtime.service.embedder = Broken()
    result = await run(runtime, target)
    assert result.status == "pending" and result.error == "OSError"
    assert result.attempts == 1
    assert (await run(runtime, target)).attempts == 1


async def test_semantic_capture_returns_proposal_without_applying(runtime):
    await begin(runtime)
    first = (await capture(runtime)).job_ids[0]
    await run(runtime, first)

    async def reconcile(memory, neighbors):
        return AttachEvidence(
            target_id=neighbors[0].memory.id,
            expected_revision=neighbors[0].memory.revision,
        )

    runtime.service.reconciler = reconcile
    target = (await capture(runtime, finding("Different observation"), "new")).job_ids[
        0
    ]
    result = await run(runtime, target)
    assert result.status == "proposed"
    assert result.result.kind == "capture_proposal"
    assert (await run(runtime, target)).attempts == 1


async def test_exhausted_capture_changes_only_requested_job(runtime):
    await begin(runtime)
    target = (await capture(runtime)).job_ids[0]
    other = (await capture(runtime, event_id="other")).job_ids[0]
    with runtime.queue.transaction("alice") as session:
        session.execute(
            text("UPDATE memory_jobs SET status='running', lease_until=0, attempts=:n"),
            {"n": runtime.policy.max_attempts},
        )
    result = await run(runtime, target)
    assert result.status == "failed" and result.error == "LeaseAttemptsExhausted"
    assert runtime.queue.capture_job("alice", other).status == "running"
