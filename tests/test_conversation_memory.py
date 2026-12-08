from __future__ import annotations

import asyncio
import hashlib
import json
import re

import pytest

from memory_core import Database, EmbeddingSpec, MemoryCore, MemoryService
from memory_core.integrations import (
    ContextUpdate,
    ConversationMemory,
    DecisionsRelevanceGate,
    Exchange,
    RelevanceInput,
    RelevanceVerdict,
    Segment,
    SegmentOutcome,
    SelectionPolicy,
    Speaker,
    TurnRequest,
)
from memory_core.integrations.conversation import split_segments
from memory_core.memory.errors import ConflictError, RelevanceError
from memory_core.memory.models import (
    AttachEvidence,
    Eq,
    FieldDefinition,
    FieldType,
    ObservationMemory,
    ProjectScope,
    RecallRequest,
    RegisterFieldRequest,
    TaskContext,
    UserScope,
)
from memory_core.runtime import MaintenancePolicy, TaskOutcome
from memory_core.runtime.models import (
    BeginTaskRequest,
    CompleteTaskRequest,
    MaintenanceStatusRequest,
)

DIMENSIONS = 64
UV = "I always use uv for Python packages."
SPINNAKER = "We deploy every service with Spinnaker pipelines."
CONTEXT = TaskContext(task_id="chat", project_id="app")


class Embedder:
    """Hashed bag of words: shared words give a positive cosine, deterministic."""

    async def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * DIMENSIONS
            for word in re.findall(r"\w+", text.casefold()):
                vector[hashlib.sha256(word.encode()).digest()[0] % DIMENSIONS] += 1.0
            vectors.append(vector if any(vector) else [1.0] + [0.0] * (DIMENSIONS - 1))
        return vectors


class Gate:
    """Scores by marker text; records every request."""

    def __init__(self, scores=None, default=(0.05, 0.0)):
        self.scores = scores or {}
        self.default = default
        self.requests = []

    async def __call__(self, request):
        self.requests.append(request)
        verdicts = []
        for segment in request.segments:
            relevance, importance = next(
                (v for marker, v in self.scores.items() if marker in segment.text),
                self.default,
            )
            verdicts.append(
                RelevanceVerdict(
                    index=segment.index, relevance=relevance, importance=importance
                )
            )
        return verdicts


@pytest.fixture
def memory(tmp_path):
    runtime = MemoryCore(
        MemoryService(
            Database(tmp_path / "conversation.db"),
            embedding_spec=EmbeddingSpec(
                model_id="fixture", revision="1", dimensions=DIMENSIONS
            ),
            embedder=Embedder(),
        ),
        maintenance=MaintenancePolicy(
            background=False, retry_seconds=0, dream_after_writes=10000
        ),
    )
    yield runtime
    runtime.service.store.db.dispose()


def conversation(memory, gate, *, owner="alice", **policy):
    return ConversationMemory(
        memory,
        owner_id=owner,
        gate=gate,
        count_tokens=len,
        policy=SelectionPolicy(**policy),
    )


def turn(text, *, task="chat", project="app", budget=20000, limit=5):
    return TurnRequest(
        context=TaskContext(task_id=task, project_id=project),
        user_text=text,
        max_tokens=budget,
        limit=limit,
    )


async def drain(memory):
    """What the background worker does when the host runs `async with memory`."""
    while await memory.worker.run_once():
        pass


async def jobs(memory, *, owner="alice"):
    response = await memory.call(MaintenanceStatusRequest(), owner_id=owner)
    return {job.id: job for job in response.jobs}


async def recall(memory, query, *, owner="alice", project="app", **kwargs):
    response = await memory.call(
        RecallRequest(query=query, project_id=project, **kwargs), owner_id=owner
    )
    return response.hits


def test_segments_follow_paragraphs_fences_and_bounds():
    code = "```python\nx = 1\n\ny = 2\n```"
    exchange = Exchange(
        user_text=f"Hello.\n\n\n{UV}\n...\n\n---",
        assistant_text=f"Here is the code:\n{code}\n\n" + "Long sentence here. " * 10,
    )
    segments, unjudged = split_segments(exchange, SelectionPolicy(max_segment_chars=64))
    assert unjudged == 0
    assert [s.index for s in segments] == list(range(len(segments)))
    assert [(s.speaker, s.text) for s in segments[:3]] == [
        (Speaker.USER, "Hello."),
        (Speaker.USER, f"{UV}\n..."),
        (Speaker.ASSISTANT, f"Here is the code:\n{code}"),
    ]
    rest = segments[3:]
    assert len(rest) > 1
    assert all(s.speaker is Speaker.ASSISTANT and len(s.text) <= 64 for s in rest)
    assert " ".join(s.text for s in rest) == ("Long sentence here. " * 10).strip()


def test_segments_split_unbroken_text_and_respect_limits_and_sides():
    exchange = Exchange(user_text="a" * 150, assistant_text="one\n\ntwo\n\nthree")
    segments, unjudged = split_segments(
        exchange, SelectionPolicy(max_segment_chars=64, max_segments=4)
    )
    assert [len(s.text) for s in segments[:3]] == [64, 64, 22]
    assert (segments[3].text, unjudged) == ("one", 2)
    only_user, _ = split_segments(exchange, SelectionPolicy(capture_assistant=False))
    assert {s.speaker for s in only_user} == {Speaker.USER}
    assert split_segments(Exchange(user_text=" \n?!\n"), SelectionPolicy()) == ([], 0)


async def test_capture_selects_ranks_and_queues_findings(memory):
    gate = Gate({"uv": (0.9, 0.5), "Spinnaker": (0.8, 1.0), "tabs": (0.7, 0.2)})
    chat = conversation(memory, gate, max_selected=2)
    draft = await chat.before_reply(turn("Hello!"))
    assert (draft.update, draft.supporting) == (ContextUpdate.INITIAL, [])
    report = await chat.after_reply(
        draft,
        Exchange(
            turn_id="t1",
            user_text=f"Hello!\n\n{UV}\n\nI indent with tabs.",
            assistant_text=f"Noted.\n\n{SPINNAKER}",
        ),
    )
    assert report.error is None and report.unjudged_segments == 0
    assert [(s.segment.text, s.outcome) for s in report.segments] == [
        ("Hello!", SegmentOutcome.IRRELEVANT),
        (UV, SegmentOutcome.QUEUED),
        ("I indent with tabs.", SegmentOutcome.RANKED_OUT),
        ("Noted.", SegmentOutcome.IRRELEVANT),
        (SPINNAKER, SegmentOutcome.QUEUED),
    ]
    assert len(gate.requests) == 1 and len(report.job_ids) == 2

    # Nothing is written by the conversation layer itself: the queue is the write path.
    queued = await jobs(memory)
    assert set(queued) == set(report.job_ids)
    assert {job.status for job in queued.values()} == {"pending"}
    assert await recall(memory, "Spinnaker pipelines deploy") == []

    await drain(memory)
    done = await jobs(memory)
    assert {job.status for job in done.values()} == {"done"}
    stored = (await recall(memory, "Spinnaker pipelines deploy"))[0].memory
    assert isinstance(stored, ObservationMemory)
    assert stored.id == done[report.segments[4].job_id].result.memory_id
    assert (stored.summary, stored.observation) == (SPINNAKER, SPINNAKER)
    assert stored.scope == ProjectScope(project_id="app")
    assert stored.source_refs == ["conversation:t1:assistant:4"]
    assert len(await recall(memory, "uv Spinnaker tabs", limit=10)) == 2


async def test_captured_memory_carries_the_task_attributes(memory):
    await memory.call(
        RegisterFieldRequest(
            definition=FieldDefinition(name="language", type=FieldType.KEYWORD)
        ),
        owner_id="alice",
    )
    context = TaskContext(
        task_id="chat", project_id="app", attributes={"language": "python"}
    )
    chat = conversation(memory, Gate({"uv": (0.9, 1.0)}))
    await chat.capture(context, Exchange(user_text=UV))
    await drain(memory)
    hits = await recall(
        memory, "packages", filter=Eq(field="language", value="python"), limit=10
    )
    assert [hit.memory.summary for hit in hits] == [UV]
    assert hits[0].memory.metadata == {
        "language": "python",
        "speaker": "user",
        "importance": 1.0,
    }


async def test_next_turn_recalls_what_the_previous_turn_captured(memory):
    gate = Gate({"uv": (0.9, 1.0)})
    chat = conversation(memory, gate)
    first = await chat.before_reply(turn("Remember this."))
    await chat.after_reply(first, Exchange(user_text=UV, assistant_text="Noted."))
    assert gate.requests[-1].known == []
    await drain(memory)

    second = await chat.before_reply(turn("Which tool for Python packages?"))
    assert second.update is ContextUpdate.UPDATED
    assert [hit.memory.summary for hit in second.supporting] == [UV]
    assert UV in second.text and second.used_tokens == len(second.text)
    report = await chat.after_reply(
        second, Exchange(user_text="Which tool for Python packages?")
    )
    # The gate is told what the model was already given, so echoes are not new.
    assert gate.requests[-1].known == [UV]
    assert report.job_ids == []
    # A different question that selects the same memory is not injected again.
    third = await chat.before_reply(turn("Remind me about Python packages, uv?"))
    assert (third.update, third.text, third.used_tokens) == (
        ContextUpdate.UNCHANGED,
        "",
        0,
    )
    assert [hit.memory.summary for hit in third.supporting] == [UV]
    # A later conversation of the same owner starts with the stored memory.
    later = conversation(memory, Gate())
    fresh = await later.before_reply(turn("python packages", task="chat-2"))
    assert [hit.memory.summary for hit in fresh.supporting] == [UV]
    # An empty message still resolves preferences but performs no semantic search.
    blank = await later.before_reply(turn("   ", task="chat-2"))
    assert blank.supporting == []


async def test_known_notes_are_bounded_and_deduplicated(memory):
    gate = Gate()
    chat = conversation(memory, gate, max_known=2, max_segment_chars=64)
    await chat.capture(
        CONTEXT, Exchange(user_text=UV), known=["a" * 100, "a" * 100, " ", "b", "c"]
    )
    assert gate.requests[0].known == ["a" * 64, "b"]


async def test_retried_exchange_returns_the_same_jobs(memory):
    chat = conversation(memory, Gate({"uv": (0.9, 1.0)}))
    exchange = Exchange(turn_id="t1", user_text=UV)
    first = await chat.capture(CONTEXT, exchange)
    again = await conversation(memory, Gate({"uv": (0.9, 1.0)})).capture(
        CONTEXT, exchange
    )
    assert first.job_ids == again.job_ids and len(first.job_ids) == 1
    await drain(memory)
    assert len(await recall(memory, UV, limit=10)) == 1
    # The same turn ID with different content is refused by the event log.
    changed = await chat.capture(CONTEXT, Exchange(turn_id="t1", user_text=UV))
    assert changed.error == ConflictError.__name__
    assert changed.segments == []  # Rejected before judging the changed turn.
    assert len(await jobs(memory)) == 1


async def test_reconciler_changes_wait_for_review(memory):
    chat = conversation(memory, Gate({"uv": (0.9, 1.0), "Spinnaker": (0.9, 1.0)}))
    await chat.capture(CONTEXT, Exchange(user_text=UV))
    await drain(memory)

    async def reconciler(incoming, neighbors):
        return AttachEvidence(
            target_id=neighbors[0].memory.id,
            expected_revision=neighbors[0].memory.revision,
        )

    memory.service.reconciler = reconciler
    report = await chat.capture(CONTEXT, Exchange(user_text=SPINNAKER))
    await drain(memory)
    job = (await jobs(memory))[report.job_ids[0]]
    # apply_semantic_changes is off by default: the merge is proposed, not applied.
    assert (job.status, job.result.kind) == ("proposed", "capture_proposal")
    stored = await recall(memory, "uv Spinnaker packages pipelines", limit=10)
    assert [(h.memory.summary, h.memory.revision) for h in stored] == [(UV, 1)]


async def test_capture_is_scoped_to_owner_and_project(memory):
    gate = Gate({"uv": (0.9, 1.0), "Spinnaker": (0.9, 1.0)})
    alice = conversation(memory, gate)
    await alice.capture(
        TaskContext(task_id="a", project_id="app"), Exchange(user_text=UV)
    )
    await alice.capture(TaskContext(task_id="b"), Exchange(user_text=SPINNAKER))
    await drain(memory)

    assert (await recall(memory, UV, owner="bob")) == []
    other = await recall(memory, "uv Spinnaker packages pipelines", project="other")
    assert [h.memory.summary for h in other] == [SPINNAKER]
    assert other[0].memory.scope == UserScope()
    bob = conversation(memory, Gate(), owner="bob")
    assert (await bob.before_reply(turn("uv python packages"))).supporting == []


@pytest.mark.parametrize(
    ("verdicts", "error"),
    [
        (lambda segments: [], "RelevanceError"),
        (
            lambda segments: [
                RelevanceVerdict(index=0, relevance=1, importance=1),
                RelevanceVerdict(index=0, relevance=1, importance=1),
            ],
            "RelevanceError",
        ),
        (
            lambda segments: [{"index": 0, "relevance": 2.0, "importance": 1.0}],
            "ValidationError",
        ),
    ],
)
async def test_invalid_gate_output_queues_nothing(memory, verdicts, error):
    async def gate(request):
        return verdicts(request.segments)

    report = await conversation(memory, gate).capture(
        CONTEXT, Exchange(user_text=UV, assistant_text=SPINNAKER)
    )
    assert (report.error, report.segments, report.job_ids) == (error, [], [])
    assert await jobs(memory) == {}


async def test_gate_failure_and_timeout_are_reported_not_raised(memory):
    async def broken(request):
        raise ConnectionError("offline")

    async def slow(request):
        await asyncio.sleep(5)
        return []

    exchange = Exchange(user_text=UV)
    failed = await conversation(memory, broken).capture(CONTEXT, exchange)
    timed_out = await conversation(memory, slow, gate_timeout_seconds=0.01).capture(
        CONTEXT, exchange
    )
    assert (failed.error, timed_out.error) == ("ConnectionError", "TimeoutError")
    # A failed capture never blocks the next turn.
    chat = conversation(memory, broken)
    draft = await chat.before_reply(turn("hello"))
    assert (await chat.after_reply(draft, exchange)).error == "ConnectionError"
    assert (await chat.before_reply(turn("again"))).update is ContextUpdate.UNCHANGED


async def test_queue_refusal_marks_selected_segments_failed(memory):
    chat = conversation(memory, Gate({"uv": (0.9, 1.0)}))
    await memory.call(
        BeginTaskRequest(context=CONTEXT, objective=chat.objective), owner_id="alice"
    )
    await memory.call(
        CompleteTaskRequest(
            task_id="chat", outcome=TaskOutcome(status="cancelled", summary="closed")
        ),
        owner_id="alice",
    )
    report = await chat.capture(CONTEXT, Exchange(user_text=f"Hi.\n\n{UV}"))
    assert report.error == ConflictError.__name__
    assert [s.outcome for s in report.segments] == [
        SegmentOutcome.IRRELEVANT,
        SegmentOutcome.FAILED,
    ]
    assert report.job_ids == []


async def test_task_begun_with_another_objective_is_not_adopted(memory):
    gate = Gate({"uv": (0.9, 1.0)})
    await conversation(memory, gate).capture(CONTEXT, Exchange(user_text=UV))
    other = ConversationMemory(
        memory, owner_id="alice", gate=gate, count_tokens=len, objective="Different"
    )
    report = await other.capture(CONTEXT, Exchange(user_text=SPINNAKER + " uv"))
    assert report.error == ConflictError.__name__
    assert [s.outcome for s in report.segments] == [SegmentOutcome.FAILED]


def test_requires_an_embedder():
    memory = MemoryCore(
        MemoryService(
            Database(":memory:"),
            embedding_spec=EmbeddingSpec(model_id="x", revision="1", dimensions=2),
        ),
        maintenance=MaintenancePolicy(background=False),
    )
    with pytest.raises(ValueError, match="Embedder"):
        conversation(memory, Gate())


SEGMENTS = RelevanceInput(
    segments=[
        Segment(index=0, speaker=Speaker.USER, text=UV),
        Segment(index=1, speaker=Speaker.ASSISTANT, text="Noted."),
        Segment(index=2, speaker=Speaker.ASSISTANT, text=SPINNAKER),
    ]
)
ANSWERS = [
    {"type": "predicate", "name": "keep_0", "probability": 0.97},
    {"type": "score", "name": "rank_0", "score": 3.0, "confidence": 0.9},
    {"type": "predicate", "name": "keep_1", "probability": 0.02},
    {"type": "score", "name": "rank_1", "score": 0.0, "confidence": 0.9},
    {"type": "refusal", "name": "keep_2"},
    {"type": "score", "name": "rank_2", "score": 1.5, "confidence": 0.4},
]


class Decisions:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return {"answers": self.answers, "model": "gpt-6-luna", "unknown": True}


async def test_decisions_gate_asks_two_questions_per_segment():
    api = Decisions(ANSWERS)
    verdicts = await DecisionsRelevanceGate(api.create)(SEGMENTS)
    assert verdicts == [
        RelevanceVerdict(index=0, relevance=0.97, importance=1.0),
        RelevanceVerdict(index=1, relevance=0.02, importance=0.0),
        RelevanceVerdict(index=2, relevance=0.0, importance=0.5),
    ]
    (call,) = api.calls
    assert call["model"] == "gpt-6-luna" and call["timeout"] == 10.0
    assert "Already remembered notes:\n\n(none)\n\nSegments:" in call["input"]
    assert f"[S0] (user) {UV}" in call["input"]
    assert f"[S2] (assistant) {SPINNAKER}" in call["input"]
    questions = call["questions"]
    assert [q["name"] for q in questions] == [a["name"] for a in ANSWERS]
    assert [q["type"] for q in questions] == ["predicate", "score"] * 3
    assert "[S2]" in questions[4]["instructions"]
    assert "already remembered note" in questions[4]["instructions"]
    assert [level["label"] for level in questions[1]["levels"]] == [
        "negligible",
        "minor",
        "useful",
        "essential",
    ]
    json.dumps(call)  # The request is plain JSON.


@pytest.mark.parametrize(
    "answers",
    [
        ANSWERS[:-1],
        [*ANSWERS[:4], ANSWERS[5], ANSWERS[4]],
        [{**ANSWERS[0], "name": None}, *ANSWERS[1:]],
    ],
)
async def test_decisions_gate_rejects_mismatched_answers(answers):
    with pytest.raises(RelevanceError):
        await DecisionsRelevanceGate(Decisions(answers).create)(SEGMENTS)


def test_decisions_gate_validates_configuration():
    api = Decisions(ANSWERS)
    with pytest.raises(ValueError, match="levels"):
        DecisionsRelevanceGate(api.create, levels=())
    with pytest.raises(ValueError, match="timeout"):
        DecisionsRelevanceGate(api.create, request_timeout_seconds=0)


async def test_decisions_gate_drives_capture_end_to_end(memory):
    api = Decisions(ANSWERS)
    chat = conversation(memory, DecisionsRelevanceGate(api.create))
    report = await chat.capture(
        CONTEXT,
        Exchange(user_text=UV, assistant_text=f"Noted.\n\n{SPINNAKER}"),
        known=["Prefers tabs."],
    )
    assert report.error is None
    assert [s.outcome for s in report.segments] == [
        SegmentOutcome.QUEUED,
        SegmentOutcome.IRRELEVANT,
        SegmentOutcome.IRRELEVANT,
    ]
    assert (
        "Already remembered notes:\n\n[K0] Prefers tabs.\n\n" in api.calls[0]["input"]
    )
    await drain(memory)
    assert [h.memory.summary for h in await recall(memory, "uv packages")] == [UV]


async def test_decisions_gate_matches_the_openai_sdk_wire_format():
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx2")
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "answers": [
                    {
                        "type": "predicate",
                        "name": "keep_0",
                        "probability": 0.9,
                    },
                    {
                        "type": "score",
                        "name": "rank_0",
                        "score": 2.0,
                        "confidence": 0.8,
                        "probabilities": [
                            {"value": 2, "label": "useful", "probability": 1.0}
                        ],
                    },
                ],
                "model": "gpt-6-luna",
                "usage": {
                    "input_tokens": 10,
                    "input_tokens_details": {
                        "cache_write_tokens": 0,
                        "cached_tokens": 0,
                    },
                    "output_tokens": 0,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 10,
                },
            },
        )

    async with openai.AsyncOpenAI(
        api_key="test",
        base_url="https://example.invalid/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ) as client:
        gate = DecisionsRelevanceGate(client.decisions.create)
        verdicts = await gate(
            RelevanceInput(segments=[Segment(index=0, speaker=Speaker.USER, text=UV)])
        )
    assert verdicts == [RelevanceVerdict(index=0, relevance=0.9, importance=2.0 / 3.0)]
    ((path, body),) = seen
    assert path == "/v1/decisions"
    assert body["model"] == "gpt-6-luna"
    assert [q["type"] for q in body["questions"]] == ["predicate", "score"]


@pytest.mark.parametrize("use_default", [True, False])
async def test_legacy_capture_is_searchable_when_after_reply_returns(
    memory, use_default
):
    from memory_core.integrations import (
        CapturedSegment,
        CaptureOutcome,
        CapturePolicy,
        CaptureReport,
    )

    options = (
        {}
        if use_default
        else {"policy": CapturePolicy(max_saved=1, duplicate_score=0.9)}
    )
    chat = ConversationMemory(
        memory,
        owner_id="alice",
        gate=Gate({"uv": (1, 0.8)}),
        count_tokens=len,
        **options,
    )
    draft = await chat.before_reply(turn("Remember this"))
    exchange = Exchange(user_text=UV)
    report = await chat.after_reply(draft, exchange)
    assert isinstance(report, CaptureReport)
    (segment,) = report.segments
    assert isinstance(segment, CapturedSegment)
    assert segment.outcome is CaptureOutcome.SAVED
    assert report.saved == [segment.memory_id]
    (hit,) = await recall(memory, UV, filter=Eq(field="speaker", value="user"))
    assert hit.memory.id == segment.memory_id
    assert hit.memory.metadata["importance"] == 0.8
    replay = await chat.capture(CONTEXT, exchange)
    assert (replay.job_ids, replay.saved) == (report.job_ids, report.saved)
    duplicate = await chat.capture(CONTEXT, Exchange(user_text=UV))
    assert duplicate.segments[0].outcome is CaptureOutcome.DUPLICATE
    assert duplicate.segments[0].memory_id == segment.memory_id
    assert duplicate.saved == []
