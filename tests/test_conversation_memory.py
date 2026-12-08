from __future__ import annotations

import asyncio
import hashlib
import json
import re

import pytest

from memory_core import Database, EmbeddingSpec, MemoryCore, MemoryService
from memory_core.integrations import (
    CaptureOutcome,
    CapturePolicy,
    ContextUpdate,
    ConversationMemory,
    DecisionsRelevanceGate,
    Exchange,
    RelevanceInput,
    RelevanceVerdict,
    Segment,
    Speaker,
    TurnRequest,
)
from memory_core.integrations.conversation import split_segments
from memory_core.memory.errors import RelevanceError, SchemaError
from memory_core.memory.models import (
    Eq,
    FieldDefinition,
    FieldType,
    ObservationMemory,
    ProjectScope,
    Range,
    RecallRequest,
    RegisterFieldRequest,
    TaskContext,
    UserScope,
)
from memory_core.runtime import MaintenancePolicy

DIMENSIONS = 64
UV = "I always use uv for Python packages."
SPINNAKER = "We deploy every service with Spinnaker pipelines."


class Embedder:
    """Hashed bag of words: shared words give a positive cosine, deterministic."""

    def __init__(self):
        self.batches = []

    async def embed(self, texts):
        self.batches.append(list(texts))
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
def runtime(tmp_path):
    embedder = Embedder()
    memory = MemoryCore(
        MemoryService(
            Database(tmp_path / "conversation.db"),
            embedding_spec=EmbeddingSpec(
                model_id="fixture", revision="1", dimensions=DIMENSIONS
            ),
            embedder=embedder,
        ),
        maintenance=MaintenancePolicy(background=False, dream_after_writes=10000),
    )
    yield memory, embedder
    memory.service.store.db.dispose()


def conversation(memory, gate, *, owner="alice", **policy):
    return ConversationMemory(
        memory,
        owner_id=owner,
        gate=gate,
        count_tokens=len,
        policy=CapturePolicy(**policy),
    )


def turn(text, *, task="chat", project="app", budget=20000, limit=5):
    return TurnRequest(
        context=TaskContext(task_id=task, project_id=project),
        user_text=text,
        max_tokens=budget,
        limit=limit,
    )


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
    segments, unjudged = split_segments(exchange, CapturePolicy(max_segment_chars=64))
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
        exchange, CapturePolicy(max_segment_chars=64, max_segments=4)
    )
    assert [len(s.text) for s in segments[:3]] == [64, 64, 22]
    assert (segments[3].text, unjudged) == ("one", 2)
    only_user, _ = split_segments(exchange, CapturePolicy(capture_assistant=False))
    assert {s.speaker for s in only_user} == {Speaker.USER}
    assert split_segments(Exchange(user_text=" \n?!\n"), CapturePolicy()) == ([], 0)


async def test_capture_gates_ranks_and_saves_with_embeddings(runtime):
    memory, embedder = runtime
    gate = Gate({"uv": (0.9, 0.5), "Spinnaker": (0.8, 1.0), "tabs": (0.7, 0.2)})
    chat = conversation(memory, gate, max_saved=2)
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
        ("Hello!", CaptureOutcome.IRRELEVANT),
        (UV, CaptureOutcome.SAVED),
        ("I indent with tabs.", CaptureOutcome.RANKED_OUT),
        ("Noted.", CaptureOutcome.IRRELEVANT),
        (SPINNAKER, CaptureOutcome.SAVED),
    ]
    assert len(report.saved) == 2
    # One gate call per turn and one embedding batch for the kept segments, by rank.
    assert len(gate.requests) == 1
    assert embedder.batches[-1] == [SPINNAKER, UV]

    hits = await recall(memory, "Spinnaker pipelines deploy")
    stored = hits[0].memory
    assert isinstance(stored, ObservationMemory)
    assert (stored.summary, stored.observation) == (SPINNAKER, SPINNAKER)
    assert stored.scope == ProjectScope(project_id="app")
    assert stored.source_refs == ["conversation:t1:assistant:4"]
    assert stored.metadata == {"speaker": "assistant", "importance": 1.0}
    by_user = await recall(
        memory, "packages", filter=Eq(field="speaker", value="user"), limit=10
    )
    assert [h.memory.summary for h in by_user] == [UV]
    important = await recall(
        memory, "deploy", filter=Range(field="importance", minimum=0.9), limit=10
    )
    assert [h.memory.summary for h in important] == [SPINNAKER]


async def test_next_turn_recalls_what_the_previous_turn_captured(runtime):
    memory, _ = runtime
    chat = conversation(memory, Gate({"uv": (0.9, 1.0)}))
    first = await chat.before_reply(turn("Remember this."))
    await chat.after_reply(first, Exchange(user_text=UV, assistant_text="Noted."))

    second = await chat.before_reply(turn("Which tool for Python packages?"))
    assert second.update is ContextUpdate.UPDATED
    assert [hit.memory.summary for hit in second.supporting] == [UV]
    assert UV in second.text and second.used_tokens == len(second.text)
    report = await chat.after_reply(
        second, Exchange(user_text="Which tool for Python packages?")
    )
    assert report.saved == []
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


async def test_repeated_statement_is_a_duplicate_not_a_second_memory(runtime):
    memory, _ = runtime
    chat = conversation(memory, Gate({"uv": (0.9, 1.0)}))
    context = TaskContext(task_id="chat", project_id="app")
    first = await chat.capture(context, Exchange(turn_id="t1", user_text=UV))
    again = await chat.capture(
        context, Exchange(turn_id="t2", user_text=UV, assistant_text=f"Yes. {UV}")
    )
    assert [s.outcome for s in first.segments] == [CaptureOutcome.SAVED]
    assert [s.outcome for s in again.segments] == [CaptureOutcome.DUPLICATE] * 2
    assert {s.memory_id for s in again.segments} == set(first.saved)
    assert again.saved == []
    assert len(await recall(memory, UV, limit=10)) == 1


async def test_capture_is_scoped_to_owner_and_project(runtime):
    memory, _ = runtime
    gate = Gate({"uv": (0.9, 1.0), "Spinnaker": (0.9, 1.0)})
    alice = conversation(memory, gate)
    await alice.capture(
        TaskContext(task_id="a", project_id="app"), Exchange(user_text=UV)
    )
    await alice.capture(TaskContext(task_id="b"), Exchange(user_text=SPINNAKER))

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
async def test_invalid_gate_output_saves_nothing(runtime, verdicts, error):
    memory, embedder = runtime

    async def gate(request):
        return verdicts(request.segments)

    report = await conversation(memory, gate).capture(
        TaskContext(task_id="chat", project_id="app"),
        Exchange(user_text=UV, assistant_text=SPINNAKER),
    )
    assert (report.error, report.segments, report.saved) == (error, [], [])
    assert embedder.batches == []


async def test_gate_failure_and_timeout_are_reported_not_raised(runtime):
    memory, _ = runtime

    async def broken(request):
        raise ConnectionError("offline")

    async def slow(request):
        await asyncio.sleep(5)
        return []

    context = TaskContext(task_id="chat", project_id="app")
    exchange = Exchange(user_text=UV)
    failed = await conversation(memory, broken).capture(context, exchange)
    timed_out = await conversation(memory, slow, gate_timeout_seconds=0.01).capture(
        context, exchange
    )
    assert (failed.error, timed_out.error) == ("ConnectionError", "TimeoutError")
    # A failed capture never blocks the next turn.
    chat = conversation(memory, broken)
    draft = await chat.before_reply(turn("hello"))
    assert (await chat.after_reply(draft, exchange)).error == "ConnectionError"
    assert (await chat.before_reply(turn("again"))).update is ContextUpdate.UNCHANGED


async def test_storage_failure_marks_kept_segments_failed(runtime):
    memory, _ = runtime
    await memory.call(
        RegisterFieldRequest(
            definition=FieldDefinition(name="importance", type=FieldType.KEYWORD)
        ),
        owner_id="alice",
    )
    report = await conversation(memory, Gate({"uv": (0.9, 1.0)})).capture(
        TaskContext(task_id="chat", project_id="app"),
        Exchange(user_text=f"Hi.\n\n{UV}"),
    )
    assert report.error == SchemaError.__name__
    assert [s.outcome for s in report.segments] == [
        CaptureOutcome.IRRELEVANT,
        CaptureOutcome.FAILED,
    ]
    assert report.saved == []


def test_requires_an_embedder(tmp_path):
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
    assert f"[S0] (user) {UV}" in call["input"]
    assert f"[S2] (assistant) {SPINNAKER}" in call["input"]
    questions = call["questions"]
    assert [q["name"] for q in questions] == [a["name"] for a in ANSWERS]
    assert [q["type"] for q in questions] == ["predicate", "score"] * 3
    assert "[S2]" in questions[4]["instructions"]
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


async def test_decisions_gate_drives_capture_end_to_end(runtime):
    memory, _ = runtime
    api = Decisions(ANSWERS)
    chat = conversation(memory, DecisionsRelevanceGate(api.create))
    report = await chat.capture(
        TaskContext(task_id="chat", project_id="app"),
        Exchange(user_text=UV, assistant_text=f"Noted.\n\n{SPINNAKER}"),
    )
    assert report.error is None
    assert [s.outcome for s in report.segments] == [
        CaptureOutcome.SAVED,
        CaptureOutcome.IRRELEVANT,
        CaptureOutcome.IRRELEVANT,
    ]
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
