"""Automatic per-turn recall and capture for an existing conversation.

Before a reply, the user's message is matched against the owner's index. After the
reply, both sides of the exchange are split into segments, an injected gate judges
them, and the selected ones are recorded as findings on the conversation's task.

This module selects; it never writes memory. The runtime queue and worker stay the
only write path, so reconciliation, review policy, retries, and replay are theirs.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Protocol
from uuid import uuid4

from pydantic import AwareDatetime, Field, TypeAdapter, computed_field
from sqlalchemy import text

from memory_core.memory.errors import ConflictError, RelevanceError
from memory_core.memory.models import (
    Create,
    FieldDefinition,
    FieldType,
    Model,
    Nonempty,
    RecallRequest,
    RegisterFieldRequest,
    TaskContext,
)
from memory_core.runtime.core import MemoryCore
from memory_core.runtime.models import (
    BeginTaskRequest,
    CaptureApplied,
    CaptureResponse,
    Evidence,
    Finding,
    JobStatus,
    RecordFindingRequest,
)

from .session import (
    SessionContext,
    SessionContextRequest,
    SessionContextResponse,
    SupportingLimit,
    TokenBudget,
    TokenCounter,
)

Probability = Annotated[float, Field(ge=0, le=1)]
SegmentIndex = Annotated[int, Field(ge=0)]
TurnId = Annotated[str, Field(min_length=1, max_length=128)]
MessageText = Annotated[str, Field(max_length=1_000_000)]
MAX_GATED_SEGMENTS = 200
MAX_KNOWN_NOTES = 64
_QUERY_LIMIT = 4096
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"\w")


SPEAKER_FIELD = FieldDefinition(
    name="speaker",
    type=FieldType.KEYWORD,
    description="Who said a captured conversation segment: user or assistant.",
)
IMPORTANCE_FIELD = FieldDefinition(
    name="importance",
    type=FieldType.NUMBER,
    description="Relevance-gate importance of a captured segment, from 0 to 1.",
)


class Speaker(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class SegmentOutcome(StrEnum):
    SAVED = "saved"
    MERGED = "merged"
    DUPLICATE = "duplicate"
    QUEUED = "queued"
    IRRELEVANT = "irrelevant"
    RANKED_OUT = "ranked_out"
    FAILED = "failed"


class Segment(Model):
    index: SegmentIndex
    speaker: Speaker
    text: Nonempty


class RelevanceInput(Model):
    segments: list[Segment] = Field(min_length=1, max_length=MAX_GATED_SEGMENTS)
    # Memory already delivered to the model this turn; restating it is not new.
    known: list[Nonempty] = Field(default_factory=list, max_length=MAX_KNOWN_NOTES)


class RelevanceVerdict(Model):
    index: SegmentIndex
    # Probability that the segment holds durable, new information worth keeping.
    relevance: Probability
    # Rank among kept segments; 0 is trivial and 1 is essential.
    importance: Probability


VERDICTS_ADAPTER: TypeAdapter[list[RelevanceVerdict]] = TypeAdapter(
    list[RelevanceVerdict]
)


class RelevanceGate(Protocol):
    """Judges every supplied segment exactly once. It classifies; it never rewrites."""

    async def __call__(self, request: RelevanceInput) -> list[RelevanceVerdict]: ...


class _ConversationPolicy(Model):
    min_relevance: Probability = 0.6
    max_segment_chars: int = Field(default=800, ge=64, le=4096)
    max_segments: int = Field(default=48, ge=1, le=MAX_GATED_SEGMENTS)
    capture_user: bool = True
    capture_assistant: bool = True
    gate_timeout_seconds: float = Field(default=10.0, gt=0, le=300)


class SelectionPolicy(_ConversationPolicy):
    """Queue selected findings for background reconciliation."""

    max_selected: int = Field(default=8, ge=1, le=MAX_GATED_SEGMENTS)
    max_known: int = Field(default=16, ge=0, le=MAX_KNOWN_NOTES)


class CapturePolicy(_ConversationPolicy):
    """Process selected jobs before returning and filter near-duplicates on recall."""

    duplicate_score: Probability = 0.9
    max_saved: int = Field(default=8, ge=1, le=MAX_GATED_SEGMENTS)

    @property
    def max_selected(self) -> int:
        """Number of selected segments allowed per exchange."""
        return self.max_saved

    @property
    def max_known(self) -> int:
        """Maximum recalled notes supplied to the relevance gate."""
        return 16


class TurnRequest(Model):
    context: TaskContext
    user_text: MessageText
    max_tokens: TokenBudget
    limit: SupportingLimit = 5


class Exchange(Model):
    """One user message and its reply. Reuse the same instance to retry a capture."""

    turn_id: TurnId = Field(default_factory=lambda: str(uuid4()))
    user_text: MessageText = ""
    assistant_text: MessageText = ""
    # Part of each finding's identity: a replay must carry the original time.
    occurred_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))


class JudgedSegment(Model):
    segment: Segment
    relevance: Probability
    importance: Probability
    outcome: SegmentOutcome
    # The capture job that will reconcile a queued segment into memory.
    job_id: str | None = None
    memory_id: str | None = None


class ExchangeReport(Model):
    turn_id: TurnId
    segments: list[JudgedSegment] = Field(default_factory=list)
    # Segments beyond SelectionPolicy.max_segments were never judged.
    unjudged_segments: int = Field(default=0, ge=0)
    # Exception type name. The reply was already delivered, so capture never raises.
    error: str | None = None

    @computed_field
    @property
    def saved(self) -> list[str]:
        """Memory IDs confirmed as written by the runtime worker."""
        return [
            item.memory_id
            for item in self.segments
            if item.memory_id is not None
            and item.outcome in (SegmentOutcome.SAVED, SegmentOutcome.MERGED)
        ]

    @computed_field
    @property
    def job_ids(self) -> list[str]:
        return [item.job_id for item in self.segments if item.job_id is not None]


CaptureReport = ExchangeReport
CapturedSegment = JudgedSegment
CaptureOutcome = SegmentOutcome


def _paragraphs(text: str) -> list[str]:
    """Blank-line paragraphs; a fenced code block stays in its paragraph."""
    blocks: list[str] = []
    current: list[str] = []
    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if line.strip() or fenced:
            current.append(line.rstrip())
        elif current:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def _bounded(block: str, limit: int) -> list[str]:
    if len(block) <= limit:
        return [block]
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(block):
        while len(sentence) > limit:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:limit])
            sentence = sentence[limit:]
        joined = f"{current} {sentence}" if current else sentence
        if len(joined) <= limit:
            current = joined
        else:
            pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def split_segments(
    exchange: Exchange, policy: SelectionPolicy | CapturePolicy
) -> tuple[list[Segment], int]:
    """Ordered segments for the gate, plus how many exceeded the per-turn bound."""
    sources = (
        (Speaker.USER, exchange.user_text, policy.capture_user),
        (Speaker.ASSISTANT, exchange.assistant_text, policy.capture_assistant),
    )
    texts = [
        (speaker, piece.strip())
        for speaker, text, enabled in sources
        if enabled
        for block in _paragraphs(text)
        for piece in _bounded(block, policy.max_segment_chars)
        if _WORD.search(piece)
    ]
    segments = [
        Segment(index=index, speaker=speaker, text=text)
        for index, (speaker, text) in enumerate(texts[: policy.max_segments])
    ]
    return segments, len(texts) - len(segments)


class ConversationMemory:
    """One instance per live conversation; reuse it across that conversation's turns.

    The conversation is one runtime task (`context.task_id`). It is begun on first
    capture with `objective` and is never completed by this class.
    """

    def __init__(
        self,
        memory: MemoryCore,
        *,
        owner_id: Nonempty,
        gate: RelevanceGate,
        count_tokens: TokenCounter,
        objective: Nonempty = "Conversation",
        policy: SelectionPolicy | CapturePolicy | None = None,
    ) -> None:
        if memory.service.embedder is None:
            raise ValueError("conversation memory requires a configured Embedder")
        self._embedder = memory.service.embedder
        self.session = SessionContext(
            memory, owner_id=owner_id, count_tokens=count_tokens
        )
        self.policy = (
            policy
            if isinstance(policy, SelectionPolicy)
            else CapturePolicy.model_validate(policy or CapturePolicy())
        )
        self._fields_ready = False
        self.objective = objective
        self._memory = memory
        self._owner_id = owner_id
        self._gate = gate
        self._begun: dict[str, tuple[str, str]] = {}

    async def before_reply(self, request: TurnRequest) -> SessionContextResponse:
        """Recall for this message. Prepend `.text` to the prompt when nonempty."""
        query = request.user_text.strip()[:_QUERY_LIMIT]
        return await self.session.prepare(
            SessionContextRequest(
                context=request.context,
                query=query or None,
                max_tokens=request.max_tokens,
                limit=request.limit,
            )
        )

    async def after_reply(
        self, draft: SessionContextResponse, exchange: Exchange
    ) -> ExchangeReport:
        """Call once the provider confirmed the reply: acknowledge injection, then capture."""
        self.session.commit(draft)
        delivered = [
            *draft.preferences.effective,
            *(hit.memory for hit in draft.supporting),
        ]
        return await self.capture(
            draft.context, exchange, known=[memory.summary for memory in delivered]
        )

    def reset(self) -> None:
        """The provider compacted or replaced its context; reinject a full snapshot next."""
        self.session.reset()

    async def capture(
        self, context: TaskContext, exchange: Exchange, *, known: Sequence[str] = ()
    ) -> ExchangeReport:
        """Judge one exchange and queue the selected segments as findings."""
        # Frozen models can contain mutable containers. Snapshot task attributes
        # before awaiting providers so the digest and findings use identical input.
        context = TaskContext.model_validate(context.model_dump())
        exchange = Exchange.model_validate(exchange.model_dump())
        segments, unjudged = split_segments(exchange, self.policy)
        results: list[JudgedSegment] = []
        error: str | None = None
        try:
            await self._capture(context, exchange, segments, known, results)
        # Capture must not fail a delivered reply.
        except Exception as exc:  # noqa: BLE001
            error = type(exc).__name__
        return ExchangeReport(
            turn_id=exchange.turn_id,
            segments=sorted(results, key=lambda item: item.segment.index),
            unjudged_segments=unjudged,
            error=error,
        )

    async def _judge(
        self, segments: list[Segment], known: Sequence[str]
    ) -> dict[int, RelevanceVerdict]:
        limit = self.policy.max_segment_chars
        notes = list(dict.fromkeys(note[:limit] for note in known if note.strip()))
        async with asyncio.timeout(self.policy.gate_timeout_seconds):
            raw = await self._gate(
                RelevanceInput(segments=segments, known=notes[: self.policy.max_known])
            )
        judged = VERDICTS_ADAPTER.validate_python(raw)
        verdicts = {verdict.index: verdict for verdict in judged}
        if len(verdicts) != len(judged) or verdicts.keys() != {
            segment.index for segment in segments
        }:
            raise RelevanceError("gate must judge every supplied segment exactly once")
        return verdicts

    async def _selection(
        self,
        context: TaskContext,
        exchange: Exchange,
        segments: list[Segment],
        known: Sequence[str],
    ) -> dict[int, RelevanceVerdict]:
        """Persist the first successful judgment so retries cannot select new facts."""
        identity = hashlib.sha256(
            json.dumps(
                {
                    "context": context.model_dump(mode="json"),
                    "objective": self.objective,
                    "exchange": exchange.model_dump(mode="json"),
                    "segments": [item.model_dump(mode="json") for item in segments],
                    "min_relevance": self.policy.min_relevance,
                    "max_selected": self.policy.max_selected,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()

        def resolve(candidate: str | None = None) -> dict[int, RelevanceVerdict] | None:
            with (
                self._memory.service._owner_lock(self._owner_id),
                self._memory.queue.transaction(self._owner_id) as session,
            ):
                values = {
                    "owner": self._owner_id,
                    "task": context.task_id,
                    "turn": exchange.turn_id,
                }
                if candidate is not None:
                    session.execute(
                        text(
                            """INSERT OR IGNORE INTO memory_conversation_selections
                        (owner,task_id,turn_id,identity,verdicts,created_at)
                        VALUES (:owner,:task,:turn,:identity,:verdicts,:created)"""
                        ),
                        dict(
                            values,
                            identity=identity,
                            verdicts=candidate,
                            created=time.time(),
                        ),
                    )
                row = session.execute(
                    text(
                        """SELECT identity,verdicts FROM memory_conversation_selections
                    WHERE owner=:owner AND task_id=:task AND turn_id=:turn"""
                    ),
                    values,
                ).one_or_none()
                if row is None:
                    return None
                if row[0] != identity:
                    raise ConflictError("conversation turn reused with different input")
                if row[1] is None:
                    raise ConflictError("conversation turn replay window expired")
                return {
                    verdict.index: verdict
                    for verdict in VERDICTS_ADAPTER.validate_json(row[1])
                }

        saved = await asyncio.to_thread(resolve)
        if saved is not None:
            return saved
        judged = await self._judge(segments, known) if segments else {}
        serialized = VERDICTS_ADAPTER.dump_json(list(judged.values())).decode()
        saved = await asyncio.to_thread(resolve, serialized)
        assert saved is not None
        return saved

    async def _capture(
        self,
        context: TaskContext,
        exchange: Exchange,
        segments: list[Segment],
        known: Sequence[str],
        results: list[JudgedSegment],
    ) -> None:
        verdicts = await self._selection(context, exchange, segments, known)
        ranked: list[tuple[Segment, RelevanceVerdict]] = []
        for segment in segments:
            verdict = verdicts[segment.index]
            if verdict.relevance >= self.policy.min_relevance:
                ranked.append((segment, verdict))
            else:
                results.append(_result(segment, verdict, SegmentOutcome.IRRELEVANT))
        ranked.sort(
            key=lambda pair: (-pair[1].importance, -pair[1].relevance, pair[0].index)
        )
        selected = ranked[: self.policy.max_selected]
        results.extend(
            _result(segment, verdict, SegmentOutcome.RANKED_OUT)
            for segment, verdict in ranked[self.policy.max_selected :]
        )
        # Every selected segment gets a result even when a later step fails.
        pending = dict.fromkeys(range(len(selected)))
        try:
            if selected:
                await self._begin(context)
            vectors: dict[int, list[float]] = {}
            if selected and isinstance(self.policy, CapturePolicy):
                events = {
                    segment.index: f"conversation:{exchange.turn_id}:{segment.index}"
                    for segment, _ in selected
                }
                replayed = await asyncio.to_thread(
                    self._memory.queue.finding_events,
                    self._owner_id,
                    context.task_id,
                    list(events.values()),
                )
                fresh = [
                    segment
                    for segment, _ in selected
                    if events[segment.index] not in replayed
                ]
                if fresh:
                    batch = await self._embedder.embed(
                        [segment.text for segment in fresh]
                    )
                    if len(batch) != len(fresh):
                        raise RelevanceError(
                            "embedder must return one vector per segment"
                        )
                    vectors = {
                        segment.index: vector
                        for segment, vector in zip(fresh, batch, strict=True)
                    }
            for position, (segment, verdict) in enumerate(selected):
                result = await self._capture_segment(
                    context, exchange, segment, verdict, vectors.get(segment.index)
                )
                results.append(result)
                del pending[position]
        finally:
            results.extend(
                _result(*selected[position], SegmentOutcome.FAILED)
                for position in pending
            )

    async def _begin(self, context: TaskContext) -> None:
        # Cache the full input, including mutable attribute values, rather than just
        # the task ID. A changed context or objective must reach begin_task so the
        # runtime can reject an attempt to reuse another conversation's task.
        identity = (context.model_dump_json(), self.objective)
        if self._begun.get(context.task_id) == identity:
            return
        # Idempotent for the same context and objective; a mismatch fails explicitly.
        await self._memory.call(
            BeginTaskRequest(context=context, objective=self.objective),
            owner_id=self._owner_id,
        )
        self._begun[context.task_id] = identity

    async def _capture_segment(
        self,
        context: TaskContext,
        exchange: Exchange,
        segment: Segment,
        verdict: RelevanceVerdict,
        embedding: list[float] | None,
    ) -> JudgedSegment:
        event_id = f"conversation:{exchange.turn_id}:{segment.index}"
        metadata = None
        if isinstance(self.policy, CapturePolicy):
            if not self._fields_ready:
                for definition in (SPEAKER_FIELD, IMPORTANCE_FIELD):
                    await self._memory.call(
                        RegisterFieldRequest(definition=definition),
                        owner_id=self._owner_id,
                    )
                self._fields_ready = True
            if embedding is not None:
                recalled = await self._memory.call(
                    RecallRequest(
                        query=segment.text,
                        project_id=context.project_id,
                        limit=1,
                        embedding=embedding,
                    ),
                    owner_id=self._owner_id,
                )
                if (
                    recalled.hits
                    and recalled.hits[0].score >= self.policy.duplicate_score
                ):
                    return _result(
                        segment,
                        verdict,
                        SegmentOutcome.DUPLICATE,
                        memory_id=recalled.hits[0].memory.id,
                    )
            metadata = {
                "speaker": segment.speaker.value,
                "importance": round(verdict.importance, 4),
            }
        job_id = await self._record(
            context.task_id, exchange, segment, event_id, metadata
        )
        if metadata is not None:
            job = await self._memory.worker.run_capture(
                owner_id=self._owner_id, job_id=job_id, embedding=embedding
            )
            if job.status == JobStatus.DONE and isinstance(job.result, CaptureApplied):
                outcome = (
                    SegmentOutcome.SAVED
                    if isinstance(job.result.decision, Create)
                    else SegmentOutcome.MERGED
                )
                return _result(segment, verdict, outcome, job_id, job.result.memory_id)
            if job.status in (JobStatus.REJECTED, JobStatus.FAILED):
                return _result(segment, verdict, SegmentOutcome.FAILED, job_id)
        return _result(segment, verdict, SegmentOutcome.QUEUED, job_id)

    async def _record(
        self,
        task_id: str,
        exchange: Exchange,
        segment: Segment,
        event_id: str,
        metadata: dict[str, str | float] | None,
    ) -> str:
        request = RecordFindingRequest(
            task_id=task_id,
            event_id=event_id,
            finding=Finding(
                statement=segment.text,
                evidence=[
                    Evidence(
                        id=event_id,
                        uri=f"conversation:{exchange.turn_id}:{segment.speaker.value}:{segment.index}",
                        excerpt=segment.text,
                        observed_at=exchange.occurred_at,
                    )
                ],
            ),
        )
        if metadata is None:
            response = await self._memory.call(request, owner_id=self._owner_id)
        else:
            response = await asyncio.to_thread(
                self._memory._record, request, self._owner_id, capture_metadata=metadata
            )
        if not isinstance(response, CaptureResponse):
            raise TypeError("record_finding returned an unexpected response")
        return response.job_ids[0]


def _result(
    segment: Segment,
    verdict: RelevanceVerdict,
    outcome: SegmentOutcome,
    job_id: str | None = None,
    memory_id: str | None = None,
) -> JudgedSegment:
    return JudgedSegment(
        segment=segment,
        relevance=verdict.relevance,
        importance=verdict.importance,
        outcome=outcome,
        job_id=job_id,
        memory_id=memory_id,
    )
