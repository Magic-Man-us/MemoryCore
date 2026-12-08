"""Automatic per-turn recall and capture for an existing conversation.

Before a reply, the user's message is embedded and matched against the owner's index;
related memories are rendered for injection. After the reply, both sides of the exchange
are split into segments, judged by an injected relevance gate, ranked, and saved with
their embeddings. The host still owns the provider client, prompt, and owner identity.
"""

from __future__ import annotations

import asyncio
import re
from enum import StrEnum
from typing import Annotated, Protocol
from uuid import uuid4

from pydantic import Field, TypeAdapter, computed_field

from memory_core.memory.errors import ConflictError, RelevanceError
from memory_core.memory.models import (
    Create,
    FieldDefinition,
    FieldType,
    Model,
    Nonempty,
    ObservationMemory,
    ProjectScope,
    RecallRequest,
    RecallResponse,
    RegisterFieldRequest,
    RememberRequest,
    RememberResponse,
    TaskContext,
    UserScope,
)
from memory_core.runtime.core import MemoryCore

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


class CaptureOutcome(StrEnum):
    SAVED = "saved"
    MERGED = "merged"
    DUPLICATE = "duplicate"
    IRRELEVANT = "irrelevant"
    RANKED_OUT = "ranked_out"
    FAILED = "failed"


class Segment(Model):
    index: SegmentIndex
    speaker: Speaker
    text: Nonempty


class RelevanceInput(Model):
    segments: list[Segment] = Field(min_length=1, max_length=MAX_GATED_SEGMENTS)


class RelevanceVerdict(Model):
    index: SegmentIndex
    # Probability that the segment holds durable information worth keeping.
    relevance: Probability
    # Rank among kept segments; 0 is trivial and 1 is essential.
    importance: Probability


VERDICTS_ADAPTER: TypeAdapter[list[RelevanceVerdict]] = TypeAdapter(
    list[RelevanceVerdict]
)


class RelevanceGate(Protocol):
    """Judges every supplied segment exactly once. It classifies; it never rewrites."""

    async def __call__(self, request: RelevanceInput) -> list[RelevanceVerdict]: ...


class CapturePolicy(Model):
    min_relevance: Probability = 0.6
    # Blended recall score at or above which a segment repeats an existing memory.
    duplicate_score: Probability = 0.9
    max_segment_chars: int = Field(default=800, ge=64, le=4096)
    max_segments: int = Field(default=48, ge=1, le=MAX_GATED_SEGMENTS)
    max_saved: int = Field(default=8, ge=1, le=MAX_GATED_SEGMENTS)
    capture_user: bool = True
    capture_assistant: bool = True
    gate_timeout_seconds: float = Field(default=10.0, gt=0, le=300)


class TurnRequest(Model):
    context: TaskContext
    user_text: MessageText
    max_tokens: TokenBudget
    limit: SupportingLimit = 5


class Exchange(Model):
    turn_id: TurnId = Field(default_factory=lambda: str(uuid4()))
    user_text: MessageText = ""
    assistant_text: MessageText = ""


class CapturedSegment(Model):
    segment: Segment
    relevance: Probability
    importance: Probability
    outcome: CaptureOutcome
    # The stored memory for saved/merged, or the existing memory a duplicate repeats.
    memory_id: str | None = None


class CaptureReport(Model):
    turn_id: TurnId
    segments: list[CapturedSegment] = Field(default_factory=list)
    # Segments beyond CapturePolicy.max_segments were never judged.
    unjudged_segments: int = Field(default=0, ge=0)
    # Exception type name. The reply was already delivered, so capture never raises.
    error: str | None = None

    @computed_field
    @property
    def saved(self) -> list[str]:
        return [
            item.memory_id
            for item in self.segments
            if item.memory_id is not None
            and item.outcome in (CaptureOutcome.SAVED, CaptureOutcome.MERGED)
        ]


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
    exchange: Exchange, policy: CapturePolicy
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
    """One instance per live conversation; reuse it across that conversation's turns."""

    def __init__(
        self,
        memory: MemoryCore,
        *,
        owner_id: Nonempty,
        gate: RelevanceGate,
        count_tokens: TokenCounter,
        policy: CapturePolicy | None = None,
    ) -> None:
        if memory.service.embedder is None:
            raise ValueError("conversation memory requires a configured Embedder")
        self.session = SessionContext(
            memory, owner_id=owner_id, count_tokens=count_tokens
        )
        self.policy = CapturePolicy.model_validate(policy or CapturePolicy())
        self._memory = memory
        self._embedder = memory.service.embedder
        self._owner_id = owner_id
        self._gate = gate
        self._fields_ready = False
        self._capture_lock = asyncio.Lock()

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
    ) -> CaptureReport:
        """Call once the provider confirmed the reply: acknowledge injection, then capture."""
        self.session.commit(draft)
        return await self.capture(draft.context, exchange)

    def reset(self) -> None:
        """The provider compacted or replaced its context; reinject a full snapshot next."""
        self.session.reset()

    async def capture(self, context: TaskContext, exchange: Exchange) -> CaptureReport:
        exchange = Exchange.model_validate(exchange.model_dump())
        segments, unjudged = split_segments(exchange, self.policy)
        results: list[CapturedSegment] = []
        error: str | None = None
        if segments:
            try:
                async with self._capture_lock:
                    await self._capture(context, exchange.turn_id, segments, results)
            except Exception as exc:  # noqa: BLE001 — capture must not fail a delivered reply
                error = type(exc).__name__
        return CaptureReport(
            turn_id=exchange.turn_id,
            segments=sorted(results, key=lambda item: item.segment.index),
            unjudged_segments=unjudged,
            error=error,
        )

    async def _judge(self, segments: list[Segment]) -> dict[int, RelevanceVerdict]:
        async with asyncio.timeout(self.policy.gate_timeout_seconds):
            raw = await self._gate(RelevanceInput(segments=segments))
        judged = VERDICTS_ADAPTER.validate_python(raw)
        verdicts = {verdict.index: verdict for verdict in judged}
        if len(verdicts) != len(judged) or verdicts.keys() != {
            segment.index for segment in segments
        }:
            raise RelevanceError("gate must judge every supplied segment exactly once")
        return verdicts

    async def _capture(
        self,
        context: TaskContext,
        turn_id: str,
        segments: list[Segment],
        results: list[CapturedSegment],
    ) -> None:
        verdicts = await self._judge(segments)
        ranked: list[tuple[Segment, RelevanceVerdict]] = []
        for segment in segments:
            verdict = verdicts[segment.index]
            if verdict.relevance >= self.policy.min_relevance:
                ranked.append((segment, verdict))
            else:
                results.append(_result(segment, verdict, CaptureOutcome.IRRELEVANT))
        ranked.sort(
            key=lambda pair: (-pair[1].importance, -pair[1].relevance, pair[0].index)
        )
        kept = ranked[: self.policy.max_saved]
        results.extend(
            _result(segment, verdict, CaptureOutcome.RANKED_OUT)
            for segment, verdict in ranked[self.policy.max_saved :]
        )
        if not kept:
            return
        # Every kept segment gets a result even when a later step fails.
        pending = {segment.index: (segment, verdict) for segment, verdict in kept}
        try:
            await self._ensure_fields()
            vectors = await self._embedder.embed([segment.text for segment, _ in kept])
            if len(vectors) != len(kept):
                raise RelevanceError("embedder must return one vector per segment")
            for (segment, verdict), vector in zip(kept, vectors, strict=True):
                results.append(
                    await self._store(context, turn_id, segment, verdict, vector)
                )
                del pending[segment.index]
        finally:
            results.extend(
                _result(segment, verdict, CaptureOutcome.FAILED)
                for segment, verdict in pending.values()
            )

    async def _ensure_fields(self) -> None:
        if self._fields_ready:
            return
        for definition in (SPEAKER_FIELD, IMPORTANCE_FIELD):
            # Idempotent for an identical definition; a different one fails explicitly.
            await self._memory.call(
                RegisterFieldRequest(definition=definition), owner_id=self._owner_id
            )
        self._fields_ready = True

    async def _store(
        self,
        context: TaskContext,
        turn_id: str,
        segment: Segment,
        verdict: RelevanceVerdict,
        vector: list[float],
    ) -> CapturedSegment:
        recalled = await self._memory.call(
            RecallRequest(
                query=segment.text,
                project_id=context.project_id,
                limit=1,
                embedding=vector,
            ),
            owner_id=self._owner_id,
        )
        if not isinstance(recalled, RecallResponse):
            raise TypeError("recall returned an unexpected response")
        if recalled.hits and recalled.hits[0].score >= self.policy.duplicate_score:
            return _result(
                segment, verdict, CaptureOutcome.DUPLICATE, recalled.hits[0].memory.id
            )
        request = RememberRequest(
            memory=ObservationMemory(
                scope=ProjectScope(project_id=context.project_id)
                if context.project_id
                else UserScope(),
                summary=segment.text,
                observation=segment.text,
                source_refs=[
                    f"conversation:{turn_id}:{segment.speaker.value}:{segment.index}"
                ],
                metadata={
                    SPEAKER_FIELD.name: segment.speaker.value,
                    IMPORTANCE_FIELD.name: round(verdict.importance, 4),
                },
            ),
            embedding=vector,
        )
        try:
            stored = await self._memory.call(request, owner_id=self._owner_id)
        except ConflictError:
            # Another writer advanced the owner generation between inspect and commit.
            stored = await self._memory.call(request, owner_id=self._owner_id)
        if not isinstance(stored, RememberResponse):
            raise TypeError("remember returned an unexpected response")
        return _result(
            segment,
            verdict,
            CaptureOutcome.SAVED
            if isinstance(stored.decision, Create)
            else CaptureOutcome.MERGED,
            stored.memory.id,
        )


def _result(
    segment: Segment,
    verdict: RelevanceVerdict,
    outcome: CaptureOutcome,
    memory_id: str | None = None,
) -> CapturedSegment:
    return CapturedSegment(
        segment=segment,
        relevance=verdict.relevance,
        importance=verdict.importance,
        outcome=outcome,
        memory_id=memory_id,
    )
