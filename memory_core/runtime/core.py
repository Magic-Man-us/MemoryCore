"""Provider-neutral task memory facade; Python and tools share this dispatcher."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Self, TypedDict, Unpack, overload

from pydantic import BaseModel
from sqlalchemy import bindparam, text

from memory_core.memory.errors import ConflictError, ContextRequiredError, SchemaError
from memory_core.memory.metadata import Registry
from memory_core.memory.models import (
    DescribeSchemaRequest,
    EmbeddingSpec,
    SchemaResponse,
    TaskContext,
)
from memory_core.memory.service import MemoryService
from memory_core.storage import Database
from memory_core.storage.codec import JSON_VALUE

from .knowledge import is_current
from .models import (
    KNOWLEDGE_ADAPTER,
    REQUEST_ADAPTER,
    BeginTaskRequest,
    CaptureResponse,
    CompleteTaskRequest,
    ContextContribution,
    ContextInput,
    JobStatus,
    KnowledgeResponse,
    KnowledgeResult,
    MaintenancePolicy,
    MaintenanceResponse,
    MaintenanceStatusRequest,
    OutcomeStatus,
    PreparedTask,
    PrepareTaskRequest,
    RecordFindingRequest,
    RequireKnowledgeRequest,
    ResolvedKnowledge,
    RetryJobRequest,
    RetryResponse,
    ReviewJobRequest,
    ReviewResponse,
    UnresolvedKnowledge,
)
from .queue import Queue, canonical
from .worker import Worker

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path
    from types import TracebackType

    from pydantic import JsonValue
    from sqlalchemy.orm import Session

    from memory_core.indexing.semantic import IndexPolicy
    from memory_core.memory.interfaces import DreamPlanner, Embedder, Reconciler
    from memory_core.memory.models import (
        ContextResponse,
        DreamApplyRequest,
        DreamPlanRequest,
        DreamResponse,
        FieldResponse,
        FieldsResponse,
        ListFieldsRequest,
        ListValuesRequest,
        Nonempty,
        PreferencesResponse,
        PrepareContextRequest,
        RecallRequest,
        RecallResponse,
        RegisterFieldRequest,
        RememberRequest,
        RememberResponse,
        ResolvePreferencesRequest,
        ValuesResponse,
    )

    from .metrics import MemoryMeasurements
    from .models import Finding, RuntimeRequestInput, RuntimeResponse, TaskResponse
    from .providers import ContextResolver, KnowledgeEvaluator, Researcher
    from .queue import TransactionGuard
    from .retention import ReclaimReport, RetentionPolicy, RetentionResult
    from .task import TaskSession

    class RuntimeOptions(TypedDict, total=False):
        maintenance: MaintenancePolicy | dict[str, JsonValue] | None
        retention: RetentionPolicy | dict[str, JsonValue] | None
        researcher: Researcher | None
        knowledge_evaluator: KnowledgeEvaluator | None
        context_resolvers: Iterable[ContextResolver]


class MemoryCore:
    """Owns lifecycle orchestration around a MemoryService; never infers owner identity."""

    def __init__(
        self,
        service: MemoryService,
        *,
        maintenance: MaintenancePolicy | dict[str, JsonValue] | None = None,
        retention: RetentionPolicy | dict[str, JsonValue] | None = None,
        researcher: Researcher | None = None,
        knowledge_evaluator: KnowledgeEvaluator | None = None,
        context_resolvers: Iterable[ContextResolver] = (),
    ) -> None:
        from .retention import RetentionPolicy

        self.retention = RetentionPolicy.model_validate(retention or RetentionPolicy())
        self.service = service
        self.policy = MaintenancePolicy.model_validate(
            maintenance or MaintenancePolicy()
        )
        if self.policy.lease_seconds <= self.policy.job_timeout_seconds:
            raise ValueError("lease_seconds must exceed job_timeout_seconds")
        if service._commit_observer is not None:
            raise ValueError("a service can have only one lifecycle runtime")
        self.researcher = researcher
        self.knowledge_evaluator = knowledge_evaluator
        self.context_resolvers = tuple(context_resolvers)
        self.queue = Queue(service, self.policy)
        service._commit_observer = self.queue.schedule_dream
        self.worker = Worker(self)

    async def __aenter__(self) -> Self:
        if self.policy.background:
            await self.worker.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.worker.stop()
        await self.service.checkpoint_indexes(force=True)

    async def maintain(self, *, owner_id: str) -> RetentionResult:
        from .retention import maintain

        return await maintain(self, owner_id)

    async def reclaim_storage(self, *, pages: int = 256) -> ReclaimReport:
        from .retention import reclaim

        return await reclaim(self, pages=pages)

    async def measurements(self, *, owner_id: str) -> MemoryMeasurements:
        """Sample owner counts and whole-database disk usage without loading memories."""
        from .metrics import measure

        return await asyncio.to_thread(measure, self, owner_id)

    def task(
        self, *, owner_id: str, context: TaskContext, objective: Nonempty
    ) -> TaskSession:
        from .task import TaskSession

        return TaskSession(self, owner_id, context, objective)

    @overload
    async def call(
        self,
        request: BeginTaskRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> TaskResponse: ...
    @overload
    async def call(
        self,
        request: PrepareTaskRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> PreparedTask: ...
    @overload
    async def call(
        self,
        request: RequireKnowledgeRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> KnowledgeResponse: ...
    @overload
    async def call(
        self,
        request: RecordFindingRequest | CompleteTaskRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> CaptureResponse: ...
    @overload
    async def call(
        self,
        request: MaintenanceStatusRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> MaintenanceResponse: ...
    @overload
    async def call(
        self,
        request: RetryJobRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> RetryResponse: ...
    @overload
    async def call(
        self,
        request: ReviewJobRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> ReviewResponse: ...
    @overload
    async def call(
        self,
        request: RememberRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> RememberResponse: ...
    @overload
    async def call(
        self,
        request: RecallRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> RecallResponse: ...
    @overload
    async def call(
        self,
        request: ResolvePreferencesRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> PreferencesResponse: ...
    @overload
    async def call(
        self,
        request: PrepareContextRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> ContextResponse: ...
    @overload
    async def call(
        self,
        request: DescribeSchemaRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> SchemaResponse: ...
    @overload
    async def call(
        self,
        request: ListFieldsRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> FieldsResponse: ...
    @overload
    async def call(
        self,
        request: RegisterFieldRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> FieldResponse: ...
    @overload
    async def call(
        self,
        request: ListValuesRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> ValuesResponse: ...
    @overload
    async def call(
        self,
        request: DreamPlanRequest | DreamApplyRequest,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> DreamResponse: ...
    @overload
    async def call(
        self,
        request: RuntimeRequestInput,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> RuntimeResponse: ...
    async def call(
        self,
        request: RuntimeRequestInput,
        *,
        owner_id: str,
        _transaction_guard: TransactionGuard | None = None,
    ) -> RuntimeResponse:
        if not owner_id:
            raise ValueError("authenticated owner must be nonempty")
        request = REQUEST_ADAPTER.validate_python(
            request.model_dump(mode="json")
            if isinstance(request, BaseModel)
            else request
        )
        if isinstance(request, BeginTaskRequest):
            return await self._begin(request, owner_id)
        if isinstance(request, PrepareTaskRequest):
            return await self._prepare_task(request, owner_id)
        if isinstance(request, RequireKnowledgeRequest):
            from .knowledge import resolve

            return await resolve(
                self, request, owner_id, transaction_guard=_transaction_guard
            )
        if isinstance(request, (RecordFindingRequest, CompleteTaskRequest)):
            return await asyncio.to_thread(
                self._record, request, owner_id, transaction_guard=_transaction_guard
            )
        if isinstance(request, MaintenanceStatusRequest):
            return await asyncio.to_thread(self._status, request, owner_id)
        if isinstance(request, RetryJobRequest):
            return await asyncio.to_thread(self._retry, request, owner_id)
        if isinstance(request, ReviewJobRequest):
            return await asyncio.to_thread(self._review, request, owner_id)
        response = await self.service.call(request, owner_id=owner_id)
        if isinstance(response, SchemaResponse):
            return response.model_copy(
                update={"request_schema": REQUEST_ADAPTER.json_schema()}
            )
        return response

    async def record_finding(
        self,
        request: RecordFindingRequest,
        *,
        owner_id: str,
        metadata: Mapping[str, str | float],
    ) -> CaptureResponse:
        """Record a finding and merge trusted host metadata into its captured memory.

        Host-only: `metadata` is not part of the request schema, so a model that is
        given the record_finding operation cannot set it.
        """
        if not owner_id:
            raise ValueError("authenticated owner must be nonempty")
        request = RecordFindingRequest.model_validate(request.model_dump(mode="json"))
        return await asyncio.to_thread(
            self._record, request, owner_id, capture_metadata=dict(metadata)
        )

    async def _begin(self, request: BeginTaskRequest, owner: str) -> TaskResponse:
        def existing() -> TaskResponse | None:
            with (
                self.service._owner_lock(owner),
                self.service.store.read_transaction(owner) as session,
            ):
                row = session.execute(
                    text(
                        "SELECT objective,context FROM memory_tasks WHERE owner=:o AND id=:t"
                    ),
                    {"o": owner, "t": request.context.task_id},
                ).first()
                if row:
                    saved = self.queue.task(session, owner, request.context.task_id)
                    # Resume accepts omitted inferred values, but never changed explicit inputs.
                    if (
                        saved.objective != request.objective
                        or saved.context.project_id != request.context.project_id
                        or any(
                            saved.context.attributes.get(k) != v
                            for k, v in request.context.attributes.items()
                        )
                    ):
                        raise ConflictError(
                            "task ID reused with different context/objective"
                        )
                    return saved
            return None

        saved = await asyncio.to_thread(existing)
        if saved is not None:
            return saved
        schema = await self.service.call(DescribeSchemaRequest(), owner_id=owner)
        registry = Registry(schema.fields)
        attributes, sources = {}, {}
        for resolver in self.context_resolvers:
            async with asyncio.timeout(self.policy.provider_timeout_seconds):
                contribution = ContextContribution.model_validate(
                    await resolver(
                        ContextInput(
                            context=request.context.model_copy(deep=True),
                            objective=request.objective,
                            fields=[f.model_copy(deep=True) for f in schema.fields],
                        )
                    )
                )
            normalized = registry.normalize(contribution.attributes)
            explicit = registry.normalize(request.context.attributes)
            for name, value in normalized.items():
                if name in explicit:
                    continue
                if name in attributes and attributes[name] != value:
                    raise SchemaError(f"context resolvers disagree on {name}")
                attributes[name], sources[name] = value, contribution.source
        explicit = registry.normalize(request.context.attributes)
        attributes.update(explicit)
        sources.update({name: "caller" for name in explicit})
        context = TaskContext(
            task_id=request.context.task_id,
            project_id=request.context.project_id,
            attributes=attributes,
        )

        def save() -> TaskResponse:
            with (
                self.service._owner_lock(owner),
                self.queue.transaction(owner) as session,
            ):
                session.execute(
                    text(
                        """INSERT OR IGNORE INTO memory_tasks
                    (owner,id,context,objective,sources) VALUES (:o,:t,:c,:q,:s)"""
                    ),
                    {
                        "o": owner,
                        "t": context.task_id,
                        "c": context.model_dump_json(),
                        "q": request.objective,
                        "s": JSON_VALUE.dump_json(sources).decode(),
                    },
                )
                saved = self.queue.task(session, owner, context.task_id)
                if saved.context != context or saved.objective != request.objective:
                    raise ConflictError(
                        "concurrent task initialization changed context"
                    )
                return saved

        return await asyncio.to_thread(save)

    def _record(
        self,
        request: RecordFindingRequest | CompleteTaskRequest,
        owner: str,
        *,
        capture_metadata: dict[str, str | float] | None = None,
        transaction_guard: TransactionGuard | None = None,
    ) -> CaptureResponse:
        with self.service._owner_lock(owner), self.queue.transaction(owner) as session:
            if transaction_guard is not None:
                transaction_guard(session)
            self.queue.task(session, owner, request.task_id)
            if isinstance(request, RecordFindingRequest):
                return CaptureResponse(
                    job_ids=[
                        self._capture_finding(
                            session,
                            owner,
                            request.task_id,
                            "finding:" + request.event_id,
                            request.finding,
                            capture_metadata=capture_metadata,
                        )
                    ]
                )
            serialized = canonical(request)
            old = session.execute(
                text("SELECT completion FROM memory_tasks WHERE owner=:o AND id=:t"),
                {"o": owner, "t": request.task_id},
            ).scalar_one()
            if old is not None:
                if old != serialized:
                    raise ConflictError("task completion is immutable")
                event_ids = [f"completion:{i}" for i in range(len(request.findings))]
                event_ids.append("outcome")
                lookup = text(
                    """SELECT id, job_id FROM memory_events
                       WHERE owner=:o AND task_id=:t AND id IN :ids
                       UNION ALL
                       SELECT id, job_id FROM memory_event_archives
                       WHERE owner=:o AND task_id=:t AND id IN :ids"""
                ).bindparams(bindparam("ids", expanding=True))
                rows = session.execute(
                    lookup, {"o": owner, "t": request.task_id, "ids": event_ids}
                )
                jobs_by_event = {event_id: job_id for event_id, job_id in rows}
                return CaptureResponse(
                    job_ids=[jobs_by_event[key] for key in event_ids]
                )
            if request.outcome.status == OutcomeStatus.SUCCEEDED:
                self.assert_gaps(session, owner, request.task_id)
            jobs = [
                self._capture_finding(
                    session, owner, request.task_id, f"completion:{i}", finding
                )
                for i, finding in enumerate(request.findings)
            ]
            jobs.append(
                self.queue.capture(
                    session,
                    owner,
                    request.task_id,
                    "outcome",
                    {
                        "outcome": request.outcome.model_dump(mode="json"),
                        "captured_at": datetime.now(UTC).isoformat(),
                    },
                )
            )
            session.execute(
                text("UPDATE memory_tasks SET completion=:c WHERE owner=:o AND id=:t"),
                {"o": owner, "t": request.task_id, "c": serialized},
            )
            return CaptureResponse(job_ids=jobs)

    def _capture_finding(
        self,
        session: Session,
        owner: str,
        task_id: str,
        event_id: str,
        finding: Finding,
        *,
        capture_metadata: dict[str, str | float] | None = None,
    ) -> str:
        # Use the existing timestamp on replay; event content, not retry time, determines identity.
        old = session.execute(
            text(
                "SELECT payload FROM memory_events WHERE owner=:o AND task_id=:t AND id=:id"
            ),
            {"o": owner, "t": task_id, "id": event_id},
        ).scalar_one_or_none()
        captured_at = (
            JSON_VALUE.validate_json(old)["captured_at"]
            if old
            else datetime.now(UTC).isoformat()
        )
        return self.queue.capture(
            session,
            owner,
            task_id,
            event_id,
            {
                **(
                    {"capture_metadata": dict(capture_metadata)}
                    if capture_metadata
                    else {}
                ),
                "finding": finding.model_dump(mode="json"),
                "captured_at": captured_at,
            },
        )

    @staticmethod
    def assert_gaps(session: Session, owner: str, task_id: str) -> None:
        for row in session.execute(
            text("SELECT gap,result FROM memory_gaps WHERE owner=:o AND task_id=:t"),
            {"o": owner, "t": task_id},
        ).mappings():
            if not is_current(session, owner, row["gap"], row["result"]):
                raise ContextRequiredError(
                    "task has unresolved or expired knowledge gaps"
                )

    def _status(
        self, request: MaintenanceStatusRequest, owner: str
    ) -> MaintenanceResponse:
        with (
            self.service._owner_lock(owner),
            self.service.store.read_transaction(owner) as session,
        ):
            condition = " AND status=:s" if request.status else ""
            rows = (
                session.execute(
                    text(
                        "SELECT * FROM memory_jobs WHERE owner=:o"
                        + condition
                        + " ORDER BY id LIMIT :n OFFSET :offset"
                    ),
                    {
                        "o": owner,
                        "s": request.status,
                        "n": request.limit + 1,
                        "offset": request.offset,
                    },
                )
                .mappings()
                .all()
            )
            return MaintenanceResponse(
                jobs=[self.queue.view(r) for r in rows[: request.limit]],
                next_offset=(
                    request.offset + request.limit
                    if len(rows) > request.limit
                    else None
                ),
            )

    def _review(self, request: ReviewJobRequest, owner: str) -> ReviewResponse:
        with self.service._owner_lock(owner), self.queue.transaction(owner) as session:
            row = (
                session.execute(
                    text("SELECT * FROM memory_jobs WHERE owner=:o AND id=:id"),
                    {"o": owner, "id": request.job_id},
                )
                .mappings()
                .one_or_none()
            )
            if row is None or row["status"] != JobStatus.PROPOSED:
                raise ConflictError("job is not awaiting review")
            result = JSON_VALUE.validate_json(row["result"])
            if (
                request.accept
                and result["generation"]
                != self.service.store.state(session, owner)["generation"]
            ):
                raise ConflictError("proposal is stale; retry the job to replan")
            result["approved"] = request.accept
            session.execute(
                text(
                    """UPDATE memory_jobs SET status=:s,result=:r,attempts=0,available=0
                WHERE owner=:o AND id=:id"""
                ),
                {
                    "o": owner,
                    "id": request.job_id,
                    "s": JobStatus.PENDING if request.accept else JobStatus.REJECTED,
                    "r": JSON_VALUE.dump_json(result).decode(),
                },
            )
            row = (
                session.execute(
                    text("SELECT * FROM memory_jobs WHERE owner=:o AND id=:id"),
                    {"o": owner, "id": request.job_id},
                )
                .mappings()
                .one()
            )
            return ReviewResponse(job=self.queue.view(row))

    def _retry(self, request: RetryJobRequest, owner: str) -> RetryResponse:
        with self.service._owner_lock(owner), self.queue.transaction(owner) as session:
            changed = session.execute(
                text(
                    """UPDATE memory_jobs SET status='pending',
                attempts=0,available=0,result=NULL,error=NULL,token=NULL,lease_until=NULL
                WHERE owner=:o AND id=:id AND status IN ('failed','proposed','rejected')"""
                ),
                {"o": owner, "id": request.job_id},
            ).rowcount  # pyright: ignore[reportAttributeAccessIssue]  # a DML execute returns a CursorResult
            if not changed:
                raise ConflictError(
                    "only failed, proposed, or rejected jobs may be retried"
                )
            row = (
                session.execute(
                    text("SELECT * FROM memory_jobs WHERE owner=:o AND id=:id"),
                    {"o": owner, "id": request.job_id},
                )
                .mappings()
                .one()
            )
            return RetryResponse(job=self.queue.view(row))

    async def prepare_task_context(
        self,
        context: TaskContext,
        *,
        owner_id: str,
        query: str | None = None,
        limit: int = 5,
    ) -> ContextResponse:
        from memory_core.memory.models import PrepareContextRequest

        return await self.call(
            PrepareContextRequest(context=context, query=query, limit=limit),
            owner_id=owner_id,
        )

    @classmethod
    def local(
        cls,
        path: str | Path,
        *,
        embedding_spec: EmbeddingSpec | dict[str, JsonValue],
        embedder: Embedder | None,
        reconciler: Reconciler | None = None,
        dream_planner: DreamPlanner | None = None,
        max_cached_owners: int = 16,
        index_policy: IndexPolicy | dict[str, JsonValue] | None = None,
        **kwargs: Unpack[RuntimeOptions],
    ) -> Self:
        """Create a local runtime with optional reasoning/research providers."""
        service = MemoryService(
            Database(path),
            embedding_spec=EmbeddingSpec.model_validate(embedding_spec),
            embedder=embedder,
            reconciler=reconciler,
            dream_planner=dream_planner,
            max_cached_owners=max_cached_owners,
            index_policy=index_policy,
        )
        return cls(service, **kwargs)

    async def _prepare_task(
        self,
        request: PrepareTaskRequest,
        owner: str,
        *,
        cached: PreparedTask | None = None,
    ) -> PreparedTask:
        def load() -> TaskResponse:
            with (
                self.service._owner_lock(owner),
                self.service.store.read_transaction(
                    owner, embedding_spec=self.service.spec.model_dump_json()
                ) as session,
            ):
                return self.queue.task(session, owner, request.task_id)

        task = await asyncio.to_thread(load)
        response = None
        if (
            cached is not None
            and cached.context == task.context
            and cached.objective == task.objective
        ):
            try:
                await self.service.validate_context(
                    cached.receipt, task.context, owner_id=owner
                )
                response = cached
            except ContextRequiredError:
                pass
        if response is None:
            response = await self.service.prepare_task_context(
                task.context, owner_id=owner, query=task.objective
            )

        def collect() -> dict[str, KnowledgeResult]:
            with (
                self.service._owner_lock(owner),
                self.service.store.read_transaction(
                    owner, embedding_spec=self.service.spec.model_dump_json()
                ) as session,
            ):
                current = self.queue.task(session, owner, request.task_id)
                if request.guard:
                    if current.outcome is not None:
                        raise ConflictError("task is already complete")
                    if response.preferences.conflicts:
                        raise ContextRequiredError(
                            "resolve preference conflicts before acting"
                        )
                    self.assert_gaps(session, owner, request.task_id)
                knowledge = {}
                for row in session.execute(
                    text(
                        "SELECT id,gap,result FROM memory_gaps WHERE owner=:o AND task_id=:t"
                    ),
                    {"o": owner, "t": request.task_id},
                ).mappings():
                    result = (
                        KNOWLEDGE_ADAPTER.validate_json(row["result"])
                        if row["result"]
                        else UnresolvedKnowledge(reason="Research is pending")
                    )
                    if isinstance(result, ResolvedKnowledge) and not is_current(
                        session, owner, row["gap"], row["result"]
                    ):
                        result = UnresolvedKnowledge(
                            reason="Evidence expired; resolve the gap again"
                        )
                    knowledge[row["id"]] = result
                return knowledge

        knowledge = await asyncio.to_thread(collect)
        if request.guard:
            await self.service.validate_context(
                response.receipt, task.context, owner_id=owner
            )
        return PreparedTask(
            **response.model_dump(
                exclude={"operation", "context", "objective", "knowledge"}
            ),
            context=task.context,
            objective=task.objective,
            knowledge=knowledge,
        )
