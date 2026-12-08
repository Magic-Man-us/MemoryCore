"""Atomic reconciliation decisions with scope and revision checks."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sqlalchemy import text

from memory_core.storage.codec import canonical_json, encode_embedding

from .errors import ConflictError, SchemaError
from .models import (
    AttachEvidence,
    Create,
    FlagConflict,
    PreferenceMemory,
    PreserveException,
    ProjectScope,
    Status,
    Supersede,
)

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from .cache import OwnerCache
    from .models import Memory, MemoryHit, Reconciliation, TargetAction
    from .service import MemoryService


def equivalence_key(memory: Memory) -> str:
    """Canonical structured content; lifecycle and evidence do not change identity."""
    excluded = {
        "id",
        "created_at",
        "updated_at",
        "revision",
        "source_refs",
        "supersedes_id",
    }
    return canonical_json(memory.model_dump(mode="json", exclude=excluded))


def equivalent(a: Memory, b: Memory) -> bool:
    return equivalence_key(a) == equivalence_key(b)


def conservative_reconciliation(
    memory: Memory, neighbors: list[MemoryHit]
) -> Reconciliation:
    """Attach evidence to the first exact structured match, otherwise create."""
    for hit in neighbors:
        if equivalent(memory, hit.memory):
            return AttachEvidence(
                target_id=hit.memory.id, expected_revision=hit.memory.revision
            )
    return Create()


def validate_reconciliation_target(
    memory: Memory, target: Memory, decision: TargetAction
) -> None:
    """Validate a proposed change against the selected stored memory."""
    if target.revision != decision.expected_revision or target.status != Status.ACTIVE:
        raise ConflictError("target revision/status changed")
    if isinstance(decision, (AttachEvidence, Supersede, FlagConflict)):
        if target.kind != memory.kind or target.scope != memory.scope:
            raise SchemaError("merge/supersede requires the same kind and scope")
        if (
            isinstance(decision, Supersede)
            and isinstance(memory, PreferenceMemory)
            and isinstance(target, PreferenceMemory)
            and target.explicit
            and not memory.explicit
        ):
            raise SchemaError(
                "an inferred preference cannot supersede an explicit one; flag a conflict"
            )
        if (
            isinstance(memory, PreferenceMemory)
            and isinstance(target, PreferenceMemory)
        ) and (
            target.preference_key != memory.preference_key
            or target.applicability != memory.applicability
        ):
            raise SchemaError("preference keys and applicability must match")
        if (
            isinstance(decision, AttachEvidence)
            and isinstance(memory, PreferenceMemory)
            and isinstance(target, PreferenceMemory)
            and (canonical_json(target.value) != canonical_json(memory.value))
        ):
            raise SchemaError(
                "cannot attach contradictory preference values as evidence"
            )
    if isinstance(decision, PreserveException):
        if not isinstance(memory.scope, ProjectScope) or isinstance(
            target.scope, ProjectScope
        ):
            raise SchemaError(
                "an exception requires a project memory and global target"
            )
        if (
            not isinstance(memory, PreferenceMemory)
            or not isinstance(target, PreferenceMemory)
            or memory.preference_key != target.preference_key
        ):
            raise SchemaError("an exception requires matching preference keys")


def apply_reconciliation(
    service: MemoryService,
    session: Session,
    owner: str,
    cache: OwnerCache,
    memory: Memory,
    vector: list[float] | None,
    decision: Reconciliation,
    allowed: set[str],
    *,
    write: bool = True,
) -> tuple[Memory, int]:
    """Apply one reconciliation decision.

    ``write=False`` for maintenance (dream) applies: they must not count toward
    ``dream_after_writes``, or consolidation output schedules more consolidation.
    """
    if service.store.contains(session, owner, memory.id):
        raise ConflictError("new memory id already exists")
    target = None
    if not isinstance(decision, Create):
        target = cache.memories.get(decision.target_id)
        if target is None or target.id not in allowed:
            raise ConflictError(
                "reconciliation target is outside the authorized candidate set"
            )
        validate_reconciliation_target(memory, target, decision)
    generation = service.store.bump(
        session,
        owner,
        decision.action,
        {
            "new_id": memory.id,
            "target_id": None if isinstance(decision, Create) else decision.target_id,
            "sources": list(memory.source_refs),
        },
        write=write,
    )
    now = datetime.now(UTC)
    if isinstance(decision, AttachEvidence):
        # Every non-Create decision resolved and authorized its target above.
        assert target is not None
        updated = target.model_copy(
            update={
                "source_refs": sorted(set(target.source_refs + memory.source_refs)),
                "revision": target.revision + 1,
                "updated_at": now,
            }
        )
        raw = session.execute(
            text("SELECT embedding FROM memories_v1 WHERE owner=:o AND id=:id"),
            {"o": owner, "id": target.id},
        ).scalar_one()
        service.store.put(session, owner, updated, raw, generation)
        return updated, generation
    if isinstance(decision, (Supersede, FlagConflict)):
        status = (
            Status.SUPERSEDED if isinstance(decision, Supersede) else Status.DISPUTED
        )
        assert target is not None
        updated = target.model_copy(
            update={
                "status": status,
                "revision": target.revision + 1,
                "updated_at": now,
            }
        )
        raw = session.execute(
            text("SELECT embedding FROM memories_v1 WHERE owner=:o AND id=:id"),
            {"o": owner, "id": target.id},
        ).scalar_one()
        service.store.put(session, owner, updated, raw, generation)
        memory = memory.model_copy(
            update=(
                {"supersedes_id": target.id}
                if isinstance(decision, Supersede)
                else {"status": Status.DISPUTED}
            )
        )
    service.store.put(session, owner, memory, encode_embedding(vector), generation)
    return memory, generation
