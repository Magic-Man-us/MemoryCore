"""Evaluate a configured reasoning callback against explicit, reviewable labels."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
from pathlib import Path

from pydantic import TypeAdapter

from memory_core.memory.models import Create
from memory_core.memory.reconciliation import conservative_reconciliation
from memory_core.memory.reconciliation_evaluation import (
    DecisionResult,
    ReconciliationCase,
    evaluate_reconciliation,
)
from memory_core.runtime.reasoning import StructuredReasoner


async def run(args: argparse.Namespace) -> dict[str, object]:
    """Evaluate the selected decision source and expose target/revision mistakes."""
    fixture = json.loads(Path(args.fixture).read_text())
    cases = TypeAdapter(list[ReconciliationCase]).validate_python(fixture["cases"])
    if args.provider:
        module, attribute = args.provider.split(":", 1)
        # Explicit trusted host callback. Importing arbitrary modules executes code.
        generate = getattr(importlib.import_module(module), attribute)
        reconciler = StructuredReasoner(generate).reconcile
    elif getattr(args, "service_default", False):

        async def reconciler(memory, neighbors):
            return conservative_reconciliation(memory, neighbors)

    else:

        async def reconciler(memory, neighbors):
            return Create()

    report = await evaluate_reconciliation(
        reconciler, cases, timeout_seconds=args.timeout
    )
    wrong_targets = []
    wrong_revisions = []
    cases_by_id = {case.id: case for case in cases}
    for result in report.results:
        if not isinstance(result, DecisionResult):
            continue
        case = cases_by_id[result.case_id]
        actual = result.decision
        # Compare target/revision independently of action, against all valid labels.
        if isinstance(actual, Create):
            target_correct = any(isinstance(label, Create) for label in case.acceptable)
            revision_correct = True
        else:
            matching_targets = [
                label
                for label in case.acceptable
                if not isinstance(label, Create) and label.target_id == actual.target_id
            ]
            target_correct = bool(matching_targets)
            revision_correct = not matching_targets or any(
                label.expected_revision == actual.expected_revision
                for label in matching_targets
            )
        detail = {
            "case_id": case.id,
            "expected": [label.model_dump(mode="json") for label in case.acceptable],
            "actual": actual.model_dump(mode="json"),
        }
        if not target_correct:
            wrong_targets.append(detail)
        if not revision_correct:
            wrong_revisions.append(detail)
    return {
        "provider": args.provider
        or (
            "service conservative default (no AI)"
            if getattr(args, "service_default", False)
            else "always-create baseline (no AI)"
        ),
        "fixture": fixture["description"],
        "evaluation": report.model_dump(mode="json"),
        "wrong_targets": wrong_targets,
        "wrong_revisions": wrong_revisions,
        "interpretation": (
            "Curated smoke labels, not independent model validation. "
            "Decisions were scored but never applied. Correct action alone is "
            "insufficient: target ID and revision must also match."
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the benchmark CLI with explicit, exclusive decision sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--service-default",
        action="store_true",
        help="Use the service conservative exact-equivalence default (no AI)",
    )
    source.add_argument(
        "--provider", help="Trusted module:async_generate accepting a ReasoningRequest"
    )
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument(
        "--fixture",
        default=str(
            Path(__file__).resolve().parents[1] / "tests/fixtures/reconciliation.json"
        ),
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    print(json.dumps(asyncio.run(run(args)), indent=2))
