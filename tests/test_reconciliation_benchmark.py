"""Benchmark decision-source selection and actionable target diagnostics."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from benchmarks import reconciliation_quality as benchmark
from memory_core.memory.models import AttachEvidence, Create, Supersede
from memory_core.memory.reconciliation import conservative_reconciliation
from memory_core.memory.reconciliation_evaluation import ReconciliationCase


def fixture_cases() -> list[ReconciliationCase]:
    """Load the reviewed smoke cases used by the CLI."""
    fixture = Path(__file__).parent / "fixtures/reconciliation.json"
    return TypeAdapter(list[ReconciliationCase]).validate_python(
        json.loads(fixture.read_text())["cases"]
    )


def test_service_default_and_provider_are_explicit_and_exclusive():
    parser = benchmark.build_parser()
    assert parser.parse_args([]).service_default is False
    assert parser.parse_args([]).provider is None
    assert parser.parse_args(["--service-default"]).service_default is True
    assert parser.parse_args(["--provider", "example:generate"]).provider == (
        "example:generate"
    )
    with pytest.raises(SystemExit):
        parser.parse_args(["--service-default", "--provider", "example:generate"])


async def test_default_baseline_and_service_default_have_distinct_results(tmp_path):
    case = next(case for case in fixture_cases() if case.id == "duplicate")
    # Observation timestamps are semantic content; pin exact equivalence explicitly.
    neighbor = case.neighbors[0].model_copy(
        update={"memory": case.memory.model_copy(update={"id": "stored"})}
    )
    case = case.model_copy(update={"neighbors": [neighbor]})
    fixture = tmp_path / "exact.json"
    fixture.write_text(
        json.dumps(
            {"description": "Exact duplicate", "cases": [case.model_dump(mode="json")]}
        )
    )
    parser = benchmark.build_parser()
    baseline = await benchmark.run(parser.parse_args(["--fixture", str(fixture)]))
    service = await benchmark.run(
        parser.parse_args(["--service-default", "--fixture", str(fixture)])
    )
    baseline_results = baseline["evaluation"]["results"]
    service_results = service["evaluation"]["results"]
    assert all(
        result["decision"] == {"action": "create"} for result in baseline_results
    )
    duplicate = next(
        result for result in service_results if result["case_id"] == "duplicate"
    )
    assert duplicate["status"] == "correct"
    assert duplicate["decision"]["action"] == "attach_evidence"
    assert service["provider"] == "service conservative default (no AI)"
    assert baseline["provider"] == "always-create baseline (no AI)"


def test_conservative_default_retains_first_exact_match_and_does_not_mutate():
    case = next(case for case in fixture_cases() if case.id == "duplicate")
    original = case.model_dump(mode="json")
    first = case.neighbors[0].model_copy(
        update={"memory": case.memory.model_copy(update={"id": "stored"})}
    )
    second = first.model_copy(
        update={
            "memory": first.memory.model_copy(
                update={"id": "second-match", "revision": 9}
            )
        }
    )
    assert conservative_reconciliation(case.memory, [first, second]) == AttachEvidence(
        target_id=first.memory.id, expected_revision=first.memory.revision
    )
    assert conservative_reconciliation(case.memory, [second, first]) == AttachEvidence(
        target_id="second-match", expected_revision=9
    )
    assert conservative_reconciliation(case.memory, []) == Create()
    assert case.model_dump(mode="json") == original
    unrelated = fixture_cases()[0]
    assert (
        conservative_reconciliation(unrelated.memory, unrelated.neighbors) == Create()
    )


async def test_report_lists_wrong_targets_even_with_wrong_action_and_revisions(
    tmp_path, monkeypatch
):
    sample = next(case for case in fixture_cases() if case.id == "duplicate")
    first = sample.neighbors[0].model_copy(
        update={"memory": sample.neighbors[0].memory.model_copy(update={"revision": 3})}
    )
    other = first.model_copy(
        update={
            "memory": first.memory.model_copy(
                update={"id": "other", "summary": "Another claim"}
            )
        }
    )
    sample = sample.model_copy(
        update={
            "neighbors": [first, other],
            "acceptable": [AttachEvidence(target_id="stored", expected_revision=3)],
        }
    )

    cases = []
    predictions = []
    for case_id, decision in [
        ("wrong-action-target", Supersede(target_id="other", expected_revision=3)),
        ("wrong-revision", AttachEvidence(target_id="stored", expected_revision=1)),
        ("missing-target", Create()),
        ("acceptable-create", Create()),
        ("second-label", AttachEvidence(target_id="other", expected_revision=3)),
        ("wrong-action-only", Supersede(target_id="stored", expected_revision=3)),
    ]:
        case = sample.model_copy(deep=True, update={"id": case_id})
        if case_id == "acceptable-create":
            case.acceptable.append(Create())
        if case_id == "second-label":
            case.acceptable.append(
                AttachEvidence(target_id="other", expected_revision=3)
            )
        cases.append(case.model_dump(mode="json"))
        predictions.append(decision.model_dump(mode="json"))
    fixture = tmp_path / "cases.json"
    fixture.write_text(
        json.dumps({"description": "Focused audit cases", "cases": cases})
    )
    outputs = iter(predictions)

    async def generate(request):
        assert request.operation == "reconcile"
        return next(outputs)

    monkeypatch.setattr(
        benchmark.importlib,
        "import_module",
        lambda name: SimpleNamespace(generate=generate),
    )
    report = await benchmark.run(
        Namespace(
            provider="trusted:generate",
            service_default=False,
            fixture=fixture,
            timeout=30,
        )
    )
    assert [entry["case_id"] for entry in report["wrong_targets"]] == [
        "wrong-action-target",
        "missing-target",
    ]
    assert [entry["case_id"] for entry in report["wrong_revisions"]] == [
        "wrong-revision"
    ]
    target = report["wrong_targets"][0]
    assert target["expected"] == [
        {"action": "attach_evidence", "target_id": "stored", "expected_revision": 3}
    ]
    assert target["actual"] == predictions[0]
    assert report["wrong_revisions"][0]["actual"]["expected_revision"] == 1
    assert report["evaluation"]["correct"] == 2
