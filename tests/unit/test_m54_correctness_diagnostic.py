from __future__ import annotations

import hashlib
import json
import socket
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from semanticflow.optimizer import m54_correctness_diagnostic as diagnostic
from semanticflow.optimizer.m54_correctness_diagnostic import (
    DEFAULT_INPUT,
    materialize_predictions,
    prepare,
    run_execute,
    score,
    validate_adjudication,
)
from semanticflow.optimizer.m522_live_acquisition import DeterministicMockProvider
from semanticflow.optimizer.m531_protocol import MODEL
from semanticflow.optimizer.m532_protocol import ROOT


def _refuse(*_: object, **__: object) -> None:
    raise AssertionError("offline preparation must not open a network connection")


def _no_reusable_outputs(*_: object, **__: object) -> dict[str, object]:
    """Keep the mock execution test independent of committed live observations."""

    return {
        "schema_version": f"{diagnostic.SCHEMA_VERSION}-reuse-match-v1",
        "match_contract": {
            "required": [],
            "similar_records_or_aggregate_tables_are_ineligible": True,
        },
        "sources_scanned": [],
        "exact_matches": [],
        "ambiguous_target_actions_not_reused": [],
        "eligible_reusable_actions": [],
        "eligible_count": 0,
        "finding": "No exact reusable observations were found in the isolated mock test.",
    }


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict, str]:
    source = ROOT / DEFAULT_INPUT
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path_factory.mktemp("m54-correctness") / "diagnostic"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", _refuse)
        patch.setattr(socket, "create_connection", _refuse)
        patch.setattr(httpx.Client, "send", _refuse)
        patch.setattr(httpx.AsyncClient, "send", _refuse)
        patch.setattr(diagnostic, "find_reusable_outputs", _no_reusable_outputs)
        result = prepare(source, output)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    return output, result, before


@pytest.mark.controlled_evidence("m54_calibration_adjudication", "m532_replay")
def test_input_validation_and_blinding(prepared: tuple[Path, dict, str]) -> None:
    output, result, before = prepared
    _, validation = validate_adjudication(ROOT / DEFAULT_INPUT)
    assert validation["status"] == "PASS"
    assert validation["input_sha256"] == before
    assert validation["counts"] == {
        "items": 160,
        "distinct_calibration_item_ids": 160,
        "distinct_evaluation_ids": 60,
        "predicate_labels": {"FALSE": 108, "TRUE": 52},
        "query_labels": {"FALSE": 50, "TRUE": 10},
    }
    assert validation["freeze_assessment"]["project_native_freeze_validator_status"] == (
        "NOT_A_PROJECT_NATIVE_EVENT"
    )
    assert result["provider_requests_made"] == 0
    blinded = json.loads((output / "blinded_input_manifest.json").read_text("utf-8"))
    serialized = json.dumps(blinded).lower()
    for forbidden in (
        "calibration_reference_label",
        "calibration_query_label",
        "reviewer_judgments",
        "human_adjudication_rationale",
        "case_rules",
    ):
        assert forbidden not in serialized
    assert len(blinded["records"]) == 60
    assert sum(len(row["predicates"]) for row in blinded["records"]) == 160


@pytest.mark.controlled_evidence("m54_calibration_adjudication", "m532_replay")
def test_plan_uses_frozen_identity_and_has_hard_caps(prepared: tuple[Path, dict, str]) -> None:
    output, result, _ = prepared
    config = json.loads((output / "frozen_configuration_manifest.json").read_text("utf-8"))
    universe = json.loads((output / "authorized_action_universe.json").read_text("utf-8"))
    assert result["planned_new_physical_requests"] == 220
    assert result["maximum_http_attempts"] == 660
    assert config["provider"]["model"] == MODEL
    assert config["provider"]["threshold"] == 0.5
    assert config["policy"]["name"] == "cost_risk_aware"
    assert config["policy"]["development_profile_fingerprint"].startswith("904d4e1e")
    assert config["authorization"]["paid_provider_requests_authorized"] is False
    assert len(universe["actions"]) == 220
    assert sum(row["physical_operator"] == "single" for row in universe["actions"]) == 160
    assert sum(row["physical_operator"] == "multi_decision" for row in universe["actions"]) == 60
    reuse = json.loads((output / "reusable_observation_report.json").read_text("utf-8"))
    assert reuse["eligible_count"] == 0


@pytest.fixture(scope="module")
def mock_scored(prepared: tuple[Path, dict, str]) -> Iterator[Path]:
    output, result, _ = prepared

    def provider_factory() -> DeterministicMockProvider:
        return DeterministicMockProvider(model=MODEL, scenario="informative")

    execution = run_execute(
        output=output,
        authorize_paid=True,
        provider_factory=provider_factory,
        hard_request_limit=result["planned_new_physical_requests"],
        hard_attempt_limit=result["maximum_http_attempts"],
        hard_cost_usd=result["proposed_hard_spending_cap_usd"],
    )
    assert execution["completed_physical_requests"] == 220
    materialized = materialize_predictions(output)
    assert materialized["query_rows"] == 180
    scored = score(ROOT / DEFAULT_INPUT, output)
    assert scored["provider_requests_made_during_scoring"] == 0
    yield output


@pytest.mark.controlled_evidence("m54_calibration_adjudication", "m532_replay")
def test_mock_end_to_end_keeps_short_circuit_and_scoring_auditable(
    mock_scored: Path,
) -> None:
    summary = json.loads((mock_scored / "scored_summary.json").read_text("utf-8"))
    assert summary["scope"] == "reviewer_calibration_exploratory_diagnostic_only"
    assert summary["independent_unit_for_uncertainty"] == "record, not predicate item"
    assert len(summary["paired_query_differences"]) == 2
    unsupported = {(row["id"], row["display"]) for row in summary["unsupported_metrics"]}
    assert ("beauty_hard_to_use", "N/A") in unsupported
    assert ("banking_unauthorized_activity", "N/A") in unsupported
    cost = summary["cost_accounting"]
    assert cost["actual_shared_collection_counted_once"]["completed_physical_requests"] == 220
    assert cost["separate_full_predicate_diagnostic_overhead"][
        "not_charged_to_normal_separate_short_circuit"
    ]
    prediction_manifest = json.loads((mock_scored / "prediction_manifest.json").read_text("utf-8"))
    assert prediction_manifest["labels_opened"] is False
    assert prediction_manifest["join_to_human_labels_performed"] is False
