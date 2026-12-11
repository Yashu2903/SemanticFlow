from __future__ import annotations

import json

import pytest

from semanticflow.optimizer import m54_readiness as readiness
from semanticflow.optimizer.m532_protocol import ROOT

STATUSES = {"COMPLETE", "READY_FOR_HUMAN_ACTION", "BLOCKED", "NOT_STARTED"}


@pytest.fixture(scope="module")
def memo():
    return readiness.sample_size_memo()


def test_amendment_register_copies_a1_to_a6_verbatim_and_records_no_approval() -> None:
    register = readiness.amendment_register()
    protocol = json.loads(
        (ROOT / readiness.V2_OUTPUT / "revised_prospective_protocol_draft.json").read_text("utf-8")
    )
    published = {entry["id"]: entry for entry in protocol["amendments"]}
    assert [row["amendment_id"] for row in register["amendments"]] == [
        "A1",
        "A2",
        "A3",
        "A4",
        "A5",
        "A6",
    ]
    for row in register["amendments"]:
        assert row["exact_proposed_change"] == published[row["amendment_id"]]["change"]
        assert row["status_in_protocol_draft"] == published[row["amendment_id"]]["status"]
        assert row["human_approval_required"] is True
        assert row["approval_recorded"] is False
        assert "AI-drafted" in row["recommendation_provenance"]
        for field in ("motivation", "scientific_consequence", "alternatives", "recommended_choice"):
            assert row[field]
    assert register["approvals_recorded"] == 0


def test_sample_size_memo_reuses_v2_power_and_selects_nothing(memo) -> None:
    assert memo["selected_option"] is None
    assert memo["requires_explicit_researcher_selection"] is True
    assert all(memo["method"]["cross_check_against_v2_at_450"].values())
    assert len(memo["method"]["cross_check_against_v2_at_450"]) == 7
    options = {row["option"]: row for row in memo["options"]}
    assert set(options) == {"A", "B1", "B2", "B3", "C", "D"}
    assert options["A"]["representative_recruited"] == 450
    assert options["D"]["confirmatory_claim_possible"] is False
    for key in ("B1", "B2", "B3"):
        row = options[key]
        assert row["representative_recruited"] % 3 == 0
        assert row["representative_recruited"] >= row["m541_recommended_recruited"]
    for row in options.values():
        assert row["assumed_unresolved_label_rate"] == 0.10
        assert row["expected_effective_records"] == pytest.approx(
            row["representative_recruited"] * 0.9
        )
        assert row["human_labeling"]["total_independent_judgments"] > 0
        assert row["physical_execution"]["total_physical_actions"] > 0
        assert row["provider_budget_usd"]["forecast_token_priced_cost"] > 0


def test_larger_cohorts_never_lower_power(memo) -> None:
    options = {row["option"]: row for row in memo["options"]}
    sizes = ["A", "B1", "B2", "B3"]
    for scenario in range(7):
        values = [
            options[key]["paired_noninferiority_power"][scenario]["power_at_10pct_unresolved"]
            for key in sizes
        ]
        assert values == sorted(values)


def test_memo_states_that_decision_discordance_is_not_correctness_evidence(memo) -> None:
    basis = memo["method"]["scenario_basis"]
    assert "not human-grounded correctness evidence" in basis
    assert "unidentified" in basis


def test_readiness_checklist_has_fifteen_classified_gates(memo) -> None:
    checklist = readiness.readiness_checklist(memo, {})
    gates = checklist["gates"]
    assert len(gates) == 15
    assert {gate["status"] for gate in gates} <= STATUSES
    assert all(gate["approval_recorded"] is False for gate in gates)
    by_name = {gate["gate"]: gate for gate in gates}
    for decision in (
        "researcher_source_exposure_attestation",
        "sms_calibration_overlap_decision",
        "statistical_sample_size_decision",
        "protocol_amendments_a1_to_a6",
    ):
        assert by_name[decision]["status"] == "READY_FOR_HUMAN_ACTION"
    for blocked in ("rubric_v4_freeze", "holdout_freeze", "explicit_live_jev_authorization"):
        assert by_name[blocked]["status"] == "BLOCKED"
    assert checklist["live_execution_enabled"] is False
    assert checklist["status"] == "NOT_READY_FOR_M5_5_LIVE_EXECUTION"


def test_live_execution_guard_still_refuses() -> None:
    assert readiness.live_execution_is_disabled() is True


def test_generation_refuses_closed_outputs() -> None:
    for location in (readiness.V1_OUTPUT, readiness.V2_OUTPUT):
        with pytest.raises(ValueError, match="refusing"):
            readiness.generate(location)
