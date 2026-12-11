from __future__ import annotations

from collections import Counter

import pytest

from semanticflow.optimizer import m54_protocol
from semanticflow.optimizer.m54_protocol import (
    EvidencePinError,
    budget_forecast,
    build_action_plan,
    detectable_margin,
    live_readiness_checks,
    paired_noninferiority_n,
    policy_definitions,
    sample_size_assessment,
    stage_d_planning_evidence,
    wilson_upper,
)
from semanticflow.optimizer.m54_sampling import (
    COHORT_CALIBRATION,
    COHORT_PILOT,
    COHORT_REPRESENTATIVE,
    COHORT_STRESS,
    HoldoutRecord,
)
from semanticflow.optimizer.m533_stability import frozen_policy_specs
from semanticflow.optimizer.m534_protocol import live_execution_disabled

WORKLOADS = {
    "m51_beauty_failure_usability": ("amazon_all_beauty", 2),
    "m51_banking_card_unauthorized_refund": ("banking77_queries", 3),
    "m51_sms_prize_urgency_contact": ("sms_spam", 3),
}


def test_paired_non_inferiority_sample_size_reference_values() -> None:
    assert paired_noninferiority_n(0.02, 0.02) == 393
    assert paired_noninferiority_n(0.05, 0.02) == 982
    assert paired_noninferiority_n(0.01, 0.03) == 88
    assert detectable_margin(0.02, 393) == pytest.approx(0.02, abs=5e-5)


def test_wilson_upper_bound() -> None:
    assert 0 < wilson_upper(0, 100) < 0.04
    assert wilson_upper(3, 1200) == pytest.approx(0.0073, abs=2e-4)


@pytest.mark.controlled_evidence("complete_corpus")
def test_sample_size_is_derived_not_assumed() -> None:
    result = sample_size_assessment()
    assert result["unit_of_analysis"].startswith("record")
    assert result["records_required_at_planning_values"] == 393
    assert result["planned_effective_records_after_unresolved"] == 405
    assert result["design_sufficient_at_planning_values"] is True
    assert result["superiority_over_batch"]["assessment"].startswith("Not testable")
    stage_d = result["planning_evidence"]
    assert stage_d["pooled_records"] == 1200 and stage_d["pooled_changed_decisions"] == 3
    assert any(not row["planned_design_sufficient"] for row in result["grid"])


@pytest.mark.controlled_evidence("complete_corpus")
def test_planning_evidence_is_pinned(monkeypatch) -> None:
    monkeypatch.setattr(m54_protocol, "STAGE_D_AGREEMENT_SHA256", "0" * 64)
    with pytest.raises(EvidencePinError):
        stage_d_planning_evidence()


def test_policies_are_the_unchanged_frozen_m533_specs() -> None:
    names = [row["name"] for row in policy_definitions()]
    assert names == [spec.name for spec in frozen_policy_specs()]
    roles = {row["name"]: row["role"] for row in policy_definitions()}
    assert roles["cost_risk_aware"] == "adaptive_primary"
    assert roles["always_separate"] == "baseline_reference"


def _record(index: int, workload: str, cohort: str) -> HoldoutRecord:
    dataset, _ = WORKLOADS[workload]
    return HoldoutRecord(
        evaluation_id=f"m54eval_{index:024d}",
        record_id=f"{dataset}:{index:024d}",
        dataset=dataset,
        workload_id=workload,
        cohort=cohort,
        source_record_id=f"s:{index}",
        source_partition="test",
        source_path="x",
        source_sha256="0" * 64,
        exact_text_sha256=f"{index:064d}",
        normalized_text_sha256=f"{index:064d}",
        simhash64="0" * 16,
        rank_position=index,
        selection_rule="test",
        selection_score=0.0,
        primary_group=f"g{index}",
        secondary_group=None,
        text="text",
    )


@pytest.fixture(scope="module")
def records():
    output = []
    index = 0
    for workload in WORKLOADS:
        for cohort in (COHORT_REPRESENTATIVE, COHORT_STRESS, COHORT_PILOT, COHORT_CALIBRATION):
            for _ in range(2):
                output.append(_record(index, workload, cohort))
                index += 1
    return output


@pytest.mark.controlled_evidence("complete_corpus")
def test_action_plan_covers_every_counterfactual_and_excludes_calibration(records) -> None:
    universe, plan = build_action_plan(
        records, (COHORT_REPRESENTATIVE, COHORT_STRESS), experiment_id="test"
    )
    per_record = Counter(row["evaluation_id"] for row in plan)
    expected = {
        r.evaluation_id: WORKLOADS[r.workload_id][1] + 1
        for r in records
        if r.cohort in {COHORT_REPRESENTATIVE, COHORT_STRESS}
    }
    assert dict(per_record) == expected
    assert not {row["cohort"] for row in plan} & {COHORT_CALIBRATION, COHORT_PILOT}
    assert {row["authorization_status"] for row in plan} == {"NOT_AUTHORIZED"}
    assert len(universe.actions) == len(plan) == len({row["action_id"] for row in plan})
    batch_first = {row["evaluation_id"]: row["batch_first"] for row in plan}
    assert set(batch_first.values()) == {True, False}


@pytest.mark.controlled_evidence("complete_corpus")
def test_changed_cohort_recomputes_actions(records) -> None:
    _, full = build_action_plan(records, (COHORT_REPRESENTATIVE,), experiment_id="test")
    _, fewer = build_action_plan(records[1:], (COHORT_REPRESENTATIVE,), experiment_id="test")
    assert len(fewer) < len(full)
    _, pilot = build_action_plan(records, (COHORT_PILOT,), experiment_id="pilot")
    assert not {row["action_id"] for row in pilot} & {row["action_id"] for row in full}


@pytest.mark.controlled_evidence("complete_corpus")
def test_budget_sums_actions(records) -> None:
    _, plan = build_action_plan(records, (COHORT_REPRESENTATIVE,), experiment_id="test")
    budget = budget_forecast({"plan": plan}, records)
    summary = budget["plans"]["plan"]
    assert summary["physical_actions"] == len(plan)
    assert summary["maximum_http_attempts"] == 3 * len(plan)
    assert summary["maximum_reserved_cost_usd"] >= summary["forecast_token_priced_cost_usd"]
    assert budget["forecast_is_not_a_spending_cap"] is True
    assert budget["authorized_hard_cost_limit_usd"] is None


def test_live_execution_stays_disabled() -> None:
    with pytest.raises(PermissionError):
        live_execution_disabled()
    gates = {
        gate["gate"]: gate["status"]
        for gate in live_readiness_checks(
            {"status": "PASS"}, {"design_sufficient_at_planning_values": True}
        )
    }
    assert gates["live execution code path"] == "DISABLED"
    assert gates["exact live authorization with hard spending cap"] == "ABSENT"
    assert "REQUIRED_NOT_RECORDED" in gates.values()
