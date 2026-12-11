from __future__ import annotations

import pytest

from semanticflow.optimizer.m533_stability import (
    ActionObservation,
    DevelopmentProfile,
    ReplayTrial,
)
from semanticflow.optimizer.m541_evidence import (
    directional_correctness,
    replay_rows,
    summarize_policy,
    truth_status,
)

WORKLOAD = "m51_banking_card_unauthorized_refund"
PREDICATES = ("p1", "p2")


def _observation(name, predicates, probabilities, cost=1e-5):
    return ActionObservation(
        action_id=name,
        predicate_ids=tuple(predicates),
        probabilities={p: probabilities[p] for p in predicates},
        decisions={p: probabilities[p] >= 0.5 for p in predicates},
        input_tokens=10,
        output_tokens=2,
        cost_usd=cost,
        reserved_cost_usd=cost,
    )


def _trial(record_id, batch, separate, repetition=1, missing=()):
    return ReplayTrial(
        record_id=record_id,
        workload_id=WORKLOAD,
        group="synthetic",
        source_stratum="synthetic",
        repetition=repetition,
        predicate_ids=PREDICATES,
        batch=_observation("b", PREDICATES, batch),
        separate={p: _observation(f"s{p}", (p,), separate) for p in PREDICATES if p not in missing},
    )


PROFILE = DevelopmentProfile(
    estimates={},
    predicted_costs={(WORKLOAD, p): 1e-5 for p in PREDICATES},
    reserved_costs={(WORKLOAD, p): 2e-5 for p in PREDICATES},
    global_ordinal_risk=0.0,
    source_record_ids=(),
    fingerprint="synthetic",
)


def _rows(trials):
    return replay_rows(trials, PROFILE, source="synthetic")


def _row(rows, policy, record="r"):
    return next(row for row in rows if row["policy"] == policy and row["record_id"] == record)


def test_matched_policy_versus_separate_disagreement() -> None:
    # Batch and separate disagree on p2, which the selective policy does not verify.
    trial = _trial("r", {"p1": 0.9, "p2": 0.9}, {"p1": 0.9, "p2": 0.1})
    rows = _rows([trial])
    assert _row(rows, "always_separate")["query_differs_from_separate"] is False
    assert _row(rows, "always_batch")["query_differs_from_separate"] is True
    selective = _row(rows, "fixed_margin_0_05")
    assert selective["query_differs_from_separate"] is True
    assert selective["predicate_decisions_changed_from_batch"] == 0
    summary = summarize_policy(rows, "always_batch")
    assert summary["records_with_any_query_decision_differing_from_separate"] == 1
    assert summary["decision_discordance_exact_one_sided_95_upper"] == 1.0


def test_hybrid_disagreement_when_baselines_agree() -> None:
    # Batch (T, F) and separate (F, T) are both FALSE at the query; the policy verifies only
    # the near-threshold p2 and combines (T from batch, T from separate) into TRUE.
    trial = _trial("r", {"p1": 0.9, "p2": 0.48}, {"p1": 0.1, "p2": 0.9})
    rows = _rows([trial])
    selective = _row(rows, "fixed_margin_0_05")
    assert selective["batch_and_separate_agree"] is True
    assert selective["final_query"] is True and selective["separate_query"] is False
    assert selective["predicate_decisions_changed_from_batch"] == 1
    summary = summarize_policy(rows, "fixed_margin_0_05")
    assert summary["records_where_batch_and_separate_agree_but_policy_differs"] == 1
    assert summary["hybrid_discordant_record_ids"] == ["r"]
    assert (
        summarize_policy(rows, "always_batch")[
            "records_with_any_query_decision_differing_from_separate"
        ]
        == 0
    )


def test_missing_counterfactual_is_reported_not_imputed() -> None:
    trial = _trial("r", {"p1": 0.9, "p2": 0.9}, {"p1": 0.9, "p2": 0.9}, missing=("p2",))
    rows = _rows([trial])
    assert all(row["available"] is False for row in rows)
    assert {row["unavailable_reason"] for row in rows} == {
        "UNAVAILABLE_UnavailableCounterfactualError"
    }
    summary = summarize_policy(rows, "cost_risk_aware")
    assert summary["records_with_complete_outcomes"] == 0
    assert summary["record_level_decision_discordance"] is None
    assert summary["unavailable_reasons"]


def test_record_is_the_unit_across_repetitions() -> None:
    trials = [
        _trial("r", {"p1": 0.9, "p2": 0.9}, {"p1": 0.9, "p2": 0.1}, repetition=1),
        _trial("r", {"p1": 0.9, "p2": 0.9}, {"p1": 0.9, "p2": 0.9}, repetition=2),
        _trial("q", {"p1": 0.9, "p2": 0.9}, {"p1": 0.9, "p2": 0.9}, repetition=1),
    ]
    summary = summarize_policy(_rows(trials), "always_batch")
    assert summary["trials_with_query_decision_differing_from_separate"] == 1
    assert summary["records_with_any_query_decision_differing_from_separate"] == 1
    assert summary["records_with_complete_outcomes"] == 2


def test_missing_and_unresolved_human_truth() -> None:
    trial = _trial("r", {"p1": 0.9, "p2": 0.9}, {"p1": 0.9, "p2": 0.1})
    other = _trial("u", {"p1": 0.9, "p2": 0.9}, {"p1": 0.9, "p2": 0.9})
    rows = _rows([trial, other, _trial("n", {"p1": 0.1, "p2": 0.1}, {"p1": 0.1, "p2": 0.1})])
    truth = {"r": {"combined_provisional": "FALSE"}, "u": {"combined_provisional": "UNRESOLVED"}}
    result = directional_correctness(rows, truth, "combined_provisional", policy="always_batch")
    assert result["records_with_determinate_truth"] == 1
    assert result["records_unresolved"] == 1
    assert result["records_without_labels"] == 1
    assert result["label_status"] == "PROVISIONAL_NOT_APPROVED"
    assert truth_status("n", truth, 0) == "NO_HUMAN_TRUTH"
    assert truth_status("u", truth, 0) == "PROVISIONAL_HUMAN_LABELS_UNRESOLVED"
    assert truth_status("r", truth, 0) == "PROVISIONAL_HUMAN_LABELS_DETERMINATE"
    assert truth_status("r", truth, 3).startswith("APPROVAL_EVENTS_PRESENT")


def test_directional_correctness_cells_and_structural_bound() -> None:
    # Batch says TRUE, separate says FALSE, truth FALSE: reference-only correct.
    trial = _trial("r", {"p1": 0.9, "p2": 0.9}, {"p1": 0.9, "p2": 0.1})
    rows = _rows([trial])
    result = directional_correctness(
        rows, {"r": {"s": "FALSE"}}, "s", policy="always_batch", reference="always_separate"
    )
    cells = result["trial_level_cells_dependent_repetitions"]
    assert cells["policy_incorrect_reference_correct"] == 1
    assert cells["policy_correct_reference_incorrect"] == 0
    assert result["record_level_comparison"]["reference_more_often_correct"] == 1
    # Equal decisions imply equal correctness, so this can never be positive.
    assert result["correctness_differs_while_decisions_agree"] == 0
    flipped = directional_correctness(
        rows, {"r": {"s": "TRUE"}}, "s", policy="always_batch", reference="always_separate"
    )
    assert (
        flipped["trial_level_cells_dependent_repetitions"]["policy_correct_reference_incorrect"]
        == 1
    )


@pytest.mark.controlled_evidence("m532_replay")
def test_frozen_replay_on_historical_evidence_reproduces_pins() -> None:
    from semanticflow.optimizer.m541_evidence import policy_disagreement_evidence

    artifact, planning = policy_disagreement_evidence()
    assert artifact["m533_repeatability_replay"]["reconciliation_with_frozen_m533_v2"][
        "reproduces_frozen_rows"
    ]
    stage = artifact["m51_stage_d_replay"]
    assert stage["reproduces_pinned_batch_vs_separate_count"] is True
    assert stage["overlap_with_profile_development_records"] == 0
    assert artifact["frozen_policy_replay"]["prompt_compatibility"]["compatible"] is True
    assert artifact["human_truth_availability"]["approved_gold_records"] == 0
    assert planning["stage_d_primary_records"] == 1200
    assert planning["validated_correctness_evidence"] is False
    assert (
        artifact["directional_correctness_evidence"]["status"]
        == "PROVISIONAL_DIAGNOSTIC_NO_VALIDATED_CORRECTNESS_DISAGREEMENT_RATE"
    )
