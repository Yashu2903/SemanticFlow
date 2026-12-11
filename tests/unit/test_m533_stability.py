from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest

from semanticflow.optimizer.m532_protocol import RepeatabilityRecord
from semanticflow.optimizer.m533_stability import (
    ActionObservation,
    DevelopmentProfile,
    PolicySpec,
    ReconciliationRule,
    ReplayBudget,
    ReplayTrial,
    StabilityEstimate,
    UnavailableCounterfactualError,
    empirical_cvar,
    frozen_record_split,
    query_sensitive_predicates,
    replay_trial,
    select_verifications,
    summarize_outcomes,
    uncertainty_score,
)


def _observation(
    action_id: str,
    probabilities: dict[str, float],
    decisions: dict[str, bool],
    cost: float = 0.00001,
    reserve: float = 0.00002,
) -> ActionObservation:
    return ActionObservation(
        action_id=action_id,
        predicate_ids=tuple(probabilities),
        probabilities=probabilities,
        decisions=decisions,
        input_tokens=100,
        output_tokens=10,
        cost_usd=cost,
        reserved_cost_usd=reserve,
    )


def _trial(
    batch_probabilities: dict[str, float] | None = None,
    batch_decisions: dict[str, bool] | None = None,
    separate_decisions: dict[str, bool] | None = None,
) -> ReplayTrial:
    probabilities = batch_probabilities or {"p1": 0.51, "p2": 0.9}
    batch_values = batch_decisions or {"p1": True, "p2": True}
    separate_values = separate_decisions or {"p1": False, "p2": True}
    return ReplayTrial(
        record_id="record-1",
        workload_id="workload",
        group="near_threshold_agreement",
        source_stratum="representative_random",
        repetition=1,
        predicate_ids=("p1", "p2"),
        batch=_observation("batch", probabilities, batch_values),
        separate={
            predicate: _observation(
                f"separate-{predicate}",
                {predicate: 0.49 if not separate_values[predicate] else 0.9},
                {predicate: separate_values[predicate]},
            )
            for predicate in ("p1", "p2")
        },
    )


def _profile() -> DevelopmentProfile:
    estimates = {
        "p1": StabilityEstimate("p1", 6, 2, 4, 1, 0.3),
        "p2": StabilityEstimate("p2", 6, 0, 4, 0, 0.0),
    }
    return DevelopmentProfile(
        estimates=estimates,
        predicted_costs={("workload", "p1"): 0.00001, ("workload", "p2"): 0.00001},
        reserved_costs={("workload", "p1"): 0.00002, ("workload", "p2"): 0.00002},
        global_ordinal_risk=0.1,
        source_record_ids=("development-record",),
        fingerprint="profile",
    )


def test_uncertainty_threshold_boundaries() -> None:
    assert uncertainty_score(0.5) == 1.0
    assert uncertainty_score(0.0) == 0.0
    assert uncertainty_score(1.0) == 0.0
    spec = PolicySpec("margin", "selective", margin=0.05)
    boundary = _trial(batch_probabilities={"p1": 0.55, "p2": 0.9})
    assert select_verifications(boundary, spec, _profile()) == ("p1",)
    outside = _trial(batch_probabilities={"p1": 0.551, "p2": 0.9})
    assert select_verifications(outside, spec, _profile()) == ()


def test_query_impact_for_conjunction() -> None:
    assert query_sensitive_predicates(_trial()) == {"p1", "p2"}
    two_false = _trial(batch_decisions={"p1": False, "p2": False})
    assert query_sensitive_predicates(two_false) == set()
    one_false = _trial(batch_decisions={"p1": False, "p2": True})
    assert query_sensitive_predicates(one_false) == {"p1"}


def test_policy_ranking_cannot_see_hidden_separate_outcome() -> None:
    spec = PolicySpec(
        "stability",
        "selective",
        margin=0.1,
        use_stability=True,
        use_query_impact=True,
    )
    original = _trial()
    changed = _trial(separate_decisions={"p1": True, "p2": False})
    assert select_verifications(original, spec, _profile()) == select_verifications(
        changed, spec, _profile()
    )


def test_reserved_budget_is_enforced_before_verification() -> None:
    trial = _trial(batch_probabilities={"p1": 0.51, "p2": 0.52})
    spec = PolicySpec("margin", "selective", margin=0.05, max_verifications=2)
    assert len(select_verifications(trial, spec, _profile())) == 2
    budget = ReplayBudget(max_reserved_verification_cost_usd=0.00002)
    assert len(select_verifications(trial, spec, _profile(), budget)) == 1
    zero = ReplayBudget(max_verification_requests=0)
    assert select_verifications(trial, spec, _profile(), zero) == ()


def test_trust_verified_reconciles_and_charges_recorded_action() -> None:
    result = replay_trial(
        _trial(), PolicySpec("margin", "selective", margin=0.05), _profile()
    )
    assert result["query_mismatch_relative_to_separate"] is False
    assert result["corrected_query_mismatch_relative_to_separate"] is True
    assert result["physical_requests"] == 2
    assert result["verification_requests"] == 1
    assert result["cost_usd"] == pytest.approx(0.00002)


def test_reconciliation_rules_have_explicit_failure_behavior() -> None:
    trial = _trial()
    spec = PolicySpec("margin", "selective", margin=0.05)
    conservative = replay_trial(
        trial,
        spec,
        _profile(),
        reconciliation=ReconciliationRule.CONSERVATIVE_REJECT,
    )
    assert conservative["final_query"] is False
    abstain = replay_trial(
        trial,
        spec,
        _profile(),
        reconciliation=ReconciliationRule.ABSTAIN_ON_DISAGREEMENT,
    )
    assert abstain["final_query"] == "ABSTAIN"
    assert abstain["query_mismatch_relative_to_separate"] is None


def test_always_separate_short_circuits() -> None:
    result = replay_trial(
        _trial(), PolicySpec("separate", "always_separate"), _profile()
    )
    assert result["physical_requests"] == 1
    assert result["final_query"] is False
    assert result["query_mismatch_relative_to_separate"] is False


def test_repeated_reconciliation_requires_complete_recorded_series() -> None:
    trial = _trial()
    spec = PolicySpec("margin", "selective", margin=0.05)
    with pytest.raises(ValueError, match="all three recorded repetitions"):
        replay_trial(
            trial,
            spec,
            _profile(),
            reconciliation=ReconciliationRule.REPEATED_SEPARATE_MAJORITY,
            all_trials=[trial],
        )


def test_missing_counterfactual_is_explicitly_unavailable() -> None:
    trial = _trial()
    incomplete = replace(trial, separate={"p1": trial.separate["p1"]})
    with pytest.raises(UnavailableCounterfactualError, match="counterfactual unavailable"):
        replay_trial(incomplete, PolicySpec("batch", "always_batch"), _profile())


def test_frozen_split_is_deterministic_and_record_level() -> None:
    records = [
        RepeatabilityRecord(
            workload_id="workload",
            dataset="dataset",
            record_id=f"{group}-{index}",
            text="text",
            text_sha256=str(index),
            stratum="representative_random",
            repeatability_group=group,
            selection_score=float(index),
        )
        for group in ("group-a", "group-b")
        for index in range(4)
    ]
    first = frozen_record_split(records)
    second = frozen_record_split(list(reversed(records)))
    assert first == second
    for group in ("group-a", "group-b"):
        assert Counter(first[f"{group}-{index}"] for index in range(4)) == {
            "development": 2,
            "evaluation": 2,
        }


def test_policy_selection_is_unaffected_by_action_outcome_mutation() -> None:
    trial = _trial()
    changed_action = replace(
        trial.separate["p1"],
        probabilities={"p1": 0.99},
        decisions={"p1": True},
        input_tokens=9999,
        output_tokens=9999,
        cost_usd=0.9,
    )
    changed = replace(trial, separate={**trial.separate, "p1": changed_action})
    spec = PolicySpec("cost", "selective", margin=0.1, use_cost=True)
    assert select_verifications(trial, spec, _profile()) == select_verifications(
        changed, spec, _profile()
    )


def _majority_trials() -> list[ReplayTrial]:
    base = _trial(
        batch_probabilities={"p1": 0.51, "p2": 0.52},
        separate_decisions={"p1": False, "p2": False},
    )
    return [replace(base, repetition=repetition) for repetition in (1, 2, 3)]


@pytest.mark.parametrize(
    ("request_budget", "expected_selected"),
    ((2, 0), (3, 1), (5, 1), (6, 2)),
)
def test_majority_selection_reserves_three_physical_requests_per_predicate(
    request_budget: int, expected_selected: int
) -> None:
    trial = _majority_trials()[0]
    spec = PolicySpec("margin", "selective", margin=0.05, max_verifications=2)
    selected = select_verifications(
        trial,
        spec,
        _profile(),
        ReplayBudget(max_verification_requests=request_budget),
        physical_requests_per_predicate=3,
    )
    assert len(selected) == expected_selected


def test_majority_selection_enforces_cost_and_combined_limits() -> None:
    trial = _majority_trials()[0]
    spec = PolicySpec("margin", "selective", margin=0.05, max_verifications=2)
    insufficient = ReplayBudget(max_reserved_verification_cost_usd=0.000059)
    assert select_verifications(
        trial,
        spec,
        _profile(),
        insufficient,
        physical_requests_per_predicate=3,
    ) == ()
    one = ReplayBudget(
        max_verification_requests=6,
        max_reserved_verification_cost_usd=0.00006,
    )
    assert len(
        select_verifications(
            trial,
            spec,
            _profile(),
            one,
            physical_requests_per_predicate=3,
        )
    ) == 1
    two = ReplayBudget(
        max_verification_requests=6,
        max_reserved_verification_cost_usd=0.00012,
    )
    assert len(
        select_verifications(
            trial,
            spec,
            _profile(),
            two,
            physical_requests_per_predicate=3,
        )
    ) == 2


def test_majority_replay_never_exceeds_request_or_cost_reservation() -> None:
    trials = _majority_trials()
    result = replay_trial(
        trials[0],
        PolicySpec("margin", "selective", margin=0.05, max_verifications=2),
        _profile(),
        budget=ReplayBudget(
            max_verification_requests=3,
            max_reserved_verification_cost_usd=0.00006,
        ),
        reconciliation=ReconciliationRule.REPEATED_SEPARATE_MAJORITY,
        all_trials=trials,
    )
    assert result["verification_requests"] == 3
    assert result["reserved_verification_requests"] == 3
    assert result["physical_requests"] == 4
    assert result["reserved_verification_cost_usd"] == pytest.approx(0.00006)
    assert result["cost_usd"] - trials[0].batch.cost_usd <= result[
        "reserved_verification_cost_usd"
    ]


def test_missing_development_cost_profile_rejects_verification() -> None:
    trial = _trial()
    profile = replace(_profile(), reserved_costs={})
    spec = PolicySpec("margin", "selective", margin=0.05)
    assert select_verifications(trial, spec, profile) == ()
    changed = replace(
        trial,
        separate={
            **trial.separate,
            "p1": replace(trial.separate["p1"], reserved_cost_usd=999.0),
        },
    )
    assert select_verifications(changed, spec, profile) == ()


def _summary_row(record_id: str, repetition: int, loss: bool, group: str) -> dict[str, object]:
    return {
        "record_id": record_id,
        "workload_id": "workload",
        "diagnostic_group": group,
        "policy": "policy",
        "repetition": repetition,
        "physical_requests": 1,
        "input_tokens": 1,
        "output_tokens": 1,
        "cost_usd": 1.0,
        "verification_triggered": False,
        "verification_requests": 0,
        "query_mismatch_relative_to_separate": loss,
        "final_query": False,
        "corrected_query_mismatch_relative_to_separate": False,
        "introduced_query_mismatch_relative_to_separate": False,
        "predicate_mismatches_relative_to_separate": int(loss),
    }


def test_cvar_uses_record_means_and_retains_trial_diagnostic() -> None:
    rows = [
        _summary_row("record-a", repetition, repetition == 1, "group-a")
        for repetition in (1, 2, 3)
    ] + [
        _summary_row("record-b", repetition, False, "group-b")
        for repetition in (1, 2, 3)
    ]
    overall = next(
        row
        for row in summarize_outcomes(rows)
        if row["scope_type"] == "diagnostic_fixed_mix"
    )
    assert overall["record_level_consistency_loss_cvar_90"] == pytest.approx(1 / 3)
    assert overall["trial_level_consistency_loss_cvar_90_diagnostic"] == 1.0
    group_a = next(
        row
        for row in summarize_outcomes(rows)
        if row["scope_type"] == "diagnostic_group" and row["scope_value"] == "group-a"
    )
    assert group_a["record_level_consistency_loss_cvar_90"] == pytest.approx(1 / 3)


def test_empirical_cvar_tail_rounding_and_fixed_ties() -> None:
    assert empirical_cvar([1.0, 0.5, 0.0, 0.0], alpha=0.5) == 0.75
    assert empirical_cvar([1.0, 0.5, 0.5, 0.0], alpha=0.75) == 1.0
    assert empirical_cvar([0.5] * 16, alpha=0.9) == 0.5
    with pytest.raises(ValueError, match="alpha"):
        empirical_cvar([1.0], alpha=1.0)
