from __future__ import annotations

from dataclasses import replace

import pytest

from semanticflow.optimizer.m534_review import HumanJudgment, QueryTruth
from semanticflow.optimizer.m535_retrospective import (
    M532_SOURCE,
    M533_SOURCE,
    EvidenceJoinError,
    MissingCounterfactualError,
    QueryObservation,
    join_m533_rows,
    m532_query_observations,
    paired_comparison,
)
from semanticflow.optimizer.m536_adjudication import INTERPRETATION_SENSITIVE_ITEMS, LabelStatus
from semanticflow.optimizer.m536_evaluation import (
    MIN_RECORDS_FOR_INTERVAL,
    AdjudicationInputs,
    LabelScenario,
    approved_judgments,
    completion_bounds,
    conclusion_robustness,
    conclusions,
    evaluate_scenario,
    paired_intervals,
    reconcile_with_m535,
    run_analysis,
    scenario_review,
)
from tests.committed_evidence import committed_m536_headline

UNRESOLVED_RECORD = "banking77_queries:b9fd85c3074e70e2db58e0ac"


@pytest.fixture(scope="module")
def analysis():
    return run_analysis(AdjudicationInputs())


@pytest.fixture(scope="module")
def intake(analysis):
    return analysis["intake"]


@pytest.fixture(scope="module")
def evidence(analysis):
    return analysis["evidence"]


@pytest.mark.controlled_evidence("m532_replay")
def test_scenarios_exclude_approved_labels_until_approvals_exist(analysis) -> None:
    ids = [e["scenario"].scenario_id for e in analysis["evaluations"]]
    assert ids == [
        "reviewer_1",
        "reviewer_2",
        "combined_provisional",
        "card_broad_reading_true",
        "card_rubric_ambiguity",
    ]
    combined = analysis["by_id"]["combined_provisional"]["scenario"].judgments
    for scenario_id, value in (
        ("card_broad_reading_true", HumanJudgment.TRUE),
        ("card_rubric_ambiguity", HumanJudgment.AMBIGUOUS),
    ):
        judgments = analysis["by_id"][scenario_id]["scenario"].judgments
        changed = {item for item in judgments if judgments[item] != combined[item]}
        assert changed == INTERPRETATION_SENSITIVE_ITEMS
        assert all(judgments[item] == value for item in changed)


@pytest.mark.controlled_evidence("m532_replay")
def test_provisional_labels_cannot_enter_the_approved_scenario(analysis) -> None:
    with pytest.raises(TypeError, match="TrustedGoldLabels"):
        approved_judgments({"record": {"predicate": "TRUE"}}, analysis["intake"].labels)


@pytest.mark.controlled_evidence("m532_replay")
def test_combined_query_truth_coverage_is_recomputed(analysis) -> None:
    coverage = analysis["by_id"]["combined_provisional"]["coverage"]
    full = coverage["record_level"]["m532_full_cohort"]
    assert (full["records"], full["determinate_query_truth_records"]) == (16, 15)
    assert full["query_truth_counts"] == {"FALSE": 14, "TRUE": 1, "UNRESOLVED": 1}
    overlap = coverage["record_level"]["m533_policy_overlap_cohort"]
    assert (overlap["records"], overlap["determinate_query_truth_records"]) == (10, 9)
    assert coverage["unresolved_records_and_non_binary_or_missing_predicates"] == {
        UNRESOLVED_RECORD: ["banking_unauthorized_activity"]
    }
    predicate = coverage["predicate_level"]
    assert (predicate["binary_items"], predicate["non_binary_items"]) == (35, 5)


@pytest.mark.controlled_evidence("m532_replay")
def test_ambiguous_is_never_silently_false(analysis) -> None:
    truths = analysis["by_id"]["combined_provisional"]["truths"]
    assert truths[UNRESOLVED_RECORD] == QueryTruth.UNRESOLVED
    observations = analysis["by_id"]["combined_provisional"]["observations"]
    unresolved = [o for o in observations if o.record_id == UNRESOLVED_RECORD]
    assert unresolved and not any(o.scorable for o in unresolved)


@pytest.mark.controlled_evidence("m532_replay")
def test_unlabelled_items_leave_queries_unresolved_unless_false(intake, evidence) -> None:
    combined = {
        label.review_item_id: label.selected_final_judgment
        for label in intake.labels
        if label.selected_final_judgment is not None
    }
    by_record = {}
    for label in intake.labels:
        by_record.setdefault(label.record_id, []).append(label)
    true_record = next(
        record
        for record, labels in by_record.items()
        if all(label.selected_final_judgment == HumanJudgment.TRUE for label in labels)
    )
    dropped = by_record[true_record][0].review_item_id
    scenario = LabelScenario(
        "drop", "TEST", "test", "", {k: v for k, v in combined.items() if k != dropped}
    )
    result = evaluate_scenario(intake, scenario, evidence)
    assert result["truths"][true_record] == QueryTruth.UNRESOLVED
    assert result["coverage"]["predicate_level"]["unlabelled_items"] == 1


@pytest.mark.controlled_evidence("m532_replay")
def test_card_interpretation_changes_predicates_but_not_query_truth(analysis) -> None:
    combined = analysis["by_id"]["combined_provisional"]
    for scenario_id in ("card_broad_reading_true", "card_rubric_ambiguity"):
        alternative = analysis["by_id"][scenario_id]
        assert alternative["truths"] == combined["truths"]
    assert (
        analysis["by_id"]["card_broad_reading_true"]["headline"][
            "predicate_separate_minus_batch_matches"
        ]
        != combined["headline"]["predicate_separate_minus_batch_matches"]
    )


@pytest.mark.controlled_evidence("m532_replay")
def test_reviewer_1_scenario_reproduces_frozen_m535(analysis) -> None:
    assert analysis["m535"]["status"] == "REPRODUCED"
    assert analysis["m535"]["discrepancies"] == []
    assert reconcile_with_m535(analysis["by_id"]["reviewer_1"])["comparisons"] > 200


@pytest.mark.controlled_evidence("m532_replay")
def test_cohorts_are_never_mixed_in_paired_comparisons(analysis) -> None:
    for evaluation in analysis["evaluations"]:
        for row in evaluation["paired_comparisons"]:
            if row["source"] == M532_SOURCE:
                assert (row["left_policy"], row["right_policy"]) == (
                    "always_batch",
                    "always_separate",
                )
            else:
                assert row["source"] == M533_SOURCE
                assert row["paired_independent_records"] <= 10


@pytest.mark.controlled_evidence("m532_replay")
def test_incorrect_policy_joins_are_rejected(intake, evidence) -> None:
    review = intake.reviewer_1.as_review("TEST")
    rows = list(evidence.m533_rows)
    flipped = replace(rows[0], batch_query=not rows[0].batch_query)
    with pytest.raises(EvidenceJoinError, match="batch decision"):
        join_m533_rows([flipped, *rows[1:]], evidence.trials, review)
    moved = replace(rows[0], workload_id="another_workload")
    with pytest.raises(EvidenceJoinError, match="workload"):
        join_m533_rows([moved, *rows[1:]], evidence.trials, review)
    with pytest.raises(EvidenceJoinError, match="duplicate"):
        join_m533_rows([rows[0], *rows], evidence.trials, review)


@pytest.mark.controlled_evidence("m532_replay")
def test_inconsistent_repetitions_are_rejected(intake, evidence) -> None:
    review = intake.reviewer_1.as_review("TEST")
    rows = list(evidence.m533_rows)
    record = rows[0].record_id
    missing_rep = [r for r in rows if not (r.record_id == record and r.repetition == 3)]
    with pytest.raises(MissingCounterfactualError, match="repetitions"):
        join_m533_rows(missing_rep, evidence.trials, review)
    trials = {key: value for key, value in evidence.trials.items() if key != (record, 2)}
    truths = {record: QueryTruth.FALSE}
    with pytest.raises(MissingCounterfactualError, match="repetition 2"):
        m532_query_observations(review, trials, truths)


def _observation(record: str, repetition: int, policy: str, decision: bool, truth: QueryTruth):
    return QueryObservation(
        source=M533_SOURCE,
        record_id=record,
        dataset="d",
        workload_id="w",
        diagnostic_group="g",
        repetition=repetition,
        policy=policy,
        human_query_truth=truth,
        model_query_decision=decision,
        physical_requests=1 if policy == "always_batch" else 2,
        input_tokens=0,
        output_tokens=0,
        token_priced_cost_usd=1.0 if policy == "always_batch" else 2.0,
    )


def test_paired_comparison_counts_corrections_and_regressions() -> None:
    f, t, u = QueryTruth.FALSE, QueryTruth.TRUE, QueryTruth.UNRESOLVED
    left = [
        _observation("a", 1, "always_batch", True, f),  # wrong
        _observation("a", 2, "always_batch", False, f),  # right
        _observation("b", 1, "always_batch", True, t),  # right
        _observation("c", 1, "always_batch", True, u),  # unresolved, excluded
    ]
    right = [
        _observation("a", 1, "always_separate", False, f),  # corrected
        _observation("a", 2, "always_separate", True, f),  # regression
        _observation("b", 1, "always_separate", True, t),  # both right
        _observation("c", 1, "always_separate", False, u),
    ]
    result = paired_comparison(left + right, M533_SOURCE, "always_batch", "always_separate")
    assert result["left_errors_corrected_by_right"] == 1
    assert result["new_errors_introduced_by_right"] == 1
    assert result["net_correct_observation_change"] == 0
    assert result["unresolved_paired_observations_excluded"] == 1
    assert result["paired_independent_records"] == 2
    assert result["mean_cost_change_usd"] == pytest.approx(1.0)
    with pytest.raises(MissingCounterfactualError, match="not paired"):
        paired_comparison(left + right[:-1], M533_SOURCE, "always_batch", "always_separate")


def test_record_intervals_need_enough_independent_records() -> None:
    few = [
        _observation(f"r{i}", 1, policy, i % 2 == 0, QueryTruth.TRUE)
        for i in range(MIN_RECORDS_FOR_INTERVAL - 1)
        for policy in ("always_batch", "always_separate")
    ]
    result = paired_intervals(few, M533_SOURCE, "always_batch", "always_separate")
    assert result["record_cluster_95pct_interval"] is None
    assert result["interval_status"].startswith("NOT_REPORTED")


@pytest.mark.controlled_evidence("m532_replay")
def test_single_decision_sensitivity_covers_every_disputed_item(analysis) -> None:
    rows = analysis["single"]
    assert {row["review_item_id"] for row in rows} == {
        s.review_item_id for s in analysis["intake"].adjudication.selections
    }
    assert all(row["scenario_is_label_correction"] is False for row in rows)
    assert all(row["scenario_judgment"] != row["selected_judgment"] for row in rows)


@pytest.mark.controlled_evidence("m532_replay")
def test_completion_bounds_enumerate_every_binary_completion(analysis, intake, evidence) -> None:
    combined = next(b for b in analysis["bounds"] if b["scenario"] == "combined_provisional")
    uncertain = sorted(
        item
        for item, value in analysis["by_id"]["combined_provisional"]["scenario"].judgments.items()
        if value not in {HumanJudgment.TRUE, HumanJudgment.FALSE}
    )
    assert combined["completed_items"] == uncertain
    assert combined["completions_enumerated"] == 2 ** len(uncertain) == 32
    # Every completion makes all 16 queries determinate, so 48 M5.3.2 observations score.
    assert combined["metric_bounds"]["m532_always_batch_scored"] == {"min": 48, "max": 48}
    # Completing only the one unresolved record cannot reverse the query-level findings.
    assert combined["conclusions_invariant_under_completion"]["m532_separate_vs_batch_net"]
    # A two-item scenario enumerates exactly four completions.
    judgments = dict(analysis["by_id"]["combined_provisional"]["scenario"].judgments)
    for item in uncertain[2:]:
        judgments[item] = HumanJudgment.FALSE
    small = completion_bounds(intake, LabelScenario("small", "T", "t", "", judgments), evidence)
    assert small["completions_enumerated"] == 4


@pytest.mark.controlled_evidence("m532_replay")
def test_conclusions_change_with_reviewer_choice_and_are_reported(analysis) -> None:
    robustness = analysis["robustness"]
    assert "m532_separate_vs_batch_net" in robustness["non_robust_conclusions"]
    entry = robustness["conclusions"]["m532_separate_vs_batch_net"]
    assert entry["by_scenario"]["reviewer_1"] == "ZERO"
    assert entry["by_scenario"]["combined_provisional"] == "POSITIVE"
    assert entry["stable_within_group"]["adjudication_and_card_interpretations"] is True
    reversals = robustness["disputed_decision_reversals"]["conclusions"]
    assert reversals["m532_separate_vs_batch_net"]["minimum_reversals"] == 2


@pytest.mark.controlled_evidence("m532_replay")
def test_committed_headline_matches_live_analysis(analysis) -> None:
    live = analysis["by_id"]["combined_provisional"]["headline"]
    assert committed_m536_headline("combined_provisional") == live


def test_robustness_logic_on_synthetic_headlines() -> None:
    # Committed M5.3.6 headline (manifest-verified); equal to the live analysis headline per
    # test_committed_headline_matches_live_analysis in the controlled workflow.
    base = committed_m536_headline("combined_provisional")
    same = [
        {"scenario": LabelScenario(name, "T", "t", "", {}), "headline": base}
        for name in ("reviewer_1", "reviewer_2", "combined_provisional")
    ]
    result = conclusion_robustness(same, [])
    assert all(v["robust_across_label_scenarios"] for v in result["conclusions"].values())
    flipped = dict(base, m532_always_separate_net_vs_batch=-1)
    differing = [*same[:2], {"scenario": same[2]["scenario"], "headline": flipped}]
    result = conclusion_robustness(differing, [])
    assert result["conclusions"]["m532_separate_vs_batch_net"]["verdict"] == (
        "NOT_ROBUST_TO_LABEL_INTERPRETATION"
    )
    assert conclusions(flipped)["m532_separate_vs_batch_net"] == "NEGATIVE"


@pytest.mark.controlled_evidence("m532_replay")
def test_scenario_review_never_marks_labels_approved(analysis, intake) -> None:
    for evaluation in analysis["evaluations"]:
        review = scenario_review(intake, evaluation["scenario"])
        assert review.label_status != LabelStatus.HUMAN_APPROVED.value
        assert all(label.label_status != "HUMAN_APPROVED" for label in review.labels)
