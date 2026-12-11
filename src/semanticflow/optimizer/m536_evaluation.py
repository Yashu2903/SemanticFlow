"""M5.3.6 offline diagnostic evaluation over provisional and (future) approved labels.

This reuses the M5.3.5 retrospective evaluator unchanged: the same frozen M5.3.2
executions and M5.3.3 corrected-v2 policy replays, the same exact joins, the same
three-valued AND query truth, and the same paired comparisons. Only the label sets
differ. Each label set is a named scenario; none is gold:

* ``reviewer_1`` and ``reviewer_2``: each independent review on its own.
* ``combined_provisional``: agreements plus the researcher's selected adjudications
  (``ADJUDICATION_SELECTED_PROVISIONAL``), not approved.
* ``card_broad_reading_true`` / ``card_rubric_ambiguity``: sensitivity scenarios for the
  three interpretation-sensitive card decisions. They are not label corrections.
* ``human_approved``: only when a ledger built from genuine approval events validates
  through the unchanged M5.3.4 contract (``TrustedGoldLabels``).

The authoritative evaluator (``evaluate_trusted_research``) is not called or weakened:
historical replays are not trusted execution manifests, and provisional labels can
never construct ``TrustedGoldLabels``.
"""

from __future__ import annotations

import csv
import itertools
import json
import random
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from semanticflow.optimizer.m531_protocol import canonical_hash, file_hash
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m533_stability import ReplayTrial
from semanticflow.optimizer.m534_evaluation import (
    TrustedGoldLabels,
    _record_bootstrap_accuracy_interval,
)
from semanticflow.optimizer.m534_review import RUBRIC_VERSION, HumanJudgment, QueryTruth
from semanticflow.optimizer.m535_retrospective import (
    BASELINE_POLICY,
    M532_POLICIES,
    M532_SESSION,
    M532_SOURCE,
    M533_POLICIES,
    M533_SOURCE,
    M533_V2_OUTPUT,
    V3_OUTPUT,
    M533TrialRow,
    QueryObservation,
    ValidatedHumanReview,
    _predicate_observation_row,
    _query_observation_row,
    compute_results,
    cost_correctness_rows,
    display_path,
    join_m533_rows,
    load_m532_evidence,
    load_m533_evidence,
    m532_predicate_observations,
    paired_comparison,
    resolve_repo_path,
    summarize_predicates,
)
from semanticflow.optimizer.m535_retrospective import (
    DEFAULT_OUTPUT as M535_OUTPUT,
)
from semanticflow.optimizer.m535_retrospective import (
    verify_artifacts as verify_m535_artifacts,
)
from semanticflow.optimizer.m536_adjudication import (
    APPROVAL_LOG,
    BINARY,
    EXPERIMENT_ID,
    INTERPRETATION_SENSITIVE_ITEMS,
    SOURCE_PACKAGE,
    SOURCE_ZIP,
    CombinedLabel,
    IntakeResult,
    LabelStatus,
    approval_readiness_report,
    disagreement_rows,
    item_texts,
    labels_to_review,
    missing_provenance_report,
    run_intake,
    summarize_intake,
)

SCHEMA_VERSION = "m5.3.6-adjudication-diagnostic-v1"
CLASSIFICATION = "PROVISIONAL_ADJUDICATION_RETROSPECTIVE_DIAGNOSTIC_NOT_GOLD_EVALUATION"
APPROVED_CLASSIFICATION = "HUMAN_APPROVED_RETROSPECTIVE_DIAGNOSTIC_NOT_PROSPECTIVE_EVALUATION"
DEFAULT_OUTPUT = Path("results/milestone_5_3_6/provisional_adjudication_v1")
APPROVED_OUTPUT = Path("results/milestone_5_3_6/approved_adjudication_v1")
APPROVED_PLACEHOLDER_MARKER = "<!-- m5.3.6-approved-output-placeholder -->"
BOOTSTRAP_SEED = 53611
BOOTSTRAP_ITERATIONS = 2000
MIN_RECORDS_FOR_INTERVAL = 8
SELECTIVE_POLICIES = tuple(
    policy for policy in M533_POLICIES if policy not in {BASELINE_POLICY, "always_separate"}
)
COHORTS = {
    M532_SOURCE: "M5.3.2 full reviewed cohort (all reviewed records, executed batch/separate)",
    M533_SOURCE: (
        "M5.3.3 policy-overlap cohort (reviewed records in the M5.3.3 evaluation partition)"
    ),
}
PROTECTED_ROOTS = (
    Path("results/milestone_5_3_2"),
    Path("results/milestone_5_3_3"),
    Path("results/milestone_5_3_4"),
    Path("results/milestone_5_3_5"),
    Path("experiments"),
    Path("docs"),
    Path("src"),
    Path("tests"),
)
IMPLEMENTATION_PATHS = (
    Path("src/semanticflow/optimizer/m536_workbook.py"),
    Path("src/semanticflow/optimizer/m536_adjudication.py"),
    Path("src/semanticflow/optimizer/m536_evaluation.py"),
    Path("src/semanticflow/optimizer/m535_retrospective.py"),
    Path("experiments/milestone_5_3_6/run_adjudication.py"),
)


class MissingHistoricalSourceError(FileNotFoundError):
    """A required frozen historical source is absent from this checkout."""


class NoApprovedLabelsError(RuntimeError):
    """The approved-label analysis was requested but no approval has been recorded."""


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LabelScenario:
    scenario_id: str
    label_status: str
    kind: str
    description: str
    judgments: Mapping[str, HumanJudgment]


def _combined_judgments(labels: Sequence[CombinedLabel]) -> dict[str, HumanJudgment]:
    return {
        label.review_item_id: label.selected_final_judgment
        for label in labels
        if label.selected_final_judgment is not None
    }


def approved_judgments(
    trusted: TrustedGoldLabels, labels: Sequence[CombinedLabel]
) -> dict[str, HumanJudgment]:
    """Map validated ledger labels back to review items; only TrustedGoldLabels qualify."""

    if not isinstance(trusted, TrustedGoldLabels):
        raise TypeError("approved scenarios require ledger-validated TrustedGoldLabels")
    index = {(label.record_id, label.predicate_id): label.review_item_id for label in labels}
    output: dict[str, HumanJudgment] = {}
    for record, predicates in trusted.labels.items():
        for predicate, judgment in predicates.items():
            output[index[(record, predicate)]] = HumanJudgment(judgment)
    return output


def build_scenarios(intake: IntakeResult) -> list[LabelScenario]:
    combined = _combined_judgments(intake.labels)
    missing_sensitive = sorted(INTERPRETATION_SENSITIVE_ITEMS - set(combined))
    if missing_sensitive:
        raise ValueError(f"interpretation-sensitive items lack labels: {missing_sensitive}")
    scenarios = [
        LabelScenario(
            "reviewer_1",
            "REVIEWER_1_INDEPENDENT_UNADJUDICATED",
            "independent_reviewer",
            "Reviewer 1's original 40 judgments (the M5.3.5 input).",
            {value.review_item_id: value.judgment for value in intake.reviewer_1.judgments},
        ),
        LabelScenario(
            "reviewer_2",
            "REVIEWER_2_INDEPENDENT_UNADJUDICATED",
            "independent_reviewer",
            "Reviewer 2's original 40 judgments.",
            {value.review_item_id: value.judgment for value in intake.reviewer_2.judgments},
        ),
        LabelScenario(
            "combined_provisional",
            "PROVISIONAL_ADJUDICATED_NOT_APPROVED",
            "provisional_adjudication",
            "26 reviewer agreements plus the 14 user-selected adjudications, none approved.",
            combined,
        ),
        LabelScenario(
            "card_broad_reading_true",
            "SENSITIVITY_SCENARIO_NOT_A_LABEL",
            "interpretation_alternative",
            "Combined provisional labels with the three interpretation-sensitive card items "
            "judged TRUE under a broad reading of the frozen predicate wording.",
            {
                **combined,
                **dict.fromkeys(INTERPRETATION_SENSITIVE_ITEMS, HumanJudgment.TRUE),
            },
        ),
        LabelScenario(
            "card_rubric_ambiguity",
            "SENSITIVITY_SCENARIO_NOT_A_LABEL",
            "interpretation_alternative",
            "Combined provisional labels with the three interpretation-sensitive card items "
            "treated as AMBIGUOUS because the frozen wording supports two readings.",
            {
                **combined,
                **dict.fromkeys(INTERPRETATION_SENSITIVE_ITEMS, HumanJudgment.AMBIGUOUS),
            },
        ),
    ]
    if intake.ledger.trusted is not None:
        scenarios.append(
            LabelScenario(
                "human_approved",
                "HUMAN_APPROVED_LEDGER_VALIDATED",
                "approved",
                "Only labels frozen in a validated approved gold ledger built from genuine "
                "human approval events.",
                approved_judgments(intake.ledger.trusted, intake.labels),
            )
        )
    return scenarios


def scenario_review(intake: IntakeResult, scenario: LabelScenario) -> ValidatedHumanReview:
    return labels_to_review(
        scenario.judgments,
        intake.reviewer_1.judgments,
        label_status=scenario.label_status,
        sha256=canonical_hash(
            {key: value.value for key, value in sorted(scenario.judgments.items())}
        ),
        size=len(scenario.judgments),
        items_fingerprint=intake.reviewer_1.items_fingerprint,
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Evidence:
    trials: Mapping[tuple[str, int], ReplayTrial]
    m533_rows: tuple[M533TrialRow, ...]
    partitions: Mapping[str, str]
    m532_provenance: Mapping[str, Any]
    m533_provenance: Mapping[str, Any]


def require_historical_sources(
    *, v3_output: Path | str, m532_session: Path | str, m533_output: Path | str
) -> None:
    missing = [
        (label, resolve_repo_path(path))
        for label, path in (
            ("frozen M5.3.4 v3 review artifacts", v3_output),
            ("durable M5.3.2 repeatability session", m532_session),
            ("frozen M5.3.3 corrected-v2 analysis", m533_output),
        )
        if not resolve_repo_path(path).exists()
    ]
    if missing:
        details = "; ".join(f"{label}: {display_path(path)}" for label, path in missing)
        raise MissingHistoricalSourceError(
            "required historical sources are absent from this checkout (" + details + "). "
            "results/milestone_5_3_2/repeatability_session_01 is excluded from git and must be "
            "restored locally from the original session. Source validation and agreement can "
            "still run with --validate-sources-only; no policy evaluation is attempted."
        )


def load_evidence(
    intake: IntakeResult, *, m532_session: Path | str, m533_output: Path | str
) -> Evidence:
    m532 = load_m532_evidence(m532_session)
    m533 = load_m533_evidence(m533_output, m532_session)
    reference = intake.reviewer_1.as_review("JOIN_REFERENCE")
    joined = join_m533_rows(m533.rows, m532.trials, reference)
    return Evidence(
        trials=m532.trials,
        m533_rows=tuple(joined),
        partitions=m533.partitions,
        m532_provenance=m532.provenance,
        m533_provenance=m533.provenance,
    )


def _relabel(rows: Iterable[Mapping[str, Any]], scenario: LabelScenario) -> list[dict[str, Any]]:
    return [
        {"scenario": scenario.scenario_id, **dict(row), "label_status": scenario.label_status}
        for row in rows
    ]


def _bootstrap_mean_interval(values: Sequence[float], *, seed: int, iterations: int) -> list[float]:
    rng = random.Random(seed)
    draws = sorted(mean(rng.choice(values) for _ in values) for _ in range(iterations))
    return [draws[int(0.025 * (iterations - 1))], draws[int(0.975 * (iterations - 1))]]


def _interval_fields(records: int, interval: list[float] | None) -> dict[str, Any]:
    if records < MIN_RECORDS_FOR_INTERVAL or interval is None:
        return {
            "record_cluster_95pct_interval": None,
            "interval_status": (
                f"NOT_REPORTED_FEWER_THAN_{MIN_RECORDS_FOR_INTERVAL}_INDEPENDENT_RECORDS"
            ),
        }
    return {
        "record_cluster_95pct_interval": interval,
        "interval_status": (
            "DESCRIPTIVE_RECORD_CLUSTER_BOOTSTRAP_OVER_DIAGNOSTICALLY_SELECTED_RECORDS"
        ),
    }


def policy_intervals(
    observations: Sequence[QueryObservation], source: str, policy: str
) -> dict[str, Any]:
    by_record: dict[str, list[float]] = defaultdict(list)
    for value in observations:
        if value.source == source and value.policy == policy and value.scorable:
            by_record[value.record_id].append(float(bool(value.correct)))
    losses = [1 - mean(flags) for _, flags in sorted(by_record.items())]
    interval = _record_bootstrap_accuracy_interval(
        losses, seed=BOOTSTRAP_SEED, iterations=BOOTSTRAP_ITERATIONS
    )
    return _interval_fields(len(losses), interval)


def paired_intervals(
    observations: Sequence[QueryObservation], source: str, left: str, right: str
) -> dict[str, Any]:
    keyed: dict[str, dict[tuple[str, int], QueryObservation]] = {left: {}, right: {}}
    for value in observations:
        if value.source == source and value.policy in keyed:
            keyed[value.policy][(value.record_id, value.repetition)] = value
    by_record: dict[str, list[float]] = defaultdict(list)
    for key, value in keyed[left].items():
        other = keyed[right][key]
        if value.scorable and other.scorable:
            by_record[key[0]].append(float(bool(other.correct)) - float(bool(value.correct)))
    differences = [mean(values) for _, values in sorted(by_record.items())]
    interval = (
        _bootstrap_mean_interval(differences, seed=BOOTSTRAP_SEED, iterations=BOOTSTRAP_ITERATIONS)
        if differences
        else None
    )
    return _interval_fields(len(differences), interval)


def evaluate_scenario(
    intake: IntakeResult, scenario: LabelScenario, evidence: Evidence
) -> dict[str, Any]:
    review = scenario_review(intake, scenario)
    results = compute_results(review, evidence.trials, evidence.m533_rows)
    observations: list[QueryObservation] = results["observations"]
    m533 = [value for value in observations if value.source == M533_SOURCE]
    comparisons = list(results["paired_comparisons"])
    comparisons.extend(
        paired_comparison(m533, M533_SOURCE, "always_separate", policy)
        for policy in SELECTIVE_POLICIES
    )
    for row in comparisons:
        row.update(
            {
                f"difference_{key}": value
                for key, value in paired_intervals(
                    observations, row["source"], row["left_policy"], row["right_policy"]
                ).items()
            }
        )
    summary = results["policy_summary"]
    for row in summary:
        row.update(policy_intervals(observations, row["source"], row["policy"]))
        row["cohort"] = COHORTS[row["source"]]
    predicate_observations = m532_predicate_observations(review, evidence.trials)
    predicate_summary = summarize_predicates(predicate_observations)
    return {
        "scenario": scenario,
        "review": review,
        "truths": results["truths"],
        "observations": observations,
        "policy_summary": _relabel(summary, scenario),
        "paired_comparisons": _relabel(comparisons, scenario),
        "cost_correctness": _relabel(
            cost_vs_separate(cost_correctness_rows(results), comparisons), scenario
        ),
        "predicate_observations": predicate_observations,
        "predicate_summary": predicate_summary,
        "coverage": scenario_coverage(intake, scenario, results["truths"], evidence),
        "headline": headline(results["policy_summary"], comparisons, predicate_summary),
    }


def cost_vs_separate(
    rows: Sequence[Mapping[str, Any]], comparisons: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    versus = {
        (row["source"], row["right_policy"]): row
        for row in comparisons
        if row["left_policy"] == "always_separate"
    }
    output = []
    for row in rows:
        pair = versus.get((row["source"], row["policy"]))
        output.append(
            {
                **dict(row),
                "separate_errors_corrected": pair["left_errors_corrected_by_right"]
                if pair
                else None,
                "new_errors_vs_separate": pair["new_errors_introduced_by_right"] if pair else None,
                "net_correct_change_vs_separate": (
                    pair["net_correct_observation_change"] if pair else None
                ),
                "cost_change_vs_separate_pct": pair["cost_change_pct"] if pair else None,
            }
        )
    return output


def scenario_coverage(
    intake: IntakeResult,
    scenario: LabelScenario,
    truths: Mapping[str, QueryTruth],
    evidence: Evidence,
) -> dict[str, Any]:
    items = intake.reviewer_1.judgments
    all_records = sorted({value.record_id for value in items})
    labelled = scenario.judgments
    counts = Counter(judgment.value for judgment in labelled.values())
    record_truth = {record: truths.get(record, QueryTruth.UNRESOLVED) for record in all_records}
    overlap = sorted({row.record_id for row in evidence.m533_rows} & set(all_records))

    def cohort(records: Sequence[str]) -> dict[str, Any]:
        determinate = [r for r in records if record_truth[r] != QueryTruth.UNRESOLVED]
        return {
            "records": len(records),
            "determinate_query_truth_records": len(determinate),
            "unresolved_query_truth_records": len(records) - len(determinate),
            "unresolved_rate": (len(records) - len(determinate)) / len(records)
            if records
            else None,
            "query_truth_counts": dict(
                sorted(Counter(record_truth[r].value for r in records).items())
            ),
        }

    unresolved_detail = {
        record: sorted(
            value.predicate_id
            for value in items
            if value.record_id == record and (labelled.get(value.review_item_id) not in BINARY)
        )
        for record in all_records
        if record_truth[record] == QueryTruth.UNRESOLVED
    }
    false_dominated = sorted(
        record
        for record in all_records
        if record_truth[record] == QueryTruth.FALSE
        and any(
            value.record_id == record and labelled.get(value.review_item_id) not in BINARY
            for value in items
        )
    )
    return {
        "scenario": scenario.scenario_id,
        "label_status": scenario.label_status,
        "predicate_level": {
            "review_items": len(items),
            "labelled_items": len(labelled),
            "unlabelled_items": len(items) - len(labelled),
            "binary_items": sum(value in BINARY for value in labelled.values()),
            "non_binary_items": sum(value not in BINARY for value in labelled.values()),
            "binary_coverage_rate": sum(value in BINARY for value in labelled.values())
            / len(items),
            "judgment_counts": dict(sorted(counts.items())),
        },
        "query_level": cohort(all_records),
        "record_level": {
            "m532_full_cohort": cohort(all_records),
            "m533_policy_overlap_cohort": cohort(overlap),
            "m533_partition_of_reviewed_records": dict(
                sorted(Counter(evidence.partitions.get(r, "absent") for r in all_records).items())
            ),
        },
        "unresolved_records_and_non_binary_or_missing_predicates": unresolved_detail,
        "false_dominant_records_with_non_binary_co_predicates": false_dominated,
        "query_truth_rule": (
            "AND: any FALSE predicate makes the query FALSE; TRUE requires every predicate "
            "TRUE; otherwise UNRESOLVED. AMBIGUOUS and INSUFFICIENT_EVIDENCE are never counted "
            "as binary judgments or converted to FALSE."
        ),
    }


def _sign(value: float) -> str:
    return "POSITIVE" if value > 0 else "NEGATIVE" if value < 0 else "ZERO"


def headline(
    summary: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
    predicate_summary: Mapping[str, Any],
) -> dict[str, Any]:
    rows = {(row["source"], row["policy"]): row for row in summary}
    pairs = {(row["source"], row["left_policy"], row["right_policy"]): row for row in comparisons}
    values: dict[str, Any] = {}
    for policy in M532_POLICIES:
        row = rows[(M532_SOURCE, policy)]
        values[f"m532_{policy}_correct"] = row["correct_observations"]
        values[f"m532_{policy}_scored"] = row["scored_dependent_observations"]
    values["m532_scored_records"] = rows[(M532_SOURCE, BASELINE_POLICY)]["scored_records"]
    values["m532_always_separate_net_vs_batch"] = pairs[
        (M532_SOURCE, BASELINE_POLICY, "always_separate")
    ]["net_correct_observation_change"]
    values["m533_scored_records"] = rows[(M533_SOURCE, BASELINE_POLICY)]["scored_records"]
    values["m533_scored_observations"] = rows[(M533_SOURCE, BASELINE_POLICY)][
        "scored_dependent_observations"
    ]
    for policy in M533_POLICIES:
        values[f"m533_{policy}_correct"] = rows[(M533_SOURCE, policy)]["correct_observations"]
        if policy != BASELINE_POLICY:
            values[f"m533_{policy}_net_vs_batch"] = pairs[(M533_SOURCE, BASELINE_POLICY, policy)][
                "net_correct_observation_change"
            ]
    for policy in SELECTIVE_POLICIES:
        values[f"m533_{policy}_net_vs_separate"] = pairs[(M533_SOURCE, "always_separate", policy)][
            "net_correct_observation_change"
        ]
    for operator in ("batch", "separate"):
        row = predicate_summary["by_operator"][operator]
        values[f"predicate_{operator}_matches"] = row["matches"]
        values[f"predicate_{operator}_scored"] = row["scored_dependent_observations"]
    values["predicate_separate_minus_batch_matches"] = (
        values["predicate_separate_matches"] - values["predicate_batch_matches"]
    )
    return values


def conclusions(values: Mapping[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {
        "m532_separate_vs_batch_net": _sign(values["m532_always_separate_net_vs_batch"]),
        "predicate_separate_vs_batch": _sign(values["predicate_separate_minus_batch_matches"]),
    }
    for policy in M533_POLICIES:
        if policy != BASELINE_POLICY:
            output[f"m533_{policy}_vs_batch_net"] = _sign(values[f"m533_{policy}_net_vs_batch"])
    output["any_selective_policy_net_gain_vs_batch"] = any(
        values[f"m533_{policy}_net_vs_batch"] > 0 for policy in SELECTIVE_POLICIES
    )
    output["any_selective_policy_net_loss_vs_batch"] = any(
        values[f"m533_{policy}_net_vs_batch"] < 0 for policy in SELECTIVE_POLICIES
    )
    return output


# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------


def _quick_headline(
    intake: IntakeResult, judgments: Mapping[str, HumanJudgment], evidence: Evidence
) -> dict[str, Any]:
    scenario = LabelScenario("probe", "SENSITIVITY_SCENARIO_NOT_A_LABEL", "probe", "", judgments)
    review = scenario_review(intake, scenario)
    results = compute_results(review, evidence.trials, evidence.m533_rows)
    m533 = [value for value in results["observations"] if value.source == M533_SOURCE]
    comparisons = list(results["paired_comparisons"])
    comparisons.extend(
        paired_comparison(m533, M533_SOURCE, "always_separate", policy)
        for policy in SELECTIVE_POLICIES
    )
    predicate = summarize_predicates(m532_predicate_observations(review, evidence.trials))
    values = headline(results["policy_summary"], comparisons, predicate)
    values["query_truth_counts"] = dict(
        sorted(Counter(truth.value for truth in results["truths"].values()).items())
    )
    return values


def completion_bounds(
    intake: IntakeResult, scenario: LabelScenario, evidence: Evidence
) -> dict[str, Any]:
    """Exact bounds over every binary completion of the scenario's non-binary labels.

    Each AMBIGUOUS / INSUFFICIENT_EVIDENCE / INVALID_ITEM label is set to TRUE or FALSE in
    every combination. This bounds how far resolving the uncertain labels could move the
    headline counts; it is not a claim that any completion is correct.
    """

    uncertain = sorted(item for item, value in scenario.judgments.items() if value not in BINARY)
    unlabelled = sorted(
        value.review_item_id
        for value in intake.reviewer_1.judgments
        if value.review_item_id not in scenario.judgments
    )
    targets = uncertain + unlabelled
    metrics: dict[str, list[Any]] = defaultdict(list)
    conclusion_values: dict[str, set[Any]] = defaultdict(set)
    for combination in itertools.product(
        (HumanJudgment.TRUE, HumanJudgment.FALSE), repeat=len(targets)
    ):
        judgments = {**scenario.judgments, **dict(zip(targets, combination, strict=True))}
        values = _quick_headline(intake, judgments, evidence)
        for key, value in values.items():
            if isinstance(value, int):
                metrics[key].append(value)
        for key, value in conclusions(values).items():
            conclusion_values[key].add(value)
    return {
        "scenario": scenario.scenario_id,
        "label_status": scenario.label_status,
        "completed_items": targets,
        "completions_enumerated": 2 ** len(targets),
        "method": (
            "exhaustive TRUE/FALSE completion of every non-binary or unlabelled item; "
            "every completion makes all queries determinate"
        ),
        "metric_bounds": {
            key: {"min": min(values), "max": max(values)} for key, values in sorted(metrics.items())
        },
        "conclusion_values_reachable": {
            key: sorted(values, key=str) for key, values in sorted(conclusion_values.items())
        },
        "conclusions_invariant_under_completion": {
            key: len(values) == 1 for key, values in sorted(conclusion_values.items())
        },
    }


def single_decision_sensitivity(
    intake: IntakeResult, base: Mapping[str, Any], evidence: Evidence
) -> list[dict[str, Any]]:
    """Swap one disputed item's selected label for each reviewer's original label."""

    combined = _combined_judgments(intake.labels)
    output: list[dict[str, Any]] = []
    for selection in intake.adjudication.selections:
        for source, alternative in (
            ("reviewer_1", selection.reviewer_1_judgment),
            ("reviewer_2", selection.reviewer_2_judgment),
        ):
            if alternative == selection.selected_judgment:
                continue
            values = _quick_headline(
                intake, {**combined, selection.review_item_id: alternative}, evidence
            )
            row: dict[str, Any] = {
                "review_item_id": selection.review_item_id,
                "record_id": selection.record_id,
                "predicate_id": selection.predicate_id,
                "selected_judgment": selection.selected_judgment.value,
                "scenario_judgment": alternative.value,
                "scenario_source": source,
                "interpretation_sensitive": selection.interpretation_sensitive,
                "scenario_is_label_correction": False,
            }
            for key, value in values.items():
                if isinstance(value, int):
                    row[f"scenario_{key}"] = value
                    row[f"delta_{key}"] = value - base[key]
            changed = {
                key: value
                for key, value in conclusions(values).items()
                if value != conclusions(base)[key]
            }
            row["conclusions_changed"] = "|".join(sorted(changed))
            output.append(row)
    return output


def decision_reversal_robustness(
    intake: IntakeResult,
    base: Mapping[str, Any],
    evidence: Evidence,
    *,
    max_reversals: int = 3,
) -> dict[str, Any]:
    """Smallest set of disputed selections whose reversal changes each conclusion.

    A reversal replaces a selected adjudication with the label of the reviewer it did not
    follow. Every subset of up to ``max_reversals`` disputed items is evaluated exactly.
    """

    combined = _combined_judgments(intake.labels)
    alternatives: dict[str, HumanJudgment] = {}
    for selection in intake.adjudication.selections:
        others = {selection.reviewer_1_judgment, selection.reviewer_2_judgment} - {
            selection.selected_judgment
        }
        if len(others) == 1:
            alternatives[selection.review_item_id] = next(iter(others))
    base_conclusions = conclusions(base)
    minimal: dict[str, dict[str, Any]] = {}
    evaluated = 0
    for size in range(1, max_reversals + 1):
        changed_by: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for subset in itertools.combinations(sorted(alternatives), size):
            values = _quick_headline(
                intake, {**combined, **{item: alternatives[item] for item in subset}}, evidence
            )
            evaluated += 1
            for key, value in conclusions(values).items():
                if value != base_conclusions[key] and key not in minimal:
                    changed_by[key].append(subset)
        for key, subsets in changed_by.items():
            minimal[key] = {
                "minimum_reversals": size,
                "subsets_of_that_size_changing_it": len(subsets),
                "example_subset": list(subsets[0]),
            }
    return {
        "method": (
            "exhaustive reversal of every subset of up to "
            f"{max_reversals} disputed selections to the other reviewer's label"
        ),
        "reversible_disputed_items": len(alternatives),
        "subsets_evaluated": evaluated,
        "base_conclusions": base_conclusions,
        "conclusions": {
            key: minimal.get(
                key,
                {
                    "minimum_reversals": None,
                    "note": f"unchanged by any reversal of up to {max_reversals} decisions",
                },
            )
            for key in sorted(base_conclusions)
        },
    }


def conclusion_robustness(
    evaluations: Sequence[Mapping[str, Any]], bounds: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    by_scenario = {
        evaluation["scenario"].scenario_id: conclusions(evaluation["headline"])
        for evaluation in evaluations
    }
    keys = sorted(next(iter(by_scenario.values())))
    combined_bounds = next(
        (row for row in bounds if row["scenario"] == "combined_provisional"), None
    )
    groups = {
        "independent_reviewers": ("reviewer_1", "reviewer_2"),
        "adjudication_and_card_interpretations": (
            "combined_provisional",
            "card_broad_reading_true",
            "card_rubric_ambiguity",
        ),
    }

    def same(values: Iterable[Any]) -> bool:
        return len({json.dumps(value) for value in values}) == 1

    output: dict[str, Any] = {}
    for key in keys:
        values = {scenario: result[key] for scenario, result in by_scenario.items()}
        across = same(values.values())
        under_completion = (
            combined_bounds["conclusions_invariant_under_completion"][key]
            if combined_bounds is not None
            else None
        )
        output[key] = {
            "by_scenario": values,
            "stable_within_group": {
                name: same(values[s] for s in members if s in values)
                for name, members in groups.items()
            },
            "robust_across_label_scenarios": across,
            "robust_under_binary_completion_of_combined_labels": under_completion,
            "verdict": (
                "ROBUST"
                if across and under_completion
                else "NOT_ROBUST_TO_LABEL_INTERPRETATION"
                if not across
                else "NOT_ROBUST_TO_RESOLVING_UNCERTAIN_LABELS"
            ),
        }
    return {
        "scenarios_compared": sorted(by_scenario),
        "conclusions": output,
        "non_robust_conclusions": sorted(k for k, v in output.items() if v["verdict"] != "ROBUST"),
        "note": (
            "A conclusion is reported as robust only if it is the same under every label "
            "scenario and under every binary completion of the combined provisional labels."
        ),
    }


# ---------------------------------------------------------------------------
# M5.3.5 reconciliation
# ---------------------------------------------------------------------------


def reconcile_with_m535(
    reviewer_1: Mapping[str, Any], m535_output: Path | str = M535_OUTPUT
) -> dict[str, Any]:
    """Reviewer 1 is byte-identical to the M5.3.5 input; its scenario must reproduce it."""

    verification = verify_m535_artifacts(m535_output)
    root = resolve_repo_path(m535_output)
    if verification["status"] != "PASS":
        return {"status": "M535_ARTIFACTS_FAILED_VERIFICATION", "verification": verification}
    summary = json.loads((root / "results_summary.json").read_text("utf-8"))
    discrepancies: list[str] = []
    checks = 0
    native_policy = {(r["source"], r["policy"]): r for r in reviewer_1["policy_summary"]}
    for row in summary["policy_summary"]:
        native = native_policy[(row["source"], row["policy"])]
        for key, value in row.items():
            if key == "label_status":
                continue
            checks += 1
            if _differs(native.get(key), value):
                discrepancies.append(f"policy {row['source']}/{row['policy']}.{key}")
    native_pairs = {
        (r["source"], r["left_policy"], r["right_policy"]): r
        for r in reviewer_1["paired_comparisons"]
    }
    for row in summary["paired_comparisons"]:
        native = native_pairs[(row["source"], row["left_policy"], row["right_policy"])]
        for key, value in row.items():
            if key == "label_status":
                continue
            checks += 1
            if _differs(native.get(key), value):
                discrepancies.append(f"pair {row['source']}/{row['right_policy']}.{key}")
    return {
        "role": (
            "Reviewer 1's sheet is byte-identical to the M5.3.5 input, so the reviewer_1 "
            "scenario must reproduce the frozen M5.3.5 results exactly."
        ),
        "m535_output": display_path(root),
        "m535_artifact_verification": verification["status"],
        "m535_manifest_fingerprint": verification["manifest_fingerprint"],
        "comparisons": checks,
        "discrepancies": discrepancies,
        "status": "REPRODUCED" if not discrepancies else "DISCREPANCIES_FOUND",
    }


def _differs(left: Any, right: Any) -> bool:
    if isinstance(left, float) or isinstance(right, float):
        if left is None or right is None:
            return left is not right
        return abs(float(left) - float(right)) > 1e-12
    return left != right


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _cell(value: Any) -> Any:
    if isinstance(value, list):
        return json.dumps(value)
    return value


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path.name}")
    columns: list[str] = []
    for row in rows:
        columns.extend(key for key in row if key not in columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: _cell(value) for key, value in row.items()} for row in rows)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default)
        + "\n",
        encoding="utf-8",
    )


def _json_default(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _tree_hashes(paths: Iterable[Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for root in paths:
        if root.is_file():
            hashes[display_path(root)] = file_hash(root)
        elif root.is_dir():
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    hashes[display_path(path)] = file_hash(path)
    return hashes


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _prepare_output(output: Path, inputs: Sequence[Path]) -> None:
    for root in PROTECTED_ROOTS:
        if _is_within(output, ROOT / root):
            raise ValueError(f"refusing to write M5.3.6 outputs inside protected {root.as_posix()}")
    for source in inputs:
        if _is_within(output, source) or _is_within(source, output):
            raise ValueError("output directory overlaps an input artifact")
    if output.exists() and any(output.iterdir()):
        present = sorted(
            path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()
        )
        placeholder = output / "README.md"
        if present == ["README.md"] and APPROVED_PLACEHOLDER_MARKER in placeholder.read_text(
            "utf-8"
        ):
            shutil.rmtree(output)
        else:
            manifest_path = output / "artifact_integrity_manifest.json"
            if not manifest_path.is_file():
                raise ValueError("output directory is non-empty and not a prior M5.3.6 output")
            manifest = json.loads(manifest_path.read_text("utf-8"))
            if manifest.get("experiment_id") != EXPERIMENT_ID:
                raise ValueError("output directory belongs to another experiment")
            known = set(manifest.get("generated_artifact_sha256", {})) | {manifest_path.name}
            unknown = sorted(set(present) - known)
            if unknown:
                raise ValueError(f"output directory contains unrecognized files: {unknown}")
            shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)


def artifact_manifest(
    output: Path, sources: Mapping[str, str], *, classification: str
) -> dict[str, Any]:
    generated = {
        path.relative_to(output).as_posix(): file_hash(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "artifact_integrity_manifest.json"
    }
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": "m5.3.6-artifact-integrity-v1",
        "classification": classification,
        "source_artifact_sha256": dict(sorted(sources.items())),
        "implementation_sha256": {
            path.as_posix(): file_hash(ROOT / path) for path in IMPLEMENTATION_PATHS
        },
        "generated_artifact_sha256": generated,
        "provider_requests_made": 0,
        "human_approvals_fabricated": 0,
        "historical_sources_unchanged": True,
    }
    payload["manifest_fingerprint"] = canonical_hash(payload)
    return payload


def verify_artifacts(output: Path | str = DEFAULT_OUTPUT) -> dict[str, Any]:
    """Check generated outputs and recorded sources without regenerating anything."""

    output_path = resolve_repo_path(output)
    manifest_path = output_path / "artifact_integrity_manifest.json"
    if not manifest_path.is_file():
        return {"status": "FAIL", "reason": f"no manifest at {display_path(manifest_path)}"}
    manifest = json.loads(manifest_path.read_text("utf-8"))
    payload = dict(manifest)
    fingerprint = payload.pop("manifest_fingerprint")
    generated_mismatches = sorted(
        relative
        for relative, expected in manifest["generated_artifact_sha256"].items()
        if not (output_path / relative).is_file() or file_hash(output_path / relative) != expected
    )
    present = {
        path.relative_to(output_path).as_posix()
        for path in output_path.rglob("*")
        if path.is_file() and path.name != "artifact_integrity_manifest.json"
    }
    unexpected = sorted(present - set(manifest["generated_artifact_sha256"]))
    source_mismatches = sorted(
        label
        for label, expected in manifest["source_artifact_sha256"].items()
        if not resolve_repo_path(label).is_file() or file_hash(resolve_repo_path(label)) != expected
    )
    fingerprint_valid = canonical_hash(payload) == fingerprint
    passed = not (generated_mismatches or unexpected or source_mismatches) and fingerprint_valid
    return {
        "status": "PASS" if passed else "FAIL",
        "generated_artifact_mismatches": generated_mismatches,
        "unexpected_files": unexpected,
        "source_artifact_mismatches": source_mismatches,
        "manifest_fingerprint_valid": fingerprint_valid,
        "manifest_fingerprint": fingerprint,
    }


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdjudicationInputs:
    package_root: Path | str = SOURCE_PACKAGE
    source_zip: Path | str | None = SOURCE_ZIP
    approval_log: Path | str | None = APPROVAL_LOG
    v3_output: Path | str = V3_OUTPUT
    m532_session: Path | str = M532_SESSION
    m533_output: Path | str = M533_V2_OUTPUT
    m535_output: Path | str = M535_OUTPUT


def _source_roots(inputs: AdjudicationInputs) -> list[Path]:
    roots = [
        resolve_repo_path(inputs.package_root),
        resolve_repo_path(inputs.v3_output),
        resolve_repo_path(inputs.m532_session),
        resolve_repo_path(inputs.m533_output),
        resolve_repo_path(inputs.m535_output),
    ]
    for optional in (inputs.source_zip, inputs.approval_log):
        if optional is not None and resolve_repo_path(optional).exists():
            roots.append(resolve_repo_path(optional))
    return roots


def run_analysis(inputs: AdjudicationInputs) -> dict[str, Any]:
    require_historical_sources(
        v3_output=inputs.v3_output,
        m532_session=inputs.m532_session,
        m533_output=inputs.m533_output,
    )
    intake = run_intake(
        package_root=inputs.package_root,
        zip_path=inputs.source_zip,
        v3_output=inputs.v3_output,
        approval_log=inputs.approval_log,
    )
    evidence = load_evidence(
        intake, m532_session=inputs.m532_session, m533_output=inputs.m533_output
    )
    scenarios = build_scenarios(intake)
    evaluations = [evaluate_scenario(intake, scenario, evidence) for scenario in scenarios]
    by_id = {evaluation["scenario"].scenario_id: evaluation for evaluation in evaluations}
    bounds = [
        completion_bounds(intake, evaluation["scenario"], evidence)
        for evaluation in evaluations
        if evaluation["scenario"].kind != "approved" or evaluation["scenario"].judgments
    ]
    single = single_decision_sensitivity(
        intake, by_id["combined_provisional"]["headline"], evidence
    )
    robustness = conclusion_robustness(evaluations, bounds)
    robustness["disputed_decision_reversals"] = decision_reversal_robustness(
        intake, by_id["combined_provisional"]["headline"], evidence
    )
    m535 = reconcile_with_m535(by_id["reviewer_1"], inputs.m535_output)
    return {
        "intake": intake,
        "evidence": evidence,
        "evaluations": evaluations,
        "by_id": by_id,
        "bounds": bounds,
        "single": single,
        "robustness": robustness,
        "m535": m535,
    }


def query_truth_rows(
    intake: IntakeResult, evaluations: Sequence[Mapping[str, Any]], evidence: Evidence
) -> list[dict[str, Any]]:
    combined = {label.review_item_id: label for label in intake.labels}
    records = sorted({value.record_id for value in intake.reviewer_1.judgments})
    output = []
    for record in records:
        labels = sorted(
            (label for label in combined.values() if label.record_id == record),
            key=lambda value: value.predicate_id,
        )
        row: dict[str, Any] = {
            "record_id": record,
            "dataset": labels[0].dataset,
            "workload_id": labels[0].workload_id,
            "query_predicate_ids": "|".join(labels[0].query_predicate_ids),
            "m533_partition": evidence.partitions.get(record, "absent"),
            "combined_predicate_labels": " | ".join(
                f"{label.predicate_id}="
                f"{label.selected_final_judgment.value if label.selected_final_judgment else '-'}"
                f"[{label.label_status.value}]"
                for label in labels
            ),
        }
        for evaluation in evaluations:
            truth = evaluation["truths"].get(record, QueryTruth.UNRESOLVED)
            row[f"query_truth_{evaluation['scenario'].scenario_id}"] = truth.value
        row["truth_differs_across_scenarios"] = (
            len({row[f"query_truth_{e['scenario'].scenario_id}"] for e in evaluations}) > 1
        )
        output.append(row)
    return output


def approval_worklist(intake: IntakeResult) -> list[dict[str, Any]]:
    """Adjudicator-facing worklist. Contains no model outputs."""

    texts = item_texts(intake)
    rows = []
    for label in sorted(
        intake.labels,
        key=lambda value: (
            value.label_status != LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL,
            not value.interpretation_sensitive,
            value.review_item_id,
        ),
    ):
        presentation = intake.context.presentations[label.review_item_id]
        text = texts[label.review_item_id]
        rows.append(
            {
                "review_item_id": label.review_item_id,
                "dataset": label.dataset,
                "record_id": label.record_id,
                "predicate_id": label.predicate_id,
                "predicate_instruction_frozen_v3": text["predicate_instruction"],
                "interpretation_guidance_frozen_v3": text["interpretation_guidance"],
                "original_content": text["original_content"],
                "reviewer_1_judgment": label.reviewer_1_judgment.value,
                "reviewer_1_rationale": "MISSING_NOT_SUPPLIED",
                "reviewer_2_judgment": label.reviewer_2_judgment.value,
                "reviewer_2_rationale": text["reviewer_2_rationale"],
                "presented_label": presentation.presented_judgment,
                "presented_label_status": presentation.presented_label_status,
                "presented_rationale_provenance": presentation.presented_rationale_provenance,
                "ai_draft_rationale_not_human_authored": (
                    presentation.presented_rationale
                    if presentation.presented_rationale_provenance == "AI_DRAFT_RATIONALE"
                    else ""
                ),
                "interpretation_sensitive": label.interpretation_sensitive,
                "current_label_status": label.label_status.value,
                "current_approval_status": label.approval_status.value,
                "required_action": (
                    "CONFIRM_OR_REVISE_WITH_EXPLICIT_INTERPRETATION"
                    if label.interpretation_sensitive
                    and label.label_status != LabelStatus.HUMAN_APPROVED
                    else "CONFIRM_REVISE_OR_MARK_UNRESOLVED"
                    if label.label_status == LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL
                    else "CONFIRM_REVIEWER_AGREEMENT"
                    if label.label_status == LabelStatus.REVIEWER_AGREEMENT
                    else "NONE_RECORDED"
                ),
            }
        )
    return rows


def adjudication_selection_rows(intake: IntakeResult) -> list[dict[str, Any]]:
    return [
        {
            "review_item_id": s.review_item_id,
            "dataset": s.dataset,
            "record_id": s.record_id,
            "predicate_id": s.predicate_id,
            "workbook_row": s.workbook_row,
            "reviewer_1_judgment": s.reviewer_1_judgment.value,
            "reviewer_2_judgment": s.reviewer_2_judgment.value,
            "selected_final_judgment": s.selected_judgment.value,
            "selected_matches": s.selected_matches,
            "judgment_provenance": s.judgment_provenance,
            "rationale_provenance": s.rationale_provenance,
            "draft_rationale": s.draft_rationale or "",
            "draft_rationale_sha256": s.draft_rationale_sha256 or "",
            "adjudicator_id": s.workbook_adjudicator_id or "MISSING_NOT_SUPPLIED",
            "adjudication_timestamp_utc": s.workbook_timestamp_utc or "MISSING_NOT_SUPPLIED",
            "interpretation_sensitive": s.interpretation_sensitive,
            "approval_status": "NOT_APPROVED",
        }
        for s in intake.adjudication.selections
    ]


def research_limitations() -> dict[str, Any]:
    return {
        "limitations": [
            "No label in this analysis is human-approved gold. Agreements are two independent "
            "reviews; disputed items carry user-selected provisional labels with AI-drafted "
            "rationales that have not been reviewed or approved.",
            "Reviewer 1 supplied no identity, timestamps, or rationales; Reviewer 2 supplied "
            "rationales but no identity or timestamps. None of this is inferred.",
            "The 16 records were selected for disagreement, instability, and a few controls. "
            "The 40 predicates are clustered within those records and are not a random sample.",
            "Repeated executions of a record are dependent observations; the record is the "
            "independent unit and intervals resample records.",
            "M5.3.3 policies are counterfactual replays of recorded M5.3.2 actions over the "
            "reviewed records in the M5.3.3 evaluation partition only; they are compared only "
            "with each other on identical records and repetitions.",
            "Cost figures are token-priced historical executions (M5.3.2) or token-priced "
            "replays of recorded actions (M5.3.3).",
            "Intervals describe resampling variability over these records; they are not "
            "population confidence intervals and support no superiority or equivalence claim.",
        ],
        "not_supported": [
            "approved-gold accuracy",
            "population-level policy superiority, inferiority, or equivalence",
            "production cost-quality claims",
            "any prospective M5.3.4 result",
        ],
    }


def generate(
    output: Path | str = DEFAULT_OUTPUT, inputs: AdjudicationInputs | None = None
) -> dict[str, Any]:
    inputs = inputs or AdjudicationInputs()
    output_path = resolve_repo_path(output)
    sources = _source_roots(inputs)
    _prepare_output(output_path, sources)
    before = _tree_hashes(sources)
    analysis = run_analysis(inputs)
    intake: IntakeResult = analysis["intake"]
    evidence: Evidence = analysis["evidence"]
    evaluations = analysis["evaluations"]
    by_id = analysis["by_id"]
    combined = by_id["combined_provisional"]
    readiness = approval_readiness_report(intake.labels, intake.approvals, intake.ledger)
    provenance = missing_provenance_report(
        intake.reviewer_1, intake.reviewer_2, intake.adjudication, intake.approvals
    )
    integrity = {
        "experiment_id": EXPERIMENT_ID,
        "source_package": intake.package.report(),
        "frozen_v3_review_source": {
            "path": display_path(resolve_repo_path(inputs.v3_output)),
            "artifact_manifest_sha256": intake.frozen.artifact_manifest_sha256,
            "items_fingerprint": intake.frozen.items_fingerprint,
            "pending_adjudication_ledger_status": intake.frozen.pending_ledger_status,
            "approved_gold_items_in_frozen_ledger": intake.frozen.pending_ledger_approved_items,
            "rubric_version": RUBRIC_VERSION,
            "rubric_modified": False,
        },
        "m532_evidence": {
            "path": display_path(resolve_repo_path(inputs.m532_session)),
            **evidence.m532_provenance,
        },
        "m533_evidence": {
            "path": display_path(resolve_repo_path(inputs.m533_output)),
            **evidence.m533_provenance,
        },
        "m535_reconciliation_status": analysis["m535"]["status"],
        "approval_log": {
            "path": APPROVAL_LOG.as_posix(),
            "present": intake.approvals.log_path is not None,
            "sha256": intake.approvals.log_sha256,
            "events": len(intake.approvals.events),
        },
        "provider_requests_made": 0,
        "historical_artifacts_modified": False,
    }
    headline_rows = [
        {
            "scenario": e["scenario"].scenario_id,
            "label_status": e["scenario"].label_status,
            "kind": e["scenario"].kind,
            **e["headline"],
            **{f"conclusion_{k}": v for k, v in conclusions(e["headline"]).items()},
        }
        for e in evaluations
    ]
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": SCHEMA_VERSION,
        "classification": CLASSIFICATION,
        "rubric_version": RUBRIC_VERSION,
        "reviewer_agreement": {
            key: intake.agreement[key]
            for key in (
                "review_items",
                "records",
                "exact_agreements",
                "disagreements",
                "raw_agreement",
                "cohens_kappa_five_category",
                "cohens_kappa_items_both_binary",
                "direct_true_false_disagreements",
                "disagreements_involving_ambiguous_or_insufficient_evidence",
                "query_level",
            )
        },
        "combined_label_status_counts": readiness["label_status_counts"],
        "combined_judgment_counts": combined["coverage"]["predicate_level"]["judgment_counts"],
        "query_truth_coverage": {
            e["scenario"].scenario_id: e["coverage"]["record_level"] for e in evaluations
        },
        "scenario_headlines": headline_rows,
        "combined_policy_summary": combined["policy_summary"],
        "combined_paired_comparisons": combined["paired_comparisons"],
        "conclusion_robustness": {
            key: value["verdict"] for key, value in analysis["robustness"]["conclusions"].items()
        },
        "approval_status": readiness["status"],
        "approved_items": len(intake.approvals.approved_items),
        "m535_reconciliation": analysis["m535"]["status"],
        "workbook_reconciliation": intake.adjudication.workbook_reconciliation["status"],
        "demonstrated_semantic_correctness_advantage": False,
        "population_level_claims": "NONE",
    }

    _write_json(output_path / "source_integrity_manifest.json", integrity)
    _write_json(
        output_path / "reviewer_intake_validation.json",
        {
            "reviewer_1": {
                "source_file": intake.reviewer_1.source_file,
                "sha256": intake.reviewer_1.sha256,
                "checks": intake.reviewer_1.checks,
                "metadata": intake.reviewer_1.metadata,
            },
            "reviewer_2": {
                "source_file": intake.reviewer_2.source_file,
                "sha256": intake.reviewer_2.sha256,
                "checks": intake.reviewer_2.checks,
                "metadata": intake.reviewer_2.metadata,
            },
            "normalization": {
                "rule": (
                    "Judgments are matched case-insensitively after trimming; spreadsheet "
                    "booleans map to TRUE/FALSE. Normalization is for computation only; "
                    "source files are unchanged."
                ),
                "reviewer_2_raw_to_normalized": dict(
                    sorted(
                        Counter(
                            f"{v.raw_type}:{v.raw_value}->{v.judgment.value}"
                            for v in intake.reviewer_2.judgments
                        ).items()
                    )
                ),
            },
        },
    )
    _write_json(output_path / "reviewer_agreement_summary.json", intake.agreement)
    _write_csv(
        output_path / "reviewer_disagreements.csv",
        disagreement_rows(intake.reviewer_1, intake.reviewer_2),
    )
    _write_csv(output_path / "adjudication_selections.csv", adjudication_selection_rows(intake))
    _write_json(
        output_path / "adjudication_workbook_reconciliation.json",
        {
            **intake.adjudication.workbook_reconciliation,
            "interpretation_sensitive_decisions": intake.adjudication.interpretation_flags,
        },
    )
    _write_csv(
        output_path / "combined_provisional_labels.csv", [label.row() for label in intake.labels]
    )
    _write_csv(
        output_path / "query_truth_by_scenario.csv", query_truth_rows(intake, evaluations, evidence)
    )
    _write_json(
        output_path / "label_coverage_report.json",
        {e["scenario"].scenario_id: e["coverage"] for e in evaluations},
    )
    _write_csv(
        output_path / "policy_comparison.csv",
        [row for e in evaluations for row in e["policy_summary"]],
    )
    _write_csv(
        output_path / "paired_policy_changes.csv",
        [row for e in evaluations for row in e["paired_comparisons"]],
    )
    _write_csv(
        output_path / "cost_correctness_comparison.csv",
        [row for e in evaluations for row in e["cost_correctness"]],
    )
    _write_json(
        output_path / "predicate_level_summary.json",
        {e["scenario"].scenario_id: e["predicate_summary"] for e in evaluations},
    )
    label_status = {label.review_item_id: label for label in intake.labels}
    _write_csv(
        output_path / "predicate_level_observations_combined.csv",
        [
            {
                **_predicate_observation_row(value),
                "label_status": label_status[value.review_item_id].label_status.value,
                "judgment_provenance": label_status[value.review_item_id].judgment_provenance.value,
            }
            for value in combined["predicate_observations"]
        ],
    )
    _write_csv(
        output_path / "query_observations.csv",
        [
            {
                "scenario": e["scenario"].scenario_id,
                **_query_observation_row(value),
                "label_status": e["scenario"].label_status,
            }
            for e in evaluations
            for value in e["observations"]
        ],
    )
    _write_csv(output_path / "label_sensitivity_scenarios.csv", headline_rows)
    _write_csv(output_path / "label_sensitivity_single_decisions.csv", analysis["single"])
    _write_json(output_path / "label_completion_bounds.json", analysis["bounds"])
    _write_json(output_path / "conclusion_robustness.json", analysis["robustness"])
    _write_json(output_path / "m535_reconciliation.json", analysis["m535"])
    _write_json(output_path / "missing_provenance_report.json", provenance)
    _write_json(output_path / "approval_readiness_report.json", readiness)
    _write_csv(output_path / "adjudicator_packet/approval_worklist.csv", approval_worklist(intake))
    (output_path / "adjudicator_packet/README.md").write_text(adjudicator_packet_readme(), "utf-8")
    _write_json(output_path / "research_limitations.json", research_limitations())
    _write_json(output_path / "results_summary.json", summary)
    (output_path / "REPRODUCTION.md").write_text(reproduction_document(), "utf-8")

    after = _tree_hashes(sources)
    if after != before:
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        raise RuntimeError(f"input or historical evidence changed during generation: {changed}")
    manifest = artifact_manifest(output_path, before, classification=CLASSIFICATION)
    _write_json(output_path / "artifact_integrity_manifest.json", manifest)
    return {
        "status": "COMPLETE",
        "experiment_id": EXPERIMENT_ID,
        "classification": CLASSIFICATION,
        "manifest_fingerprint": manifest["manifest_fingerprint"],
        "generated_artifacts": len(manifest["generated_artifact_sha256"]),
        "approved_items": len(intake.approvals.approved_items),
        "m535_reconciliation": analysis["m535"]["status"],
        "non_robust_conclusions": analysis["robustness"]["non_robust_conclusions"],
    }


def generate_approved(
    output: Path | str = APPROVED_OUTPUT, inputs: AdjudicationInputs | None = None
) -> dict[str, Any]:
    """Approved-label analysis. Refuses to run unless genuine approvals validate."""

    inputs = inputs or AdjudicationInputs()
    intake = run_intake(
        package_root=inputs.package_root,
        zip_path=inputs.source_zip,
        v3_output=inputs.v3_output,
        approval_log=inputs.approval_log,
    )
    if intake.ledger.trusted is None or intake.ledger.ledger is None:
        raise NoApprovedLabelsError(
            "no approved gold ledger can be built: "
            + "; ".join(intake.ledger.blockers or ("no validated approvals",))
        )
    output_path = resolve_repo_path(output)
    sources = _source_roots(inputs)
    _prepare_output(output_path, sources)
    before = _tree_hashes(sources)
    analysis = run_analysis(inputs)
    approved = analysis["by_id"]["human_approved"]
    _write_json(output_path / "approved_gold_ledger.json", intake.ledger.ledger)
    _write_json(
        output_path / "approved_results_summary.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "classification": APPROVED_CLASSIFICATION,
            "approved_items": len(approved["scenario"].judgments),
            "ledger_fingerprint": intake.ledger.ledger["ledger_fingerprint"],
            "ledger_blockers": list(intake.ledger.blockers),
            "coverage": approved["coverage"],
            "headline": approved["headline"],
            "conclusions": conclusions(approved["headline"]),
            "provisional_headline": analysis["by_id"]["combined_provisional"]["headline"],
            "robustness": analysis["robustness"],
        },
    )
    _write_csv(output_path / "policy_comparison.csv", approved["policy_summary"])
    _write_csv(output_path / "paired_policy_changes.csv", approved["paired_comparisons"])
    (output_path / "README.md").write_text(
        "# M5.3.6 approved-label retrospective diagnostic\n\nGenerated from a gold ledger "
        "built only from validated human approval events. Historical replays remain a "
        "retrospective diagnostic, not the prospective authoritative evaluation.\n",
        "utf-8",
    )
    after = _tree_hashes(sources)
    if after != before:
        raise RuntimeError("input or historical evidence changed during generation")
    manifest = artifact_manifest(output_path, before, classification=APPROVED_CLASSIFICATION)
    _write_json(output_path / "artifact_integrity_manifest.json", manifest)
    return {
        "status": "COMPLETE",
        "classification": APPROVED_CLASSIFICATION,
        "approved_items": len(approved["scenario"].judgments),
        "manifest_fingerprint": manifest["manifest_fingerprint"],
    }


def validate_sources_only(inputs: AdjudicationInputs | None = None) -> dict[str, Any]:
    """Parts A-D only: no historical execution evidence is needed or loaded."""

    inputs = inputs or AdjudicationInputs()
    intake = run_intake(
        package_root=inputs.package_root,
        zip_path=inputs.source_zip,
        v3_output=inputs.v3_output,
        approval_log=inputs.approval_log,
    )
    return {"status": "PASS", **summarize_intake(intake)}


def adjudicator_packet_readme() -> str:
    return "\n".join(
        [
            "# Adjudicator packet (no model outputs)",
            "",
            "`approval_worklist.csv` lists every review item with the frozen v3 predicate "
            "wording, the source text, both reviewers' judgments, the presented label, and "
            "its provenance. Disputed items carry an AI-drafted rationale that is **not "
            "human-authored** and has not been approved.",
            "",
            "Everything else in the parent directory reveals model decisions. Do not open it "
            "while adjudicating.",
            "",
            "Record decisions only through the interactive workflow:",
            "",
            "```bash",
            "python experiments/milestone_5_3_6/run_adjudication.py approve",
            "```",
            "",
        ]
    )


def reproduction_document() -> str:
    return "\n".join(
        [
            "# M5.3.6 provisional adjudication diagnostic: reproduction",
            "",
            "Offline only. No provider credentials, network access, or paid inference.",
            "",
            "```bash",
            "python experiments/milestone_5_3_6/run_adjudication.py            # regenerate",
            "python experiments/milestone_5_3_6/run_adjudication.py --verify-only",
            "python experiments/milestone_5_3_6/run_adjudication.py --validate-sources-only",
            "```",
            "",
            "Required local inputs (all repository-relative):",
            "",
            f"- `{SOURCE_PACKAGE.as_posix()}/`: unchanged M5.3.6 input package, verified "
            "against its manifest and independent pins.",
            f"- `{SOURCE_ZIP.as_posix()}`: the original package ZIP (optional; verified when "
            "present).",
            f"- `{APPROVAL_LOG.as_posix()}`: human approval events (absent until a human "
            "records one).",
            f"- `{V3_OUTPUT.as_posix()}/`: frozen M5.3.4 v3 review items.",
            f"- `{M532_SESSION.as_posix()}/`: durable M5.3.2 session (gitignored; restore "
            "locally).",
            f"- `{M533_V2_OUTPUT.as_posix()}/`: frozen M5.3.3 corrected-v2 results.",
            f"- `{M535_OUTPUT.as_posix()}/`: frozen M5.3.5 results (reconciliation only).",
            "- Local dataset source text under `data/` (reviewer-visible content checks).",
            "",
            "Reruns with the same inputs and implementation produce byte-identical artifacts; "
            "`artifact_integrity_manifest.json` records every hash.",
            "",
        ]
    )
