"""M5.4 offline preparation: independence audit, candidate holdout, rubric, design, plan.

Offline only. No provider client is constructed and live execution is disabled. Every
output is a draft until its gate is satisfied by genuine evidence (human attestations,
reviewer calibration, a recorded rubric freeze, and a separate live authorization).
"""

from __future__ import annotations

import csv
import io
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import NormalDist, mean, pstdev
from typing import Any

from semanticflow.optimizer.m52_evidence import EvidenceTrack
from semanticflow.optimizer.m54_independence import (
    RecordAssessment,
    assess_record,
    build_exposure_registry,
    registry_summary,
    summarize_assessments,
)
from semanticflow.optimizer.m54_rubric import (
    build_calibration_items,
    build_v4_draft,
    calibration_protocol,
    calibration_template,
    load_v3_rubric,
    rubric_changes,
)
from semanticflow.optimizer.m54_sampling import (
    COHORT_CALIBRATION,
    COHORT_PILOT,
    COHORT_REPRESENTATIVE,
    COHORT_STRESS,
    COHORTS,
    REPRESENTATIVE_PER_WORKLOAD,
    WORKLOAD_SOURCES,
    HoldoutRecord,
    holdout_fingerprint,
    holdout_manifest_bytes,
    holdout_snapshot_manifest,
    load_snapshot_index,
    sample_workload,
    sampling_procedure,
    snapshots_logically_equal,
    stable_record_id,
    validate_holdout,
    verify_snapshot_file,
    write_snapshot_parquet,
)
from semanticflow.optimizer.m522_action_universe import (
    AuthorizedActionUniverse,
    AuthorizedLiveAction,
    LiveMeasurementType,
    PhysicalOperatorType,
    action_identity,
    universe_fingerprint,
)
from semanticflow.optimizer.m531_protocol import (
    MODEL,
    THRESHOLD,
    _predicate_instructions,
    _workloads,
    canonical_hash,
    file_hash,
)
from semanticflow.optimizer.m532_protocol import ROOT, _historical_action_costs
from semanticflow.optimizer.m533_stability import frozen_policy_specs
from semanticflow.optimizer.m534_evaluation import M533_V2_REPLAY_AUTHORITY_SHA256
from semanticflow.optimizer.m534_protocol import live_execution_disabled
from semanticflow.optimizer.m535_retrospective import M533_V2_ARTIFACT_MANIFEST_SHA256
from semanticflow.optimizer.m541_publication import (
    QUARANTINE_DIRECTORY,
    STAGING_DIRECTORY,
    ExternalSnapshot,
    PreparedOutput,
    checkpoint,
    csv_bytes,
    json_bytes,
    staged_generate,
)

EXPERIMENT_ID = "semanticflow-m5.4-independent-prospective-evaluation-draft-v1"
PROTOCOL_VERSION = "m5.4-prospective-protocol-draft-v1"
DEFAULT_OUTPUT = Path("results/milestone_5_4/offline_preparation_v1")
# Deliberately outside data/milestone_*: M5.3.1/M5.3.2 glob that pattern for snapshots.
HOLDOUT_SNAPSHOT = Path("data/prospective_m5_4/candidate_holdout_v1.parquet")
M534_V3 = Path("results/milestone_5_3_4/offline_preparation_v3")
M534_V3_MANIFEST_SHA256 = "d816d2b291de0e5fb98955acc55404ce624369d299b554728858b1ada0c86ee3"
M5_SNAPSHOT = Path("data/milestone_5")
STAGE_D_AGREEMENT = Path("results/milestone_5_1/stage_d_results/query_level_agreement.csv")
STAGE_D_AGREEMENT_SHA256 = "39aaa46f2793d93765cc1620376e48ea7118870190a5a192fbe3f29d0a5d3cab"
M533_OUTPUT = Path("results/milestone_5_3_3/offline_analysis_v2")
MAX_RETRIES = 2
RESERVATION_FACTOR = 1.15
ALPHA_ONE_SIDED = 0.025
POWER = 0.80
NON_INFERIORITY_MARGIN = 0.02
PLANNING_DISCORDANCE = 0.02
PLANNING_UNRESOLVED_RATE = 0.10
EXECUTION_ORDER_SEED = 54002
BOOTSTRAP_ITERATIONS = 10_000
PROTECTED_ROOTS = (
    Path("results/milestone_5_3_2"),
    Path("results/milestone_5_3_3"),
    Path("results/milestone_5_3_4"),
    Path("results/milestone_5_3_5"),
    Path("results/milestone_5_3_6"),
    Path("experiments"),
    Path("docs"),
    Path("src"),
    Path("tests"),
)
IMPLEMENTATION_PATHS = (
    Path("src/semanticflow/optimizer/m54_independence.py"),
    Path("src/semanticflow/optimizer/m54_sampling.py"),
    Path("src/semanticflow/optimizer/m54_rubric.py"),
    Path("src/semanticflow/optimizer/m54_protocol.py"),
    Path("experiments/milestone_5_4/run_offline_preparation.py"),
)
PRIMARY_POLICY = "cost_risk_aware"
REFERENCE_POLICY = "always_separate"


class EvidencePinError(ValueError):
    """Evidence used for planning differs from its pinned hash."""


# ---------------------------------------------------------------------------
# Existing 300-record cohort audit
# ---------------------------------------------------------------------------


def load_existing_cohort() -> tuple[list[dict[str, str]], dict[str, Any]]:
    root = ROOT / M534_V3
    manifest_path = root / "artifact_integrity_manifest.json"
    if file_hash(manifest_path) != M534_V3_MANIFEST_SHA256:
        raise EvidencePinError("M5.3.4 v3 artifact manifest differs from its pin")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    relative = "prospective_cohort_manifest.csv"
    if file_hash(root / relative) != manifest["generated_artifact_sha256"][relative]:
        raise EvidencePinError("M5.3.4 v3 prospective cohort differs from its manifest")
    rows = list(csv.DictReader(io.StringIO((root / relative).read_text("utf-8"), newline="")))
    return rows, {"path": (M534_V3 / relative).as_posix(), "sha256": file_hash(root / relative)}


def m5_snapshot_rows() -> tuple[dict[str, dict[str, Any]], dict[str, bool]]:
    """M5 snapshot rows and whether each snapshot file matches its manifest."""

    import pyarrow.parquet as pq

    rows: dict[str, dict[str, Any]] = {}
    integrity: dict[str, bool] = {}
    for path in sorted((ROOT / M5_SNAPSHOT).glob("*.parquet")):
        manifest = json.loads(path.with_suffix(".parquet.manifest.json").read_text("utf-8"))
        integrity[path.name] = file_hash(path) == manifest["output_sha256"]
        for row in pq.read_table(path).to_pylist():
            rows[str(row["review_id"])] = row
    return rows, integrity


def audit_existing_cohort(
    cohort: Sequence[Mapping[str, str]],
    registry: Any,
    snapshot_rows: Mapping[str, Mapping[str, Any]],
    snapshot_integrity: Mapping[str, bool],
    resolved_sources: Mapping[str, str],
) -> list[tuple[Mapping[str, str], RecordAssessment, dict[str, Any]]]:
    output = []
    for row in cohort:
        record_id = row["record_id"]
        snapshot_row = snapshot_rows.get(record_id)
        dataset = row["dataset"]
        checks = {
            "in_m5_snapshot": snapshot_row is not None,
            "snapshot_file_matches_manifest": bool(
                snapshot_integrity.get(f"{dataset}.parquet", False)
            ),
            "content_hash_matches_cohort_manifest": bool(
                snapshot_row and str(snapshot_row["text_sha256"]) == row["text_sha256"]
            ),
            "stable_id_matches_source_identity": bool(
                snapshot_row
                and stable_record_id(dataset, str(snapshot_row["source_record_id"])) == record_id
            ),
            "raw_source_text_matches": bool(
                snapshot_row
                and resolved_sources.get(str(snapshot_row["source_record_id"]))
                == str(snapshot_row["review_text"])
            ),
        }
        assessment = assess_record(
            record_id,
            str(snapshot_row["review_text"]) if snapshot_row else None,
            registry,
            provenance_valid=all(checks.values()),
        )
        output.append((row, assessment, checks))
    return output


# ---------------------------------------------------------------------------
# Sample size
# ---------------------------------------------------------------------------


def _z(probability: float) -> float:
    return NormalDist().inv_cdf(probability)


def paired_noninferiority_n(discordance: float, margin: float) -> int:
    """NORMAL APPROXIMATION ONLY; superseded by ``m541_statistics`` (M5.4.1).

    n = (z_{1-alpha} + z_{power})^2 * p_discordant / margin^2 assumes zero true difference and
    uses the alternative-hypothesis variance at the non-inferiority boundary. It understates
    the records required by the frozen Tango score test (e.g. 393 here versus 518 exactly at
    2% discordance) and treats batch/separate discordance as the primary policy's. Kept only
    to reproduce and compare with the M5.4 v1 artifact.
    """

    z_total = _z(1 - ALPHA_ONE_SIDED) + _z(POWER)
    return math.ceil(z_total**2 * discordance / margin**2)


def detectable_margin(discordance: float, records: int) -> float:
    z_total = _z(1 - ALPHA_ONE_SIDED) + _z(POWER)
    return z_total * math.sqrt(discordance / records)


def wilson_upper(successes: int, trials: int, confidence: float = 0.95) -> float:
    z = _z(1 - (1 - confidence) / 2)
    p = successes / trials
    denominator = 1 + z**2 / trials
    centre = p + z**2 / (2 * trials)
    spread = z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2))
    return (centre + spread) / denominator


def stage_d_planning_evidence() -> dict[str, Any]:
    path = ROOT / STAGE_D_AGREEMENT
    if file_hash(path) != STAGE_D_AGREEMENT_SHA256:
        raise EvidencePinError("M5.1 Stage D agreement table differs from its pin")
    workloads = {source.workload_id for source in WORKLOAD_SOURCES}
    rows = {}
    for row in csv.DictReader(io.StringIO(path.read_text("utf-8"), newline="")):
        if row["workload_id"] in workloads and row["candidate"] == "full_batch":
            rows[row["workload_id"]] = row
    per_workload = {
        workload: {
            "records": int(row["sample_count"]),
            "batch_vs_separate_changed_decisions": round(
                float(row["changed_decision_rate"]) * int(row["sample_count"])
            ),
            "model_positive_queries": int(row["reference_positive_count"]),
        }
        for workload, row in sorted(rows.items())
    }
    records = sum(value["records"] for value in per_workload.values())
    changed = sum(value["batch_vs_separate_changed_decisions"] for value in per_workload.values())
    positives = sum(value["model_positive_queries"] for value in per_workload.values())
    return {
        "source": STAGE_D_AGREEMENT.as_posix(),
        "sha256": STAGE_D_AGREEMENT_SHA256,
        "population": "M5.1 Stage D: 400 uniformly sampled held-out records per workload",
        "per_workload": per_workload,
        "pooled_records": records,
        "pooled_changed_decisions": changed,
        "pooled_discordance": changed / records,
        "pooled_discordance_wilson_95_upper": wilson_upper(changed, records),
        "pooled_model_positive_rate": positives / records,
        "caveat": (
            "Model-versus-model decision changes from one execution, not human-label "
            "correctness; a policy's correctness discordance cannot exceed its decision "
            "discordance on the same observations. Records belong to the exposed M5.1 snapshot "
            "and are used only as planning evidence."
        ),
    }


def replay_cost_evidence() -> dict[str, Any]:
    root = ROOT / M533_OUTPUT
    manifest_path = root / "artifact_integrity_manifest.json"
    if file_hash(manifest_path) != M533_V2_ARTIFACT_MANIFEST_SHA256:
        raise EvidencePinError("M5.3.3 v2 manifest differs from its pin")
    if file_hash(root / "frozen_experiment_config.json") != M533_V2_REPLAY_AUTHORITY_SHA256:
        raise EvidencePinError("M5.3.3 v2 configuration differs from its pin")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    relative = "primary_trial_results.csv"
    recorded = manifest["generated_artifact_hashes"][relative]
    expected = recorded["sha256"] if isinstance(recorded, dict) else recorded
    if file_hash(root / relative) != expected:
        raise EvidencePinError("M5.3.3 v2 trial rows differ from their manifest")
    costs: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO((root / relative).read_text("utf-8"), newline="")):
        costs[(row["record_id"], row["policy"])].append(float(row["cost_usd"]))
    records = sorted({record for record, _ in costs})
    separate = [mean(costs[(r, REFERENCE_POLICY)]) for r in records]
    primary = [mean(costs[(r, PRIMARY_POLICY)]) for r in records]
    differences = [p - s for p, s in zip(primary, separate, strict=True)]
    sd = pstdev(differences)
    mean_separate = mean(separate)
    target = 0.05 * mean_separate
    return {
        "source": (M533_OUTPUT / relative).as_posix(),
        "records": len(records),
        "mean_cost_always_separate_usd": mean_separate,
        "mean_cost_cost_risk_aware_usd": mean(primary),
        "mean_relative_change": mean(primary) / mean_separate - 1,
        "sd_record_cost_difference_usd": sd,
        "records_for_95pct_half_width_of_5pct_of_separate_cost": math.ceil(
            (_z(0.975) * sd / target) ** 2
        )
        if target
        else None,
        "records_to_detect_mean_reduction_at_power": math.ceil(
            ((_z(1 - ALPHA_ONE_SIDED) + _z(POWER)) * sd / abs(mean(differences))) ** 2
        )
        if differences and mean(differences)
        else None,
        "caveat": "diagnostically selected M5.3.3 evaluation records; replayed costs",
    }


def sample_size_assessment() -> dict[str, Any]:
    stage_d = stage_d_planning_evidence()
    cost = replay_cost_evidence()
    workloads = len(WORKLOAD_SOURCES)
    planned = REPRESENTATIVE_PER_WORKLOAD * workloads
    effective = math.floor(planned * (1 - PLANNING_UNRESOLVED_RATE))
    grid = []
    for discordance in sorted(
        {
            round(stage_d["pooled_discordance"], 6),
            round(stage_d["pooled_discordance_wilson_95_upper"], 6),
            0.01,
            PLANNING_DISCORDANCE,
            0.05,
        }
    ):
        for margin in (0.01, 0.02, 0.03):
            needed = paired_noninferiority_n(discordance, margin)
            grid.append(
                {
                    "discordance": discordance,
                    "margin": margin,
                    "records_required": needed,
                    "records_required_after_unresolved_inflation": math.ceil(
                        needed / (1 - PLANNING_UNRESOLVED_RATE)
                    ),
                    "planned_design_sufficient": effective >= needed,
                }
            )
    required = paired_noninferiority_n(PLANNING_DISCORDANCE, NON_INFERIORITY_MARGIN)
    max_discordance = (
        effective * NON_INFERIORITY_MARGIN**2 / ((_z(1 - ALPHA_ONE_SIDED) + _z(POWER)) ** 2)
    )
    expected_discordant = stage_d["pooled_discordance"] * effective
    return {
        "unit_of_analysis": "record (one execution per action; repetitions are not units)",
        "primary_test": (
            f"paired non-inferiority of {PRIMARY_POLICY} versus {REFERENCE_POLICY} in "
            f"record-level query correctness, margin {NON_INFERIORITY_MARGIN}, one-sided alpha "
            f"{ALPHA_ONE_SIDED}, power {POWER}"
        ),
        "planning_evidence": stage_d,
        "planning_discordance": PLANNING_DISCORDANCE,
        "planning_discordance_rationale": (
            "about 2.7 times the Wilson 95% upper bound of representative Stage D decision "
            "discordance, to allow for new records, new labels, and run-to-run instability"
        ),
        "planning_unresolved_label_rate": PLANNING_UNRESOLVED_RATE,
        "planned_representative_records": planned,
        "planned_effective_records_after_unresolved": effective,
        "records_required_at_planning_values": required,
        "design_sufficient_at_planning_values": effective >= required,
        "maximum_discordance_supported_by_design": max_discordance,
        "detectable_margin_at_planned_n": {
            str(discordance): detectable_margin(discordance, effective)
            for discordance in (stage_d["pooled_discordance"], 0.01, PLANNING_DISCORDANCE, 0.05)
        },
        "zero_adverse_discordance_upper_bound_97_5pct": 1 - ALPHA_ONE_SIDED ** (1 / effective),
        "grid": grid,
        "superiority_over_batch": {
            "expected_discordant_records_at_observed_rate": expected_discordant,
            "assessment": (
                "Not testable: at representative discordance the expected number of records on "
                "which policies differ is about one or two, so correctness superiority (or "
                "inferiority) cannot be established with any feasible sample. Reported "
                "descriptively only."
            ),
        },
        "per_workload": {
            "effective_records": effective // workloads,
            "detectable_margin_at_planning_discordance": detectable_margin(
                PLANNING_DISCORDANCE, effective // workloads
            ),
            "role": "secondary, descriptive; the primary test pools workloads with stratification",
        },
        "positive_query_precision": {
            "expected_model_positive_queries_in_representative_cohort": stage_d[
                "pooled_model_positive_rate"
            ]
            * planned,
            "assessment": (
                "Too few positives for precise recall; recall and false-negative behaviour are "
                "studied descriptively and in the enriched stress cohort, never pooled."
            ),
        },
        "cost": cost,
        "cost_assessment": (
            f"Detecting the cost reduction needs about "
            f"{cost['records_to_detect_mean_reduction_at_power']} records; estimating it to "
            f"within +/-5% of separate-execution cost needs about "
            f"{cost['records_for_95pct_half_width_of_5pct_of_separate_cost']}. The planned "
            f"{effective} effective representative records cover both, "
            + (
                "but the precision target has little slack."
                if effective < 1.5 * cost["records_for_95pct_half_width_of_5pct_of_separate_cost"]
                else "with margin."
            )
        ),
        "pre_registered_decision_rule": (
            "If the exploratory pilot shows policy decision discordance above "
            f"{max_discordance:.4f}, the representative cohort must be enlarged before the "
            "protocol is frozen; the rule uses model decisions only, never human labels or "
            "correctness."
        ),
        "prior_plan_not_assumed_sufficient": (
            "The earlier 300-record plan was not reused as a sample size; this analysis derives "
            "the requirement independently."
        ),
    }


# ---------------------------------------------------------------------------
# Protocol, actions, budget
# ---------------------------------------------------------------------------


def policy_definitions() -> list[dict[str, Any]]:
    roles = {
        "always_batch": "baseline",
        "always_separate": "baseline_reference",
        "fixed_margin_0_05": "baseline_selective",
        "cost_risk_aware": "adaptive_primary",
        "stability_aware": "adaptive_secondary",
    }
    return [
        {**asdict(spec), "role": roles[spec.name]}
        for spec in frozen_policy_specs()
        if spec.name in roles
    ]


def m533_profile_reference() -> dict[str, Any]:
    path = ROOT / M533_OUTPUT / "frozen_experiment_config.json"
    if file_hash(path) != M533_V2_REPLAY_AUTHORITY_SHA256:
        raise EvidencePinError("M5.3.3 v2 configuration differs from its pin")
    config = json.loads(path.read_text("utf-8"))
    return {
        "source": (M533_OUTPUT / "frozen_experiment_config.json").as_posix(),
        "experiment_fingerprint": config["experiment_fingerprint"],
        "development_profile_fingerprint": config["development_profile_fingerprint"],
        "refit_on_holdout": False,
    }


def prospective_protocol(
    sample_size: Mapping[str, Any], holdout: str, sampling: Mapping[str, Any], rubric: Mapping
) -> dict[str, Any]:
    policies = policy_definitions()
    protocol = {
        "schema_version": PROTOCOL_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "status": "DRAFT_NOT_FROZEN_NOT_AUTHORIZED",
        "live_execution_enabled": False,
        "research_question": (
            "Can selective verification and semantic execution optimization reduce LLM "
            "execution cost while preserving semantic correctness on independently evaluated "
            "records?"
        ),
        "primary_hypothesis": {
            "statement": (
                f"On the representative confirmatory cohort, {PRIMARY_POLICY} is non-inferior to "
                f"{REFERENCE_POLICY} in record-level query correctness against frozen human "
                f"labels (margin {NON_INFERIORITY_MARGIN}) AND has lower mean token-priced cost "
                f"per record than {REFERENCE_POLICY}."
            ),
            "co_primary_endpoints": [
                {
                    "name": "correctness_non_inferiority",
                    "estimand": (
                        f"P(correct | {PRIMARY_POLICY}) - P(correct | {REFERENCE_POLICY}) over "
                        "representative records with determinate human query truth"
                    ),
                    "test": "paired difference, one-sided lower 97.5% bound > -margin",
                    "interval": "Tango score interval for paired proportions; record bootstrap "
                    "stratified by workload as sensitivity",
                },
                {
                    "name": "cost_reduction",
                    "estimand": (
                        f"mean cost per record ({PRIMARY_POLICY}) / mean cost per record "
                        f"({REFERENCE_POLICY})"
                    ),
                    "test": "upper 95% record-bootstrap bound of the ratio < 1",
                },
            ],
            "success": "both co-primary endpoints met (intersection-union; no alpha split)",
            "stated_before_execution": True,
        },
        "secondary_hypotheses": [
            "Correctness of every policy versus always_batch: errors corrected, errors "
            "introduced, net change (descriptive; superiority not powered).",
            "stability_aware and fixed_margin_0_05 versus always_separate on the same endpoints.",
            "Request and token counts per record by policy.",
        ],
        "policies": policies,
        "policy_specification_fingerprint": canonical_hash(policies),
        "policy_implementation": (
            "unchanged M5.3.3 replay (m533_stability.replay_policies) over observed batch and "
            "separate actions; development profile frozen from M5.3.3 and never refit"
        ),
        "development_profile": m533_profile_reference(),
        "metrics": {
            "primary_correctness": "record-level query correctness vs frozen human query truth",
            "primary_cost": "token-priced cost per record from provider-reported tokens",
            "secondary": [
                "physical requests per record",
                "input and output tokens per record",
                "predicate-level accuracy, precision, recall",
                "false-negative and false-positive query counts",
                "errors corrected and introduced relative to always_batch and always_separate",
                "latency per record where recorded (descriptive)",
            ],
            "risk_and_tail": [
                "90% CVaR of per-record cost",
                "maximum per-record cost",
                "false negatives among human-positive queries",
                "worst-workload error rate",
                "share of errors concentrated in the five highest-error records",
            ],
        },
        "abstentions": (
            "A policy abstention counts as incorrect in the primary analysis and is reported "
            "separately; a sensitivity analysis excludes abstained records for every policy."
        ),
        "unresolved_labels": (
            "Records whose three-valued AND query truth is UNRESOLVED are excluded from "
            "correctness denominators and reported as coverage; best- and worst-case "
            "completions bound their effect. AMBIGUOUS is never treated as FALSE."
        ),
        "paired_comparisons": (
            "Every comparison pairs identical records; errors corrected = comparator wrong and "
            "policy right; errors introduced = comparator right and policy wrong."
        ),
        "confidence_intervals": {
            "unit": "record",
            "method": "record bootstrap stratified by workload",
            "iterations": BOOTSTRAP_ITERATIONS,
            "seed": EXECUTION_ORDER_SEED,
        },
        "multiplicity": "secondary comparisons are descriptive with Holm-adjusted p-values",
        "cohorts": {
            COHORT_REPRESENTATIVE: "confirmatory; the only cohort for the primary hypothesis",
            COHORT_STRESS: "diagnostic only; analysed separately; never pooled",
            COHORT_PILOT: "exploratory only; estimates discordance; never pooled",
            COHORT_CALIBRATION: "reviewer calibration only; never executed or evaluated",
        },
        "repetition_protocol": (
            "one execution per authorized action; the record is the unit; any repeatability "
            "sub-study is exploratory and separate"
        ),
        "execution_order": (
            f"records interleaved by a seeded shuffle (seed {EXECUTION_ORDER_SEED}); batch-first "
            "versus separate-first alternates by record to balance order and drift"
        ),
        "human_labels": {
            "rubric": rubric["schema_version"],
            "rubric_fingerprint": rubric["rubric_fingerprint"],
            "rubric_status_required": "FROZEN by a recorded human decision after calibration",
            "reviewers": "two independent blinded reviewers per item",
            "metadata": "reviewer ID, submission time, judgment, rationale per item",
            "adjudication": "hash-chained human approval log; no automatic approval",
        },
        "data": {
            "holdout_fingerprint": holdout,
            "sampling_procedure_fingerprint": sampling["fingerprint"],
        },
        "sample_size": {
            key: sample_size[key]
            for key in (
                "planned_representative_records",
                "planned_effective_records_after_unresolved",
                "records_required_at_planning_values",
                "design_sufficient_at_planning_values",
                "pre_registered_decision_rule",
            )
        },
        "no_tuning_on_holdout": True,
    }
    protocol["protocol_fingerprint"] = canonical_hash(protocol)
    return protocol


def build_action_plan(
    records: Sequence[HoldoutRecord], cohorts: Iterable[str], *, experiment_id: str
) -> tuple[AuthorizedActionUniverse, list[dict[str, Any]]]:
    selected = [record for record in records if record.cohort in set(cohorts)]
    workloads = {str(row["id"]): row for row in _workloads()}
    instructions = _predicate_instructions()
    costs = _historical_action_costs()
    rng = random.Random(EXECUTION_ORDER_SEED)
    order = sorted(selected, key=lambda record: record.evaluation_id)
    rng.shuffle(order)
    position = {record.evaluation_id: index for index, record in enumerate(order)}
    actions: list[AuthorizedLiveAction] = []
    plan: list[dict[str, Any]] = []
    for record in sorted(selected, key=lambda value: position[value.evaluation_id]):
        predicates = tuple(map(str, workloads[record.workload_id]["predicate_ids"]))
        representative = record.cohort == COHORT_REPRESENTATIVE
        batch_first = position[record.evaluation_id] % 2 == 0
        operators: list[tuple[str, tuple[str, ...]]] = [("batch", predicates)] + [
            ("single", (predicate,)) for predicate in predicates
        ]
        if not batch_first:
            operators = operators[1:] + operators[:1]
        for order_index, (kind, predicate_ids) in enumerate(operators):
            estimate = costs[(record.workload_id, kind)]
            is_batch = kind == "batch"
            action = AuthorizedLiveAction(
                action_id=action_identity(
                    {
                        "experiment": experiment_id,
                        "evaluation_id": record.evaluation_id,
                        "operator": kind,
                        "predicates": list(predicate_ids),
                    }
                ),
                workload_id=record.workload_id,
                dataset=record.dataset,
                source_partition=record.cohort,
                record_id=record.record_id,
                record_text_sha256=record.normalized_text_sha256,
                measurement_type=(
                    (
                        LiveMeasurementType.REPRESENTATIVE_CANDIDATE
                        if is_batch
                        else LiveMeasurementType.REPRESENTATIVE_REFERENCE
                    )
                    if representative
                    else (
                        LiveMeasurementType.DISCOVERY_FOLLOWUP
                        if is_batch
                        else LiveMeasurementType.DISCOVERY_SCREEN
                    )
                ),
                physical_operator=(
                    PhysicalOperatorType.MULTI_DECISION if is_batch else PhysicalOperatorType.SINGLE
                ),
                track=EvidenceTrack.CERTIFICATION if representative else EvidenceTrack.DISCOVERY,
                predicate_ids=predicate_ids,
                predicate_instructions=tuple(
                    instructions[record.dataset][item] for item in predicate_ids
                ),
                threshold=THRESHOLD,
                requested_model=MODEL,
                maximum_attempts=MAX_RETRIES + 1,
                predicted_input_tokens=math.ceil(estimate["input_tokens"]),
                predicted_output_tokens=math.ceil(estimate["output_tokens"]),
                predicted_cost_usd=float(estimate["cost_usd"]),
            )
            actions.append(action)
            plan.append(
                {
                    "action_id": action.action_id,
                    "experiment_id": experiment_id,
                    "evaluation_id": record.evaluation_id,
                    "record_id": record.record_id,
                    "workload_id": record.workload_id,
                    "cohort": record.cohort,
                    "physical_operator": action.physical_operator.value,
                    "predicate_ids": "|".join(predicate_ids),
                    "record_execution_position": position[record.evaluation_id],
                    "operator_order_within_record": order_index,
                    "batch_first": batch_first,
                    "exact_text_sha256": record.exact_text_sha256,
                    "requested_model": MODEL,
                    "threshold": THRESHOLD,
                    "prompt_identity_sha256": canonical_hash(
                        {
                            "model": MODEL,
                            "threshold": THRESHOLD,
                            "physical_operator": action.physical_operator.value,
                            "predicate_ids": list(predicate_ids),
                            "predicate_instructions": list(action.predicate_instructions),
                        }
                    ),
                    "predicted_input_tokens": action.predicted_input_tokens,
                    "predicted_output_tokens": action.predicted_output_tokens,
                    "predicted_cost_usd": action.predicted_cost_usd,
                    "maximum_attempts": action.maximum_attempts,
                    "maximum_reserved_cost_usd": float(estimate["maximum_cost_usd"])
                    * RESERVATION_FACTOR,
                    "authorization_status": "NOT_AUTHORIZED",
                }
            )
    universe = AuthorizedActionUniverse(
        experiment_id=experiment_id,
        actions=tuple(actions),
        maximum_actions_per_record=4,
        universe_fingerprint=universe_fingerprint(experiment_id, actions),
    )
    return universe, plan


def budget_forecast(
    plans: Mapping[str, Sequence[Mapping[str, Any]]], records: Sequence[HoldoutRecord]
) -> dict[str, Any]:
    def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "records": len({row["evaluation_id"] for row in rows}),
            "physical_actions": len(rows),
            "maximum_http_attempts": sum(int(row["maximum_attempts"]) for row in rows),
            "forecast_input_tokens": sum(int(row["predicted_input_tokens"]) for row in rows),
            "forecast_output_tokens": sum(int(row["predicted_output_tokens"]) for row in rows),
            "forecast_token_priced_cost_usd": sum(float(row["predicted_cost_usd"]) for row in rows),
            "maximum_reserved_cost_usd": sum(
                float(row["maximum_reserved_cost_usd"]) for row in rows
            ),
        }

    workloads = {str(row["id"]): len(row["predicate_ids"]) for row in _workloads()}
    labeling = Counter()
    for record in records:
        if record.cohort in {COHORT_REPRESENTATIVE, COHORT_STRESS, COHORT_CALIBRATION}:
            labeling[record.cohort] += workloads[record.workload_id]
    return {
        "plans": {name: summary(rows) for name, rows in plans.items()},
        "by_cohort_and_workload": {
            name: {
                f"{cohort}|{workload}": summary(
                    [r for r in rows if r["cohort"] == cohort and r["workload_id"] == workload]
                )
                for cohort, workload in sorted({(r["cohort"], r["workload_id"]) for r in rows})
            }
            for name, rows in plans.items()
        },
        "cost_basis": (
            "per-action mean token-priced cost and maximum observed cost from the reconciled "
            "M5.3.1 live session (same model, prompts, workloads); reservation = maximum x "
            f"{RESERVATION_FACTOR}; attempts = {MAX_RETRIES + 1} per action"
        ),
        "forecast_is_not_a_spending_cap": True,
        "authorized_hard_cost_limit_usd": None,
        "human_labeling": {
            "items_by_cohort": dict(sorted(labeling.items())),
            "independent_judgments_required_two_reviewers": 2 * sum(labeling.values()),
        },
        "comparison_with_m534_v3": {
            "m534_v3_records": 300,
            "m534_v3_actions": 1100,
            "m534_v3_maximum_attempts": 3300,
            "m534_v3_forecast_cost_usd": 0.016131612,
            "note": "recomputed for the new cohort; the earlier figures are not reused",
        },
    }


def live_readiness_checks(
    holdout_summary: Mapping[str, Any], sample_size: Mapping[str, Any]
) -> list[dict[str, Any]]:
    try:
        live_execution_disabled()
        disabled = False
    except PermissionError:
        disabled = True
    return [
        {
            "gate": "candidate holdout sampled and validated",
            "status": "PASS" if holdout_summary.get("status") == "PASS" else "FAIL",
        },
        {
            "gate": "researcher attestation: raw source files were not browsed outside prepared "
            "snapshots and the holdout texts have not been inspected",
            "status": "REQUIRED_NOT_RECORDED",
        },
        {"gate": "holdout frozen by recorded decision", "status": "NOT_FROZEN"},
        {"gate": "rubric v4 calibrated and frozen", "status": "DRAFT_PENDING_CALIBRATION"},
        {"gate": "two-reviewer calibration completed", "status": "PACKAGE_READY_NOT_STARTED"},
        {
            "gate": "sample size adequate at planning assumptions",
            "status": "PASS" if sample_size["design_sufficient_at_planning_values"] else "FAIL",
        },
        {"gate": "exploratory pilot executed (discordance check)", "status": "NOT_AUTHORIZED"},
        {"gate": "protocol frozen", "status": "DRAFT"},
        {"gate": "live durable event-log integration validated", "status": "NOT_VALIDATED"},
        {"gate": "exact live authorization with hard spending cap", "status": "ABSENT"},
        {"gate": "live execution code path", "status": "DISABLED" if disabled else "ENABLED"},
    ]


# ---------------------------------------------------------------------------
# Generation and verification
# ---------------------------------------------------------------------------


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _tree_hashes(paths: Iterable[Path]) -> dict[str, str]:
    output: dict[str, str] = {}
    for root in paths:
        if root.is_file():
            output[root.relative_to(ROOT).as_posix()] = file_hash(root)
        elif root.is_dir():
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    output[path.relative_to(ROOT).as_posix()] = file_hash(path)
    return output


def _check_output_location(output: Path) -> None:
    """Refuse protected locations. Nothing is ever deleted (M5.4.1 correction).

    M5.4 v1 removed an existing output directory before the replacement was generated, so a
    later failure could destroy valid results. Generation now stages, verifies, and publishes
    with ``m541_publication.staged_generate``; a published directory is never replaced.
    """

    for root in PROTECTED_ROOTS:
        if _is_within(output, ROOT / root):
            raise ValueError(f"refusing to write M5.4 outputs inside protected {root.as_posix()}")
    if output.name in {STAGING_DIRECTORY, QUARANTINE_DIRECTORY}:
        raise ValueError("refusing to publish into a staging or quarantine directory")


def watched_source_paths() -> list[Path]:
    return [
        ROOT / "results/milestone_5_3_2",
        ROOT / "results/milestone_5_3_3",
        ROOT / "results/milestone_5_3_4",
        ROOT / "results/milestone_5_3_5",
        ROOT / "results/milestone_5_3_6",
        ROOT / "data/milestone_5",
        ROOT / "data/milestone_5_1",
        *(ROOT / source.raw_path for source in WORKLOAD_SOURCES),
    ]


def implementation_hashes() -> dict[str, str]:
    return {path.as_posix(): file_hash(ROOT / path) for path in IMPLEMENTATION_PATHS}


def holdout_snapshot_externals(
    records: Sequence[HoldoutRecord], snapshot: Path = HOLDOUT_SNAPSHOT
) -> list[ExternalSnapshot]:
    """The parquet snapshot and its manifest, published as immutable external files."""

    content = holdout_manifest_bytes(records)

    def write_manifest(path: Path) -> None:
        path.write_bytes(content)

    def verify_manifest(path: Path) -> None:
        if path.read_bytes() != content:
            raise ValueError("snapshot manifest content differs")

    final = ROOT / snapshot
    return [
        ExternalSnapshot(
            final,
            lambda path: write_snapshot_parquet(path, records),
            lambda path: verify_snapshot_file(path, records),
            snapshots_logically_equal,
        ),
        ExternalSnapshot(
            final.with_suffix(final.suffix + ".manifest.json"), write_manifest, verify_manifest
        ),
    ]


def run_preparation() -> dict[str, Any]:
    checkpoint("source_loading")
    snapshots = load_snapshot_index()
    registry = build_exposure_registry(snapshot_rows=snapshots.ids)
    cohort, cohort_source = load_existing_cohort()
    wanted: dict[str, set[str]] = defaultdict(set)
    m5_rows, m5_integrity = m5_snapshot_rows()
    for row in cohort:
        snapshot_row = m5_rows.get(row["record_id"])
        if snapshot_row is not None:
            wanted[row["dataset"]].add(str(snapshot_row["source_record_id"]))
    checkpoint("sampling")
    samples = []
    resolved: dict[str, str] = {}
    referenced = set(registry.references)
    for source in WORKLOAD_SOURCES:
        sample = sample_workload(
            source,
            snapshots,
            referenced,
            quoted=registry.quoted,
            resolve_source_ids=wanted[source.dataset],
        )
        samples.append(sample)
        resolved.update(sample.resolved_source_texts)
    records = [record for sample in samples for record in sample.records]
    checkpoint("duplicate_validation")
    validation = validate_holdout(records, snapshots)
    existing = audit_existing_cohort(cohort, registry, m5_rows, m5_integrity, resolved)
    holdout_assessments = [
        assess_record(
            record.record_id,
            record.text,
            registry,
            provenance_valid=True,
            diagnostic_by_design=record.cohort == COHORT_STRESS,
        )
        for record in records
    ]
    v3 = load_v3_rubric()
    v4 = build_v4_draft(v3)
    calibration_items = build_calibration_items(
        [record for record in records if record.cohort == COHORT_CALIBRATION], v4
    )
    checkpoint("statistical_analysis")
    sample_size = sample_size_assessment()
    fingerprint = holdout_fingerprint(records)
    sampling = sampling_procedure()
    protocol = prospective_protocol(sample_size, fingerprint, sampling, v4)
    universe, plan = build_action_plan(
        records, (COHORT_REPRESENTATIVE, COHORT_STRESS), experiment_id=EXPERIMENT_ID
    )
    pilot_universe, pilot_plan = build_action_plan(
        records, (COHORT_PILOT,), experiment_id=EXPERIMENT_ID + "-exploratory-pilot"
    )
    budget = budget_forecast(
        {"confirmatory_and_diagnostic": plan, "exploratory_pilot": pilot_plan}, records
    )
    return {
        "snapshots": snapshots,
        "registry": registry,
        "samples": samples,
        "records": records,
        "validation": validation,
        "existing": existing,
        "existing_source": cohort_source,
        "holdout_assessments": holdout_assessments,
        "v3": v3,
        "v4": v4,
        "calibration_items": calibration_items,
        "sample_size": sample_size,
        "sampling": sampling,
        "holdout_fingerprint": fingerprint,
        "protocol": protocol,
        "universe": universe,
        "plan": plan,
        "pilot_universe": pilot_universe,
        "pilot_plan": pilot_plan,
        "budget": budget,
    }


def holdout_snapshot_publication(
    records: Sequence[HoldoutRecord], snapshot: Path = HOLDOUT_SNAPSHOT
) -> tuple[list[ExternalSnapshot], dict[str, str]]:
    """New snapshot files to publish, or pins of an existing logically identical snapshot.

    An existing snapshot is never rewritten. It is reused only if it holds exactly these rows
    and its manifest has exactly the expected content (line endings aside, since M5.4 v1 was
    written in platform text mode); anything else is refused.
    """

    final = ROOT / snapshot
    manifest = final.with_suffix(final.suffix + ".manifest.json")
    if not final.exists() and not manifest.exists():
        return holdout_snapshot_externals(records, snapshot), {}
    if not (final.exists() and manifest.exists()):
        raise FileExistsError(f"incomplete existing holdout snapshot publication at {snapshot}")
    try:
        verify_snapshot_file(final, records)
    except ValueError as error:
        raise FileExistsError(
            f"refusing to replace a different holdout snapshot: {error}"
        ) from None
    if json.loads(manifest.read_text("utf-8")) != holdout_snapshot_manifest(records):
        raise FileExistsError("refusing to replace a different holdout snapshot manifest")
    return [], {
        snapshot.as_posix(): file_hash(final),
        manifest.relative_to(ROOT).as_posix(): file_hash(manifest),
    }


def build_output_files(prep: Mapping[str, Any]) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Every M5.4 artifact as bytes (nothing is written here) plus a run summary."""

    records: list[HoldoutRecord] = prep["records"]
    snapshot_manifest = holdout_snapshot_manifest(records)
    files: dict[str, bytes] = {}
    existing_rows = []
    for row, assessment, checks in prep["existing"]:
        existing_rows.append(
            {
                "record_id": row["record_id"],
                "workload_id": row["workload_id"],
                "m534_cohort": row["cohort"],
                "m534_sampling_stratum": row["sampling_stratum"],
                **assessment.row(),
                **{f"provenance_{key}": value for key, value in checks.items()},
            }
        )
    holdout_rows = [
        {
            **record.manifest_row(),
            **{
                key: value
                for key, value in assessment.row().items()
                if key not in {"record_id", "snapshot", "snapshot_partition"}
            },
        }
        for record, assessment in zip(records, prep["holdout_assessments"], strict=True)
    ]
    existing_summary = summarize_assessments([a for _, a, _ in prep["existing"]])
    holdout_summary = summarize_assessments(prep["holdout_assessments"])
    by_cohort = {
        cohort: summarize_assessments(
            [
                a
                for record, a in zip(records, prep["holdout_assessments"], strict=True)
                if record.cohort == cohort
            ]
        )
        for cohort in COHORTS
    }
    readiness = {
        "experiment_id": EXPERIMENT_ID,
        "status": "OFFLINE_PREPARATION_DRAFT_NOT_READY_FOR_LIVE_EXECUTION",
        "existing_300_records": existing_summary,
        "existing_300_independently_qualified": existing_summary["independently_qualified"],
        "new_holdout_required": existing_summary["independently_qualified"] == 0,
        "new_holdout_prepared": True,
        "new_holdout_by_cohort": by_cohort,
        "gates": live_readiness_checks(prep["validation"], prep["sample_size"]),
        "historical_m536_gold_ledger": (
            "PROVISIONAL: no human approval events recorded; Reviewer 1 rationales missing"
        ),
        "live_execution_enabled": False,
        "provider_requests_made": 0,
    }
    files["historical_exposure_audit.json"] = json_bytes(
        {
            **registry_summary(prep["registry"]),
            "existing_cohort_source": prep["existing_source"],
            "existing_cohort_summary": existing_summary,
            "m534_v3_registry_gaps_addressed": {
                "provider_execution_registry": (
                    "v3 scanned only M5.1 and M5.2.3 sessions and missed the M5 Stage B pilot "
                    "and M5 frozen plans; this audit scans every results tree"
                ),
                "prompt_development_examples": "reconstructed from IDs and verbatim quotes",
                "manual_inspection_log": (
                    "never kept; reconstructed only where inspection left a trace (IDs or quotes "
                    "in docs, reports, or review sheets)"
                ),
            },
        }
    )
    files["existing_cohort_independence.csv"] = csv_bytes(existing_rows)
    files["candidate_holdout_manifest.csv"] = csv_bytes(holdout_rows)
    files["sampling_provenance.json"] = json_bytes(
        {
            **prep["sampling"],
            "holdout_fingerprint": prep["holdout_fingerprint"],
            "holdout_snapshot": HOLDOUT_SNAPSHOT.as_posix(),
            "holdout_snapshot_manifest": snapshot_manifest,
            "sources": [
                {
                    "workload_id": source.workload_id,
                    "dataset": source.dataset,
                    "raw_path": source.raw_path.as_posix(),
                    "raw_sha256": source.raw_sha256,
                    "source_url": source.source_url,
                    "usage_rights": source.usage_rights,
                    "matches_m5_and_m5_1_snapshot_manifests": True,
                }
                for source in WORKLOAD_SOURCES
            ],
            "per_workload_accounting": {
                sample.workload_id: sample.accounting for sample in prep["samples"]
            },
        }
    )
    files["duplicate_overlap_report.json"] = json_bytes(
        {
            "holdout_validation": prep["validation"],
            "snapshot_records_indexed": len(prep["snapshots"].ids),
            "snapshot_files": prep["snapshots"].file_sha256,
            "exclusions_by_workload": {
                sample.workload_id: sample.accounting["exclusion_reasons"]
                for sample in prep["samples"]
            },
            "near_duplicate_rules": {
                "simhash_hamming_maximum": 3,
                "word_trigram_jaccard_minimum": 0.92,
            },
            "development_example_overlap": "none (IDs and verbatim quotes excluded at sampling)",
            "manual_inspection_overlap": "none documented (no inspection log exists)",
        }
    )
    files["rubric/rubric_v4_draft.json"] = json_bytes(prep["v4"])
    files["rubric/rubric_v3_to_v4_changes.json"] = json_bytes(
        rubric_changes(prep["v3"], prep["v4"])
    )
    package = "reviewer_calibration_package"
    files[f"{package}/reviewer_distribution/blinded_calibration_sheet.csv"] = csv_bytes(
        [asdict(item) for item in prep["calibration_items"]]
    )
    files[f"{package}/reviewer_distribution/calibration_import_template.csv"] = csv_bytes(
        calibration_template(prep["calibration_items"])
    )
    files[f"{package}/reviewer_distribution/calibration_rubric.json"] = json_bytes(prep["v4"])
    files[f"{package}/calibration_protocol.json"] = json_bytes(
        calibration_protocol(prep["calibration_items"])
    )
    files[f"{package}/README.md"] = calibration_readme().encode("utf-8")
    files["sample_size_assessment.json"] = json_bytes(prep["sample_size"])
    files["prospective_evaluation_protocol.json"] = json_bytes(prep["protocol"])
    files["physical_action_plan.csv"] = csv_bytes(prep["plan"])
    files["exploratory_pilot_action_plan.csv"] = csv_bytes(prep["pilot_plan"])
    files["draft_action_universe.json"] = json_bytes(
        {
            "confirmatory_and_diagnostic": {
                "experiment_id": prep["universe"].experiment_id,
                "universe_fingerprint": prep["universe"].universe_fingerprint,
                "actions": len(prep["universe"].actions),
                "maximum_actions_per_record": prep["universe"].maximum_actions_per_record,
            },
            "exploratory_pilot": {
                "experiment_id": prep["pilot_universe"].experiment_id,
                "universe_fingerprint": prep["pilot_universe"].universe_fingerprint,
                "actions": len(prep["pilot_universe"].actions),
            },
            "authorization_status": "NOT_AUTHORIZED",
            "counterfactual_evidence_requirements": [
                "every record needs one batch action and one single action per predicate",
                "selective policies are replayed only from these observed actions",
                "a record missing any required observation is reported as partial and excluded "
                "from paired comparisons, never imputed",
            ],
            "failure_handling": [
                f"at most {MAX_RETRIES} retries per action within its reservation",
                "a failed action after retries marks the record PARTIAL; no substitute record",
                "provider errors, timeouts, and invalid responses are logged as durable events",
                "budget exhaustion stops new actions; completed evidence remains valid",
            ],
            "output_manifest_structure": [
                "frozen configuration and authorization reference",
                "append-only hash-chained execution event log",
                "per-action receipts with tokens, cost, decisions, probabilities, latency",
                "reconciliation report and artifact integrity manifest",
            ],
        }
    )
    files["budget_forecast.json"] = json_bytes(prep["budget"])
    files["research_readiness_report.json"] = json_bytes(readiness)
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "existing_300": existing_summary,
        "holdout": holdout_summary,
        "holdout_fingerprint": prep["holdout_fingerprint"],
        "actions": len(prep["plan"]),
        "pilot_actions": len(prep["pilot_plan"]),
        "live_execution_enabled": False,
    }
    return files, summary


def generate(output: Path | str = DEFAULT_OUTPUT) -> dict[str, Any]:
    """Stage, verify, and publish M5.4 outputs; never deletes or replaces published ones."""

    output_path = (ROOT / output).resolve() if not Path(output).is_absolute() else Path(output)
    _check_output_location(output_path)
    watched = watched_source_paths()

    def prepare() -> PreparedOutput:
        prep = run_preparation()
        files, summary = build_output_files(prep)
        external, reused = holdout_snapshot_publication(prep["records"])
        return PreparedOutput(
            files=files,
            manifest_fields={
                "experiment_id": EXPERIMENT_ID,
                "schema_version": "m5.4-artifact-integrity-v1",
                "status": "DRAFT",
                "implementation_sha256": implementation_hashes(),
                "provider_requests_made": 0,
                "human_approvals_fabricated": 0,
                "historical_sources_unchanged": True,
            },
            external=external,
            external_reused=reused,
            summary=summary,
        )

    return staged_generate(
        output_path,
        prepare,
        repository_root=ROOT,
        source_hashes=lambda: _tree_hashes(watched),
        implementation_hashes=implementation_hashes,
    )


def verify_artifacts(output: Path | str = DEFAULT_OUTPUT) -> dict[str, Any]:
    output_path = (ROOT / output).resolve() if not Path(output).is_absolute() else Path(output)
    manifest_path = output_path / "artifact_integrity_manifest.json"
    if not manifest_path.is_file():
        return {"status": "FAIL", "reason": "artifact manifest missing"}
    manifest = json.loads(manifest_path.read_text("utf-8"))
    payload = {k: v for k, v in manifest.items() if k != "manifest_fingerprint"}
    mismatched = sorted(
        relative
        for relative, digest in manifest["generated_artifact_sha256"].items()
        if not (output_path / relative).is_file() or file_hash(output_path / relative) != digest
    )
    present = {
        path.relative_to(output_path).as_posix()
        for path in output_path.rglob("*")
        if path.is_file() and path.name != "artifact_integrity_manifest.json"
    }
    unexpected = sorted(present - set(manifest["generated_artifact_sha256"]))
    external = sorted(
        relative
        for relative, digest in manifest["external_generated_artifact_sha256"].items()
        if not (ROOT / relative).is_file() or file_hash(ROOT / relative) != digest
    )
    sources = sorted(
        relative
        for relative, digest in manifest["source_artifact_sha256"].items()
        if not (ROOT / relative).is_file() or file_hash(ROOT / relative) != digest
    )
    valid = canonical_hash(payload) == manifest["manifest_fingerprint"]
    passed = not (mismatched or unexpected or external or sources) and valid
    return {
        "status": "PASS" if passed else "FAIL",
        "generated_artifact_mismatches": mismatched,
        "unexpected_files": unexpected,
        "external_artifact_mismatches": external,
        "source_artifact_mismatches": sources,
        "manifest_fingerprint_valid": valid,
    }


def calibration_readme() -> str:
    return "\n".join(
        [
            "# M5.4 reviewer calibration package (rubric v4 draft)",
            "",
            "`reviewer_distribution/` is the only part to give reviewers. It contains the blinded",
            "calibration sheet, the import template, and the v4 draft rubric. No model or policy",
            "output appears anywhere in it.",
            "",
            "Each reviewer works alone and fills `calibration_import_template.csv` with their own",
            "identifier, the actual submission time (UTC), a judgment, and a rationale for every",
            "item, then sets `state` to `SUBMITTED`. Check submissions with",
            "`m54_rubric.validate_calibration_submission`",
            "and `calibration_agreement` to check submissions and gates.",
            "",
            "Calibration records are disjoint from the evaluation holdout and are never reused",
            "for evaluation. The rubric is frozen only by a recorded human decision after",
            "calibration disagreements are adjudicated.",
            "",
        ]
    )
