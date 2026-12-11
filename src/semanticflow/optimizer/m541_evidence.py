"""M5.4.1 policy-disagreement evidence from the frozen M5.3.3 policies (offline replay only).

Two sources of matched counterfactual evidence exist; no new inference is run:

* **M5.1 Stage D** (1,200 uniformly sampled held-out records, one execution each, with the
  batch operator and one separate operator per predicate). The frozen M5.3.3 policies are
  replayed on it with the frozen M5.3.3 development profile (never refit). It carries no
  human labels.
* **M5.3.2 repeatability session** (32 diagnostically selected records x 3 repetitions),
  replayed exactly as in M5.3.3 v2; the 16 evaluation records reproduce the frozen v2 trial
  rows. M5.3.6 supplies *provisional* human labels for 16 of these records; none is approved.

Decision disagreement (policy versus always-separate query decisions on the same
observations) is model-versus-model evidence. Correctness disagreement needs human truth.
On shared observations, a record whose two query decisions agree has identical correctness
under any binary truth, so decision discordance bounds correctness discordance from above;
the *direction* of correctness differences cannot be inferred from decisions.
"""

from __future__ import annotations

import ast
import csv
import io
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from semanticflow.optimizer.m53_evidence import (
    M51_AUDIT,
    M51_LIVE,
    WORKLOADS,
    load_stage_d_evidence,
)
from semanticflow.optimizer.m531_protocol import (
    MODEL,
    THRESHOLD,
    _predicate_instructions,
    canonical_hash,
    file_hash,
)
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m533_stability import (
    SESSION,
    ActionObservation,
    DevelopmentProfile,
    ReplayTrial,
    UnavailableCounterfactualError,
    fit_development_profile,
    frozen_policy_specs,
    load_replay_trials,
    replay_trial,
    split_manifest,
)
from semanticflow.optimizer.m534_evaluation import M533_V2_REPLAY_AUTHORITY_SHA256
from semanticflow.optimizer.m535_retrospective import M533_V2_ARTIFACT_MANIFEST_SHA256
from semanticflow.optimizer.m541_statistics import clopper_pearson_lower, clopper_pearson_upper

SCHEMA_VERSION = "m5.4.1-policy-disagreement-evidence-v1"
PRIMARY_POLICY = "cost_risk_aware"
REFERENCE_POLICY = "always_separate"
POLICIES = (
    "always_batch",
    "always_separate",
    "fixed_margin_0_05",
    "stability_aware",
    "cost_risk_aware",
)
M533_OUTPUT = Path("results/milestone_5_3_3/offline_analysis_v2")
M51_AUDIT_MANIFEST_SHA256 = "e4100c663f7ee696d93b92b620ef7645f7676f29a3b08fa168048f02618756fc"
M536_OUTPUT = Path("results/milestone_5_3_6/provisional_adjudication_v1")
M536_MANIFEST_SHA256 = "7a9182d8cb58aca1d0607162aef720d900935e2c7af2685094464dedaf2c4cb8"
M536_APPROVAL_LOG = Path("experiments/milestone_5_3_6/approvals/approval_events.jsonl")
LABEL_SCENARIOS = ("reviewer_1", "reviewer_2", "combined_provisional")


class EvidenceIntegrityError(ValueError):
    """A pinned evidence file differs from its recorded hash."""


# ---------------------------------------------------------------------------
# Pinned inputs
# ---------------------------------------------------------------------------


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def stage_d_source_hashes() -> dict[str, str]:
    paths = [
        M51_AUDIT / "artifact_integrity_manifest.json",
        M51_AUDIT / "per_request_expenditure.csv",
    ]
    for spec in WORKLOADS:
        for operator in (spec.batch_operator, *spec.single_operators.values()):
            paths.append(M51_LIVE / spec.dataset / operator / "operator.json")
            paths.append(M51_LIVE / spec.dataset / operator / "decisions.jsonl")
    return {_relative(path): file_hash(path) for path in paths}


def verify_stage_d_pins() -> None:
    manifest = M51_AUDIT / "artifact_integrity_manifest.json"
    if file_hash(manifest) != M51_AUDIT_MANIFEST_SHA256:
        raise EvidenceIntegrityError("M5.1 final audit manifest differs from its pin")
    recorded = json.loads(manifest.read_text("utf-8"))["artifact_sha256"]
    if (
        file_hash(M51_AUDIT / "per_request_expenditure.csv")
        != recorded["per_request_expenditure.csv"]
    ):
        raise EvidenceIntegrityError("M5.1 per-request expenditure differs from its manifest")


def m533_source_hashes() -> dict[str, str]:
    paths = [
        ROOT / M533_OUTPUT / "artifact_integrity_manifest.json",
        ROOT / M533_OUTPUT / "frozen_experiment_config.json",
        ROOT / M533_OUTPUT / "primary_trial_results.csv",
        SESSION / "execution_events.jsonl",
        SESSION / "frozen_experiment_config.json",
        SESSION / "authorized_action_universe.json",
    ]
    return {_relative(path): file_hash(path) for path in paths}


def m536_source_hashes() -> dict[str, str]:
    paths = [
        ROOT / M536_OUTPUT / "artifact_integrity_manifest.json",
        ROOT / M536_OUTPUT / "query_truth_by_scenario.csv",
    ]
    return {_relative(path): file_hash(path) for path in paths}


def _read_csv(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(path.read_text("utf-8"), newline="")))


# ---------------------------------------------------------------------------
# Frozen profile and trials
# ---------------------------------------------------------------------------


def frozen_replay_inputs() -> tuple[list[ReplayTrial], dict[str, str], DevelopmentProfile]:
    """M5.3.2 trials, the frozen record split, and the frozen (never refit) profile."""

    root = ROOT / M533_OUTPUT
    if file_hash(root / "artifact_integrity_manifest.json") != M533_V2_ARTIFACT_MANIFEST_SHA256:
        raise EvidenceIntegrityError("M5.3.3 v2 manifest differs from its pin")
    config_path = root / "frozen_experiment_config.json"
    if file_hash(config_path) != M533_V2_REPLAY_AUTHORITY_SHA256:
        raise EvidenceIntegrityError("M5.3.3 v2 configuration differs from its pin")
    config = json.loads(config_path.read_text("utf-8"))
    trials, _ = load_replay_trials()
    rows, _ = split_manifest()
    split = {row["record_id"]: row["partition"] for row in rows}
    development = {record for record, partition in split.items() if partition == "development"}
    profile = fit_development_profile(trials, development)
    if profile.fingerprint != config["development_profile_fingerprint"]:
        raise EvidenceIntegrityError("development profile does not reproduce the frozen profile")
    return trials, split, profile


def _observation(
    action_id: str, predicates: Sequence[str], probabilities: Mapping[str, float], usage: Mapping
) -> ActionObservation:
    return ActionObservation(
        action_id=action_id,
        predicate_ids=tuple(predicates),
        probabilities={predicate: float(probabilities[predicate]) for predicate in predicates},
        decisions={
            predicate: float(probabilities[predicate]) >= THRESHOLD for predicate in predicates
        },
        input_tokens=int(usage["input_tokens"]),
        output_tokens=int(usage["output_tokens"]),
        cost_usd=float(usage["cost_usd"]),
        reserved_cost_usd=float(usage["cost_usd"]),
    )


def stage_d_trials() -> list[ReplayTrial]:
    """Stage D records as one-repetition replay trials (exact observed actions only)."""

    verify_stage_d_pins()
    expenditure = {
        (row["operator_id"], row["record_id"]): row
        for row in _read_csv(M51_AUDIT / "per_request_expenditure.csv")
    }
    specs = {spec.workload_id: spec for spec in WORKLOADS}
    trials = []
    for record in load_stage_d_evidence():
        spec = specs[record.workload_id]
        batch_usage = expenditure[(spec.batch_operator, record.record_id)]
        separate = {}
        for predicate in record.predicate_ids:
            operator = spec.single_operators[predicate]
            separate[predicate] = _observation(
                expenditure[(operator, record.record_id)]["request_id"],
                (predicate,),
                record.separate_probabilities,
                expenditure[(operator, record.record_id)],
            )
        trials.append(
            ReplayTrial(
                record_id=record.record_id,
                workload_id=record.workload_id,
                group="m51_stage_d_uniform",
                source_stratum="representative_random",
                repetition=1,
                predicate_ids=record.predicate_ids,
                batch=_observation(
                    batch_usage["request_id"],
                    record.predicate_ids,
                    record.batch_probabilities,
                    batch_usage,
                ),
                separate=separate,
            )
        )
    return trials


def prompt_compatibility() -> dict[str, Any]:
    """Stage D and the M5.3.2 session use the configured instructions, model, threshold."""

    instructions = _predicate_instructions()
    stage_d_problems = []
    for spec in WORKLOADS:
        for operator in (spec.batch_operator, *spec.single_operators.values()):
            metadata = json.loads(
                (M51_LIVE / spec.dataset / operator / "operator.json").read_text("utf-8")
            )
            if metadata["requested_model"] != MODEL or float(metadata["threshold"]) != THRESHOLD:
                stage_d_problems.append(f"{operator}: model or threshold differs")
            if metadata["prompt_template_version"] != "m5-conjunction-v1":
                stage_d_problems.append(f"{operator}: prompt template differs")
            if metadata["fusion_mode"] == "single":
                expected = instructions[spec.dataset][metadata["predicate_ids"][0]]
                if metadata["generated_prompt"] != expected:
                    stage_d_problems.append(f"{operator}: single instruction differs")
            else:
                questions = json.loads(metadata["generated_prompt"])["questions"]
                for question in questions:
                    if question["instructions"] != instructions[spec.dataset][question["id"]]:
                        stage_d_problems.append(f"{operator}: batch instruction differs")
                if [q["id"] for q in questions] != list(spec.predicates):
                    stage_d_problems.append(f"{operator}: batch predicate order differs")
    universe = json.loads((SESSION / "authorized_action_universe.json").read_text("utf-8"))
    session_problems = []
    for action in universe["actions"]:
        predicates = _as_list(action["predicate_ids"])
        texts = _as_list(action["predicate_instructions"])
        expected = [instructions[action["dataset"]][predicate] for predicate in predicates]
        if texts != expected:
            session_problems.append(f"{action['action_id']}: instruction differs")
        if action["requested_model"] != MODEL or float(action["threshold"]) != THRESHOLD:
            session_problems.append(f"{action['action_id']}: model or threshold differs")
    return {
        "stage_d_operators_checked": sum(1 + len(spec.single_operators) for spec in WORKLOADS),
        "stage_d_problems": stage_d_problems,
        "m532_session_actions_checked": len(universe["actions"]),
        "m532_session_problems": session_problems,
        "compatible": not stage_d_problems and not session_problems,
        "statement": (
            "Same model identifier, threshold, prompt template version, predicate instructions, "
            "and batch predicate grouping. Stage D ran earlier (M5.1) than the M5.3.2 session; "
            "provider-side drift between sessions cannot be excluded."
        ),
    }


def _as_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    return [str(item) for item in value]


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def _final_predicates(trial: ReplayTrial, policy: str, selected: Iterable[str]) -> dict[str, bool]:
    reference = {name: trial.separate[name].decisions[name] for name in trial.predicate_ids}
    if policy == REFERENCE_POLICY:
        return reference
    final = dict(trial.batch.decisions)
    for predicate in selected:
        final[predicate] = reference[predicate]
    return final


def replay_rows(
    trials: Sequence[ReplayTrial],
    profile: DevelopmentProfile,
    *,
    source: str,
    partitions: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Replay every frozen policy on every trial; unavailable outcomes are kept, not imputed."""

    specs = [spec for spec in frozen_policy_specs() if spec.name in POLICIES]
    rows = []
    for trial in trials:
        partition = (partitions or {}).get(trial.record_id, "historical_evaluation")
        for spec in specs:
            base = {
                "source": source,
                "partition": partition,
                "record_id": trial.record_id,
                "workload_id": trial.workload_id,
                "repetition": trial.repetition,
                "policy": spec.name,
            }
            try:
                outcome = replay_trial(trial, spec, profile)
            except (UnavailableCounterfactualError, RuntimeError, KeyError) as error:
                reason = (
                    "VERIFICATION_COST_EXCEEDED_FROZEN_RESERVATION"
                    if "reservation" in str(error)
                    else f"UNAVAILABLE_{type(error).__name__}"
                )
                rows.append({**base, "available": False, "unavailable_reason": reason})
                continue
            selected = [item for item in str(outcome["selected_predicates"]).split("|") if item]
            final = _final_predicates(trial, spec.name, selected)
            reference_query = bool(outcome["separate_reference_query"])
            final_query = outcome["final_query"]
            rows.append(
                {
                    **base,
                    "available": final_query != "ABSTAIN",
                    "unavailable_reason": "" if final_query != "ABSTAIN" else "ABSTAIN",
                    "batch_query": bool(outcome["batch_query"]),
                    "separate_query": reference_query,
                    "final_query": final_query,
                    "query_differs_from_separate": final_query != reference_query,
                    "batch_and_separate_agree": bool(outcome["batch_query"]) == reference_query,
                    "predicate_decisions_changed_from_batch": sum(
                        final[name] != trial.batch.decisions[name] for name in trial.predicate_ids
                    ),
                    "predicate_mismatches_with_separate": int(
                        outcome["predicate_mismatches_relative_to_separate"]
                    ),
                    "selected_predicates": "|".join(selected),
                    "physical_requests": int(outcome["physical_requests"]),
                    "cost_usd": float(outcome["cost_usd"]),
                }
            )
    return rows


def summarize_policy(
    rows: Sequence[Mapping[str, Any]], policy: str, *, by_workload: bool = True
) -> dict[str, Any]:
    """Record-level summary of one policy's query decisions against always-separate."""

    selected = [row for row in rows if row["policy"] == policy]
    by_record: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in selected:
        by_record[row["record_id"]].append(row)
    available = [row for row in selected if row["available"]]
    unavailable_reasons = Counter(
        str(row["unavailable_reason"]) for row in selected if not row["available"]
    )
    complete_records = [
        record for record, values in by_record.items() if all(row["available"] for row in values)
    ]
    discordant_records = sorted(
        record
        for record in complete_records
        if any(row["query_differs_from_separate"] for row in by_record[record])
    )
    hybrid_records = sorted(
        record
        for record in complete_records
        if any(
            row["query_differs_from_separate"] and row["batch_and_separate_agree"]
            for row in by_record[record]
        )
    )
    changed_records = sorted(
        record
        for record in complete_records
        if any(row["predicate_decisions_changed_from_batch"] for row in by_record[record])
    )
    n = len(complete_records)
    summary: dict[str, Any] = {
        "policy": policy,
        "records": len(by_record),
        "trials": len(selected),
        "unavailable_or_incomplete_trials": len(selected) - len(available),
        "unavailable_reasons": dict(sorted(unavailable_reasons.items())),
        "records_with_complete_outcomes": n,
        "trials_with_query_decision_differing_from_separate": sum(
            1 for row in available if row["query_differs_from_separate"]
        ),
        "records_with_any_query_decision_differing_from_separate": len(discordant_records),
        "record_level_decision_discordance": len(discordant_records) / n if n else None,
        "decision_discordance_exact_95_two_sided": [
            clopper_pearson_lower(len(discordant_records), n, 0.975),
            clopper_pearson_upper(len(discordant_records), n, 0.975),
        ]
        if n
        else None,
        "decision_discordance_exact_one_sided_95_upper": clopper_pearson_upper(
            len(discordant_records), n, 0.95
        )
        if n
        else None,
        "records_where_batch_and_separate_agree_but_policy_differs": len(hybrid_records),
        "records_where_policy_changed_any_predicate_decision_from_batch": len(changed_records),
        "predicate_mismatches_with_separate_total": sum(
            int(row["predicate_mismatches_with_separate"]) for row in available
        ),
        "discordant_record_ids": discordant_records,
        "hybrid_discordant_record_ids": hybrid_records,
        "mean_cost_usd_per_trial": (
            sum(float(row["cost_usd"]) for row in available) / len(available) if available else None
        ),
    }
    if by_workload:
        summary["per_workload"] = {
            workload: summarize_policy(
                [row for row in selected if row["workload_id"] == workload],
                policy,
                by_workload=False,
            )
            for workload in sorted({row["workload_id"] for row in selected})
        }
    return summary


# ---------------------------------------------------------------------------
# Human truth
# ---------------------------------------------------------------------------


def approval_events_recorded() -> int:
    path = ROOT / M536_APPROVAL_LOG
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text("utf-8").splitlines() if line.strip())


def human_truth_by_record() -> dict[str, dict[str, str]]:
    """Per-record query truth by label scenario (M5.3.6, provisional; pinned)."""

    root = ROOT / M536_OUTPUT
    manifest_path = root / "artifact_integrity_manifest.json"
    if file_hash(manifest_path) != M536_MANIFEST_SHA256:
        raise EvidenceIntegrityError("M5.3.6 provisional manifest differs from its pin")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    relative = "query_truth_by_scenario.csv"
    if file_hash(root / relative) != manifest["generated_artifact_sha256"][relative]:
        raise EvidenceIntegrityError("M5.3.6 query truth differs from its manifest")
    output = {}
    for row in _read_csv(root / relative):
        output[row["record_id"]] = {
            "reviewer_1": row["query_truth_reviewer_1"],
            "reviewer_2": row["query_truth_reviewer_2"],
            "combined_provisional": row["query_truth_combined_provisional"],
        }
    return output


def truth_status(record_id: str, truth: Mapping[str, Mapping[str, str]], approved: int) -> str:
    if record_id not in truth:
        return "NO_HUMAN_TRUTH"
    if approved:
        return "APPROVAL_EVENTS_PRESENT_REQUIRES_LEDGER_VALIDATION"
    value = truth[record_id]["combined_provisional"]
    if value in {"TRUE", "FALSE"}:
        return "PROVISIONAL_HUMAN_LABELS_DETERMINATE"
    return "PROVISIONAL_HUMAN_LABELS_UNRESOLVED"


def directional_correctness(
    rows: Sequence[Mapping[str, Any]],
    truth: Mapping[str, Mapping[str, str]],
    scenario: str,
    *,
    policy: str = PRIMARY_POLICY,
    reference: str = REFERENCE_POLICY,
) -> dict[str, Any]:
    """Paired correctness cells of policy versus reference against one label scenario."""

    paired: dict[tuple[str, int], dict[str, Any]] = defaultdict(dict)
    for row in rows:
        if row["policy"] in {policy, reference} and row["available"]:
            paired[(row["record_id"], int(row["repetition"]))][row["policy"]] = row
    cells: Counter[str] = Counter()
    per_record: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    unresolved = set()
    unlabeled = set()
    violations = 0
    for (record_id, _), pair in sorted(paired.items()):
        if len(pair) != 2:
            continue
        value = truth.get(record_id, {}).get(scenario)
        if value is None:
            unlabeled.add(record_id)
            continue
        if value not in {"TRUE", "FALSE"}:
            unresolved.add(record_id)
            continue
        target = value == "TRUE"
        left = pair[policy]["final_query"] == target
        right = pair[reference]["final_query"] == target
        if (pair[policy]["final_query"] == pair[reference]["final_query"]) and left != right:
            violations += 1
        cells[_cell(left, right)] += 1
        per_record[record_id].append((left, right))
    record_cells: Counter[str] = Counter()
    for values in per_record.values():
        policy_rate = sum(left for left, _ in values) / len(values)
        reference_rate = sum(right for _, right in values) / len(values)
        if policy_rate > reference_rate:
            record_cells["policy_more_often_correct"] += 1
        elif policy_rate < reference_rate:
            record_cells["reference_more_often_correct"] += 1
        else:
            record_cells["tied"] += 1
    return {
        "label_scenario": scenario,
        "label_status": "PROVISIONAL_NOT_APPROVED",
        "records_with_determinate_truth": len(per_record),
        "records_unresolved": len(unresolved),
        "records_without_labels": len(unlabeled),
        "trial_level_cells_dependent_repetitions": {
            key: cells.get(key, 0)
            for key in (
                "both_correct",
                "policy_correct_reference_incorrect",
                "policy_incorrect_reference_correct",
                "both_incorrect",
            )
        },
        "record_level_comparison": {
            key: record_cells.get(key, 0)
            for key in ("policy_more_often_correct", "reference_more_often_correct", "tied")
        },
        "correctness_differs_while_decisions_agree": violations,
    }


def _cell(left: bool, right: bool) -> str:
    if left and right:
        return "both_correct"
    if left:
        return "policy_correct_reference_incorrect"
    if right:
        return "policy_incorrect_reference_correct"
    return "both_incorrect"


def reconcile_with_frozen_v2(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The evaluation-partition replay must reproduce the frozen M5.3.3 v2 trial rows."""

    frozen = _read_csv(ROOT / M533_OUTPUT / "primary_trial_results.csv")
    index = {
        (row["record_id"], int(row["repetition"]), row["policy"]): row
        for row in rows
        if row["partition"] == "evaluation" and row["available"]
    }
    mismatches = []
    for row in frozen:
        key = (row["record_id"], int(row["repetition"]), row["policy"])
        mine = index.get(key)
        if mine is None:
            mismatches.append({"key": list(key), "reason": "missing"})
            continue
        expected_final = row["final_query"] == "True"
        if (
            mine["final_query"] != expected_final
            or str(mine["separate_query"]) != row["separate_reference_query"]
            or str(mine["batch_query"]) != row["batch_query"]
            or mine["selected_predicates"] != row["selected_predicates"]
            or abs(float(mine["cost_usd"]) - float(row["cost_usd"])) > 1e-15
        ):
            mismatches.append({"key": list(key), "reason": "differs"})
    return {
        "frozen_rows": len(frozen),
        "replayed_evaluation_rows": len(index),
        "mismatches": mismatches,
        "reproduces_frozen_rows": not mismatches and len(frozen) == len(index),
    }


# ---------------------------------------------------------------------------
# Assembled evidence
# ---------------------------------------------------------------------------


def policy_disagreement_evidence() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (artifact, planning inputs) without running any inference."""

    trials, split, profile = frozen_replay_inputs()
    m533_rows = replay_rows(trials, profile, source="m5.3.2_repeatability", partitions=split)
    reconciliation = reconcile_with_frozen_v2(m533_rows)
    if not reconciliation["reproduces_frozen_rows"]:
        raise EvidenceIntegrityError("replay does not reproduce the frozen M5.3.3 v2 trial rows")
    stage_rows = replay_rows(stage_d_trials(), profile, source="m5.1_stage_d")
    from semanticflow.optimizer.m54_protocol import stage_d_planning_evidence

    original = stage_d_planning_evidence()
    stage_summary = {policy: summarize_policy(stage_rows, policy) for policy in POLICIES}
    batch_reproduced = (
        stage_summary["always_batch"]["records_with_any_query_decision_differing_from_separate"]
        == original["pooled_changed_decisions"]
    )
    if not batch_reproduced:
        raise EvidenceIntegrityError("Stage D replay does not reproduce the pinned 3/1200 count")
    truth = human_truth_by_record()
    approved = approval_events_recorded()
    m533_partitions = {
        name: [row for row in m533_rows if row["partition"] == name]
        for name in ("evaluation", "development")
    }
    m533_summary = {
        name: {policy: summarize_policy(values, policy) for policy in POLICIES}
        for name, values in m533_partitions.items()
    }
    truth_counts = Counter(
        truth_status(record, truth, approved) for record in sorted({t.record_id for t in trials})
    )
    directional = {
        scenario: directional_correctness(m533_rows, truth, scenario)
        for scenario in LABEL_SCENARIOS
    }
    primary = stage_summary[PRIMARY_POLICY]
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "primary_comparison": f"{PRIMARY_POLICY} versus {REFERENCE_POLICY}",
        "unit_of_analysis": "record; repetitions of a record are never independent units",
        "definitions": {
            "decision_disagreement": (
                "the two methods return different query decisions on the same observed actions "
                "(model versus model; needs no human labels)"
            ),
            "correctness_disagreement": (
                "exactly one of the two methods matches human query truth; needs determinate, "
                "validated human truth"
            ),
            "relationship": (
                "On shared observations, equal query decisions imply equal correctness under "
                "any binary truth, so correctness discordance <= decision discordance. The "
                "direction (which method is right) is not identified by decisions."
            ),
            "hybrid_disagreement": (
                "batch and separate agree on the query but the selective policy, combining "
                "unverified batch and verified separate predicate decisions, differs"
            ),
        },
        "original_m54_planning_evidence": {
            **original,
            "role": (
                "always_batch versus always_separate only; not evidence about the selective "
                "primary policy"
            ),
        },
        "frozen_policy_replay": {
            "implementation": "m533_stability.replay_trial (unchanged), trust_verified_separate",
            "development_profile_fingerprint": profile.fingerprint,
            "profile_refit": False,
            "prompt_compatibility": prompt_compatibility(),
        },
        "m51_stage_d_replay": {
            "population": (
                "1,200 M5.1 Stage D held-out records (400 uniformly sampled per workload); one "
                "execution of the batch and every separate operator per record"
            ),
            "counterfactual_coverage": "complete for every record and policy",
            "reproduces_pinned_batch_vs_separate_count": batch_reproduced,
            "overlap_with_profile_development_records": len(
                {row["record_id"] for row in stage_rows}
                & {record for record, part in split.items() if part == "development"}
            ),
            "human_truth": "NONE (no human labels exist for Stage D records)",
            "policies": stage_summary,
            "limitations": [
                "Records belong to the exposed M5.1 snapshot; usable as planning evidence only.",
                "The M5.3.2/M5.3.3 policy design was motivated by Stage D batching false "
                "negatives, so Stage D is not independent of policy design.",
                "Single historical execution; run-to-run instability and provider drift since "
                "M5.1 are not represented.",
                "Decision disagreement only; correctness direction unknown.",
                "Where a Stage D verification cost exceeds the frozen M5.3.2 reservation the "
                "frozen replay refuses it; such trials are reported unavailable, not imputed "
                "(prospective reservations must come from the prospective action plan).",
            ],
        },
        "m533_repeatability_replay": {
            "population": (
                "32 diagnostically selected records x 3 repetitions (enriched for "
                "disagreement, near-threshold, and positive queries); not representative"
            ),
            "reconciliation_with_frozen_m533_v2": reconciliation,
            "evaluation_partition": m533_summary["evaluation"],
            "development_partition_in_sample": m533_summary["development"],
            "development_caveat": (
                "the frozen profile was fitted on these records; in-sample, diagnostic only"
            ),
        },
        "human_truth_availability": {
            "approved_gold_records": 0,
            "m536_approval_events_recorded": approved,
            "m533_records_by_truth_status": dict(sorted(truth_counts.items())),
            "stage_d_records_with_human_truth": 0,
        },
        "directional_correctness_evidence": {
            "status": "PROVISIONAL_DIAGNOSTIC_NO_VALIDATED_CORRECTNESS_DISAGREEMENT_RATE",
            "scenarios": directional,
            "interpretation": (
                "Provisional, unapproved labels on diagnostically selected records. These cells "
                "describe what was observed; they are not a population correctness-disagreement "
                "rate and do not identify the direction of differences on new records."
            ),
        },
        "planning_use": (
            "Decision discordance of the primary policy on Stage D bounds plausible correctness "
            "discordance for planning scenarios only; the direction of correctness differences "
            "is varied in the power analysis because no validated evidence identifies it."
        ),
        "source_sha256": {
            **stage_d_source_hashes(),
            **m533_source_hashes(),
            **m536_source_hashes(),
        },
    }
    planning = {
        "stage_d_primary_records": primary["records_with_complete_outcomes"],
        "stage_d_primary_discordant": primary[
            "records_with_any_query_decision_differing_from_separate"
        ],
        "stage_d_primary_per_workload": {
            workload: (
                values["records_with_complete_outcomes"],
                values["records_with_any_query_decision_differing_from_separate"],
            )
            for workload, values in primary["per_workload"].items()
        },
        "stage_d_batch_discordant": original["pooled_changed_decisions"],
        "validated_correctness_evidence": False,
    }
    artifact["evidence_fingerprint"] = canonical_hash(artifact)
    return artifact, planning
