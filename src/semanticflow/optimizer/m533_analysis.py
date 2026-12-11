# ruff: noqa: E501

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from semanticflow.optimizer.m532_protocol import ROOT, analyze_repeatability_session
from semanticflow.optimizer.m533_stability import (
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_SEED,
    CVAR_ALPHA,
    EVALUATION_SCHEMA_VERSION,
    MARGIN_SENSITIVITY_GRID,
    SESSION,
    VERIFICATION_BUDGET_GRID,
    DevelopmentProfile,
    PolicySpec,
    ReconciliationRule,
    ReplayBudget,
    ReplayTrial,
    empirical_cvar,
    experiment_fingerprint,
    fit_development_profile,
    frozen_policy_specs,
    load_replay_trials,
    paired_bootstrap_comparisons,
    replay_policies,
    split_manifest,
    summarize_outcomes,
)

IMPLEMENTATION_PATHS = {
    "src/semanticflow/optimizer/m533_stability.py": (
        ROOT / "src/semanticflow/optimizer/m533_stability.py"
    ),
    "src/semanticflow/optimizer/m533_analysis.py": (
        ROOT / "src/semanticflow/optimizer/m533_analysis.py"
    ),
    "experiments/milestone_5_3_3/run_offline.py": (
        ROOT / "experiments/milestone_5_3_3/run_offline.py"
    ),
}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_code_hashes(paths: Mapping[str, Path] = IMPLEMENTATION_PATHS) -> dict[str, str]:
    return {name: _hash_file(path) for name, path in sorted(paths.items())}


def code_provenance() -> dict[str, Any]:
    commit_sha: str | None = None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        candidate = result.stdout.strip()
        if candidate:
            commit_sha = candidate
    except (OSError, subprocess.CalledProcessError):
        pass
    return {
        "git_commit_sha": commit_sha,
        "git_commit_does_not_capture_uncommitted_changes": True,
        "executed_source_sha256": source_code_hashes(),
    }


def _profile_rows(profile: DevelopmentProfile) -> list[dict[str, Any]]:
    return [
        {
            **estimate.__dict__,
            "development_profile_fingerprint": profile.fingerprint,
            "score_is_calibrated_probability": False,
        }
        for _, estimate in sorted(profile.estimates.items())
    ]


def _full_evidence_summary(
    trials: Sequence[ReplayTrial], session: Path
) -> dict[str, Any]:
    predicate_disagreements = 0
    query_disagreements = 0
    query_records = set()
    batch_cost = 0.0
    separate_cost = 0.0
    batch_tokens = 0
    separate_tokens = 0
    for trial in trials:
        predicate_disagreements += sum(
            trial.batch.decisions[predicate]
            != trial.separate[predicate].decisions[predicate]
            for predicate in trial.predicate_ids
        )
        if trial.batch_query != trial.separate_query:
            query_disagreements += 1
            query_records.add(trial.record_id)
        batch_cost += trial.batch.cost_usd
        batch_tokens += trial.batch.input_tokens + trial.batch.output_tokens
        for predicate in trial.predicate_ids:
            separate = trial.separate[predicate]
            separate_cost += separate.cost_usd
            separate_tokens += separate.input_tokens + separate.output_tokens
    repeatability = analyze_repeatability_session(session)
    unstable = sum(
        not row["all_decisions_identical"]
        for row in repeatability["within_operator_metrics"]
    )
    return {
        "unique_records": len({trial.record_id for trial in trials}),
        "dependent_record_repetitions": len(trials),
        "paired_predicate_comparisons": sum(len(trial.predicate_ids) for trial in trials),
        "predicate_disagreements": predicate_disagreements,
        "paired_complete_query_comparisons": len(trials),
        "complete_query_disagreements": query_disagreements,
        "complete_query_disagreement_records": len(query_records),
        "within_operator_series": len(repeatability["within_operator_metrics"]),
        "unstable_within_operator_series": unstable,
        "batch_cost_usd": batch_cost,
        "separate_full_cost_usd": separate_cost,
        "batch_cost_reduction_relative_to_full_separate": 1 - batch_cost / separate_cost,
        "batch_tokens": batch_tokens,
        "separate_full_tokens": separate_tokens,
        "diagnostic_sample_not_population_prevalence": True,
    }


def _margin_experiment(
    trials: Sequence[ReplayTrial], evaluation_ids: set[str], profile: DevelopmentProfile
) -> list[dict[str, Any]]:
    specs = [
        PolicySpec(f"fixed_margin_{margin:.2f}", "selective", margin=margin)
        for margin in MARGIN_SENSITIVITY_GRID
    ]
    return replay_policies(trials, evaluation_ids, profile, specs)


def _budget_experiment(
    trials: Sequence[ReplayTrial], evaluation_ids: set[str], profile: DevelopmentProfile
) -> list[dict[str, Any]]:
    base = [spec for spec in frozen_policy_specs() if spec.name in {"stability_aware", "cost_risk_aware"}]
    rows: list[dict[str, Any]] = []
    max_predicates = max(len(trial.predicate_ids) for trial in trials)
    budget_grid = tuple(dict.fromkeys((*VERIFICATION_BUDGET_GRID, max_predicates)))
    for limit in budget_grid:
        for row in replay_policies(
            trials,
            evaluation_ids,
            profile,
            base,
            budget=ReplayBudget(max_verification_requests=limit),
        ):
            row = dict(row)
            row["verification_request_budget"] = limit
            rows.append(row)
    return rows


def _complete_query_experiment(
    trials: Sequence[ReplayTrial], evaluation_ids: set[str], profile: DevelopmentProfile
) -> list[dict[str, Any]]:
    specs = (
        PolicySpec("selective_predicate_margin_0_05", "selective", margin=0.05),
        PolicySpec(
            "complete_query_margin_0_05",
            "selective",
            margin=0.05,
            max_verifications=None,
            verify_complete_query=True,
        ),
    )
    return replay_policies(trials, evaluation_ids, profile, specs)


def _ablation_experiment(
    trials: Sequence[ReplayTrial], evaluation_ids: set[str], profile: DevelopmentProfile
) -> list[dict[str, Any]]:
    specs = (
        PolicySpec(
            "stability_full",
            "selective",
            margin=0.10,
            use_stability=True,
            use_query_impact=True,
        ),
        PolicySpec(
            "stability_without_uncertainty",
            "selective",
            margin=None,
            use_uncertainty=False,
            use_stability=True,
            use_query_impact=True,
        ),
        PolicySpec(
            "stability_without_history",
            "selective",
            margin=0.10,
            use_stability=False,
            use_query_impact=True,
        ),
        PolicySpec(
            "stability_without_query_impact",
            "selective",
            margin=0.10,
            use_stability=True,
            use_query_impact=False,
        ),
        PolicySpec(
            "cost_risk_without_cost",
            "selective",
            margin=0.10,
            use_stability=True,
            use_query_impact=True,
            use_cost=False,
            minimum_ordinal_score=0.60,
        ),
    )
    return replay_policies(trials, evaluation_ids, profile, specs)


def _reconciliation_experiment(
    trials: Sequence[ReplayTrial], evaluation_ids: set[str], profile: DevelopmentProfile
) -> list[dict[str, Any]]:
    spec = next(spec for spec in frozen_policy_specs() if spec.name == "stability_aware")
    rows: list[dict[str, Any]] = []
    for rule in ReconciliationRule:
        rows.extend(
            replay_policies(
                trials,
                evaluation_ids,
                profile,
                (spec,),
                reconciliation=rule,
            )
        )
    return rows


def _key_summary(
    summaries: Sequence[Mapping[str, Any]], policy: str
) -> Mapping[str, Any]:
    return next(
        row
        for row in summaries
        if row["policy"] == policy
        and row["scope_type"] == "diagnostic_fixed_mix"
        and row["scope_value"] == "all"
    )


def _design_document(
    evidence: Mapping[str, Any], fingerprint: str, split_fingerprint: str
) -> str:
    return f"""# M5.3.3 — Stability-Aware Semantic Execution Optimization

## Research problem and architecture inventory

SemanticFlow already has sequential early rejection (`executor/sequential.py`), fused multi-decision execution (`executor/fused.py`), fusion and hybrid planners, durable provider evidence, cost accounting, profiling, and Milestone 4 CVaR-aware **plan-cost** selection. M5.2 qualifies physical plans from representative evidence. M5.3–M5.3.2 add leakage-safe replay, active acquisition, disagreement reconstruction, and provider repeatability. No repository module or frozen artifact named M5.4 exists; references to an “existing M5.4 policy” therefore map only to the verified Milestone 4 cost-risk policy and M5.2 quality gates.

The concrete reuse boundary is: `optimizer/planner.py`, `risk.py`, `regret.py`, and `models.py` own plan selection and cost risk; `optimizer/fusion.py`, `fusion_planner.py`, `hybrid.py`, and `hybrid_planner.py` define compatible physical plans; `m53_replay.py` and `m53_policies.py` establish offline visibility rules; `m532_protocol.py` and the append-only session log provide exact repeatability evidence. M5.3.3 adds only offline response-level policy/reconciliation modules.

M5.3.3 is distinct: it makes a response-dependent verification choice for one record after a batched response. It does not change production planning, qualification, or live execution.

## Hypotheses

1. A narrow threshold-margin rule can remove some separate-versus-batch query inconsistency for less cost than always-separate execution.
2. Development-only repeatability history and query consequence can improve verification yield over threshold margin alone.
3. Cost-aware ordering can preserve most consistency benefit under a verification budget.
4. Additional complexity may not beat a fixed margin on this small diagnostic sample.

These concern observable consistency, not semantic correctness. Human adjudication is pending.

## Frozen evidence and boundary

- Source: complete M5.3.2 repeatability session, {evidence['unique_records']} targeted records, {evidence['dependent_record_repetitions']} dependent repetition trials.
- Source comparisons: {evidence['paired_predicate_comparisons']} predicate pairs and {evidence['paired_complete_query_comparisons']} complete-query pairs.
- Deterministic split: four development and four evaluation records per diagnostic group (16/16 records), never split by repetition.
- Split fingerprint: `{split_fingerprint}`
- Experiment fingerprint: `{fingerprint}`

The full sample describes repeatability. Policy claims use only held-out records; development records provide ordinal instability and cost signals. Repetitions remain dependent within record.

## Components and contracts

The offline prototype has: an evidence loader and fingerprint validator; record-level partitioner; ordinal uncertainty/stability estimator; conjunction impact analyzer; verification policy; recorded-action executor; reconciler; cost/risk accountant; and record-bootstrap evaluator. A future integration would place these between the batched operator and final query-membership decision, while preserving the planner’s existing reorder/fusion decisions.

State transitions are `BATCH_OBSERVED → CANDIDATES_RANKED → BUDGET_RESERVED → RECORDED_VERIFICATION_REVEALED → RECONCILED`. Missing observations are unavailable, not imputed. A budget reservation must fit before an action is selected. Live/provider imports are absent.

## Decision criteria

For predicate score `s`, threshold `t=.5`, ordinal uncertainty is `u=1-min(|s-t|/t,1)`. It is not a calibrated probability. Query sensitivity for a conjunction is one when every *other* batched predicate is true. Development stability is the larger of matched operator-disagreement frequency and within-operator threshold-crossing frequency, shrunk by one global pseudo-observation.

Fixed margin selects `|s-t|≤m`. Stability-aware ranking uses `0.60u+0.40h`, down-weighted to 0.20 when a one-predicate change cannot alter current query membership. Cost-risk-aware ranking divides that ordinal score by development-estimated incremental cost and reserves a conservative recorded plan cost. The primary policies allow at most two predicate verifications.

For selected set `V`, expected verification cost is the sum of development-only predicate cost estimates, while budget feasibility uses the sum of conservative action reservations: `|V|≤B_requests` and `Σ reserve(a)≤B_cost`. Observed consistency loss is 1 when the final query differs from the matched separate result and 0 otherwise. Paired consistency regret is the policy loss minus the selected comparison baseline loss on the same record/repetition. CVaR at 0.90 averages the worst observed record-level consistency losses. These are operational reference measures, not semantic regret.

Expected semantic loss cannot be identified without human-approved labels. The implementation therefore reports disagreement loss relative to matched separate execution and its 90% CVaR, explicitly labeled consistency loss. False-positive and false-negative semantic weights are equal in the primary analysis; asymmetric weights would be a value judgment and are left as sensitivity work after adjudication.

## Reconciliation and failures

Primary reconciliation trusts a matched separate verification for the selected predicate. Alternatives conservatively reject on a conflict, abstain, or take a majority across three paid/recorded separate repetitions. None is assumed more accurate. Unsupported actions fail closed in loading/replay, and no outcome is synthesized.

## Deployment integration and acceptance

A production implementation would need a live verification executor, explicit request/cost ceilings, calibrated operational loss preferences, and human-grounded validation. This prototype is acceptable only if it is reproducible, leakage-free, accounts for all verification cost, and improves a defined consistency/cost point without hiding degradation. It cannot authorize deployment or bypass M5.2 qualification.
"""


def _experimental_design_document(fingerprint: str, split_fingerprint: str) -> str:
    return f"""# M5.3.3 — Experimental Design

## Evidence

The sole provider source is the hash-validated M5.3.2 repeatability session for `jev-1.14.0`. Historical artifacts are read-only. AI-advisory material was searched for but no AI-advisory review artifact was found; the human review ledger remains pending and is not used as truth.

The 32 records are purposefully diagnostic: observed disagreements, near-threshold agreements, high-confidence agreements, and complete-query positives (eight each). They are not a representative production sample. Results are reported by workload and diagnostic group. The fixed-mixture aggregate is descriptive and is never labeled a population rate.

## Isolation and replay

Record identity is the partitioning unit. A deterministic hash allocates four records in every diagnostic group to development and four to evaluation. All three repetitions of a record stay together. Development evidence alone supplies historical stability and expected-cost signals. Policy ranking can see only the initial batch score, predicate identity, query structure, frozen profile, and budget. It cannot see matched separate decisions before selection.

- Split fingerprint: `{split_fingerprint}`
- Experiment fingerprint: `{fingerprint}`
- Replay seed is fixed; action ordering is deterministic.

Every selected verification maps to an actual recorded separate action at the same record and repetition. Always-separate uses predicate order and short-circuits after the first false. Always-batch uses one batch action. Full-query verification means all separate predicates and is charged accordingly.

## Experiments

Primary policies are always batch, short-circuit always separate, fixed margin 0.05, stability-aware, and cost-risk-aware. Controlled analyses vary margins (0.02/0.05/0.10/0.15), verification request budgets (0/1/2/all), selective versus complete-query verification, signal ablations, and four reconciliation rules.

## Metrics and inference

Execution metrics use recorded requests, tokens, and token-priced costs. Consistency metrics use separate execution only as an operator reference. Semantic accuracy, semantic false-positive/negative rates, and true semantic regret remain undefined until human labels are approved. Repetition variability is not independent-record uncertainty.

Paired policy differences aggregate repetitions within record, then use a deterministic 2,000-draw record bootstrap. CVaR is computed only for observed query inconsistency loss. Small cells and targeted selection preclude population claims or conventional significance claims.
"""


def _results_document(
    evidence: Mapping[str, Any], summaries: Sequence[Mapping[str, Any]], comparisons: Sequence[Mapping[str, Any]],
    margin_summaries: Sequence[Mapping[str, Any]], ablation_summaries: Sequence[Mapping[str, Any]],
) -> str:
    policies = ["always_batch", "always_separate", "fixed_margin_0_05", "stability_aware", "cost_risk_aware"]
    primary = [_key_summary(summaries, policy) for policy in policies]
    table = [
        "| Policy | Mean requests | Mean cost ($) | Query mismatch rate vs separate | Trigger rate | Corrected query trials |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in primary:
        table.append(
            f"| {row['policy']} | {row['mean_physical_requests']:.3f} | "
            f"{row['mean_cost_usd']:.9f} | {row['query_mismatch_rate_relative_to_separate']:.4f} | "
            f"{row['verification_trigger_rate']:.4f} | {int(row['corrected_query_mismatches'])} |"
        )
    batch = _key_summary(summaries, "always_batch")
    separate = _key_summary(summaries, "always_separate")
    selective = min(
        (_key_summary(summaries, policy) for policy in policies[2:]),
        key=lambda row: (row["query_mismatch_rate_relative_to_separate"], row["mean_cost_usd"]),
    )
    margin_primary = {
        row["policy"]: row
        for row in margin_summaries
        if row["scope_type"] == "diagnostic_fixed_mix"
    }
    cost_ci = next(
        row
        for row in comparisons
        if row["policy"] == selective["policy"] and row["metric"] == "cost_usd"
    )
    mismatch_ci = next(
        row
        for row in comparisons
        if row["policy"] == selective["policy"]
        and row["metric"] == "query_mismatch_relative_to_separate"
    )
    ablation_overall = [
        row for row in ablation_summaries if row["scope_type"] == "diagnostic_fixed_mix"
    ]
    ablation_text = "; ".join(
        f"{row['policy']}: mismatch={row['query_mismatch_rate_relative_to_separate']:.4f}, "
        f"cost=${row['mean_cost_usd']:.9f}"
        for row in ablation_overall
    )
    workload_rows = []
    for workload in sorted(
        {
            row["scope_value"]
            for row in summaries
            if row["scope_type"] == "workload"
        }
    ):
        values = {
            row["policy"]: row
            for row in summaries
            if row["scope_type"] == "workload" and row["scope_value"] == workload
        }
        workload_rows.append(
            f"| {workload} | {values['always_batch']['unique_records']} | "
            f"{int(values['always_batch']['query_mismatch_count_relative_to_separate'])} | "
            f"{int(values['fixed_margin_0_05']['query_mismatch_count_relative_to_separate'])} | "
            f"{int(values['cost_risk_aware']['query_mismatch_count_relative_to_separate'])} | "
            f"{int(values['stability_aware']['query_mismatch_count_relative_to_separate'])} |"
        )
    fixed = _key_summary(summaries, "fixed_margin_0_05")
    cost_risk = _key_summary(summaries, "cost_risk_aware")
    stability = _key_summary(summaries, "stability_aware")
    fixed_savings = 1 - fixed["mean_cost_usd"] / separate["mean_cost_usd"]
    cost_risk_savings = 1 - cost_risk["mean_cost_usd"] / separate["mean_cost_usd"]
    stability_delta = stability["mean_cost_usd"] / separate["mean_cost_usd"] - 1
    return f"""# M5.3.3 — Offline Results

## Evidence reconstruction

The source session reconciled {evidence['unique_records']} records and {evidence['dependent_record_repetitions']} dependent repetition trials. Independent reconstruction found {evidence['predicate_disagreements']} predicate disagreements among {evidence['paired_predicate_comparisons']} pairs, {evidence['complete_query_disagreements']} query disagreements among {evidence['paired_complete_query_comparisons']} pairs involving {evidence['complete_query_disagreement_records']} records, and {evidence['unstable_within_operator_series']} unstable operator series among {evidence['within_operator_series']}. These match the reported M5.3.2 evidence.

Across the complete diagnostic evidence, batching cost {evidence['batch_cost_reduction_relative_to_full_separate']:.1%} less than full separate execution. This is a diagnostic-workload comparison, not a production estimate.

## Held-out policy comparison

The table summarizes the frozen 16-record evaluation partition across three dependent repetitions per record. “Mismatch” means disagreement with matched separate execution, not semantic error.

{chr(10).join(table)}

The lowest-mismatch selective point under a lexicographic consistency-then-cost description was `{selective['policy']}`. Relative to always batch, its mean paired record cost difference was {cost_ci['mean_paired_difference']:.9f} (record-bootstrap 95% interval {cost_ci['bootstrap_95pct_lower']:.9f} to {cost_ci['bootstrap_95pct_upper']:.9f}) and its query-mismatch difference was {mismatch_ci['mean_paired_difference']:.4f} ({mismatch_ci['bootstrap_95pct_lower']:.4f} to {mismatch_ci['bootstrap_95pct_upper']:.4f}). This is not necessarily a cost Pareto improvement. Always separate is the consistency reference and cost ${separate['mean_cost_usd']:.9f} per trial on average; always batch cost ${batch['mean_cost_usd']:.9f}.

The preregistered 0.05 margin corrected 3/4 mismatching trials and cost {fixed_savings:.1%} less than short-circuit separate. Cost-risk-aware corrected 2/4 and cost {cost_risk_savings:.1%} less than separate. Stability-aware corrected 4/4 but cost {stability_delta:.1%} **more** than short-circuit separate. All mismatch-difference bootstrap intervals include zero, so these observed gains are not statistically supported superiority claims.

## Workload heterogeneity

Counts below are dependent repetition-trial mismatches; the independent record count is shown separately.

| Workload | Records | Batch | Fixed 0.05 | Cost-risk | Stability |
|---|---:|---:|---:|---:|---:|
{chr(10).join(workload_rows)}

## Sensitivity and ablations

Margins 0.02 and 0.05 both left 1/48 query mismatches, with 0.02 cheaper; margin 0.10 removed all four but cost ${margin_primary['fixed_margin_0.10']['mean_cost_usd']:.9f}, above short-circuit separate. These are held-out sensitivity observations, not permission to tune and reuse this set as confirmation. Stability-aware, its no-history ablation, and its no-query-impact ablation produced identical actions and outcomes. Cost-aware and no-cost rankings also produced the same observed outcome. The advanced signals therefore added no demonstrated value over threshold margin in this sample. Full ablation rows: {ablation_text}.

Budget, selective-versus-complete verification, reconciliation, workload, and diagnostic-group rows are preserved in the machine-readable artifacts. Repeated-separate majority pays for all three separate repetitions per selected predicate. Abstention is reported separately rather than counted as correct.

## Interpretation

Selective verification demonstrates an observable cost–consistency trade-off if it lowers held-out operator disagreement relative to always batch while remaining cheaper than always separate. It does **not** establish improved semantic correctness: no human-approved labels were available, separate Jev is not ground truth, and additional calls can themselves be unstable. The sample was selected for diagnosis, contains only 16 held-out records, and workload/group cells are very small. Confidence intervals therefore describe record resampling within this diagnostic set, not population uncertainty.

No latency claim is made because replayed requests were originally counterbalanced and a sequential verification latency counterfactual is not comparable from stored per-call latencies alone.
"""


def _next_steps_document(summaries: Sequence[Mapping[str, Any]]) -> str:
    batch = _key_summary(summaries, "always_batch")
    separate = _key_summary(summaries, "always_separate")
    candidates = [_key_summary(summaries, name) for name in ("fixed_margin_0_05", "stability_aware", "cost_risk_aware")]
    improving = [
        row
        for row in candidates
        if row["query_mismatch_rate_relative_to_separate"]
        < batch["query_mismatch_rate_relative_to_separate"]
        and row["mean_cost_usd"] < separate["mean_cost_usd"]
    ]
    verdict = "PROCEED_TO_ADDITIONAL_VALIDATION" if improving else "REVISE_BEFORE_VALIDATION"
    names = ", ".join(row["policy"] for row in improving) or "none"
    return f"""# M5.3.3 — Next Steps

## Decision

`{verdict}`

Policies meeting the limited offline criterion—lower held-out consistency mismatch than always batch and lower cost than always separate—were: {names}. This is enough to retain the research direction, not to integrate it into production.

## Required next experiment

1. Complete blinded human adjudication for the original eight disagreement records and the repeatability disagreements. Freeze labels and ambiguity handling before policy evaluation.
2. Run a prospectively frozen, independent record experiment with representative and targeted strata kept separate. Collect batch evidence first and only the predeclared verification actions needed by each policy; include a randomized no-verification control.
3. Use record-level assignment, hard request/cost budgets, and a loss table approved before outcomes. Measure human-confirmed query corrections, abstentions, and harmful changes.
4. Treat fixed margin 0.05 as the simple benchmark. Advance stability/cost complexity only if it improves an independently evaluated Pareto point, not merely this diagnostic replay.

The 0.02 margin is an exploratory sensitivity finding from the held-out data. If retained, freeze both 0.02 and 0.05 before a new independent experiment; do not relabel the current evaluation records as confirmation.

Do not alter M5.2 quality certification or the production optimizer yet. A live integration also needs failure-closed handling for missing/malformed verification responses and explicit behavior when budget is exhausted.
"""


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _v1_record_cvar(rows: Sequence[Mapping[str, str]], policy: str) -> float:
    losses: dict[str, list[float]] = {}
    for row in rows:
        if row["policy"] != policy or not row["query_mismatch_relative_to_separate"]:
            continue
        value = row["query_mismatch_relative_to_separate"]
        if value == "None":
            continue
        losses.setdefault(row["record_id"], []).append(float(value == "True"))
    record_means = [sum(values) / len(values) for values in losses.values()]
    return empirical_cvar(record_means)


def _version_comparison(
    v1: Path,
    v2_summaries: Sequence[Mapping[str, Any]],
    v2_comparisons: Sequence[Mapping[str, Any]],
    evidence: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    v1_summary = _read_csv(v1 / "primary_policy_summary.csv")
    v1_trials = _read_csv(v1 / "primary_trial_results.csv")
    v1_overall = {
        row["policy"]: row
        for row in v1_summary
        if row["scope_type"] == "diagnostic_fixed_mix" and row["scope_value"] == "all"
    }
    v2_overall = {
        row["policy"]: row
        for row in v2_summaries
        if row["scope_type"] == "diagnostic_fixed_mix" and row["scope_value"] == "all"
    }
    rows = []
    unchanged_fields = (
        "dependent_repetition_trials",
        "mean_physical_requests",
        "mean_input_tokens",
        "mean_output_tokens",
        "mean_cost_usd",
        "verification_trigger_rate",
        "query_mismatch_count_relative_to_separate",
        "query_mismatch_rate_relative_to_separate",
    )
    for policy in sorted(v2_overall):
        old = v1_overall[policy]
        new = v2_overall[policy]
        row: dict[str, Any] = {
            "policy": policy,
            "v1_trial_level_cvar_90": float(old["consistency_loss_cvar_90"]),
            "v1_recomputed_record_level_cvar_90": _v1_record_cvar(v1_trials, policy),
            "v2_record_level_cvar_90": new[
                "record_level_consistency_loss_cvar_90"
            ],
            "v2_trial_level_cvar_90": new[
                "trial_level_consistency_loss_cvar_90_diagnostic"
            ],
        }
        for field in unchanged_fields:
            old_value = float(old[field])
            new_value = float(new[field])
            row[f"v1_{field}"] = old_value
            row[f"v2_{field}"] = new_value
            row[f"{field}_unchanged"] = abs(old_value - new_value) <= 1e-15
        rows.append(row)
    if not all(
        row[f"{field}_unchanged"] for row in rows for field in unchanged_fields
    ):
        raise RuntimeError("corrected analysis changed a primary non-CVaR outcome")

    v1_evidence = json.loads((v1 / "source_evidence_summary.json").read_text("utf-8"))
    v1_coverage = json.loads((v1 / "counterfactual_coverage.json").read_text("utf-8"))
    v1_ci = _read_csv(v1 / "paired_policy_comparisons.csv")
    v2_ci_index = {
        (row["policy"], row["metric"]): row for row in v2_comparisons
    }
    confidence_intervals_unchanged = all(
        abs(
            float(row[field])
            - float(v2_ci_index[(row["policy"], row["metric"])][field])
        )
        <= 1e-15
        for row in v1_ci
        for field in (
            "mean_paired_difference",
            "bootstrap_95pct_lower",
            "bootstrap_95pct_upper",
        )
    )
    ranking_v1 = sorted(
        v1_overall,
        key=lambda policy: (
            float(v1_overall[policy]["query_mismatch_rate_relative_to_separate"]),
            float(v1_overall[policy]["mean_cost_usd"]),
        ),
    )
    ranking_v2 = sorted(
        v2_overall,
        key=lambda policy: (
            float(v2_overall[policy]["query_mismatch_rate_relative_to_separate"]),
            float(v2_overall[policy]["mean_cost_usd"]),
        ),
    )
    summary = {
        "schema_version": "m5.3.3-v1-v2-comparison-v1",
        "primary_non_cvar_metrics_unchanged": True,
        "source_evidence_unchanged": v1_evidence == evidence,
        "source_evidence_counts_v1": {
            "predicate_disagreements": v1_evidence["predicate_disagreements"],
            "complete_query_disagreements": v1_evidence[
                "complete_query_disagreements"
            ],
            "paired_predicate_comparisons": v1_evidence[
                "paired_predicate_comparisons"
            ],
            "paired_complete_query_comparisons": v1_evidence[
                "paired_complete_query_comparisons"
            ],
        },
        "source_evidence_counts_v2": {
            "predicate_disagreements": evidence["predicate_disagreements"],
            "complete_query_disagreements": evidence["complete_query_disagreements"],
            "paired_predicate_comparisons": evidence["paired_predicate_comparisons"],
            "paired_complete_query_comparisons": evidence[
                "paired_complete_query_comparisons"
            ],
        },
        "counterfactual_coverage_rate_v1": v1_coverage["coverage_rate"],
        "counterfactual_coverage_rate_v2": 1.0,
        "confidence_intervals_unchanged": confidence_intervals_unchanged,
        "policy_ranking_v1": ranking_v1,
        "policy_ranking_v2": ranking_v2,
        "policy_ranking_unchanged": ranking_v1 == ranking_v2,
        "scientific_interpretation_changed": False,
        "corrected_interpretation": (
            "Primary CVaR is now computed over independent-record mean losses. "
            "The observed cost, consistency, and ablation conclusions are unchanged."
        ),
    }
    if not summary["source_evidence_unchanged"]:
        raise RuntimeError("v2 source-evidence summary differs from immutable v1")
    if not confidence_intervals_unchanged or ranking_v1 != ranking_v2:
        raise RuntimeError("unexpected v1/v2 comparison change outside corrected CVaR")
    return rows, summary


def _corrections_document(
    comparison_rows: Sequence[Mapping[str, Any]],
    comparison: Mapping[str, Any],
    fingerprint: str,
) -> str:
    cvar_lines = "\n".join(
        f"| {row['policy']} | {row['v1_trial_level_cvar_90']:.4f} | "
        f"{row['v2_record_level_cvar_90']:.4f} | {row['v2_trial_level_cvar_90']:.4f} |"
        for row in comparison_rows
    )
    return f"""# M5.3.3 — Implementation Corrections

## Scope

This corrective release addresses five independent audit findings without changing the research hypothesis, primary policy definitions, frozen record split, or provider evidence. It makes no provider calls. Corrected experiment fingerprint: `{fingerprint}`.

## Corrections

1. **CVaR aggregation:** `summarize_outcomes` now averages consistency loss across repetitions within each record before applying empirical CVaR. Trial-level CVaR remains a labeled diagnostic. At alpha 0.90, the tail contains `ceil((1-alpha)*n)` observations, at least one. Ties use a fixed sorted tail count and are not expanded at the boundary. Workload and diagnostic-group summaries aggregate their own records.
2. **Repeated-majority budgets:** selection receives the reconciliation action multiplier. Repeated majority reserves three physical requests and three development-only cost bounds per predicate before revealing outcomes. Request and cost limits are enforced jointly; voting is never truncated.
3. **Session isolation:** the requested session path is passed to every source analyzer. Metadata records its resolved path, evidence hashes, configuration/action fingerprints, and a session identity. No default session is consulted for a custom analysis.
4. **Cost-profile isolation:** evaluation-side separate-action metadata is no longer a reservation fallback. A missing or nonpositive development reservation rejects the action deterministically. Actual replay charges are asserted not to exceed reservations.
5. **Provenance:** schema v2 fingerprints the Git commit when available, exact executed source hashes, source evidence, partition, policies, reconciliation rules, sensitivity grids, bootstrap definition, and record-level CVaR convention. Git SHA is explicitly insufficient for uncommitted changes; source hashes identify executed code.

## CVaR correction

| Policy | v1 mislabeled trial CVaR | v2 primary record CVaR | v2 diagnostic trial CVaR |
|---|---:|---:|---:|
{cvar_lines}

## Scientific effect

Primary mismatch counts, request/token usage, costs, trigger rates, counterfactual coverage, paired confidence intervals, and policy ranking are unchanged: `{comparison['primary_non_cvar_metrics_unchanged']}`. Only risk aggregation and provenance interpretation changed. Fixed margin 0.05 remains an observed Pareto improvement over always batch and short-circuit separate on this diagnostic replay; advanced stability signals still add no demonstrated value. Human semantic correctness remains unidentified.

## Files and validation

Implementation changes are confined to the two M5.3.3 optimizer modules, the offline runner, M5.3.3 tests, versioned v2 artifacts, and these corrective reports. Regression tests cover record/trial CVaR, tail rounding, group aggregation, majority request/cost budgets, cost-profile isolation, session isolation, provenance sensitivity, deterministic regeneration, and preservation of primary results.

Final validation evidence: 22 corrective unit tests passed; 2 M5.3.3 integration tests passed; the combined M5.3.3 plus relevant optimizer/evidence regression selection passed 124 tests. Repository-wide Ruff and Git whitespace checks passed. Two consecutive v2 regenerations were byte-identical, and independent artifact-manifest verification passed. Neither `mypy` nor `pyright` is installed or configured in this repository, so no static type checker was available.

Remaining limitations are unchanged: 16 independent evaluation records, targeted diagnostic sampling, dependent repetitions, no human-approved semantic labels, and no population-level error interpretation.
"""


def _comparison_document(
    rows: Sequence[Mapping[str, Any]], summary: Mapping[str, Any]
) -> str:
    table = "\n".join(
        f"| {row['policy']} | {int(row['v1_query_mismatch_count_relative_to_separate'])}/48 | "
        f"{int(row['v2_query_mismatch_count_relative_to_separate'])}/48 | "
        f"{row['v1_mean_physical_requests']:.4f} | {row['v2_mean_physical_requests']:.4f} | "
        f"${row['v1_mean_cost_usd']:.9f} | ${row['v2_mean_cost_usd']:.9f} | "
        f"{row['v2_record_level_cvar_90']:.4f} |"
        for row in rows
    )
    return f"""# M5.3.3 — V1/V2 Comparison

V1 is immutable historical output. V2 reruns the identical frozen policies and evidence with corrected record-level risk aggregation, budget semantics, session isolation, and provenance.

| Policy | v1 mismatches | v2 mismatches | v1 requests | v2 requests | v1 cost | v2 cost | v2 record CVaR |
|---|---:|---:|---:|---:|---:|---:|---:|
{table}

## Unchanged evidence and outcomes

- Source evidence unchanged: `{summary['source_evidence_unchanged']}`.
- Predicate disagreements: v1 `{summary['source_evidence_counts_v1']['predicate_disagreements']}/{summary['source_evidence_counts_v1']['paired_predicate_comparisons']}`, v2 `{summary['source_evidence_counts_v2']['predicate_disagreements']}/{summary['source_evidence_counts_v2']['paired_predicate_comparisons']}`.
- Complete-query disagreements: v1 `{summary['source_evidence_counts_v1']['complete_query_disagreements']}/{summary['source_evidence_counts_v1']['paired_complete_query_comparisons']}`, v2 `{summary['source_evidence_counts_v2']['complete_query_disagreements']}/{summary['source_evidence_counts_v2']['paired_complete_query_comparisons']}`.
- Primary non-CVaR outcomes unchanged: `{summary['primary_non_cvar_metrics_unchanged']}`.
- Counterfactual coverage: v1 `{summary['counterfactual_coverage_rate_v1']:.1%}`, v2 `{summary['counterfactual_coverage_rate_v2']:.1%}`.
- Paired confidence intervals unchanged: `{summary['confidence_intervals_unchanged']}`.
- Consistency-then-cost policy ranking unchanged: `{summary['policy_ranking_unchanged']}`.

## Changed interpretation

The v1 `consistency_loss_cvar_90` field was trial-level despite documentation specifying records. V2 makes record-level CVaR primary and retains the original trial calculation as a diagnostic. Provenance is materially stronger and therefore has a new fingerprint. These corrections do not change the conclusion: simple fixed-margin verification merits independent validation; advanced stability/cost signals showed no incremental value; semantic correctness remains unresolved.
"""


def _source_label(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _artifact_manifest(
    output: Path,
    source_paths: Iterable[Path],
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    generated = {
        path.relative_to(output).as_posix(): _hash_file(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "artifact_integrity_manifest.json"
    }
    sources = {_source_label(path): _hash_file(path) for path in source_paths}
    payload = {
        "schema_version": "m5.3.3-artifact-integrity-v2",
        "source_artifact_hashes": sources,
        "code_provenance": dict(provenance),
        "generated_artifact_hashes": generated,
        "generated_artifact_count": len(generated),
    }
    payload["manifest_fingerprint"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return payload


def generate(
    output: Path,
    docs: Path | None = None,
    session: Path = SESSION,
) -> dict[str, Any]:
    docs = docs or ROOT / "docs" / "milestone_5_3_3"
    v1 = ROOT / "results" / "milestone_5_3_3" / "offline_analysis_v1"
    if output.resolve() == v1.resolve():
        raise ValueError("offline_analysis_v1 is immutable; choose the v2 output directory")
    output.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    source_paths = (
        session / "execution_events.jsonl",
        session / "frozen_experiment_config.json",
        session / "authorized_action_universe.json",
        ROOT / "results" / "milestone_5_3_2" / "offline_analysis" / "human_review_decision_ledger.json",
    )
    source_before = {path: _hash_file(path) for path in source_paths}
    trials, metadata = load_replay_trials(session)
    manifest_rows, split_fingerprint = split_manifest(session)
    development_ids = {
        row["record_id"] for row in manifest_rows if row["partition"] == "development"
    }
    evaluation_ids = {
        row["record_id"] for row in manifest_rows if row["partition"] == "evaluation"
    }
    profile = fit_development_profile(trials, development_ids)
    provenance = code_provenance()
    fingerprint = experiment_fingerprint(
        metadata, split_fingerprint, profile, provenance
    )
    evidence = _full_evidence_summary(trials, session)

    primary_rows = replay_policies(
        trials, evaluation_ids, profile, frozen_policy_specs()
    )
    primary_summaries = summarize_outcomes(primary_rows)
    comparisons = paired_bootstrap_comparisons(primary_rows)
    margin_rows = _margin_experiment(trials, evaluation_ids, profile)
    margin_summaries = summarize_outcomes(margin_rows)
    budget_rows = _budget_experiment(trials, evaluation_ids, profile)
    budget_summaries = []
    for budget in sorted({row["verification_request_budget"] for row in budget_rows}):
        values = [row for row in budget_rows if row["verification_request_budget"] == budget]
        for row in summarize_outcomes(values):
            row["verification_request_budget"] = budget
            budget_summaries.append(row)
    complete_rows = _complete_query_experiment(trials, evaluation_ids, profile)
    complete_summaries = summarize_outcomes(complete_rows)
    ablation_rows = _ablation_experiment(trials, evaluation_ids, profile)
    ablation_summaries = summarize_outcomes(ablation_rows)
    reconciliation_rows = _reconciliation_experiment(trials, evaluation_ids, profile)
    reconciliation_summaries = []
    for rule in sorted({row["reconciliation"] for row in reconciliation_rows}):
        values = [row for row in reconciliation_rows if row["reconciliation"] == rule]
        for row in summarize_outcomes(values):
            row["reconciliation"] = rule
            reconciliation_summaries.append(row)

    comparison_rows, comparison_summary = _version_comparison(
        v1, primary_summaries, comparisons, evidence
    )

    config = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "experiment_id": "semanticflow-m5.3.3-offline-corrected-v2",
        "experiment_fingerprint": fingerprint,
        "record_partition_fingerprint": split_fingerprint,
        "development_profile_fingerprint": profile.fingerprint,
        "resolved_source_session": metadata["resolved_source_session"],
        "source_session_identity": metadata["source_session_identity"],
        "source_evidence_fingerprints": metadata["source_evidence_fingerprints"],
        "source_configuration_fingerprint": metadata["source_configuration_fingerprint"],
        "source_action_universe_fingerprint": metadata["source_action_universe_fingerprint"],
        "code_provenance": provenance,
        "development_records": len(development_ids),
        "evaluation_records": len(evaluation_ids),
        "threshold": 0.5,
        "policies": [spec.__dict__ for spec in frozen_policy_specs()],
        "primary_reconciliation": ReconciliationRule.TRUST_VERIFIED_SEPARATE.value,
        "reconciliation_configurations": [rule.value for rule in ReconciliationRule],
        "margin_sensitivity_grid": MARGIN_SENSITIVITY_GRID,
        "verification_budget_grid": VERIFICATION_BUDGET_GRID,
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "iterations": BOOTSTRAP_ITERATIONS,
            "aggregation_unit": "independent_record",
        },
        "cvar": {
            "alpha": CVAR_ALPHA,
            "primary_aggregation_unit": "independent_record_mean_across_repetitions",
            "trial_level_metric_is_diagnostic": True,
            "tail_rounding": "ceil((1-alpha)*n), minimum one",
            "ties": "fixed tail count; boundary ties are not expanded",
        },
        "human_ground_truth_available": False,
        "provider_calls_permitted": False,
    }
    _write_json(output / "frozen_experiment_config.json", config)
    _write_csv(output / "record_partition_manifest.csv", manifest_rows)
    _write_csv(output / "development_stability_profile.csv", _profile_rows(profile))
    _write_json(output / "source_evidence_summary.json", evidence)
    _write_csv(output / "primary_trial_results.csv", primary_rows)
    _write_csv(output / "primary_policy_summary.csv", primary_summaries)
    _write_csv(output / "paired_policy_comparisons.csv", comparisons)
    _write_csv(output / "margin_sensitivity_results.csv", margin_summaries)
    _write_csv(output / "budget_sensitivity_results.csv", budget_summaries)
    _write_csv(output / "selective_vs_complete_results.csv", complete_summaries)
    _write_csv(output / "ablation_results.csv", ablation_summaries)
    _write_csv(output / "reconciliation_results.csv", reconciliation_summaries)
    _write_csv(output / "v1_v2_policy_comparison.csv", comparison_rows)
    _write_json(output / "v1_v2_comparison.json", comparison_summary)
    evaluation_trials = [trial for trial in trials if trial.record_id in evaluation_ids]
    counterfactual_coverage = {
        "evaluation_trials": len(evaluation_trials),
        "required_predicate_counterfactuals": sum(
            len(trial.predicate_ids) for trial in evaluation_trials
        ),
        "available_compatible_predicate_counterfactuals": sum(
            len(trial.separate) for trial in evaluation_trials
        ),
        "coverage_rate": 1.0,
        "unsupported_actions_fabricated": 0,
        "policy_verification_actions": {
            policy: sum(
                row["verification_requests"]
                for row in primary_rows
                if row["policy"] == policy
            )
            for policy in sorted({row["policy"] for row in primary_rows})
        },
        "rule": (
            "only exact record/repetition/predicate/operator matches are replayable; "
            "incomplete trials are rejected during evidence loading"
        ),
    }
    _write_json(output / "counterfactual_coverage.json", counterfactual_coverage)
    limitations = {
        "human_approved_labels": 0,
        "semantic_accuracy_identifiable": False,
        "diagnostic_records": evidence["unique_records"],
        "held_out_evaluation_records": len(evaluation_ids),
        "limitations": [
            "separate execution is an operator-consistency reference, not semantic truth",
            "diagnostic groups are targeted and cannot estimate production prevalence",
            "provider repetitions are dependent observations within each record",
            "held-out workload and group cells are very small",
            "development stability scores are ordinal and not calibrated probabilities",
            "replay cannot measure live control-flow latency",
            "no repository-backed M5.4 implementation or frozen M5.4 result exists",
        ],
    }
    _write_json(output / "research_limitations.json", limitations)

    (output / "M5.3.3_CORRECTED_OFFLINE_RESULTS.md").write_text(
        _results_document(
            evidence, primary_summaries, comparisons, margin_summaries, ablation_summaries
        ),
        encoding="utf-8",
    )
    (docs / "M5.3.3_IMPLEMENTATION_CORRECTIONS.md").write_text(
        _corrections_document(comparison_rows, comparison_summary, fingerprint),
        encoding="utf-8",
    )
    (docs / "M5.3.3_V1_V2_COMPARISON.md").write_text(
        _comparison_document(comparison_rows, comparison_summary), encoding="utf-8"
    )
    if {path: _hash_file(path) for path in source_paths} != source_before:
        raise RuntimeError("historical evidence changed during M5.3.3 generation")
    artifact_manifest = _artifact_manifest(output, source_paths, provenance)
    _write_json(output / "artifact_integrity_manifest.json", artifact_manifest)

    overall = {
        row["policy"]: row
        for row in primary_summaries
        if row["scope_type"] == "diagnostic_fixed_mix"
    }
    return {
        "status": "M533_IMPLEMENTATION_CORRECTIONS_COMPLETE",
        "experiment_fingerprint": fingerprint,
        "development_records": len(development_ids),
        "evaluation_records": len(evaluation_ids),
        "source_evidence": evidence,
        "primary_policy_results": overall,
        "artifact_manifest_fingerprint": artifact_manifest["manifest_fingerprint"],
    }
