# ruff: noqa: E501

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from semanticflow.optimizer.m531_protocol import canonical_hash, file_hash
from semanticflow.optimizer.m532_protocol import (
    M531_SESSION,
    ROOT,
    build_repeatability_experiment,
    build_targeted_validation_experiment,
    compare_false_negative_policies,
    disagreement_characteristics,
    feasibility_analysis,
    historical_false_negatives,
    import_human_reviews,
    make_review_packages,
    reconstruct_disagreements,
    select_independent_targeted_candidates,
    write_csv,
)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _risk_comparison_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["workload_id"], row["policy"], row["record_budget"])].append(row)
    output = []
    for (workload, policy, budget), values in sorted(grouped.items()):
        output.append(
            {
                "workload_id": workload,
                "policy": policy,
                "record_budget": budget,
                "replay_seeds": len(values),
                "false_negatives_mean": mean(row["false_negatives_found"] for row in values),
                "query_disagreements_mean": mean(
                    row["query_disagreements_found"] for row in values
                ),
                "predicate_disagreement_records_mean": mean(
                    row["predicate_disagreement_records_found"] for row in values
                ),
                "separate_query_positives_mean": mean(
                    row["separate_query_positives_found"] for row in values
                ),
                "observed_followup_cost_usd_mean": mean(
                    row["observed_followup_cost_usd"] for row in values
                ),
            }
        )
    return output


def _experimental_design(config: dict[str, Any]) -> str:
    return f"""# Milestone 5.3.2 — Experimental Design

## Scope and research questions

M5.3.2 separates semantic correctness from execution agreement. It asks whether the eight M5.3.1 operator disagreements are human-confirmed errors, whether identical Jev operations repeat, how rare batching false negatives might be found, and what bounded evidence increment is economically useful. No provider calls are part of this offline development run.

## Evidence separation

The analysis retains distinct provenance for M5.1 historical evaluation, M5.2.3 instrumentation, M5.3.1 representative-random evidence, M5.3.1 lexical enrichment, pending human adjudication, and any future M5.3.2 repetitions. Repetitions are dependent observations within a record. Targeted discovery yield is not population prevalence.

## Disagreement reconstruction and review

Persisted M5.3.1 receipts and raw responses are independently thresholded at 0.50. The process must reconstruct exactly eight predicate-disagreement records, two complete-query disagreements, and zero false negatives or fail. Blind review packages anonymize operator identities until a reviewer records TRUE, FALSE, or AMBIGUOUS judgments. Separate Jev is never treated as human truth.

## Repeatability design

The frozen sample contains {config["selected_records"]} unique records: eight observed disagreements, eight near-threshold agreements, eight high-confidence agreements, and eight disjoint complete-query positives. All separate predicates and the exact batch operator are repeated {config["repetitions_per_operator"]} times. Execution order is counterbalanced by record and repetition. This yields {config["request_count"]} requests, at most {config["maximum_http_attempts"]} attempts, with two retries per request.

The design estimates within-operator decision consistency, probability variation, threshold crossings, query-membership changes, and persistent versus intermittent between-operator disagreement. It is targeted and cannot estimate population prevalence.

## False-negative investigation

The transparent risk score requires a positive screen (necessary but not sufficient for a conjunctive positive), emphasizes threshold vulnerability, and divides by follow-up cost. It is compared retrospectively with random, uncertainty, positive-oriented, and the existing weighted hybrid on M5.1 evidence. This is exploratory development evidence, not untouched confirmation.

The prospective targeted manifest excludes stable IDs and content hashes from all M5.1, M5.2.3, and M5.3.1 provider evidence. It preserves 150 representative-random records and 150 risk-targeted records. Targeted and representative results must remain separate.

## Statistics and stopping

Record is the sampling unit. Wilson and exact one-sided bounds describe sparse events. Replay seeds measure ordering variability only. The future live experiment stops at the frozen request, attempt, retry, and token-priced cost limits and fails closed on ambiguous dispatch. Human correctness is reported only for completed reviews.

## Frozen repeatability fingerprints

- Configuration: `{config["configuration_fingerprint"]}`
- Action universe: `{config["action_universe_fingerprint"]}`
- Model: `{config["model"]}`
- Forecast cost: `${config["forecast_token_priced_cost_usd"]:.9f}`
- Hard token-priced cap: `${config["default_hard_cost_usd"]:.9f}`
"""


def _review_guide() -> str:
    return """# Milestone 5.3.2 — Human Review Guide

Review each JSON package in `results/milestone_5_3_2/offline_analysis/human_review_packages/` without opening `operator_reveal_after_review` first.

1. Read the complete input, semantic query, and every predicate instruction.
2. Judge each predicate as `TRUE`, `FALSE`, or `AMBIGUOUS` from the rubric alone.
3. Judge the complete conjunction independently.
4. Record a grounded explanation, confidence, rubric sufficiency, reviewer ID, and timestamp in the decision ledger.
5. Only then reveal operator identities and classify the execution difference.

Valid states are `PENDING_REVIEW`, `REVIEWED`, `NEEDS_ADJUDICATION`, and `INSUFFICIENT_CONTEXT`. A `REVIEWED` entry must cover the exact predicate group and contain all required provenance. Do not copy Jev outputs into the human judgment. Multiple reviewers should submit independent entries; agreement is not fabricated when only one reviewer is available.

Derived outcomes are: separate correct/batch incorrect, batch correct/separate incorrect, both incorrect, both acceptable under ambiguity, insufficient evidence, or unresolved. Pending cases are never counted as errors or correct answers.
"""


def _execution_guide(config: dict[str, Any]) -> str:
    return f"""# Milestone 5.3.2 — Execution Guide

## Offline regeneration

```powershell
.venv\\Scripts\\python.exe -m experiments.milestone_5_3_2.run_offline
```

This command reads committed evidence, creates review and planning artifacts, and makes zero provider calls.

## Repeatability dry run

```powershell
.venv\\Scripts\\python.exe -m experiments.milestone_5_3_2.run_repeatability --output results/milestone_5_3_2/repeatability_session_01
```

Dry run is the default and does not import the Jev adapter or read credentials.

## Proposed separately authorized live command

Do not run until the user explicitly authorizes this exact M5.3.2 scope:

```powershell
.venv\\Scripts\\python.exe -m experiments.milestone_5_3_2.run_repeatability --authorize-paid --output results/milestone_5_3_2/repeatability_session_01 --hard-request-limit {config["maximum_unique_requests"]} --hard-attempt-limit {config["maximum_http_attempts"]} --hard-dollar-limit {config["default_hard_cost_usd"]:.9f}
```

Authorization must name experiment `{config["experiment_id"]}`, model `{config["model"]}`, configuration `{config["configuration_fingerprint"]}`, and action universe `{config["action_universe_fingerprint"]}`. M5.3.1 authorization is invalid for this scope. Ambiguous requests fail closed and are not automatically resent.

## Human review import

Fill a copy of `human_review_decision_template.json` and pass it to the offline importer in a subsequent analysis run. Operator identities should remain hidden until the initial judgment is recorded.
"""


def _final_report(
    disagreements: list[dict[str, Any]],
    characteristics: list[dict[str, Any]],
    historical: list[dict[str, Any]],
    config: dict[str, Any],
    comparison: list[dict[str, Any]],
    feasibility: dict[str, Any],
) -> str:
    predicates = defaultdict(int)
    workloads = defaultdict(int)
    for row in disagreements:
        workloads[row["workload_id"]] += 1
        for predicate in row["disagreeing_predicates"]:
            predicates[predicate] += 1
    risk_100 = [
        row
        for row in comparison
        if row["record_budget"] == 100 and row["policy"] == "false_negative_risk"
    ]
    random_100 = [
        row
        for row in comparison
        if row["record_budget"] == 100 and row["policy"] == "uniform_random"
    ]
    return f"""# Milestone 5.3.2 — Final Offline Research Report

## Status

Development and offline analysis are complete. Human adjudication and new provider repetitions remain pending. No paid provider call was made.

## Reconstructed M5.3.1 disagreements

All {len(disagreements)} records were reconstructed directly from the hash-linked M5.3.1 event log: {sum(row["complete_query_disagreement"] for row in disagreements)} changed complete-query membership, both as batching false positives relative to separate Jev, and zero were batching false negatives. Counts match the committed M5.3.1 report.

- Workloads: {dict(workloads)}
- Disagreeing predicates: {dict(predicates)}
- Threshold mechanism: {sum(row["all_disagreements_within_0_10_of_threshold"] for row in characteristics)}/{len(characteristics)} cases had both conflicting probabilities within 0.10 of 0.50.
- Human reviews completed: 0. Semantic correctness, operator blame, and ambiguity remain pending.

Every observed change is a small threshold crossing, but that establishes a numerical mechanism rather than a semantic cause. The evidence suggests boundary sensitivity; it does not distinguish batching interference from separate-operator variability without repetition and human review.

## Historical false negatives

M5.1 contains {len(historical)} unique query-level batching false negatives: Banking77 record `{historical[0]["record_id"]}` and Beauty record `{historical[1]["record_id"]}`. The causal predicates were `{historical[0]["causal_predicates"][0]}` (0.50 separate versus 0.49 batch) and `{historical[1]["causal_predicates"][0]}` (0.54 versus 0.49). They use the same model, threshold, exact predicate groups, and prompt-template version as M5.3.1. They remain historical evaluation evidence and are not pooled with the fresh sample.

## Risk-focused prototype

The risk score combines a necessary positive screen, threshold vulnerability, and observed follow-up cost. At 100 selected records, its retrospective M5.1 mean false-negative discoveries by workload were `{ {row["workload_id"]: row["false_negatives_mean"] for row in risk_100} }`; random means were `{ {row["workload_id"]: row["false_negatives_mean"] for row in random_100} }`. With only two events, the comparison is identifiable as ranking behavior but not sufficient to calibrate or establish superiority. The same historical data informed the hypothesis and evaluates it, so independent confirmation is required.

## Repeatability protocol and economics

The proposed experiment contains {config["selected_records"]} unique targeted records and {config["request_count"]} physical requests ({config["maximum_http_attempts"]} maximum attempts), with three repetitions of every compatible separate and batch operator. Forecast usage is {config["forecast_input_tokens"]:,} input and {config["forecast_output_tokens"]:,} output tokens. Forecast token-priced cost is ${config["forecast_token_priced_cost_usd"]:.9f}; the conservative hard cap is ${config["default_hard_cost_usd"]:.9f}. Execution order is counterbalanced. The design characterizes these cases, not population prevalence.

## Rare-event feasibility

M5.3.1's 0/300 false-negative result has Wilson 95% interval {feasibility["m531_zero_false_negatives"]["wilson_95pct_interval"]} and exact one-sided upper bound {feasibility["m531_zero_false_negatives"]["exact_one_sided_95pct_upper"]:.4f}. Under the historical 2/1200 rate, approximately {next(row["records_for_95pct_chance_of_at_least_one"] for row in feasibility["detection_scenarios"] if abs(row["assumed_record_false_negative_rate"] - 2 / 1200) < 1e-12)} independent representative records are needed for a 95% chance of observing at least one event if that rate transfers. Targeted enrichment may improve discovery yield, but cannot certify population safety.

The independent targeted design freezes 300 unevaluated records split evenly between representative-random and risk-targeted strata. A fully paired design is forecast from the observed M5.3.1 per-record cost; larger 600- and 1,200-record options are documented rather than automatically authorized.

## Conclusions and limitations

- RQ1 remains pending human adjudication; disagreement is not error.
- RQ2 requires the frozen repeatability calls; one response per operator cannot estimate provider variability.
- RQ3 has a plausible false-negative-specific rule, but only two historical events make offline superiority inconclusive.
- RQ4 supports a bounded {config["request_count"]}-call repeatability experiment as the smallest direct variability study. False-negative prevalence needs substantially more representative evidence than this targeted repeatability sample.
- Economic value cannot be resolved without a value model for avoided semantic errors and the optimizer decision that additional evidence could change. The artifacts provide sensitivity inputs without fabricating that value.

The implementation is ready for explicit, scope-matched M5.3.2 live authorization, but the scientific questions are not resolved.

`M532_DEVELOPMENT_COMPLETE_PENDING_ADJUDICATION_AND_LIVE_VALIDATION`
"""


def _artifact_manifest(output: Path, source_hashes: dict[str, str]) -> dict[str, Any]:
    files = {}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "artifact_integrity_manifest.json":
            files[path.relative_to(output).as_posix()] = file_hash(path)
    manifest = {
        "schema_version": "m5.3.2-artifact-integrity-v1",
        "source_artifact_hashes": source_hashes,
        "generated_artifact_hashes": files,
        "generated_artifact_count": len(files),
    }
    manifest["manifest_fingerprint"] = canonical_hash(manifest)
    return manifest


def generate(output: Path, docs: Path | None = None) -> dict[str, Any]:
    docs = docs or ROOT / "docs"
    output.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    source_files = (
        M531_SESSION / "execution_events.jsonl",
        M531_SESSION / "frozen_experiment_config.json",
        M531_SESSION / "authorized_action_universe.json",
        M531_SESSION / "analysis" / "human_disagreement_review.csv",
    )
    source_hashes_before = {
        path.relative_to(ROOT).as_posix(): file_hash(path) for path in source_files
    }
    disagreements = reconstruct_disagreements()
    characteristics = disagreement_characteristics(disagreements)
    packages, templates, reveals = make_review_packages(disagreements)
    ledger = import_human_reviews(templates, disagreements)
    historical = historical_false_negatives()
    config, sample, universe, plan = build_repeatability_experiment()
    candidate_rows, candidate_summary = select_independent_targeted_candidates()
    targeted_config, targeted_universe, targeted_plan = build_targeted_validation_experiment()
    comparison_seed_rows = compare_false_negative_policies()
    comparison = _risk_comparison_summary(comparison_seed_rows)
    feasibility = feasibility_analysis()

    _write_json(output / "reconstructed_disagreement_records.json", disagreements)
    write_csv(output / "disagreement_characteristics.csv", characteristics)
    package_dir = output / "human_review_packages"
    for package in packages:
        _write_json(package_dir / f"{package['record_id'].replace(':', '__')}.json", package)
    _write_json(output / "human_review_operator_reveal.json", reveals)
    _write_json(
        output / "human_review_package_index.json",
        {
            "records": [row["record_id"] for row in packages],
            "package_count": len(packages),
            "blind_until_initial_judgment": True,
        },
    )
    _write_json(output / "human_review_decision_template.json", templates)
    _write_json(output / "human_review_decision_ledger.json", ledger)
    _write_json(output / "historical_false_negative_inventory.json", historical)
    _write_json(output / "frozen_repeatability_config.json", config)
    _write_json(
        output / "frozen_repeatability_action_universe.json", universe.model_dump(mode="json")
    )
    write_csv(
        output / "repeatability_sample_manifest.csv",
        [
            {
                "workload_id": row.workload_id,
                "dataset": row.dataset,
                "record_id": row.record_id,
                "text_sha256": row.text_sha256,
                "original_stratum": row.stratum,
                "repeatability_group": row.repeatability_group,
                "selection_score": row.selection_score,
            }
            for row in sample
        ],
    )
    write_csv(output / "frozen_repeatability_request_plan.csv", plan)
    _write_json(
        output / "repeatability_cost_forecast.json",
        {
            key: config[key]
            for key in (
                "selected_records",
                "request_count",
                "maximum_unique_requests",
                "maximum_http_attempts",
                "maximum_retries_per_request",
                "forecast_input_tokens",
                "forecast_output_tokens",
                "forecast_token_priced_cost_usd",
                "maximum_reserved_cost_usd",
                "default_hard_cost_usd",
                "configuration_fingerprint",
                "action_universe_fingerprint",
            )
        },
    )
    write_csv(output / "false_negative_policy_seed_results.csv", comparison_seed_rows)
    write_csv(output / "false_negative_acquisition_policy_comparison.csv", comparison)
    write_csv(output / "independent_candidate_selection_manifest.csv", candidate_rows)
    _write_json(output / "independent_candidate_selection_summary.json", candidate_summary)
    _write_json(output / "frozen_targeted_validation_config.json", targeted_config)
    _write_json(
        output / "frozen_targeted_validation_action_universe.json",
        targeted_universe.model_dump(mode="json"),
    )
    write_csv(output / "frozen_targeted_validation_request_plan.csv", targeted_plan)
    _write_json(
        output / "targeted_validation_cost_forecast.json",
        {
            key: targeted_config[key]
            for key in (
                "selected_records",
                "strata",
                "request_count",
                "maximum_unique_requests",
                "maximum_http_attempts",
                "maximum_retries_per_request",
                "forecast_input_tokens",
                "forecast_output_tokens",
                "forecast_token_priced_cost_usd",
                "maximum_reserved_cost_usd",
                "proposed_hard_cost_usd",
                "configuration_fingerprint",
                "action_universe_fingerprint",
            )
        },
    )
    _write_json(output / "sample_size_and_budget_feasibility.json", feasibility)
    limitations = {
        "human_reviews_completed": 0,
        "provider_repetitions_completed": 0,
        "historical_false_negative_events": len(historical),
        "m531_false_negative_events": 0,
        "limitations": [
            "separate Jev is not human ground truth",
            "all eight M5.3.1 cases await human adjudication",
            "one provider observation per frozen M5.3.1 action cannot measure repeatability",
            "two historical false negatives are insufficient to calibrate a risk model",
            "replay seeds are not independent provider observations",
            "targeted and representative samples are not exchangeable",
            "future cost values are token-priced forecasts, not provider invoices",
        ],
    }
    _write_json(output / "research_limitations.json", limitations)

    design = _experimental_design(config)
    review_guide = _review_guide()
    execution_guide = _execution_guide(config)
    report = _final_report(
        disagreements, characteristics, historical, config, comparison, feasibility
    )
    for path, content in (
        (docs / "milestone_5_3_2_experimental_design.md", design),
        (docs / "milestone_5_3_2_human_review_guide.md", review_guide),
        (docs / "milestone_5_3_2_execution_guide.md", execution_guide),
        (docs / "milestone_5_3_2_final_report.md", report),
    ):
        path.write_text(content, encoding="utf-8")

    source_hashes_after = {
        path.relative_to(ROOT).as_posix(): file_hash(path) for path in source_files
    }
    if source_hashes_after != source_hashes_before:
        raise RuntimeError("historical M5.3.1 evidence changed during M5.3.2 generation")
    manifest = _artifact_manifest(output, source_hashes_before)
    _write_json(output / "artifact_integrity_manifest.json", manifest)
    return {
        "status": "M532_DEVELOPMENT_COMPLETE_PENDING_ADJUDICATION_AND_LIVE_VALIDATION",
        "disagreement_records": len(disagreements),
        "human_reviews_completed": 0,
        "historical_false_negatives": len(historical),
        "repeatability_records": len(sample),
        "repeatability_requests": config["request_count"],
        "repeatability_forecast_cost_usd": config["forecast_token_priced_cost_usd"],
        "repeatability_hard_cost_usd": config["default_hard_cost_usd"],
        "configuration_fingerprint": config["configuration_fingerprint"],
        "action_universe_fingerprint": config["action_universe_fingerprint"],
        "independent_targeted_candidates": len(candidate_rows),
        "targeted_validation_requests": targeted_config["request_count"],
        "targeted_validation_forecast_cost_usd": targeted_config["forecast_token_priced_cost_usd"],
        "artifact_manifest_fingerprint": manifest["manifest_fingerprint"],
    }
