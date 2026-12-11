"""Generation, reconciliation, and verification of the M5.5-M5.6 consolidated evaluation.

Outputs go to a versioned directory through the staged, verified, immutable publication
protocol (``m541_publication``). Before publication the reconstructed numbers are reconciled
with independently published artifacts (M5.1 final audit, M5.3.3 v2 trial rows, M5.4.1 v2
disagreement evidence, M5.3.6 provisional comparisons, session ledgers); a mismatch stops
generation. Historical outputs are verified read-only and never modified.
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from semanticflow.optimizer import m556_evaluation as evaluation
from semanticflow.optimizer import m556_figures as figures
from semanticflow.optimizer.m531_protocol import file_hash
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m534_protocol import live_execution_disabled
from semanticflow.optimizer.m541_publication import (
    PreparedOutput,
    checkpoint,
    json_bytes,
    staged_generate,
    verify_published,
)

DEFAULT_OUTPUT = Path("results/milestone_5_5_6/consolidated_evaluation_v1")
SCHEMA_VERSION = "m5.5.6-artifact-integrity-v1"
IMPLEMENTATION_PATHS = tuple(
    Path(p)
    for p in (
        "src/semanticflow/optimizer/m556_evaluation.py",
        "src/semanticflow/optimizer/m556_figures.py",
        "src/semanticflow/optimizer/m556_report.py",
        "experiments/milestone_5_5_6/run_consolidated_evaluation.py",
        "src/semanticflow/optimizer/m51_final_audit.py",
        "src/semanticflow/optimizer/m51_selection_analysis.py",
        "src/semanticflow/optimizer/m51_stage_d_analysis.py",
        "src/semanticflow/optimizer/m53_evidence.py",
        "src/semanticflow/optimizer/m531_analysis.py",
        "src/semanticflow/optimizer/m533_stability.py",
        "src/semanticflow/optimizer/m536_evaluation.py",
        "src/semanticflow/optimizer/m536_adjudication.py",
        "src/semanticflow/optimizer/m541_evidence.py",
        "src/semanticflow/optimizer/m541_statistics.py",
        "src/semanticflow/optimizer/m541_publication.py",
    )
)
WATCHED = tuple(
    Path(p)
    for p in (
        "results/milestone_5/live_fusion_pilot_20261115_stage_b_approved",
        "results/milestone_5_1/stage_d_live_v3",
        "results/milestone_5_1/final_research_audit",
        "results/milestone_5_1/selection_stage_results/stage_d_execution_schedule.json",
        "results/milestone_5_1/selection_stage_results/frozen_physical_plan_catalog.json",
        "results/milestone_5_1/selection_stage_results/frozen_strategy_selections.json",
        "configs/milestone_5_1",
        "results/milestone_5_3_1/live_validation_session_01",
        "results/milestone_5_3_2/repeatability_session_01",
        "results/milestone_5_3_3/offline_analysis_v2",
        "results/milestone_5_3_4/offline_preparation_v3",
        "results/milestone_5_3_5/retrospective_diagnostic_v1",
        "results/milestone_5_3_6/provisional_adjudication_v1",
        "experiments/milestone_5_3_6/source_package",
        "experiments/milestone_5_3_6/evidence/SemanticFlow_M5.3.6_Coding_Input_Package.zip",
        "experiments/milestone_5_3_6/approvals/approval_events.jsonl",
        "results/milestone_5_4/offline_preparation_v2/policy_disagreement_evidence.json",
    )
)
# No human approval event has ever been recorded, so the approval log does not exist; its
# absence is recorded in the provenance manifest (an absent file cannot be hash-pinned).
OPTIONAL_ABSENT_SOURCES = (Path("experiments/milestone_5_3_6/approvals/approval_events.jsonl"),)
SESSION_MANIFESTS = (
    "results/milestone_5_3_1/live_validation_session_01",
    "results/milestone_5_3_2/repeatability_session_01",
)
EXPECTED_TABLES = (
    "stage_d_strategy_comparison",
    "stage_d_reordering_ablation",
    "stage_d_paired_cost_differences",
    "m5_fusion_pilot_operators",
    "policy_comparison",
    "policy_paired_differences",
    "verification_threshold_sensitivity",
    "repeatability_operator_variability",
    "repeatability_policy_consistency",
    "human_label_policy_correctness",
    "human_label_paired_comparisons",
)


SOURCE_LABELS = {
    evaluation.SOURCE_STAGE_D: "Stage D",
    evaluation.SOURCE_M531_REP: "M5.3.1 representative",
    evaluation.SOURCE_M531_ENR: "M5.3.1 enriched",
    evaluation.SOURCE_M532: "M5.3.2 targeted",
}


class ReconciliationError(RuntimeError):
    """A reconstructed value disagrees with an independently published artifact."""


def implementation_hashes() -> dict[str, str]:
    return {path.as_posix(): file_hash(ROOT / path) for path in IMPLEMENTATION_PATHS}


def source_hashes() -> dict[str, str]:
    output: dict[str, str] = {}
    for watched in WATCHED:
        path = ROOT / watched
        if path.is_file():
            output[watched.as_posix()] = file_hash(path)
        elif path.is_dir():
            for item in sorted(path.rglob("*")):
                if item.is_file() and "__pycache__" not in item.parts:
                    output[item.relative_to(ROOT).as_posix()] = file_hash(item)
        elif watched in OPTIONAL_ABSENT_SOURCES:
            continue
        else:
            raise FileNotFoundError(f"missing source {watched}")
    return output


def _csv(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO((ROOT / path).read_text("utf-8"), newline="")))


def _live_execution_is_disabled() -> bool:
    try:
        live_execution_disabled()
    except PermissionError:
        return True
    return False


# ---------------------------------------------------------------------------
# Historical integrity (read-only)
# ---------------------------------------------------------------------------


def verify_history() -> dict[str, Any]:
    from semanticflow.optimizer import m54_readiness

    closed = m54_readiness.verify_closed_outputs()
    sessions = {}
    for directory in SESSION_MANIFESTS:
        manifest = json.loads((ROOT / directory / "artifact_integrity_manifest.json").read_text())
        mismatches = sorted(
            name
            for name, entry in manifest["artifacts"].items()
            if file_hash(ROOT / directory / name) != entry["sha256"]
            or (ROOT / directory / name).stat().st_size != entry["bytes"]
        )
        sessions[directory] = {"artifacts": len(manifest["artifacts"]), "mismatches": mismatches}
    audit = ROOT / "results/milestone_5_1/final_research_audit"
    recorded = json.loads((audit / "artifact_integrity_manifest.json").read_text("utf-8"))
    audit_mismatches = sorted(
        name
        for name, digest in recorded["artifact_sha256"].items()
        if file_hash(audit / name) != digest
    )
    calibration = m54_readiness.verify(m54_readiness.DEFAULT_OUTPUT)["status"]
    result = {
        "m54_m541_and_m532_to_m536": closed,
        "m541_v2_manifest_fingerprint": closed["m541_v2"]["manifest_fingerprint"],
        "m542_calibration_preparation": calibration,
        "session_manifests": sessions,
        "m51_final_audit": {
            "artifacts": len(recorded["artifact_sha256"]),
            "mismatches": audit_mismatches,
        },
    }
    if audit_mismatches or calibration != "PASS" or any(s["mismatches"] for s in sessions.values()):
        raise ReconciliationError(f"historical artifacts changed: {result}")
    return result


# ---------------------------------------------------------------------------
# Reconciliation with independently published artifacts
# ---------------------------------------------------------------------------


def reconcile(result: Mapping[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    published = {
        row["workload_id"]: row
        for row in _csv(
            Path("results/milestone_5_1/final_research_audit/per_workload_verified.csv")
        )
    }
    stage_d = defaultdict(dict)
    for row in result["ablation"]["strategies"]:
        stage_d[row["workload_id"]][row["strategy"]] = row
    mismatches = []
    for workload, row in published.items():
        for strategy, prefix in (
            ("existing_adaptive", "adaptive"),
            ("full_multi_decision_batch", "full_batch"),
            ("frozen_selected_plan", "selected"),
        ):
            mine = stage_d[workload][strategy]
            if abs(mine["cost_usd"] - float(row[f"{prefix}_cost_usd"])) > 1e-12 or (
                mine["requests"] != int(float(row[f"{prefix}_requests"]))
                or mine["input_tokens"] != int(float(row[f"{prefix}_input_tokens"]))
            ):
                mismatches.append(f"{workload}/{strategy}")
    checks["m51_final_audit_per_workload_costs_requests_tokens"] = {
        "workloads": len(published),
        "mismatches": mismatches,
    }

    evidence = json.loads(
        (
            ROOT / "results/milestone_5_4/offline_preparation_v2/policy_disagreement_evidence.json"
        ).read_text("utf-8")
    )
    v2 = evidence["m51_stage_d_replay"]["policies"]
    mine = {
        row["policy"]: row["record_query_discordance_vs_separate"]["count"]
        for row in result["policy_summaries"]
        if row["source"] == evaluation.SOURCE_STAGE_D and row["scope"] == "ALL"
    }
    checks["m541_v2_stage_d_policy_discordance"] = {
        "published": {
            p: v["records_with_any_query_decision_differing_from_separate"] for p, v in v2.items()
        },
        "reconstructed": mine,
        "mismatches": sorted(
            p
            for p, v in v2.items()
            if mine.get(p) != v["records_with_any_query_decision_differing_from_separate"]
        ),
    }

    trial_rows = _csv(Path("results/milestone_5_3_3/offline_analysis_v2/primary_trial_results.csv"))
    replayed = {
        (r["record_id"], int(r["repetition"]), r["policy"]): r
        for r in result["policy_rows"]["m532"]
    }
    bad = []
    for row in trial_rows:
        key = (row["record_id"], int(row["repetition"]), row["policy"])
        mine = replayed.get(key)
        if (
            mine is None
            or not mine["available"]
            or abs(mine["cost_usd"] - float(row["cost_usd"])) > 1e-15
            or str(mine["final_query"]) != row["final_query"]
            or mine["physical_requests"] != int(row["physical_requests"])
        ):
            bad.append(key)
    checks["m533_v2_primary_trial_rows"] = {"rows": len(trial_rows), "mismatches": bad[:10]}

    coverage = result["m531_coverage"]
    ledger = _csv(
        Path("results/milestone_5_3_1/live_validation_session_01/per_request_execution_records.csv")
    )
    ledger_cost = sum(float(row["token_priced_cost_usd"]) for row in ledger)
    checks["m531_session_ledger"] = {
        "requests": coverage["completed_requests"],
        "ledger_rows": len(ledger),
        "session_token_priced_cost_usd": coverage["token_priced_cost_usd"],
        "ledger_token_priced_cost_usd": ledger_cost,
        "fully_paired_records": coverage["fully_paired_records"],
        "mismatches": []
        if coverage["fully_paired_records"] == 300
        and len(ledger) == coverage["completed_requests"]
        and abs(ledger_cost - coverage["token_priced_cost_usd"]) < 1e-12
        else ["ledger"],
    }
    fusion = result["fusion"]
    checks["m5_fusion_session"] = {
        "requests_reconstructed": fusion["requests_reconstructed"],
        "http_attempts_recorded": fusion["http_attempts_recorded"],
        "mismatches": []
        if fusion["requests_reconstructed"] == fusion["http_attempts_recorded"]
        else ["requests"],
    }

    m536 = {
        (row["scenario"], row["source"], row["policy"]): row
        for row in _csv(
            Path("results/milestone_5_3_6/provisional_adjudication_v1/policy_comparison.csv")
        )
    }
    human_bad = []
    for row in result["human"]["policy_rows"]:
        key = (row["scenario"], row["source"], row["policy"])
        if key not in m536:
            continue
        if (
            int(m536[key]["correct_observations"]) != row["correct_observations"]
            or int(m536[key]["scored_dependent_observations"])
            != row["scored_dependent_observations"]
        ):
            human_bad.append(key)
    checks["m536_provisional_policy_comparison"] = {
        "rows_compared": sum(
            (r["scenario"], r["source"], r["policy"]) in m536
            for r in result["human"]["policy_rows"]
        ),
        "mismatches": human_bad,
    }
    failed = sorted(name for name, check in checks.items() if check["mismatches"])
    if failed:
        raise ReconciliationError(f"reconstruction disagrees with published artifacts: {failed}")
    return {"status": "PASS", "checks": checks}


# ---------------------------------------------------------------------------
# Tables, headline results, figures
# ---------------------------------------------------------------------------


def _short(workload: str) -> str:
    return workload.removeprefix("m51_").replace("_", " ")


def tables(result: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    return {
        "stage_d_strategy_comparison": result["ablation"]["strategies"],
        "stage_d_reordering_ablation": result["ablation"]["orders"],
        "stage_d_paired_cost_differences": result["ablation"]["comparisons"],
        "m5_fusion_pilot_operators": result["fusion"]["operators"],
        "policy_comparison": result["policy_summaries"],
        "policy_paired_differences": result["policy_comparisons"],
        "verification_threshold_sensitivity": result["sensitivity"],
        "repeatability_operator_variability": result["repeatability"]["operator_rows"],
        "repeatability_policy_consistency": result["repeatability"]["policy_consistency"],
        "human_label_policy_correctness": result["human"]["policy_rows"],
        "human_label_paired_comparisons": result["human"]["paired_rows"],
    }


def _summary(result: Mapping[str, Any], source: str, policy: str, scope: str = "ALL") -> dict:
    return next(
        row
        for row in result["policy_summaries"]
        if row["source"] == source and row["policy"] == policy and row["scope"] == scope
    )


def _comparison(
    result: Mapping[str, Any], source: str, left: str, right: str, metric: str, scope: str = "ALL"
) -> dict:
    return next(
        row
        for row in result["policy_comparisons"]
        if row["source"] == source
        and row["scope"] == scope
        and row["metric"] == metric
        and row["comparison"] == f"{right} - {left}"
    )


def headline(result: Mapping[str, Any]) -> dict[str, Any]:
    strategies = result["ablation"]["strategies"]

    def total(name: str, field: str) -> float:
        return sum(r[field] for r in strategies if r["strategy"] == name)

    adaptive = total("existing_adaptive", "cost_usd")
    stage_d = {
        "workloads": len(result["ablation"]["workloads"]),
        "records_per_workload": 400,
        "existing_adaptive_cost_usd": adaptive,
        "full_batch_cost_usd": total("full_multi_decision_batch", "cost_usd"),
        "full_batch_cost_change": total("full_multi_decision_batch", "cost_usd") / adaptive - 1,
        "frozen_selected_cost_change": total("frozen_selected_plan", "cost_usd") / adaptive - 1,
        "best_separate_order_cost_change_post_hoc": total("best_separate_order", "cost_usd")
        / adaptive
        - 1,
        "full_batch_request_change": total("full_multi_decision_batch", "requests")
        / total("existing_adaptive", "requests")
        - 1,
        "full_batch_input_token_change": total("full_multi_decision_batch", "input_tokens")
        / total("existing_adaptive", "input_tokens")
        - 1,
        "full_batch_cheaper_workloads": sum(
            r["cost_change_vs_existing_adaptive"] < 0
            for r in strategies
            if r["strategy"] == "full_multi_decision_batch"
        ),
        "full_batch_query_discordant_records": sum(
            r["query_decisions_differing_from_separate"]
            for r in strategies
            if r["strategy"] == "full_multi_decision_batch"
        ),
        "frozen_order_is_cheapest": sum(
            w["frozen_order_rank"] == 1 for w in result["ablation"]["workloads"].values()
        ),
    }
    policies = {}
    for source in (
        evaluation.SOURCE_STAGE_D,
        evaluation.SOURCE_M531_REP,
        evaluation.SOURCE_M531_ENR,
        evaluation.SOURCE_M532,
    ):
        policies[source] = {}
        for policy in evaluation.POLICIES:
            row = _summary(result, source, policy)
            entry = {
                "records": row["records"],
                "records_complete": row["records_complete"],
                "mean_cost_usd_per_record": row["mean_cost_usd_per_record"],
                "mean_requests_per_trial": row["mean_requests_per_trial"],
                "record_query_discordance_vs_separate": row["record_query_discordance_vs_separate"],
                "verification_rate": row["verification_rate"],
            }
            if policy != "always_separate":
                for metric in ("cost_usd", "physical_requests", "input_tokens"):
                    c = _comparison(result, source, "always_separate", policy, metric)
                    entry[f"{metric}_change_vs_separate"] = c["relative_change"]
                    entry[f"{metric}_change_vs_separate_95ci"] = c["relative_change_95ci"]
            policies[source][policy] = entry
    return {
        "stage_d_physical_plans": stage_d,
        "verification_policies": policies,
        "repeatability": result["repeatability"]["operator_summary"],
        "human_labels": {
            "approved_ground_truth_labels": result["human"]["approved_ground_truth_labels"],
            "reviewer_raw_agreement": result["human"]["reviewer_agreement"]["raw_agreement"],
            "reviewer_kappa_five_category": result["human"]["reviewer_agreement"][
                "cohens_kappa_five_category"
            ],
            "robustness_verdicts": {
                name: value.get("verdict")
                for name, value in result["human"]["robustness"]["conclusions"].items()
            },
        },
        "m5_fusion_pilot": {
            "requests": result["fusion"]["requests_reconstructed"],
            "cost_usd": result["fusion"]["cost_usd"],
        },
    }


def _pct(value: float | None) -> float | None:
    return None if value is None else 100 * value


def build_figures(result: Mapping[str, Any]) -> dict[str, tuple[bytes, list[dict[str, Any]]]]:
    output: dict[str, tuple[bytes, list[dict[str, Any]]]] = {}
    strategies = result["ablation"]["strategies"]
    workloads = list(result["ablation"]["workloads"])
    by = defaultdict(dict)
    for row in strategies:
        by[row["workload_id"]][row["strategy"]] = row

    def change(workload: str, strategy: str) -> float | None:
        row = by[workload].get(strategy)
        return None if row is None else 100 * row["cost_change_vs_existing_adaptive"]

    names = [
        ("Full multi-decision batch", "full_multi_decision_batch"),
        ("Best measured hybrid (post hoc)", "best_measured_hybrid"),
        ("Best separate order (post hoc)", "best_separate_order"),
        ("Worst separate order", "worst_separate_order"),
    ]
    data = [{"workload_id": w, **{key: change(w, key) for _, key in names}} for w in workloads]
    output["fig01_stage_d_cost_by_strategy"] = (
        figures.grouped_bars(
            "Execution cost by strategy, M5.1 Stage D held-out records",
            "Token-priced cost change versus the frozen existing-adaptive separate plan; "
            "400 records per workload, one execution",
            [_short(w) for w in workloads],
            [(label, [change(w, key) for w in workloads]) for label, key in names],
            axis_label="Cost change versus existing adaptive (%)",
            suffix="%",
        ),
        data,
    )
    policy_labels = [p for p in evaluation.POLICIES if p != "always_separate"]
    rows = []
    for policy in policy_labels:
        row = {"policy": policy}
        for metric in ("physical_requests", "input_tokens", "cost_usd"):
            row[metric] = _pct(
                _comparison(result, evaluation.SOURCE_STAGE_D, "always_separate", policy, metric)[
                    "relative_change"
                ]
            )
        rows.append(row)
    output["fig02_policy_request_token_cost_change"] = (
        figures.grouped_bars(
            "Request, token, and cost change of verification policies",
            "Versus always-separate (short-circuit) on 1,200 Stage D records; paired, record-level",
            policy_labels,
            [
                ("Physical requests", [r["physical_requests"] for r in rows]),
                ("Input tokens", [r["input_tokens"] for r in rows]),
                ("Token-priced cost", [r["cost_usd"] for r in rows]),
            ],
            axis_label="Change versus always-separate (%)",
            suffix="%",
        ),
        rows,
    )
    points, point_rows = [], []
    for group, source in enumerate((evaluation.SOURCE_STAGE_D,)):
        for policy in evaluation.POLICIES:
            s = _summary(result, source, policy)
            cost = (
                0.0
                if policy == "always_separate"
                else _comparison(result, source, "always_separate", policy, "cost_usd")[
                    "relative_change"
                ]
            )
            d = s["record_query_discordance_vs_separate"]
            points.append(
                figures.Point(
                    policy,
                    100 * cost,
                    100 * d["rate"],
                    100 * d["exact_95ci"][0],
                    100 * d["exact_95ci"][1],
                    group,
                )
            )
            point_rows.append(
                {
                    "source": source,
                    "policy": policy,
                    "cost_change_vs_separate_pct": 100 * cost,
                    "query_discordance_pct": 100 * d["rate"],
                    "discordance_95ci_pct": [100 * v for v in d["exact_95ci"]],
                }
            )
    output["fig03_cost_vs_decision_disagreement"] = (
        figures.scatter(
            "Cost versus query-decision disagreement with always-separate",
            "Stage D, 1,200 records. Disagreement is consistency with separate Jev, not "
            "semantic error; whiskers are exact 95% intervals",
            points,
            x_label="Cost change versus always-separate (%)",
            y_label="Records (%)",
            groups=["Stage D held-out (n=1,200 records)"],
            x_suffix="%",
            y_suffix="%",
        ),
        point_rows,
    )
    repeat = result["repeatability"]
    intervals, interval_rows = [], []
    for kind, label in (
        ("batch", "Multi-decision batch operator"),
        ("separate", "Single-predicate operator"),
    ):
        s = repeat["operator_summary"][kind]
        ci = s["record_cluster_95ci"]
        intervals.append(figures.Interval(label, 100 * s["rate"], 100 * ci[0], 100 * ci[1], 0))
        interval_rows.append(
            {"unit": label, "rate_pct": 100 * s["rate"], "ci_pct": [100 * v for v in ci]}
        )
    for row in repeat["policy_consistency"]:
        p = row["records_with_query_decision_varying_across_repetitions"]
        intervals.append(
            figures.Interval(
                f"Policy {row['policy']} (query)",
                100 * p["rate"],
                100 * p["exact_95ci"][0],
                100 * p["exact_95ci"][1],
                1,
            )
        )
        interval_rows.append(
            {
                "unit": row["policy"],
                "rate_pct": 100 * p["rate"],
                "ci_pct": [100 * v for v in p["exact_95ci"]],
            }
        )
    output["fig04_repeatability"] = (
        figures.interval_plot(
            "Decision variability across three repeated executions (M5.3.2)",
            "32 diagnostically selected records; share of record-predicate pairs (operators) "
            "or records (policies) whose decision changed",
            intervals,
            axis_label="Decision changed across repetitions (%)",
            suffix="%",
            groups=["Operator, predicate decisions", "Policy, query decisions"],
        ),
        interval_rows,
    )
    policy_workloads = sorted({r["workload_id"] for r in result["policy_rows"]["stage_d"]})
    series, rows = [], []
    for policy in evaluation.POLICIES:
        values = [
            1e6 * _summary(result, evaluation.SOURCE_STAGE_D, policy, w)["mean_cost_usd_per_record"]
            for w in policy_workloads
        ]
        series.append((policy, values))
        rows += [
            {"workload_id": w, "policy": policy, "mean_cost_micro_usd": v}
            for w, v in zip(policy_workloads, values, strict=True)
        ]
    output["fig05_workload_policy_cost"] = (
        figures.grouped_bars(
            "Workload-specific cost of verification policies",
            "Mean token-priced cost per record (micro-USD), Stage D, 400 records per workload",
            [_short(w) for w in policy_workloads],
            series,
            axis_label="Mean cost per record (micro-USD)",
        ),
        rows,
    )
    intervals, rows = [], []
    sources = (
        evaluation.SOURCE_STAGE_D,
        evaluation.SOURCE_M531_REP,
        evaluation.SOURCE_M531_ENR,
        evaluation.SOURCE_M532,
    )
    for group, source in enumerate(sources):
        for policy in policy_labels:
            c = _comparison(result, source, "always_separate", policy, "cost_usd")
            ci = c["relative_change_95ci"]
            intervals.append(
                figures.Interval(
                    f"{policy} | {SOURCE_LABELS[source]}",
                    100 * c["relative_change"],
                    100 * ci[0],
                    100 * ci[1],
                    group,
                )
            )
            rows.append(
                {
                    "source": source,
                    "policy": policy,
                    "cost_change_pct": 100 * c["relative_change"],
                    "ci_pct": [100 * v for v in ci],
                    "records": c["records"],
                }
            )
    output["fig06_verification_policy_paired_cost"] = (
        figures.interval_plot(
            "Paired cost change versus always-separate, by evidence source",
            "Record-level paired bootstrap 95% intervals (2,000 resamples); repetitions "
            "averaged within record",
            intervals,
            axis_label="Cost change versus always-separate (%)",
            suffix="%",
            groups=[
                "Stage D held-out",
                "M5.3.1 representative",
                "M5.3.1 enriched (diagnostic)",
                "M5.3.2 targeted (diagnostic)",
            ],
        ),
        rows,
    )
    ranges, rows = [], []
    orders = defaultdict(list)
    for row in result["ablation"]["orders"]:
        orders[row["workload_id"]].append(100 * row["cost_change_vs_frozen_order"])
    for w in workloads:
        ranges.append(
            figures.Range(
                _short(w),
                min(orders[w]),
                max(orders[w]),
                (
                    ("Frozen order", 0.0),
                    ("Full batch", change(w, "full_multi_decision_batch")),
                    ("Best measured hybrid", change(w, "best_measured_hybrid")),
                ),
            )
        )
        rows.append(
            {
                "workload_id": w,
                "order_min_pct": min(orders[w]),
                "order_max_pct": max(orders[w]),
                "orders": len(orders[w]),
                "full_batch_pct": change(w, "full_multi_decision_batch"),
                "best_hybrid_pct": change(w, "best_measured_hybrid"),
            }
        )
    output["fig07_reordering_fusion_ablation"] = (
        figures.range_plot(
            "Reordering and fusion ablation, Stage D",
            "Range over every separate predicate order (identical decisions) versus the "
            "frozen order; markers show fused alternatives",
            ranges,
            axis_label="Cost change versus frozen separate order (%)",
            range_name="All separate orders",
            marker_names=["Frozen order", "Full batch", "Best measured hybrid"],
            suffix="%",
        ),
        rows,
    )
    human = [r for r in result["human"]["paired_rows"] if r["left_policy"] == "always_batch"]
    source = max({r["source"] for r in human}, key=lambda s: sum(r["source"] == s for r in human))
    scenarios = list(dict.fromkeys(r["scenario"] for r in human if r["source"] == source))
    right = list(dict.fromkeys(r["right_policy"] for r in human if r["source"] == source))
    index = {(r["scenario"], r["right_policy"]): r for r in human if r["source"] == source}
    rows = [
        {
            "scenario": s,
            "policy": p,
            "net_correct_observation_change_vs_batch": index[(s, p)][
                "net_correct_observation_change"
            ],
        }
        for s in scenarios
        for p in right
        if (s, p) in index
    ]
    output["fig08_human_label_sensitivity"] = (
        figures.grouped_bars(
            "Policy correctness change versus always-batch under each label interpretation",
            f"Net correct dependent observations, {source}; provisional and "
            "independent-reviewer labels, none approved",
            scenarios,
            [
                (
                    p,
                    [
                        index[(s, p)]["net_correct_observation_change"] if (s, p) in index else None
                        for s in scenarios
                    ],
                )
                for p in right
            ],
            axis_label="Net correct observations versus always-batch",
        ),
        rows,
    )
    intervals, rows = [], []
    for c in result["ablation"]["comparisons"]:
        if c["comparison"].startswith("full_multi_decision_batch"):
            ci = c["relative_change_95ci"]
            intervals.append(
                figures.Interval(
                    f"Full batch | {_short(c['workload_id'])}",
                    100 * c["relative_change"],
                    100 * ci[0],
                    100 * ci[1],
                    0,
                )
            )
            rows.append(
                {
                    "comparison": "full batch vs existing adaptive",
                    "workload_id": c["workload_id"],
                    "change_pct": 100 * c["relative_change"],
                    "ci_pct": [100 * v for v in ci],
                }
            )
    for w in policy_workloads:
        c = _comparison(
            result, evaluation.SOURCE_STAGE_D, "always_separate", "cost_risk_aware", "cost_usd", w
        )
        ci = c["relative_change_95ci"]
        intervals.append(
            figures.Interval(
                f"Cost-risk-aware | {_short(w)}",
                100 * c["relative_change"],
                100 * ci[0],
                100 * ci[1],
                1,
            )
        )
        rows.append(
            {
                "comparison": "cost_risk_aware vs always_separate",
                "workload_id": w,
                "change_pct": 100 * c["relative_change"],
                "ci_pct": [100 * v for v in ci],
            }
        )
    output["fig09_statistical_uncertainty"] = (
        figures.interval_plot(
            "Statistical uncertainty of the main cost comparisons (Stage D)",
            "Relative cost change with paired record-bootstrap 95% intervals; one execution "
            "per record",
            intervals,
            axis_label="Cost change (%)",
            suffix="%",
            groups=["Full batch vs existing adaptive", "Cost-risk-aware vs always-separate"],
        ),
        rows,
    )
    return output


# ---------------------------------------------------------------------------
# Coverage, provenance, reproducibility
# ---------------------------------------------------------------------------


def coverage_and_limitations(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "m5.5.6-coverage-limitations-v1",
        "evidence_inventory": [
            {
                "experiment": "M5 Stage B fusion pilot",
                "reconstructed": True,
                "design": "pilot, 40 records per dataset (10 for multi-decision operators)",
                "supports": ["conjunctive-binary fusion vs separate", "multi-decision vs separate"],
            },
            {
                "experiment": "M5.1 Stage B batching pilot and selection stage",
                "reconstructed": False,
                "reason": "superseded by the independent Stage D held-out matrix; selection data "
                "chose the frozen plans and are not reused as evaluation evidence",
            },
            {
                "experiment": "M5.1 Stage D held-out matrix",
                "reconstructed": True,
                "design": "representative, 9 workloads, 400 records per dataset, one execution",
                "supports": [
                    "reordering (all separate orders)",
                    "full multi-decision batching",
                    "selective-first hybrids where measured (6 workloads)",
                    "frozen verification policies on 3 workloads",
                ],
            },
            {
                "experiment": "M5.2-M5.2.3 adaptive profiling and acquisition pilots",
                "reconstructed": False,
                "reason": "evaluate evidence-acquisition policies, not execution strategies on "
                "matched records; not comparable",
            },
            {
                "experiment": "M5.3.1 fresh paired validation",
                "reconstructed": True,
                "design": "150 representative-random + 150 lexically enriched records, one "
                "execution, every operator observed",
            },
            {
                "experiment": "M5.3.2 repeatability session",
                "reconstructed": True,
                "design": "32 diagnostically selected records x 3 repetitions",
            },
            {
                "experiment": "M5.3.3 frozen verification policies",
                "reconstructed": True,
                "design": "replayed offline; frozen development profile never refit",
                "profile_fingerprint": result["profile_fingerprint"],
            },
            {
                "experiment": "M5.3.5/M5.3.6 human review",
                "reconstructed": True,
                "design": "16 diagnostically selected M5.3.2 records, 40 predicate items, two "
                "independent reviewers plus provisional adjudication; 0 approved labels",
            },
            {
                "experiment": "M5.4-M5.4.2 prospective preparation",
                "reconstructed": False,
                "reason": "no executions; preparation only",
            },
        ],
        "unsupported_or_partial_comparisons": [
            "Latency: recorded for Stage D, M5.3.1, and the M5 pilot only (sequential sum of "
            "request latencies, not wall-clock under concurrency); not available in the "
            "M5.3.2 replay inputs.",
            "Selective-first hybrids were measured in 6 of 9 Stage D workloads only.",
            "Verification policies apply to the three M5.3 workloads only.",
            "Reordering never changes decisions here because orders share identical "
            "single-predicate observations; real re-execution could differ.",
            "Semantic correctness: no approved human ground truth exists; human-label results "
            "cover 16 diagnostically selected records and are provisional.",
            "Repetition variability is measured on 32 targeted records; Stage D and M5.3.1 have "
            "one execution per record.",
            "Cross-session comparisons (Stage D vs M5.3.1 vs M5.3.2) can include provider drift.",
            "Sensitivity variants are non-frozen offline replays; reservations come from the "
            "frozen M5.3.2 profile, so some verifications are unavailable, never imputed.",
        ],
        "limitations": [
            "Agreement with always-separate measures consistency with a reference, not "
            "semantic correctness.",
            "Costs are token-priced proxies ($0.042 per million input tokens, $0 output).",
            "Post-hoc oracles (best order, best hybrid) are chosen on held-out data and are not "
            "deployable results.",
            "Workload-stratified designs are not weighted to real traffic.",
            "Stage D records were used in development of later policies (exposed); M5.3.1 is "
            "the only fresh replication of the policy comparison.",
            "Intervals are nominal, unadjusted for multiple comparisons; secondary comparisons "
            "share records and operators.",
        ],
    }


REPRODUCIBILITY = """# Reproducing the M5.5-M5.6 consolidated evaluation

```bash
python experiments/milestone_5_5_6/run_consolidated_evaluation.py               # generate
python experiments/milestone_5_5_6/run_consolidated_evaluation.py --verify-only # verify
```

- Offline only: no provider requests, no credentials, no new observations.
- Inputs are persisted evidence pinned in `source_provenance_manifest.json`; generation
  stops if any input changes during the run or if a reconstructed value disagrees with an
  independently published artifact (`reconciliation` in the same file).
- Deterministic: record-level bootstrap streams are seeded from the base seed and the
  comparison label (SHA-256); figures and tables are byte-stable. Regenerating into a new
  directory reproduces every file byte for byte.
- Published outputs are immutable: regenerating identical content keeps the published
  directory; different content is refused (staged-verify-publish-v1).
"""


def prepare() -> PreparedOutput:
    if not _live_execution_is_disabled():
        raise RuntimeError("live execution must remain disabled")
    implementation = implementation_hashes()
    checkpoint("source_loading")
    history = verify_history()
    checkpoint("statistical_analysis")
    result = evaluation.run_evaluation()
    reconciliation = reconcile(result)
    files: dict[str, bytes] = {}
    for name, rows in tables(result).items():
        files[f"tables/{name}.csv"] = evaluation.csv_text(rows).encode("utf-8")
    for name, (svg, rows) in build_figures(result).items():
        files[f"figures/{name}.svg"] = svg
        files[f"figure_data/{name}.csv"] = evaluation.csv_text(rows).encode("utf-8")
    summary = headline(result)
    files["consolidated_results.json"] = json_bytes(
        {
            "schema_version": evaluation.SCHEMA_VERSION,
            "experiment_id": evaluation.EXPERIMENT_ID,
            "headline": summary,
            "stage_d_workloads": result["ablation"]["workloads"],
            "m5_fusion_pilot": {k: v for k, v in result["fusion"].items() if k != "operators"},
            "repeatability": {
                k: v for k, v in result["repeatability"].items() if k != "operator_rows"
            },
            "human_label_diagnostics": {
                k: v for k, v in result["human"].items() if k not in {"policy_rows", "paired_rows"}
            },
            "interpretation": {
                "agreement_with_separate": "consistency with a reference, not correctness",
                "human_labels": "diagnostic and provisional; never ground truth",
            },
        }
    )
    files["statistical_summary.json"] = json_bytes(
        {
            "schema_version": "m5.5.6-statistical-summary-v1",
            "unit_of_analysis": "record; repetitions are averaged within a record",
            "bootstrap": {
                "seed": evaluation.BOOTSTRAP_SEED,
                "iterations": evaluation.BOOTSTRAP_ITERATIONS,
                "interval": "percentile 95%, paired record resampling",
                "relative_change": "ratio of sums minus 1, paired resampling",
            },
            "proportions": "exact Clopper-Pearson 95% two-sided intervals",
            "tail_risk": "empirical CVaR at 90% of per-record cost (m533_stability)",
            "sensitivity_grid": {
                "margins": list(evaluation.MARGIN_GRID),
                "verification_caps": list(evaluation.VERIFICATION_CAP_GRID),
            },
            "stage_d_paired_cost_differences": result["ablation"]["comparisons"],
            "policy_paired_differences": result["policy_comparisons"],
            "multiplicity": "unadjusted; secondary comparisons are dependent",
        }
    )
    files["coverage_and_limitations.json"] = json_bytes(coverage_and_limitations(result))
    files["source_provenance_manifest.json"] = json_bytes(
        {
            "schema_version": "m5.5.6-source-provenance-v1",
            "sources_pinned_by_integrity_manifest": "artifact_integrity_manifest.json "
            "source_artifact_sha256",
            "loaders_reused": [
                "m51_stage_d_analysis.normalize_stage_d_session",
                "m51_selection_analysis.replay_plan",
                "m541_evidence.stage_d_trials / frozen_replay_inputs",
                "m531_analysis.load_fresh_evidence",
                "m533_stability.replay_trial",
                "m536_evaluation.run_analysis",
            ],
            "historical_integrity": history,
            "reconciliation": reconciliation,
            "counts": result["counts"],
            "m531_session": result["m531_coverage"],
            "frozen_profile_fingerprint": result["profile_fingerprint"],
            "absent_optional_sources": {
                path.as_posix(): "absent at generation: no human approval event recorded"
                for path in OPTIONAL_ABSENT_SOURCES
                if not (ROOT / path).exists()
            },
            "policies_frozen_unmodified": [p for p in evaluation.POLICIES],
        }
    )
    files["REPRODUCIBILITY.md"] = REPRODUCIBILITY.encode("utf-8")
    return PreparedOutput(
        files=files,
        manifest_fields={
            "experiment_id": evaluation.EXPERIMENT_ID,
            "schema_version": SCHEMA_VERSION,
            "configuration": {
                "bootstrap_seed": evaluation.BOOTSTRAP_SEED,
                "bootstrap_iterations": evaluation.BOOTSTRAP_ITERATIONS,
                "margin_grid": list(evaluation.MARGIN_GRID),
                "verification_cap_grid": list(evaluation.VERIFICATION_CAP_GRID),
                "policies": list(evaluation.POLICIES),
            },
            "implementation_sha256": implementation,
            "provider_requests_made": 0,
            "live_execution_enabled": False,
            "human_labels_created_or_approved": 0,
            "frozen_policies_modified": False,
            "historical_artifacts_modified": False,
        },
        summary={
            "headline_stage_d": summary["stage_d_physical_plans"],
            "reconciliation": reconciliation["status"],
        },
    )


EXPECTED_ARTIFACTS = frozenset(
    {
        "consolidated_results.json",
        "statistical_summary.json",
        "coverage_and_limitations.json",
        "source_provenance_manifest.json",
        "REPRODUCIBILITY.md",
        *(f"tables/{name}.csv" for name in EXPECTED_TABLES),
        *(
            f"{folder}/fig{index:02d}_{name}.{suffix}"
            for index, name in enumerate(
                (
                    "stage_d_cost_by_strategy",
                    "policy_request_token_cost_change",
                    "cost_vs_decision_disagreement",
                    "repeatability",
                    "workload_policy_cost",
                    "verification_policy_paired_cost",
                    "reordering_fusion_ablation",
                    "human_label_sensitivity",
                    "statistical_uncertainty",
                ),
                start=1,
            )
            for folder, suffix in (("figures", "svg"), ("figure_data", "csv"))
        ),
    }
)


def _resolve(output: Path | str) -> Path:
    path = Path(output)
    return path if path.is_absolute() else ROOT / path


def generate(output: Path | str = DEFAULT_OUTPUT, *, prepare_function=prepare) -> dict[str, Any]:
    final = _resolve(output)
    for protected in WATCHED:
        if final.resolve() == (ROOT / protected).resolve():
            raise ValueError(f"refusing to write into historical evidence {protected}")
    return staged_generate(
        final,
        prepare_function,
        repository_root=ROOT,
        source_hashes=source_hashes,
        implementation_hashes=implementation_hashes,
    )


def verify(output: Path | str = DEFAULT_OUTPUT) -> dict[str, Any]:
    final = _resolve(output)
    result = verify_published(final, ROOT)
    if result["status"] != "PASS":
        return result
    manifest = json.loads((final / "artifact_integrity_manifest.json").read_text("utf-8"))
    checks = {
        "experiment_id": manifest.get("experiment_id") == evaluation.EXPERIMENT_ID,
        "expected_artifacts": set(manifest["generated_artifact_sha256"]) == EXPECTED_ARTIFACTS,
        "no_provider_requests": manifest.get("provider_requests_made") == 0,
    }
    return {**result, "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}


def table_rows(output: Path | str, name: str) -> list[dict[str, str]]:
    return list(
        csv.DictReader(
            io.StringIO((_resolve(output) / "tables" / f"{name}.csv").read_text("utf-8"))
        )
    )


__all__ = ["DEFAULT_OUTPUT", "EXPECTED_ARTIFACTS", "generate", "prepare", "table_rows", "verify"]
