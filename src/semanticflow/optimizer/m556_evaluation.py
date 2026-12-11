"""M5.5-M5.6 consolidated offline evaluation of SemanticFlow execution strategies.

Every number here is recomputed from persisted provider evidence through the project's
existing trusted loaders; no summary value is copied from an earlier report, no provider is
called, and no observation is synthesized. Evidence sources:

* **M5 Stage B fusion pilot** (40 records per dataset): separate reference versus
  conjunctive-binary and named multi-decision fused operators on matched records.
* **M5.1 Stage D** (9 workloads, 400 held-out records per dataset, one execution): every
  measured physical plan (separate orders, full multi-decision batch, selective-first
  hybrids) replayed with ``m51_selection_analysis.replay_plan``. Because every record has
  every single-predicate observation, *all* separate predicate orders are replayable.
* **Frozen M5.3.3 verification policies** replayed with ``m533_stability.replay_trial`` on
  (a) Stage D's three policy workloads (1,200 records), (b) the fresh, fully paired M5.3.1
  session (150 representative-random and 150 lexically enriched records, analysed
  separately), and (c) the M5.3.2 repeatability session (32 diagnostically selected records,
  three repetitions; repetitions are averaged within a record, never treated as records).
* **Human-review diagnostics** (M5.3.5/M5.3.6) recomputed in memory with
  ``m536_evaluation.run_analysis`` from the validated review package. Reviewer 1, Reviewer
  2, and provisional adjudicated labels stay separate; none is approved ground truth.

Agreement with always-separate is a *consistency* measure, not semantic correctness.
Costs are token-priced proxies ($0.042 per million input tokens, $0 output), not invoices.
"""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from semanticflow.optimizer.m51_experiment import load_yaml
from semanticflow.optimizer.m51_final_audit import (
    CATALOG_PATH,
    M5_SESSION,
    SCHEDULE_PATH,
    SELECTIONS_PATH,
    STAGE_D_SESSION,
    WORKLOADS_PATH,
    _records_by_dataset,
    _strategy_map,
)
from semanticflow.optimizer.m51_selection_analysis import INPUT_PRICE, _plan_kind, replay_plan
from semanticflow.optimizer.m51_stage_d_analysis import normalize_stage_d_session
from semanticflow.optimizer.m531_protocol import canonical_hash
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m533_stability import (
    ActionObservation,
    PolicySpec,
    ReplayTrial,
    UnavailableCounterfactualError,
    empirical_cvar,
    frozen_policy_specs,
    replay_trial,
)
from semanticflow.optimizer.m541_evidence import (
    frozen_replay_inputs,
    stage_d_trials,
    verify_stage_d_pins,
)
from semanticflow.optimizer.m541_statistics import clopper_pearson_lower, clopper_pearson_upper

EXPERIMENT_ID = "semanticflow-m5.5-m5.6-consolidated-evaluation-v1"
SCHEMA_VERSION = "m5.5.6-consolidated-evaluation-v1"
BOOTSTRAP_SEED = 55601
BOOTSTRAP_ITERATIONS = 2000
MARGIN_GRID = (0.02, 0.05, 0.10, 0.15)
VERIFICATION_CAP_GRID = (0, 1, 2, 3)
POLICIES = (
    "always_separate",
    "always_batch",
    "fixed_margin_0_05",
    "stability_aware",
    "cost_risk_aware",
)
SELECTIVE = ("fixed_margin_0_05", "stability_aware", "cost_risk_aware")
M531_SESSION = Path("results/milestone_5_3_1/live_validation_session_01")
M532_SESSION = Path("results/milestone_5_3_2/repeatability_session_01")
SOURCE_STAGE_D = "m51_stage_d_heldout"
SOURCE_M531_REP = "m531_fresh_representative_random"
SOURCE_M531_ENR = "m531_fresh_lexical_enrichment"
SOURCE_M532 = "m532_repeatability_targeted"
SOURCE_DESIGN = {
    SOURCE_STAGE_D: "representative (uniform held-out evaluation partition), one execution",
    SOURCE_M531_REP: "representative-random stratum of a fresh independent session",
    SOURCE_M531_ENR: "diagnostic: lexically enriched stratum (not a population estimate)",
    SOURCE_M532: "diagnostic: targeted records, three repetitions per action",
}
REPRESENTATIVE_SOURCES = (SOURCE_STAGE_D, SOURCE_M531_REP)


class EvaluationIntegrityError(RuntimeError):
    """Evidence does not match its pins or cannot be reconstructed exactly."""


# ---------------------------------------------------------------------------
# Deterministic statistics
# ---------------------------------------------------------------------------


def stream(label: str) -> random.Random:
    digest = hashlib.sha256(f"{BOOTSTRAP_SEED}|{label}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap_mean(values: Sequence[float], label: str) -> list[float] | None:
    """Percentile 95% interval of a mean, resampling records (the independent unit)."""

    n = len(values)
    if n < 2:
        return None
    rng = stream(label)
    draws = [sum(rng.choices(values, k=n)) / n for _ in range(BOOTSTRAP_ITERATIONS)]
    return [_percentile(draws, 0.025), _percentile(draws, 0.975)]


def bootstrap_ratio(
    left: Sequence[float], right: Sequence[float], label: str
) -> list[float] | None:
    """95% interval of sum(right)/sum(left) - 1 under paired record resampling."""

    n = len(left)
    if n < 2 or sum(left) == 0:
        return None
    rng = stream(label)
    indices = range(n)
    draws = []
    for _ in range(BOOTSTRAP_ITERATIONS):
        sample = rng.choices(indices, k=n)
        base = sum(left[i] for i in sample)
        if base > 0:
            draws.append(sum(right[i] for i in sample) / base - 1)
    return [_percentile(draws, 0.025), _percentile(draws, 0.975)] if draws else None


def paired(
    left: Sequence[float], right: Sequence[float], label: str, *, relative: bool = True
) -> dict[str, Any]:
    """Paired record-level difference right - left (mean, interval, relative change)."""

    if len(left) != len(right):
        raise ValueError("paired comparison requires aligned records")
    differences = [b - a for a, b in zip(left, right, strict=True)]
    n = len(differences)
    output: dict[str, Any] = {
        "records": n,
        "mean_left": sum(left) / n if n else None,
        "mean_right": sum(right) / n if n else None,
        "mean_difference": sum(differences) / n if n else None,
        "mean_difference_95ci": bootstrap_mean(differences, label + "|diff"),
        "records_right_higher": sum(d > 0 for d in differences),
        "records_right_lower": sum(d < 0 for d in differences),
        "records_tied": sum(d == 0 for d in differences),
    }
    if relative:
        output["relative_change"] = (sum(right) / sum(left) - 1) if sum(left) else None
        output["relative_change_95ci"] = bootstrap_ratio(left, right, label + "|ratio")
    return output


def proportion(successes: int, trials: int) -> dict[str, Any]:
    return {
        "count": successes,
        "denominator": trials,
        "rate": successes / trials if trials else None,
        "exact_95ci": [
            clopper_pearson_lower(successes, trials, 0.975),
            clopper_pearson_upper(successes, trials, 0.975),
        ]
        if trials
        else None,
    }


# ---------------------------------------------------------------------------
# Stage D physical-plan ablations (reordering, batching/fusion, hybrids)
# ---------------------------------------------------------------------------


def load_stage_d() -> dict[str, Any]:
    verify_stage_d_pins()
    schedule = json.loads((ROOT / SCHEDULE_PATH).read_text("utf-8"))
    catalog = json.loads((ROOT / CATALOG_PATH).read_text("utf-8"))["plans"]
    selections = json.loads((ROOT / SELECTIONS_PATH).read_text("utf-8"))["strategies"]
    config = load_yaml(ROOT / WORKLOADS_PATH)
    normalized, lookup, session = normalize_stage_d_session(ROOT / STAGE_D_SESSION, schedule)
    records = _records_by_dataset(normalized, list(config["datasets"]))
    return {
        "catalog": catalog,
        "selections": selections,
        "workloads": config["workloads"],
        "normalized": normalized,
        "lookup": lookup,
        "records": records,
        "session_status": session.get("status"),
    }


def _single_operators(catalog: Sequence[Mapping[str, Any]], workload_id: str) -> dict[str, str]:
    output: dict[str, str] = {}
    for plan in catalog:
        if plan["workload_id"] != workload_id:
            continue
        for group in plan["groups"]:
            if group["execution_mode"] == "single":
                predicate = group["predicate_ids"][0]
                if output.setdefault(predicate, group["operator_id"]) != group["operator_id"]:
                    raise EvaluationIntegrityError(f"two single operators for {predicate}")
    return output


def _decisions(trace: Mapping[str, Any]) -> dict[str, bool]:
    return {str(k): bool(v) for k, v in trace["predicate_decisions"].items()}


def competition_rank(costs: Mapping[str, float], key: str) -> int:
    """1 + the number of strictly cheaper alternatives (ties share a rank)."""

    return 1 + sum(value < costs[key] - 1e-15 for value in costs.values())


def stage_d_ablation(stage_d: Mapping[str, Any]) -> dict[str, Any]:
    catalog, lookup = stage_d["catalog"], stage_d["lookup"]
    adaptive = _strategy_map(stage_d["selections"], "existing_adaptive")
    full = _strategy_map(stage_d["selections"], "full_multi_decision_batch")
    selected = _strategy_map(stage_d["selections"], "quality_constrained_hybrid")
    plans = {str(plan["plan_id"]): plan for plan in catalog}
    strategy_rows, order_rows, comparison_rows = [], [], []
    workload_summaries = {}
    for workload in stage_d["workloads"]:
        workload_id = str(workload["id"])
        predicates = [str(p) for p in workload["predicate_ids"]]
        ids = list(stage_d["records"][workload["dataset"]])
        singles = _single_operators(catalog, workload_id)
        if set(singles) != set(predicates):
            raise EvaluationIntegrityError(f"{workload_id}: incomplete single operators")
        missing = [
            (record, operator)
            for record in ids
            for operator in singles.values()
            if (record, operator) not in lookup
        ]
        if missing:
            raise EvaluationIntegrityError(f"{workload_id}: single observations missing")
        replays: dict[str, dict[str, Any]] = {}
        kinds: dict[str, str] = {}
        for plan in catalog:
            if plan["workload_id"] == workload_id:
                replays[str(plan["plan_id"])] = replay_plan(plan, ids, lookup)
                kinds[str(plan["plan_id"])] = _plan_kind(plan)
        orders = {}
        for order in itertools.permutations(predicates):
            plan = {
                "plan_id": "order:" + ">".join(order),
                "workload_id": workload_id,
                "groups": [
                    {"operator_id": singles[p], "predicate_ids": [p], "execution_mode": "single"}
                    for p in order
                ],
            }
            orders[plan["plan_id"]] = (order, replay_plan(plan, ids, lookup))
        adaptive_plan = plans[str(adaptive[workload_id]["plan_id"])]
        adaptive_order = tuple(g["predicate_ids"][0] for g in adaptive_plan["groups"])
        adaptive_result = orders["order:" + ">".join(adaptive_order)][1]
        if abs(adaptive_result["cost_usd"] - replays[adaptive_plan["plan_id"]]["cost_usd"]) > 1e-15:
            raise EvaluationIntegrityError(f"{workload_id}: adaptive replay mismatch")
        reference = [row["passed"] for row in adaptive_result["per_record"]]
        separate_decisions = [
            {p: _decisions(lookup[(record, singles[p])])[p] for p in predicates} for record in ids
        ]
        costs = {
            key: [r["cost_usd"] for r in result["per_record"]]
            for key, (_, result) in orders.items()
        }
        ranked = sorted(orders, key=lambda key: (orders[key][1]["cost_usd"], key))
        best_key, worst_key = ranked[0], ranked[-1]
        adaptive_key = "order:" + ">".join(adaptive_order)
        order_costs = {key: result["cost_usd"] for key, (_, result) in orders.items()}
        for key in ranked:
            rank = competition_rank(order_costs, key)
            order, result = orders[key]
            order_rows.append(
                {
                    "workload_id": workload_id,
                    "order": ">".join(order),
                    "frozen_existing_adaptive_order": key == adaptive_key,
                    "cost_rank": rank,
                    "orders_compared": len(ranked),
                    "cost_usd": result["cost_usd"],
                    "requests": result["requests"],
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                    "latency_seconds_sum": result["latency_seconds"],
                    "cost_change_vs_frozen_order": result["cost_usd"] / adaptive_result["cost_usd"]
                    - 1,
                    "query_decisions_identical_to_frozen_order": [
                        r["passed"] for r in result["per_record"]
                    ]
                    == reference,
                }
            )

        candidates = [
            ("existing_adaptive", adaptive_key, adaptive_result, "separate"),
            ("best_separate_order", best_key, orders[best_key][1], "separate"),
            ("worst_separate_order", worst_key, orders[worst_key][1], "separate"),
        ]
        full_id = str(full[workload_id]["plan_id"])
        candidates.append(("full_multi_decision_batch", full_id, replays[full_id], "full_batch"))
        hybrids = sorted(
            (pid for pid, kind in kinds.items() if kind == "selective_first_hybrid"),
            key=lambda pid: (replays[pid]["cost_usd"], pid),
        )
        if hybrids:
            candidates.append(("best_measured_hybrid", hybrids[0], replays[hybrids[0]], "hybrid"))
        selected_id = str(selected[workload_id]["plan_id"])
        candidates.append(
            ("frozen_selected_plan", selected_id, replays[selected_id], kinds[selected_id])
        )
        for name, key, result, kind in candidates:
            candidate = [row["passed"] for row in result["per_record"]]
            discordant = sum(a != b for a, b in zip(reference, candidate, strict=True))
            strategy_rows.append(
                {
                    "workload_id": workload_id,
                    "dataset": workload["dataset"],
                    "predicates": len(predicates),
                    "strategy": name,
                    "plan": key,
                    "plan_kind": kind,
                    "records": len(ids),
                    "cost_usd": result["cost_usd"],
                    "requests": result["requests"],
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                    "latency_seconds_sum": result["latency_seconds"],
                    "cost_change_vs_existing_adaptive": result["cost_usd"]
                    / adaptive_result["cost_usd"]
                    - 1,
                    "request_change_vs_existing_adaptive": result["requests"]
                    / adaptive_result["requests"]
                    - 1,
                    "query_decisions_differing_from_separate": discordant,
                    "separate_reference_positives": sum(reference),
                    "decision_discordance": proportion(discordant, len(ids)),
                }
            )
            if name != "existing_adaptive":
                comparison_rows.append(
                    {
                        "workload_id": workload_id,
                        "comparison": f"{name} - existing_adaptive",
                        "plan": key,
                        "metric": "cost_usd_per_record",
                        **paired(
                            costs[adaptive_key],
                            [r["cost_usd"] for r in result["per_record"]],
                            f"stage_d|{workload_id}|{name}|{key}",
                        ),
                        "post_hoc_oracle": name in {"best_separate_order", "best_measured_hybrid"},
                    }
                )

        # Predicate-level disagreement of the full batch with the single-predicate operators.
        batch_operator = plans[full_id]["groups"][0]["operator_id"]
        mismatches = 0
        records_with_mismatch = 0
        for record, separate in zip(ids, separate_decisions, strict=True):
            batch = _decisions(lookup[(record, batch_operator)])
            count = sum(batch[p] != separate[p] for p in predicates)
            mismatches += count
            records_with_mismatch += count > 0
        workload_summaries[workload_id] = {
            "records": len(ids),
            "predicates": predicates,
            "separate_orders_replayed": len(orders),
            "measured_catalog_plans": len(replays),
            "measured_hybrids": len(hybrids),
            "frozen_order": ">".join(adaptive_order),
            "frozen_order_rank": competition_rank(order_costs, adaptive_key),
            "cost_rank_rule": "competition ranking: 1 + number of strictly cheaper orders",
            "best_order": best_key.removeprefix("order:"),
            "worst_order": worst_key.removeprefix("order:"),
            "order_cost_spread": orders[worst_key][1]["cost_usd"] / orders[best_key][1]["cost_usd"]
            - 1,
            "full_batch_predicate_disagreements": proportion(
                mismatches, len(ids) * len(predicates)
            ),
            "full_batch_records_with_predicate_disagreement": records_with_mismatch,
        }
    return {
        "strategies": strategy_rows,
        "orders": order_rows,
        "comparisons": comparison_rows,
        "workloads": workload_summaries,
        "note": (
            "Separate orders share identical single-predicate observations, so reordering "
            "changes cost and requests but never query decisions. best_separate_order and "
            "best_measured_hybrid are post-hoc oracles chosen on held-out data."
        ),
    }


# ---------------------------------------------------------------------------
# M5 conjunctive-binary and multi-decision fusion pilot
# ---------------------------------------------------------------------------


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def m5_fusion_pilot() -> dict[str, Any]:
    root = ROOT / M5_SESSION
    session = json.loads((root / "session.json").read_text("utf-8"))
    if session.get("status") != "complete":
        raise EvaluationIntegrityError("M5 fusion session is not complete")
    rows = []
    requests = input_tokens = output_tokens = 0
    for dataset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        separate: dict[tuple[str, str], dict[str, Any]] = {}
        for row in _jsonl(dataset_dir / "separate_reference" / "decisions.jsonl"):
            separate[(row["review_id"], row["predicate_id"])] = row
            requests += 1
            input_tokens += int(row["input_tokens"])
            output_tokens += int(row["output_tokens"])
        for operator_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            if operator_dir.name == "separate_reference":
                continue
            fused = _jsonl(operator_dir / "decisions.jsonl")
            requests += len(fused)
            input_tokens += sum(int(r["input_tokens"]) for r in fused)
            output_tokens += sum(int(r["output_tokens"]) for r in fused)
            predicates = list(fused[0]["predicate_ids"])
            fused_cost, full_cost, short_cost = [], [], []
            agree = 0
            predicate_mismatch = predicate_total = 0
            latency_fused = latency_short = 0.0
            for row in fused:
                refs = [separate[(row["review_id"], p)] for p in predicates]
                fused_cost.append(int(row["input_tokens"]) * INPUT_PRICE / 1e6)
                full_cost.append(sum(int(r["input_tokens"]) for r in refs) * INPUT_PRICE / 1e6)
                acquired = []
                for ref in refs:
                    acquired.append(ref)
                    if not ref["passed"]:
                        break
                short_cost.append(sum(int(r["input_tokens"]) for r in acquired) * INPUT_PRICE / 1e6)
                latency_fused += float(row["request_latency_seconds"])
                latency_short += sum(float(r["request_latency_seconds"]) for r in acquired)
                agree += bool(row["passed"]) == all(bool(r["passed"]) for r in refs)
                if row["fusion_mode"] == "multi_decision":
                    for predicate, ref in zip(predicates, refs, strict=True):
                        probability = float(row["predicate_probabilities"][predicate])
                        predicate_total += 1
                        predicate_mismatch += (probability >= float(row["threshold"])) != bool(
                            ref["passed"]
                        )
            label = f"m5|{dataset_dir.name}|{operator_dir.name}"
            rows.append(
                {
                    "dataset": dataset_dir.name,
                    "operator": operator_dir.name,
                    "fusion_mode": fused[0]["fusion_mode"],
                    "predicates": len(predicates),
                    "predicate_ids": "|".join(predicates),
                    "matched_records": len(fused),
                    "fused_cost_usd": sum(fused_cost),
                    "separate_short_circuit_cost_usd": sum(short_cost),
                    "separate_all_predicates_cost_usd": sum(full_cost),
                    "cost_vs_separate_short_circuit": paired(short_cost, fused_cost, label),
                    "fused_requests": len(fused),
                    "separate_short_circuit_requests": None,
                    "latency_seconds_fused_sum": latency_fused,
                    "latency_seconds_separate_short_circuit_sum": latency_short,
                    "query_agreement_with_separate": proportion(agree, len(fused)),
                    "predicate_disagreement_with_separate": proportion(
                        predicate_mismatch, predicate_total
                    )
                    if predicate_total
                    else None,
                }
            )
    return {
        "session_status": session["status"],
        "requests_reconstructed": requests,
        "http_attempts_recorded": session.get("actual_http_attempts"),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": input_tokens * INPUT_PRICE / 1e6,
        "operators": rows,
        "note": (
            "Pilot records (40 per dataset; 10 for multi-decision operators). Separate "
            "short-circuit cost follows each fused operator's predicate order."
        ),
    }


# ---------------------------------------------------------------------------
# Frozen verification policies on three evidence sources
# ---------------------------------------------------------------------------


def _m531_observation(
    record: Any, row: Mapping[str, str], predicates: Sequence[str]
) -> ActionObservation:
    multi = len(predicates) > 1
    probabilities = record.batch_probabilities if multi else record.separate_probabilities
    decisions = record.batch_decisions if multi else record.separate_decisions
    return ActionObservation(
        action_id=row["action_id"],
        predicate_ids=tuple(predicates),
        probabilities={p: probabilities[p] for p in predicates},
        decisions={p: decisions[p] for p in predicates},
        input_tokens=int(row["input_tokens"]),
        output_tokens=int(row["output_tokens"]),
        cost_usd=float(row["token_priced_cost_usd"]),
        reserved_cost_usd=float(row["token_priced_cost_usd"]),
    )


def m531_trials() -> tuple[list[ReplayTrial], dict[str, str], dict[str, float], dict[str, Any]]:
    """Fully paired M5.3.1 records as one-repetition trials, with per-request latency."""

    from semanticflow.optimizer.m531_analysis import load_fresh_evidence

    records, coverage = load_fresh_evidence(ROOT / M531_SESSION)
    if coverage["partial_records"]:
        raise EvaluationIntegrityError("M5.3.1 session has partial records")
    with (ROOT / M531_SESSION / "per_request_execution_records.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        requests = list(csv.DictReader(handle))
    by_record: dict[str, list[dict[str, str]]] = defaultdict(list)
    latency: dict[str, float] = {}
    for row in requests:
        by_record[row["record_id"]].append(row)
        started = datetime.fromisoformat(row["execution_started_at_utc"])
        completed = datetime.fromisoformat(row["execution_completed_at_utc"])
        latency[row["action_id"]] = (completed - started).total_seconds()
    trials, strata = [], {}
    for record in records:
        rows = by_record[record.record_id]
        if sorted(r["action_id"] for r in rows) != sorted(record.request_ids):
            raise EvaluationIntegrityError(f"{record.record_id}: request identities differ")

        batch = next(r for r in rows if r["role"] == "complete_multi_predicate")
        separate = {
            r["predicate_group"]: _m531_observation(record, r, (r["predicate_group"],))
            for r in rows
            if r["role"] != "complete_multi_predicate"
        }
        trials.append(
            ReplayTrial(
                record_id=record.record_id,
                workload_id=record.workload_id,
                group="m531_fresh",
                source_stratum=record.partition,
                repetition=1,
                predicate_ids=record.predicate_ids,
                batch=_m531_observation(record, batch, record.predicate_ids),
                separate=separate,
            )
        )
        strata[record.record_id] = record.partition
    return trials, strata, latency, coverage


def stage_d_latency(stage_d: Mapping[str, Any]) -> dict[str, float]:
    return {str(row["request_id"]): float(row["latency_seconds"]) for row in stage_d["normalized"]}


def replay_source(
    trials: Sequence[ReplayTrial],
    profile: Any,
    source: str,
    specs: Sequence[PolicySpec],
    *,
    latency: Mapping[str, float] | None = None,
    partitions: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Replay policies; unavailable outcomes are kept with a reason, never imputed."""

    rows = []
    for trial in trials:
        for spec in specs:
            base = {
                "source": source,
                "record_id": trial.record_id,
                "workload_id": trial.workload_id,
                "repetition": trial.repetition,
                "partition": (partitions or {}).get(trial.record_id, ""),
                "policy": spec.name,
                "predicates": len(trial.predicate_ids),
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
            selected = [p for p in str(outcome["selected_predicates"]).split("|") if p]
            actions = (
                [trial.separate[p] for p in selected]
                if spec.mode == "always_separate"
                else [trial.batch, *(trial.separate[p] for p in selected)]
            )
            seconds = (
                sum(latency[a.action_id] for a in actions)
                if latency is not None and all(a.action_id in latency for a in actions)
                else None
            )
            rows.append(
                {
                    **base,
                    "available": outcome["final_query"] != "ABSTAIN",
                    "unavailable_reason": "",
                    "final_query": outcome["final_query"],
                    "separate_query": bool(outcome["separate_reference_query"]),
                    "batch_query": bool(outcome["batch_query"]),
                    "query_differs_from_separate": outcome["final_query"]
                    != outcome["separate_reference_query"],
                    "predicate_mismatches_with_separate": int(
                        outcome["predicate_mismatches_relative_to_separate"]
                    ),
                    "verification_triggered": bool(outcome["verification_triggered"]),
                    "physical_requests": int(outcome["physical_requests"]),
                    "input_tokens": int(outcome["input_tokens"]),
                    "output_tokens": int(outcome["output_tokens"]),
                    "cost_usd": float(outcome["cost_usd"]),
                    "latency_seconds_sequential": seconds,
                }
            )
    return rows


def _record_means(
    rows: Sequence[Mapping[str, Any]], policy: str, field: str
) -> dict[str, float | None]:
    """Average a field over a record's repetitions; None if any repetition is unavailable."""

    values: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        if row["policy"] == policy:
            values[row["record_id"]].append(row.get(field) if row["available"] else None)
    return {
        record: (None if any(v is None for v in vs) else sum(vs) / len(vs))
        for record, vs in values.items()
    }


def policy_summaries(rows: Sequence[Mapping[str, Any]], source: str) -> tuple[list, list]:
    summaries, comparisons = [], []
    scopes = ["ALL", *sorted({row["workload_id"] for row in rows})]
    for scope in scopes:
        scoped = [r for r in rows if scope in {"ALL", r["workload_id"]}]
        for policy in sorted({r["policy"] for r in scoped}, key=_policy_order):
            chosen = [r for r in scoped if r["policy"] == policy]
            by_record: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
            for row in chosen:
                by_record[row["record_id"]].append(row)
            complete = {r: v for r, v in by_record.items() if all(x["available"] for x in v)}
            available = [x for v in complete.values() for x in v]
            cost = _record_means(chosen, policy, "cost_usd")
            costs = [v for v in cost.values() if v is not None]
            discordant = sum(
                any(x["query_differs_from_separate"] for x in v) for v in complete.values()
            )
            predicate_slots = sum(x["predicates"] for x in available)
            latencies = [
                x["latency_seconds_sequential"]
                for x in available
                if x.get("latency_seconds_sequential") is not None
            ]
            summaries.append(
                {
                    "source": source,
                    "design": SOURCE_DESIGN[source],
                    "scope": scope,
                    "policy": policy,
                    "records": len(by_record),
                    "trials": len(chosen),
                    "records_complete": len(complete),
                    "trials_unavailable": sum(not x["available"] for x in chosen),
                    "unavailable_reasons": dict(
                        Counter(x["unavailable_reason"] for x in chosen if not x["available"])
                    ),
                    "mean_cost_usd_per_record": statistics.fmean(costs) if costs else None,
                    "mean_cost_95ci": bootstrap_mean(costs, f"{source}|{scope}|{policy}|cost"),
                    "cvar90_cost_usd_per_record": empirical_cvar(costs) if costs else None,
                    "max_cost_usd_per_record": max(costs) if costs else None,
                    "mean_requests_per_trial": _mean(x["physical_requests"] for x in available),
                    "mean_input_tokens_per_trial": _mean(x["input_tokens"] for x in available),
                    "mean_output_tokens_per_trial": _mean(x["output_tokens"] for x in available),
                    "mean_sequential_latency_seconds_per_trial": _mean(latencies)
                    if latencies
                    else None,
                    "verification_rate": _mean(
                        float(x["verification_triggered"]) for x in available
                    ),
                    "record_query_discordance_vs_separate": proportion(discordant, len(complete)),
                    "predicate_mismatch_rate_vs_separate": proportion(
                        sum(x["predicate_mismatches_with_separate"] for x in available),
                        predicate_slots,
                    ),
                }
            )
        for reference in ("always_separate", "always_batch"):
            for policy in POLICIES:
                if policy == reference:
                    continue
                for metric in ("cost_usd", "physical_requests", "input_tokens"):
                    left = _record_means(scoped, reference, metric)
                    right = _record_means(scoped, policy, metric)
                    keys = sorted(
                        k for k in left if left[k] is not None and right.get(k) is not None
                    )
                    if not keys:
                        continue
                    comparisons.append(
                        {
                            "source": source,
                            "scope": scope,
                            "comparison": f"{policy} - {reference}",
                            "metric": metric,
                            "records_excluded_incomplete": len(left) - len(keys),
                            **paired(
                                [left[k] for k in keys],
                                [right[k] for k in keys],
                                f"{source}|{scope}|{policy}|{reference}|{metric}",
                            ),
                        }
                    )
    return summaries, comparisons


def _policy_order(name: str) -> tuple[int, str]:
    return (POLICIES.index(name) if name in POLICIES else len(POLICIES), name)


def _mean(values: Iterable[float]) -> float | None:
    items = list(values)
    return sum(items) / len(items) if items else None


def sensitivity_specs() -> list[PolicySpec]:
    """Non-frozen variants for threshold and verification-cap sensitivity (offline only)."""

    specs = []
    for margin in MARGIN_GRID:
        specs.append(PolicySpec(f"sens_margin_only_m{margin:.2f}", "selective", margin=margin))
        specs.append(
            PolicySpec(
                f"sens_cost_risk_m{margin:.2f}",
                "selective",
                margin=margin,
                use_stability=True,
                use_query_impact=True,
                use_cost=True,
                minimum_ordinal_score=0.60,
            )
        )
    for cap in VERIFICATION_CAP_GRID:
        specs.append(
            PolicySpec(
                f"sens_cost_risk_cap{cap}",
                "selective",
                margin=0.10,
                max_verifications=cap,
                use_stability=True,
                use_query_impact=True,
                use_cost=True,
                minimum_ordinal_score=0.60,
            )
        )
    return specs


def sensitivity_rows(
    rows: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]], source: str
) -> list[dict[str, Any]]:
    separate = {r["record_id"]: r for r in reference if r["policy"] == "always_separate"}
    output = []
    for spec in sensitivity_specs():
        chosen = [r for r in rows if r["policy"] == spec.name]
        available = [r for r in chosen if r["available"]]
        keys = [r["record_id"] for r in available if separate[r["record_id"]]["available"]]
        index = {r["record_id"]: r for r in available}
        output.append(
            {
                "source": source,
                "variant": spec.name,
                "status": "NON_FROZEN_SENSITIVITY_VARIANT",
                "margin": spec.margin,
                "max_verifications": spec.max_verifications,
                "cost_risk_gating": spec.use_cost,
                "records": len(chosen),
                "unavailable": len(chosen) - len(available),
                "mean_cost_usd_per_record": _mean(r["cost_usd"] for r in available),
                "mean_requests_per_record": _mean(r["physical_requests"] for r in available),
                "verification_rate": _mean(float(r["verification_triggered"]) for r in available),
                "record_query_discordance_vs_separate": proportion(
                    sum(r["query_differs_from_separate"] for r in available), len(available)
                ),
                "cost_change_vs_separate": (
                    sum(index[k]["cost_usd"] for k in keys)
                    / sum(separate[k]["cost_usd"] for k in keys)
                    - 1
                )
                if keys
                else None,
            }
        )
    return output


# ---------------------------------------------------------------------------
# Repeatability (M5.3.2, three repetitions; record is the unit)
# ---------------------------------------------------------------------------


def repeatability(trials: Sequence[ReplayTrial], policy_rows: Sequence[Mapping]) -> dict:
    by_record: dict[str, list[ReplayTrial]] = defaultdict(list)
    for trial in trials:
        by_record[trial.record_id].append(trial)
    operator_rows = []
    unstable = {"batch": [], "separate": []}
    for ordinal, (record, values) in enumerate(sorted(by_record.items()), start=1):
        values.sort(key=lambda t: t.repetition)
        if len(values) != 3:
            raise EvaluationIntegrityError(f"{record}: expected three repetitions")
        first = values[0]
        for predicate in first.predicate_ids:
            for kind in ("batch", "separate"):
                actions = [t.batch if kind == "batch" else t.separate[predicate] for t in values]
                probabilities = [a.probabilities[predicate] for a in actions]
                decisions = [a.decisions[predicate] for a in actions]
                flips = len(set(decisions)) > 1
                unstable[kind].append((record, flips))
                operator_rows.append(
                    {
                        # Ordinal over the sorted M5.3.2 record identifiers: result tables do
                        # not name records, so they add no new exposure reference.
                        "record_ordinal": ordinal,
                        "workload_id": first.workload_id,
                        "stratum": first.source_stratum,
                        "diagnostic_group": first.group,
                        "predicate_id": predicate,
                        "operator": kind,
                        "decision_changes_across_repetitions": flips,
                        "probability_min": min(probabilities),
                        "probability_max": max(probabilities),
                        "probability_range": max(probabilities) - min(probabilities),
                        "input_tokens_range": max(a.input_tokens for a in actions)
                        - min(a.input_tokens for a in actions),
                        "output_tokens_range": max(a.output_tokens for a in actions)
                        - min(a.output_tokens for a in actions),
                        "cost_cv": statistics.pstdev([a.cost_usd for a in actions])
                        / statistics.fmean([a.cost_usd for a in actions]),
                    }
                )
    summary = {}
    for kind in ("batch", "separate"):
        record_rates: dict[str, list[bool]] = defaultdict(list)
        for record, flips in unstable[kind]:
            record_rates[record].append(flips)
        per_record = [sum(v) / len(v) for v in record_rates.values()]
        subset = [r for r in operator_rows if r["operator"] == kind]
        summary[kind] = {
            "record_predicate_pairs": len(subset),
            "pairs_with_decision_change": sum(
                r["decision_changes_across_repetitions"] for r in subset
            ),
            "rate": sum(r["decision_changes_across_repetitions"] for r in subset) / len(subset),
            "record_cluster_95ci": bootstrap_mean(per_record, f"repeat|{kind}"),
            "mean_probability_range": _mean(r["probability_range"] for r in subset),
            "mean_cost_cv": _mean(r["cost_cv"] for r in subset),
        }
    policy_consistency = []
    for policy in POLICIES:
        groups: dict[str, list[Mapping]] = defaultdict(list)
        for row in policy_rows:
            if row["policy"] == policy:
                groups[row["record_id"]].append(row)
        complete = {r: v for r, v in groups.items() if all(x["available"] for x in v)}
        varying = sum(len({x["final_query"] for x in v}) > 1 for v in complete.values())
        costs = [
            statistics.pstdev([x["cost_usd"] for x in v])
            / statistics.fmean([x["cost_usd"] for x in v])
            for v in complete.values()
        ]
        policy_consistency.append(
            {
                "policy": policy,
                "records": len(groups),
                "records_complete": len(complete),
                "records_with_query_decision_varying_across_repetitions": proportion(
                    varying, len(complete)
                ),
                "mean_within_record_cost_cv": _mean(costs),
                "max_within_record_cost_cv": max(costs) if costs else None,
            }
        )
    return {
        "records": len(by_record),
        "trials": len(trials),
        "design": SOURCE_DESIGN[SOURCE_M532],
        "operator_summary": summary,
        "operator_rows": operator_rows,
        "policy_consistency": policy_consistency,
    }


# ---------------------------------------------------------------------------
# Human-review diagnostics (M5.3.5 / M5.3.6), never ground truth
# ---------------------------------------------------------------------------


def human_diagnostics() -> dict[str, Any]:
    from semanticflow.optimizer.m536_evaluation import AdjudicationInputs, run_analysis

    analysis = run_analysis(AdjudicationInputs())
    intake = analysis["intake"]
    policy_rows, paired_rows, coverage = [], [], {}
    for evaluation in analysis["evaluations"]:
        scenario = evaluation["scenario"]
        coverage[scenario.scenario_id] = {
            "label_status": scenario.label_status,
            "kind": scenario.kind,
            "description": scenario.description,
            "query_level": evaluation["coverage"]["query_level"],
            "predicate_level": evaluation["coverage"]["predicate_level"],
        }
        for row in evaluation["policy_summary"]:
            policy_rows.append(
                {
                    key: row.get(key)
                    for key in (
                        "scenario",
                        "label_status",
                        "source",
                        "cohort",
                        "policy",
                        "covered_records",
                        "scored_records",
                        "scored_dependent_observations",
                        "unresolved_observations_excluded",
                        "correct_observations",
                        "incorrect_observations",
                        "record_clustered_match_rate",
                        "record_cluster_95pct_interval",
                        "false_positive_observations",
                        "false_negative_observations",
                        "mean_token_priced_cost_usd_scored",
                        "interval_status",
                    )
                }
            )
        for row in evaluation["paired_comparisons"]:
            paired_rows.append(
                {
                    key: row.get(key)
                    for key in (
                        "scenario",
                        "label_status",
                        "source",
                        "left_policy",
                        "right_policy",
                        "paired_independent_records",
                        "left_only_correct",
                        "right_only_correct",
                        "net_correct_observation_change",
                        "record_clustered_match_rate_difference",
                        "difference_record_cluster_95pct_interval",
                        "cost_change_pct",
                        "inferential_claim",
                    )
                }
            )
    single = analysis["single"]
    flips = [
        row
        for row in single
        if any(str(key).startswith("delta_") and value for key, value in row.items())
    ]
    approved = sum(1 for e in analysis["evaluations"] if e["scenario"].kind == "approved")
    return {
        "approved_ground_truth_labels": approved,
        "status": "DIAGNOSTIC_PROVISIONAL_NOT_GROUND_TRUTH",
        "reviewer_agreement": _plain(intake.agreement),
        "scenarios": coverage,
        "policy_rows": policy_rows,
        "paired_rows": paired_rows,
        "robustness": _plain(analysis["robustness"]),
        "single_decision_sensitivity": {
            "decisions_examined": len(single),
            "decisions_whose_reversal_changes_any_count": len(flips),
        },
        "m535_reconciliation": _plain(analysis["m535"]),
    }


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, default=lambda v: getattr(v, "value", str(v))))


# ---------------------------------------------------------------------------
# Orchestration of the analysis
# ---------------------------------------------------------------------------


def run_evaluation(progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    tick = progress or (lambda _: None)
    tick("stage_d")
    stage_d = load_stage_d()
    ablation = stage_d_ablation(stage_d)
    tick("m5_fusion")
    fusion = m5_fusion_pilot()
    tick("policies")
    m532, partitions, profile = frozen_replay_inputs()
    frozen = [spec for spec in frozen_policy_specs() if spec.name in POLICIES]
    sd_trials = stage_d_trials()
    sd_rows = replay_source(
        sd_trials, profile, SOURCE_STAGE_D, frozen, latency=stage_d_latency(stage_d)
    )
    m531, strata, m531_latency, m531_coverage = m531_trials()
    m531_rows = replay_source(
        m531, profile, "m531", frozen, latency=m531_latency, partitions=strata
    )
    rep_rows = [
        {**r, "source": SOURCE_M531_REP}
        for r in m531_rows
        if r["partition"] == "representative_random"
    ]
    enr_rows = [
        {**r, "source": SOURCE_M531_ENR}
        for r in m531_rows
        if r["partition"] != "representative_random"
    ]
    m532_rows = replay_source(m532, profile, SOURCE_M532, frozen, partitions=partitions)
    summaries, comparisons = [], []
    for source, rows in (
        (SOURCE_STAGE_D, sd_rows),
        (SOURCE_M531_REP, rep_rows),
        (SOURCE_M531_ENR, enr_rows),
        (SOURCE_M532, m532_rows),
    ):
        s, c = policy_summaries(rows, source)
        summaries += s
        comparisons += c
    m532_oos = [r for r in m532_rows if r["partition"] == "evaluation"]
    s, c = policy_summaries([{**r, "source": SOURCE_M532} for r in m532_oos], SOURCE_M532)
    for row in s + c:
        row["scope"] = "evaluation_partition|" + row["scope"]
    summaries += s
    comparisons += c
    tick("sensitivity")
    variants = sensitivity_specs()
    sensitivity = sensitivity_rows(
        replay_source(sd_trials, profile, SOURCE_STAGE_D, variants), sd_rows, SOURCE_STAGE_D
    ) + sensitivity_rows(
        replay_source(
            [t for t in m531 if strata[t.record_id] == "representative_random"],
            profile,
            SOURCE_M531_REP,
            variants,
        ),
        rep_rows,
        SOURCE_M531_REP,
    )
    tick("repeatability")
    repeat = repeatability(m532, m532_rows)
    tick("human")
    human = human_diagnostics()
    return {
        "ablation": ablation,
        "fusion": fusion,
        "policy_rows": {"stage_d": sd_rows, "m531": m531_rows, "m532": m532_rows},
        "policy_summaries": summaries,
        "policy_comparisons": comparisons,
        "sensitivity": sensitivity,
        "repeatability": repeat,
        "human": human,
        "profile_fingerprint": profile.fingerprint,
        "m531_coverage": {k: v for k, v in m531_coverage.items() if k != "partial_record_details"},
        "counts": {
            "stage_d_policy_trials": len(sd_trials),
            "m531_trials": len(m531),
            "m532_trials": len(m532),
        },
    }


def csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    columns: list[str] = []
    for row in rows:
        columns.extend(key for key in row if key not in columns)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: (json.dumps(v, sort_keys=True) if isinstance(v, dict | list) else v)
                for k, v in row.items()
            }
        )
    return buffer.getvalue()


def fingerprint(value: Any) -> str:
    return canonical_hash(value)
