from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

from semanticflow.optimizer.m522_action_universe import PhysicalOperatorType
from semanticflow.optimizer.m522_session import AppendOnlyEventLog
from semanticflow.optimizer.m531_live import _event_state
from semanticflow.optimizer.m531_protocol import canonical_hash
from semanticflow.optimizer.m532_protocol import (
    ROOT,
    RepeatabilityRecord,
    build_repeatability_experiment,
)

SESSION = ROOT / "results" / "milestone_5_3_2" / "repeatability_session_01"
THRESHOLD = 0.50
SPLIT_SEED = 53301
BOOTSTRAP_SEED = 53302
BOOTSTRAP_ITERATIONS = 2000
CVAR_ALPHA = 0.90
MARGIN_SENSITIVITY_GRID = (0.02, 0.05, 0.10, 0.15)
VERIFICATION_BUDGET_GRID = (0, 1, 2, 3)
EVALUATION_SCHEMA_VERSION = "m5.3.3-offline-experiment-corrected-v2"


class ReconciliationRule(StrEnum):
    TRUST_VERIFIED_SEPARATE = "trust_verified_separate"
    CONSERVATIVE_REJECT = "conservative_reject"
    ABSTAIN_ON_DISAGREEMENT = "abstain_on_disagreement"
    REPEATED_SEPARATE_MAJORITY = "repeated_separate_majority"


class UnavailableCounterfactualError(ValueError):
    """Raised when an offline verification has no exact recorded outcome."""


@dataclass(frozen=True)
class ActionObservation:
    action_id: str
    predicate_ids: tuple[str, ...]
    probabilities: Mapping[str, float]
    decisions: Mapping[str, bool]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    reserved_cost_usd: float


@dataclass(frozen=True)
class ReplayTrial:
    record_id: str
    workload_id: str
    group: str
    source_stratum: str
    repetition: int
    predicate_ids: tuple[str, ...]
    batch: ActionObservation
    separate: Mapping[str, ActionObservation]

    @property
    def batch_query(self) -> bool:
        return all(self.batch.decisions[predicate] for predicate in self.predicate_ids)

    @property
    def separate_query(self) -> bool:
        return all(
            self.separate[predicate].decisions[predicate]
            for predicate in self.predicate_ids
        )


@dataclass(frozen=True)
class StabilityEstimate:
    predicate_id: str
    matched_comparisons: int
    between_operator_disagreements: int
    operator_series: int
    unstable_operator_series: int
    ordinal_risk_score: float


@dataclass(frozen=True)
class DevelopmentProfile:
    estimates: Mapping[str, StabilityEstimate]
    predicted_costs: Mapping[tuple[str, str], float]
    reserved_costs: Mapping[tuple[str, str], float]
    global_ordinal_risk: float
    source_record_ids: tuple[str, ...]
    fingerprint: str


@dataclass(frozen=True)
class PolicySpec:
    name: str
    mode: str
    margin: float | None = None
    max_verifications: int | None = 2
    use_uncertainty: bool = True
    use_stability: bool = False
    use_query_impact: bool = False
    use_cost: bool = False
    verify_complete_query: bool = False
    minimum_ordinal_score: float = 0.0


@dataclass(frozen=True)
class ReplayBudget:
    max_verification_requests: int | None = None
    max_reserved_verification_cost_usd: float | None = None


EMPTY_REPLAY_BUDGET = ReplayBudget()


def frozen_policy_specs() -> tuple[PolicySpec, ...]:
    return (
        PolicySpec("always_batch", "always_batch", max_verifications=0),
        PolicySpec("always_separate", "always_separate", max_verifications=None),
        PolicySpec("fixed_margin_0_05", "selective", margin=0.05),
        PolicySpec(
            "stability_aware",
            "selective",
            margin=0.10,
            use_stability=True,
            use_query_impact=True,
        ),
        PolicySpec(
            "cost_risk_aware",
            "selective",
            margin=0.10,
            use_stability=True,
            use_query_impact=True,
            use_cost=True,
            minimum_ordinal_score=0.60,
        ),
    )


def _validate_session(session: Path) -> tuple[
    dict[str, Any],
    list[RepeatabilityRecord],
    Any,
    list[dict[str, Any]],
    dict[str, Any],
]:
    config, sample, universe, plan = build_repeatability_experiment()
    persisted = json.loads((session / "frozen_experiment_config.json").read_text("utf-8"))
    if persisted["configuration_fingerprint"] != config["configuration_fingerprint"]:
        raise ValueError("repeatability session configuration fingerprint differs")
    state = _event_state(AppendOnlyEventLog(session / "execution_events.jsonl").read())
    if state["status"] != "COMPLETE" or len(state["receipts"]) != len(universe.actions):
        raise ValueError("M5.3.3 requires the complete reconciled repeatability session")
    return config, sample, universe, plan, state


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_replay_trials(session: Path = SESSION) -> tuple[list[ReplayTrial], dict[str, Any]]:
    config, sample, universe, plan, state = _validate_session(session)
    action_index = {action.action_id: action for action in universe.actions}
    plan_index = {row["action_id"]: row for row in plan}
    sample_index = {record.record_id: record for record in sample}
    grouped: dict[tuple[str, int], dict[str, Any]] = defaultdict(
        lambda: {"batch": None, "separate": {}}
    )
    for action_id, receipt in state["receipts"].items():
        action = action_index[action_id]
        plan_row = plan_index[action_id]
        observation = ActionObservation(
            action_id=action_id,
            predicate_ids=tuple(action.predicate_ids),
            probabilities={
                predicate: float(receipt["probabilities"][predicate])
                for predicate in action.predicate_ids
            },
            decisions={
                predicate: bool(receipt["decisions"][predicate])
                for predicate in action.predicate_ids
            },
            input_tokens=int(receipt["input_tokens"]),
            output_tokens=int(receipt["output_tokens"]),
            cost_usd=float(receipt["token_priced_cost_usd"]),
            reserved_cost_usd=float(plan_row["maximum_reserved_cost_usd"]),
        )
        key = (action.record_id, int(plan_row["repetition"]))
        if action.physical_operator == PhysicalOperatorType.MULTI_DECISION:
            if grouped[key]["batch"] is not None:
                raise ValueError(f"duplicate batch observation for {key}")
            grouped[key]["batch"] = observation
        else:
            predicate = action.predicate_ids[0]
            if predicate in grouped[key]["separate"]:
                raise ValueError(f"duplicate separate observation for {key}/{predicate}")
            grouped[key]["separate"][predicate] = observation

    trials: list[ReplayTrial] = []
    for (record_id, repetition), values in sorted(grouped.items()):
        batch = values["batch"]
        if batch is None or set(values["separate"]) != set(batch.predicate_ids):
            raise ValueError(f"incomplete counterfactual evidence for {record_id}/{repetition}")
        record = sample_index[record_id]
        trials.append(
            ReplayTrial(
                record_id=record_id,
                workload_id=record.workload_id,
                group=record.repeatability_group,
                source_stratum=record.stratum,
                repetition=repetition,
                predicate_ids=batch.predicate_ids,
                batch=batch,
                separate=dict(values["separate"]),
            )
        )
    expected_comparisons = sum(len(trial.predicate_ids) for trial in trials)
    if len(trials) != 96 or expected_comparisons != 261:
        raise ValueError("repeatability evidence does not match the frozen 96/261 design")
    resolved_session = session.resolve()
    source_fingerprints = {
        "execution_events_sha256": _sha256_file(session / "execution_events.jsonl"),
        "frozen_experiment_config_sha256": _sha256_file(
            session / "frozen_experiment_config.json"
        ),
        "authorized_action_universe_sha256": _sha256_file(
            session / "authorized_action_universe.json"
        ),
    }
    session_identity = canonical_hash(
        {
            "configuration_fingerprint": config["configuration_fingerprint"],
            "action_universe_fingerprint": config["action_universe_fingerprint"],
            "source_fingerprints": source_fingerprints,
        }
    )
    metadata = {
        "resolved_source_session": str(resolved_session),
        "source_session_identity": session_identity,
        "source_evidence_fingerprints": source_fingerprints,
        "source_configuration_fingerprint": config["configuration_fingerprint"],
        "source_action_universe_fingerprint": config["action_universe_fingerprint"],
        "physical_requests": len(state["receipts"]),
        "http_attempts": state["attempts"],
        "source_token_priced_cost_usd": state["cost_usd"],
        "records": len(sample),
        "trials": len(trials),
        "predicate_comparisons": expected_comparisons,
    }
    return trials, metadata


def frozen_record_split(
    records: Sequence[RepeatabilityRecord], seed: int = SPLIT_SEED
) -> dict[str, str]:
    groups: dict[str, list[RepeatabilityRecord]] = defaultdict(list)
    for record in records:
        groups[record.repeatability_group].append(record)
    workloads = sorted({record.workload_id for record in records})
    total_evaluation = sum(len(values) // 2 for values in groups.values())
    workload_totals = Counter(record.workload_id for record in records)
    targets = {workload: workload_totals[workload] // 2 for workload in workloads}
    remaining = total_evaluation - sum(targets.values())
    fractional_order = sorted(
        workloads,
        key=lambda workload: (-(workload_totals[workload] % 2), workload),
    )
    for workload in fractional_order[:remaining]:
        targets[workload] += 1

    # Choose half of every diagnostic group while matching workload totals. Hash order
    # resolves ties without inspecting response outcomes.
    states: dict[tuple[int, ...], tuple[tuple[str, ...], tuple[str, ...]]] = {
        tuple(0 for _ in workloads): ((), ())
    }
    for group, values in sorted(groups.items()):
        ordered = sorted(values, key=lambda record: record.record_id)
        updated: dict[tuple[int, ...], tuple[tuple[str, ...], tuple[str, ...]]] = {}
        for choice in combinations(ordered, len(ordered) // 2):
            choice_ids = tuple(sorted(record.record_id for record in choice))
            signature = tuple(
                sorted(
                    hashlib.sha256(f"{seed}:{group}:{record_id}".encode()).hexdigest()
                    for record_id in choice_ids
                )
            )
            increments = tuple(
                sum(record.workload_id == workload for record in choice)
                for workload in workloads
            )
            for counts, (selected, prior_signature) in states.items():
                new_counts = tuple(
                    left + right for left, right in zip(counts, increments, strict=True)
                )
                new_value = (selected + choice_ids, prior_signature + signature)
                if new_counts not in updated or new_value[1] < updated[new_counts][1]:
                    updated[new_counts] = new_value
        states = updated
    target_tuple = tuple(targets[workload] for workload in workloads)
    if target_tuple in states:
        evaluation_ids = set(states[target_tuple][0])
    else:
        best_counts = min(
            states,
            key=lambda counts: (
                sum(
                    abs(counts[index] - target_tuple[index])
                    for index in range(len(workloads))
                ),
                states[counts][1],
            ),
        )
        evaluation_ids = set(states[best_counts][0])
    split = {
        record.record_id: (
            "evaluation" if record.record_id in evaluation_ids else "development"
        )
        for record in records
    }
    if set(split.values()) != {"development", "evaluation"}:
        raise ValueError("frozen split failed to create both partitions")
    return split


def split_manifest(session: Path = SESSION) -> tuple[list[dict[str, Any]], str]:
    _, sample, _, _, _ = _validate_session(session)
    split = frozen_record_split(sample)
    rows = [
        {
            "record_id": record.record_id,
            "workload_id": record.workload_id,
            "diagnostic_group": record.repeatability_group,
            "source_stratum": record.stratum,
            "partition": split[record.record_id],
        }
        for record in sorted(sample, key=lambda item: item.record_id)
    ]
    return rows, canonical_hash({"seed": SPLIT_SEED, "rows": rows})


def fit_development_profile(
    trials: Sequence[ReplayTrial], development_record_ids: set[str]
) -> DevelopmentProfile:
    development = [trial for trial in trials if trial.record_id in development_record_ids]
    if not development:
        raise ValueError("development profile requires records")
    matched_events: dict[str, list[int]] = defaultdict(list)
    operator_series: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    costs: dict[tuple[str, str], list[float]] = defaultdict(list)
    reserves: dict[tuple[str, str], list[float]] = defaultdict(list)
    for trial in development:
        for predicate in trial.predicate_ids:
            separate = trial.separate[predicate]
            matched_events[predicate].append(
                int(separate.decisions[predicate] != trial.batch.decisions[predicate])
            )
            operator_series[(trial.record_id, predicate, "batch")].append(
                trial.batch.decisions[predicate]
            )
            operator_series[(trial.record_id, predicate, "separate")].append(
                separate.decisions[predicate]
            )
            costs[(trial.workload_id, predicate)].append(separate.cost_usd)
            reserves[(trial.workload_id, predicate)].append(separate.reserved_cost_usd)
    global_events = [event for values in matched_events.values() for event in values]
    global_series = [int(len(set(values)) > 1) for values in operator_series.values()]
    global_risk = max(mean(global_events), mean(global_series)) if global_events else 0.0
    estimates: dict[str, StabilityEstimate] = {}
    for predicate in sorted(matched_events):
        predicate_series = [
            values
            for (_, name, _), values in operator_series.items()
            if name == predicate
        ]
        disagreements = sum(matched_events[predicate])
        unstable = sum(len(set(values)) > 1 for values in predicate_series)
        comparison_rate = disagreements / len(matched_events[predicate])
        instability_rate = unstable / len(predicate_series)
        raw = max(comparison_rate, instability_rate)
        # One global pseudo-observation regularizes sparse predicates. This is an ordinal
        # development score, not a calibrated probability of semantic error.
        ordinal = (raw * len(matched_events[predicate]) + global_risk) / (
            len(matched_events[predicate]) + 1
        )
        estimates[predicate] = StabilityEstimate(
            predicate_id=predicate,
            matched_comparisons=len(matched_events[predicate]),
            between_operator_disagreements=disagreements,
            operator_series=len(predicate_series),
            unstable_operator_series=unstable,
            ordinal_risk_score=ordinal,
        )
    payload = {
        "source_record_ids": sorted(development_record_ids),
        "estimates": {
            key: estimate.__dict__ for key, estimate in sorted(estimates.items())
        },
        "predicted_costs": {
            f"{key[0]}::{key[1]}": mean(values) for key, values in sorted(costs.items())
        },
        "reserved_costs": {
            f"{key[0]}::{key[1]}": max(values) for key, values in sorted(reserves.items())
        },
        "global_ordinal_risk": global_risk,
    }
    return DevelopmentProfile(
        estimates=estimates,
        predicted_costs={key: mean(values) for key, values in costs.items()},
        reserved_costs={key: max(values) for key, values in reserves.items()},
        global_ordinal_risk=global_risk,
        source_record_ids=tuple(sorted(development_record_ids)),
        fingerprint=canonical_hash(payload),
    )


def uncertainty_score(probability: float) -> float:
    return 1.0 - min(abs(probability - THRESHOLD) / THRESHOLD, 1.0)


def query_sensitive_predicates(trial: ReplayTrial) -> set[str]:
    sensitive = set()
    for predicate in trial.predicate_ids:
        others = [name for name in trial.predicate_ids if name != predicate]
        if all(trial.batch.decisions[name] for name in others):
            sensitive.add(predicate)
    return sensitive


def _candidate_score(
    trial: ReplayTrial,
    predicate: str,
    spec: PolicySpec,
    profile: DevelopmentProfile,
) -> float:
    uncertainty = uncertainty_score(trial.batch.probabilities[predicate])
    stability = profile.estimates.get(predicate)
    stability_score = (
        stability.ordinal_risk_score if stability is not None else profile.global_ordinal_risk
    )
    score = 0.0
    if spec.use_uncertainty:
        score += 0.60 * uncertainty if spec.use_stability else uncertainty
    if spec.use_stability:
        score += 0.40 * stability_score
    if spec.use_query_impact and predicate not in query_sensitive_predicates(trial):
        score *= 0.20
    if spec.use_cost:
        estimated = profile.predicted_costs.get((trial.workload_id, predicate), 0.0)
        if estimated <= 0:
            return 0.0
        score /= estimated
    return score


def select_verifications(
    trial: ReplayTrial,
    spec: PolicySpec,
    profile: DevelopmentProfile,
    budget: ReplayBudget = EMPTY_REPLAY_BUDGET,
    physical_requests_per_predicate: int = 1,
) -> tuple[str, ...]:
    if physical_requests_per_predicate < 1:
        raise ValueError("physical requests per predicate must be positive")
    if spec.mode in {"always_batch", "always_separate"}:
        return ()
    candidates = []
    for predicate in trial.predicate_ids:
        distance = abs(trial.batch.probabilities[predicate] - THRESHOLD)
        if spec.margin is not None and distance > spec.margin + 1e-12:
            continue
        base_score = _candidate_score(trial, predicate, spec, profile)
        comparison_score = base_score
        if spec.use_cost:
            estimated = profile.predicted_costs.get((trial.workload_id, predicate), 0.0)
            comparison_score = base_score * estimated if estimated else 0.0
        if comparison_score < spec.minimum_ordinal_score:
            continue
        candidates.append((predicate, base_score, distance))
    candidates.sort(key=lambda row: (-row[1], row[2], row[0]))
    if spec.verify_complete_query and candidates:
        candidates = [
            (predicate, _candidate_score(trial, predicate, spec, profile), 0.0)
            for predicate in trial.predicate_ids
        ]
        candidates.sort(key=lambda row: (-row[1], row[0]))
    selected: list[str] = []
    reserved = 0.0
    reserved_requests = 0
    for predicate, _, _ in candidates:
        if spec.max_verifications is not None and len(selected) >= spec.max_verifications:
            break
        base_reservation = profile.reserved_costs.get((trial.workload_id, predicate))
        if base_reservation is None or base_reservation <= 0:
            continue
        reservation = base_reservation * physical_requests_per_predicate
        required_requests = physical_requests_per_predicate
        if (
            budget.max_verification_requests is not None
            and reserved_requests + required_requests > budget.max_verification_requests
        ):
            continue
        if (
            budget.max_reserved_verification_cost_usd is not None
            and reserved + reservation > budget.max_reserved_verification_cost_usd + 1e-15
        ):
            continue
        selected.append(predicate)
        reserved += reservation
        reserved_requests += required_requests
    return tuple(selected)


def _sum_usage(actions: Iterable[ActionObservation]) -> tuple[int, int, int, float]:
    values = list(actions)
    return (
        len(values),
        sum(action.input_tokens for action in values),
        sum(action.output_tokens for action in values),
        sum(action.cost_usd for action in values),
    )


def replay_trial(
    trial: ReplayTrial,
    spec: PolicySpec,
    profile: DevelopmentProfile,
    budget: ReplayBudget = EMPTY_REPLAY_BUDGET,
    reconciliation: ReconciliationRule = ReconciliationRule.TRUST_VERIFIED_SEPARATE,
    all_trials: Sequence[ReplayTrial] | None = None,
) -> dict[str, Any]:
    missing = sorted(set(trial.predicate_ids) - set(trial.separate))
    if missing:
        raise UnavailableCounterfactualError(
            f"counterfactual unavailable for {trial.record_id}/{trial.repetition}: {missing}"
        )
    reference = {name: trial.separate[name].decisions[name] for name in trial.predicate_ids}
    if spec.mode == "always_separate":
        acquired: list[ActionObservation] = []
        for predicate in trial.predicate_ids:
            action = trial.separate[predicate]
            acquired.append(action)
            if not action.decisions[predicate]:
                break
        requests, input_tokens, output_tokens, cost = _sum_usage(acquired)
        final_query: bool | None = all(
            action.decisions[action.predicate_ids[0]] for action in acquired
        )
        return _outcome_row(
            trial,
            spec,
            reference,
            final_predicates=reference,
            final_query=final_query,
            selected=tuple(action.predicate_ids[0] for action in acquired),
            requests=requests,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            reconciliation="sequential_separate_short_circuit",
        )

    requests_per_predicate = (
        3 if reconciliation == ReconciliationRule.REPEATED_SEPARATE_MAJORITY else 1
    )
    selected = select_verifications(
        trial,
        spec,
        profile,
        budget,
        physical_requests_per_predicate=requests_per_predicate,
    )
    reserved_verification_cost = sum(
        profile.reserved_costs[(trial.workload_id, predicate)] * requests_per_predicate
        for predicate in selected
    )
    reserved_verification_requests = len(selected) * requests_per_predicate
    final_predicates = dict(trial.batch.decisions)
    verification_actions: list[ActionObservation] = []
    disagreement_seen = False
    if reconciliation == ReconciliationRule.REPEATED_SEPARATE_MAJORITY and selected:
        if all_trials is None:
            raise ValueError("repeated reconciliation requires the complete trial collection")
        by_key = {
            (item.record_id, item.repetition): item
            for item in all_trials
            if item.record_id == trial.record_id
        }
        for predicate in selected:
            series = [
                by_key[(trial.record_id, repetition)].separate[predicate]
                for repetition in sorted(key[1] for key in by_key)
            ]
            if len(series) != 3:
                raise ValueError("repeated reconciliation requires all three recorded repetitions")
            verification_actions.extend(series)
            votes = sum(action.decisions[predicate] for action in series)
            majority = votes >= 2
            disagreement_seen |= majority != trial.batch.decisions[predicate]
            final_predicates[predicate] = majority
    else:
        for predicate in selected:
            action = trial.separate[predicate]
            verification_actions.append(action)
            verified = action.decisions[predicate]
            disagrees = verified != trial.batch.decisions[predicate]
            disagreement_seen |= disagrees
            if reconciliation == ReconciliationRule.TRUST_VERIFIED_SEPARATE:
                final_predicates[predicate] = verified
            elif reconciliation == ReconciliationRule.CONSERVATIVE_REJECT and disagrees:
                final_predicates[predicate] = False

    final_query: bool | None = all(final_predicates.values())
    if reconciliation == ReconciliationRule.ABSTAIN_ON_DISAGREEMENT and disagreement_seen:
        final_query = None
    actions = [trial.batch, *verification_actions]
    requests, input_tokens, output_tokens, cost = _sum_usage(actions)
    charged_verification_cost = sum(action.cost_usd for action in verification_actions)
    if len(verification_actions) > reserved_verification_requests:
        raise RuntimeError("verification request charge exceeded its reservation")
    if charged_verification_cost > reserved_verification_cost + 1e-15:
        raise RuntimeError("verification cost charge exceeded its reservation")
    return _outcome_row(
        trial,
        spec,
        reference,
        final_predicates=final_predicates,
        final_query=final_query,
        selected=selected,
        requests=requests,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost=cost,
        reconciliation=reconciliation.value,
        reserved_verification_requests=reserved_verification_requests,
        reserved_verification_cost_usd=reserved_verification_cost,
    )


def _outcome_row(
    trial: ReplayTrial,
    spec: PolicySpec,
    reference: Mapping[str, bool],
    final_predicates: Mapping[str, bool],
    final_query: bool | None,
    selected: tuple[str, ...],
    requests: int,
    input_tokens: int,
    output_tokens: int,
    cost: float,
    reconciliation: str,
    reserved_verification_requests: int = 0,
    reserved_verification_cost_usd: float = 0.0,
) -> dict[str, Any]:
    reference_query = all(reference.values())
    batch_query = trial.batch_query
    predicate_mismatches = sum(
        final_predicates[predicate] != reference[predicate] for predicate in trial.predicate_ids
    )
    query_mismatch = None if final_query is None else final_query != reference_query
    corrected = (
        batch_query != reference_query
        and final_query is not None
        and final_query == reference_query
    )
    harmful = (
        batch_query == reference_query
        and final_query is not None
        and final_query != reference_query
    )
    return {
        "record_id": trial.record_id,
        "workload_id": trial.workload_id,
        "diagnostic_group": trial.group,
        "source_stratum": trial.source_stratum,
        "repetition": trial.repetition,
        "policy": spec.name,
        "reconciliation": reconciliation,
        "selected_predicates": "|".join(selected),
        "verification_triggered": bool(selected) and spec.mode != "always_separate",
        "verification_requests": max(0, requests - 1) if spec.mode != "always_separate" else 0,
        "reserved_verification_requests": reserved_verification_requests,
        "reserved_verification_cost_usd": reserved_verification_cost_usd,
        "physical_requests": requests,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost,
        "batch_query": batch_query,
        "separate_reference_query": reference_query,
        "final_query": "ABSTAIN" if final_query is None else final_query,
        "query_mismatch_relative_to_separate": query_mismatch,
        "predicate_mismatches_relative_to_separate": predicate_mismatches,
        "corrected_query_mismatch_relative_to_separate": corrected,
        "introduced_query_mismatch_relative_to_separate": harmful,
        "unsupported_counterfactual": False,
        "semantic_accuracy": None,
    }


def replay_policies(
    trials: Sequence[ReplayTrial],
    evaluation_record_ids: set[str],
    profile: DevelopmentProfile,
    specs: Sequence[PolicySpec],
    budget: ReplayBudget = EMPTY_REPLAY_BUDGET,
    reconciliation: ReconciliationRule = ReconciliationRule.TRUST_VERIFIED_SEPARATE,
) -> list[dict[str, Any]]:
    rows = []
    for trial in trials:
        if trial.record_id not in evaluation_record_ids:
            continue
        for spec in specs:
            rows.append(
                replay_trial(
                    trial,
                    spec,
                    profile,
                    budget=budget,
                    reconciliation=reconciliation,
                    all_trials=trials,
                )
            )
    return rows


def empirical_cvar(values: Sequence[float], alpha: float = CVAR_ALPHA) -> float:
    """Average the worst ceil((1-alpha)*n) observations without expanding ties."""
    if not values:
        return math.nan
    if not 0 <= alpha < 1:
        raise ValueError("CVaR alpha must be in [0, 1)")
    ordered = sorted(values, reverse=True)
    tail = max(1, math.ceil((1.0 - alpha) * len(ordered)))
    return mean(ordered[:tail])


def summarize_outcomes(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["policy"], "diagnostic_fixed_mix", "all")].append(row)
        grouped[(row["policy"], "workload", row["workload_id"])].append(row)
        grouped[(row["policy"], "diagnostic_group", row["diagnostic_group"])].append(row)
    summaries = []
    for (policy, scope_type, scope_value), values in sorted(grouped.items()):
        query_values = [
            float(row["query_mismatch_relative_to_separate"])
            for row in values
            if row["query_mismatch_relative_to_separate"] is not None
        ]
        losses_by_record: dict[str, list[float]] = defaultdict(list)
        for row in values:
            if row["query_mismatch_relative_to_separate"] is not None:
                losses_by_record[row["record_id"]].append(
                    float(row["query_mismatch_relative_to_separate"])
                )
        record_losses = [mean(losses) for losses in losses_by_record.values()]
        unique_records = len({row["record_id"] for row in values})
        summaries.append(
            {
                "policy": policy,
                "scope_type": scope_type,
                "scope_value": scope_value,
                "unique_records": unique_records,
                "dependent_repetition_trials": len(values),
                "mean_physical_requests": mean(row["physical_requests"] for row in values),
                "mean_input_tokens": mean(row["input_tokens"] for row in values),
                "mean_output_tokens": mean(row["output_tokens"] for row in values),
                "mean_cost_usd": mean(row["cost_usd"] for row in values),
                "verification_trigger_rate": mean(
                    float(row["verification_triggered"]) for row in values
                ),
                "mean_verification_requests": mean(
                    row["verification_requests"] for row in values
                ),
                "query_mismatch_count_relative_to_separate": sum(query_values),
                "query_mismatch_rate_relative_to_separate": (
                    mean(query_values) if query_values else None
                ),
                "abstention_count": sum(row["final_query"] == "ABSTAIN" for row in values),
                "corrected_query_mismatches": sum(
                    row["corrected_query_mismatch_relative_to_separate"] for row in values
                ),
                "introduced_query_mismatches": sum(
                    row["introduced_query_mismatch_relative_to_separate"] for row in values
                ),
                "mean_predicate_mismatches_relative_to_separate": mean(
                    row["predicate_mismatches_relative_to_separate"] for row in values
                ),
                "verification_yield": (
                    sum(row["corrected_query_mismatch_relative_to_separate"] for row in values)
                    / sum(row["verification_requests"] for row in values)
                    if sum(row["verification_requests"] for row in values)
                    else None
                ),
                "consistency_loss_cvar_90": empirical_cvar(record_losses),
                "record_level_consistency_loss_cvar_90": empirical_cvar(record_losses),
                "trial_level_consistency_loss_cvar_90_diagnostic": empirical_cvar(
                    query_values
                ),
                "cvar_aggregation_unit": "independent_record_mean_across_repetitions",
                "cvar_alpha": CVAR_ALPHA,
                "cvar_tail_count": max(
                    1, math.ceil((1.0 - CVAR_ALPHA) * len(record_losses))
                ),
                "trial_level_cvar_tail_count": max(
                    1, math.ceil((1.0 - CVAR_ALPHA) * len(query_values))
                ),
                "semantic_accuracy": None,
                "population_rate_interpretation": False,
            }
        )
    return summaries


def paired_bootstrap_comparisons(
    rows: Sequence[dict[str, Any]],
    baseline: str = "always_batch",
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    by_policy_record: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_policy_record[(row["policy"], row["record_id"])].append(row)
    policies = sorted({row["policy"] for row in rows if row["policy"] != baseline})
    records = sorted({row["record_id"] for row in rows})

    def record_metric(policy: str, record_id: str, field: str) -> float:
        values = by_policy_record[(policy, record_id)]
        if field == "query_mismatch_relative_to_separate":
            usable = [row[field] for row in values if row[field] is not None]
            return mean(float(value) for value in usable) if usable else math.nan
        return mean(float(row[field]) for row in values)

    randomizer = random.Random(seed)
    output = []
    for policy in policies:
        for field in ("cost_usd", "physical_requests", "query_mismatch_relative_to_separate"):
            paired = [
                (
                    record_metric(policy, record_id, field),
                    record_metric(baseline, record_id, field),
                )
                for record_id in records
            ]
            paired = [pair for pair in paired if not any(math.isnan(value) for value in pair)]
            observed = mean(left - right for left, right in paired)
            samples = []
            for _ in range(iterations):
                selected = [paired[randomizer.randrange(len(paired))] for _ in paired]
                samples.append(mean(left - right for left, right in selected))
            samples.sort()
            lower = samples[int(0.025 * (iterations - 1))]
            upper = samples[int(0.975 * (iterations - 1))]
            output.append(
                {
                    "policy": policy,
                    "baseline": baseline,
                    "metric": field,
                    "independent_record_pairs": len(paired),
                    "mean_paired_difference": observed,
                    "bootstrap_95pct_lower": lower,
                    "bootstrap_95pct_upper": upper,
                    "repetitions_aggregated_within_record": True,
                }
            )
    return output


def experiment_fingerprint(
    metadata: Mapping[str, Any],
    split_fingerprint: str,
    profile: DevelopmentProfile,
    code_provenance: Mapping[str, Any],
) -> str:
    return canonical_hash(
        {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "experiment_id": "semanticflow-m5.3.3-offline-corrected-v2",
            "metadata": dict(metadata),
            "code_provenance": dict(code_provenance),
            "split_seed": SPLIT_SEED,
            "record_partition_fingerprint": split_fingerprint,
            "development_profile_fingerprint": profile.fingerprint,
            "policies": [spec.__dict__ for spec in frozen_policy_specs()],
            "reconciliation_configurations": [rule.value for rule in ReconciliationRule],
            "margin_sensitivity_grid": MARGIN_SENSITIVITY_GRID,
            "verification_budget_grid": VERIFICATION_BUDGET_GRID,
            "threshold": THRESHOLD,
            "bootstrap": {
                "seed": BOOTSTRAP_SEED,
                "iterations": BOOTSTRAP_ITERATIONS,
                "aggregation_unit": "independent_record",
            },
            "cvar": {
                "alpha": CVAR_ALPHA,
                "primary_aggregation_unit": "independent_record_mean_across_repetitions",
                "tail_rounding": "ceil((1-alpha)*n), minimum one",
                "ties": "fixed tail count; boundary ties are not expanded",
            },
        }
    )
