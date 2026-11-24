from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, model_validator

from semanticflow.optimizer.m52_evidence import EvidenceTrack
from semanticflow.optimizer.m53_evidence import EvidenceRecord, load_stage_d_evidence
from semanticflow.optimizer.m522_action_universe import (
    AuthorizedActionUniverse,
    AuthorizedLiveAction,
    LiveMeasurementType,
    PhysicalOperatorType,
    action_identity,
    universe_fingerprint,
)
from semanticflow.optimizer.m522_session import AppendOnlyEventLog
from semanticflow.optimizer.m531_analysis import load_fresh_evidence
from semanticflow.optimizer.m531_live import _event_state
from semanticflow.optimizer.m531_protocol import (
    DATA_DIRECTORY,
    MODEL,
    THRESHOLD,
    FreshRecord,
    _enrichment_score,
    _predicate_instructions,
    _workloads,
    build_experiment,
    canonical_hash,
    file_hash,
    historical_provider_identities,
)

ROOT = Path(__file__).resolve().parents[3]
M531_SESSION = ROOT / "results" / "milestone_5_3_1" / "live_validation_session_01"
EXPERIMENT_ID = "semanticflow-m5.3.2-repeatability-v1"
TARGETED_EXPERIMENT_ID = "semanticflow-m5.3.2-targeted-false-negative-validation-v1"
REPEATABILITY_SEED = 53201
REPETITIONS = 3
MAX_RETRIES = 2
TARGET_PER_GROUP = 8
TARGETED_SELECTION_SEED = 53202
TARGETED_PER_WORKLOAD = 100
TARGETED_REPRESENTATIVE_PER_WORKLOAD = 50
TARGETED_RISK_PER_WORKLOAD = 50


@dataclass(frozen=True)
class RepeatabilityRecord:
    workload_id: str
    dataset: str
    record_id: str
    text: str
    text_sha256: str
    stratum: str
    repeatability_group: str
    selection_score: float


class HumanReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["m5.3.2-human-review-v1"] = "m5.3.2-human-review-v1"
    reviewer_id: str = ""
    record_id: str
    predicate_judgments: dict[str, Literal["TRUE", "FALSE", "AMBIGUOUS"]] = {}
    complete_query_judgment: Literal["TRUE", "FALSE", "AMBIGUOUS"] | None = None
    explanation: str = ""
    confidence: Literal["LOW", "MEDIUM", "HIGH"] | None = None
    rubric_sufficient: bool | None = None
    timestamp_utc: str | None = None
    review_status: Literal[
        "PENDING_REVIEW", "REVIEWED", "NEEDS_ADJUDICATION", "INSUFFICIENT_CONTEXT"
    ] = "PENDING_REVIEW"

    @model_validator(mode="after")
    def validate_completed_review(self) -> HumanReviewDecision:
        if self.review_status == "REVIEWED":
            if not self.reviewer_id.strip():
                raise ValueError("reviewed decisions require a reviewer identifier")
            if not self.predicate_judgments or self.complete_query_judgment is None:
                raise ValueError(
                    "reviewed decisions require predicate and complete-query judgments"
                )
            if not self.explanation.strip() or self.confidence is None:
                raise ValueError("reviewed decisions require explanation and confidence")
            if self.rubric_sufficient is None or self.timestamp_utc is None:
                raise ValueError("reviewed decisions require rubric sufficiency and timestamp")
            datetime.fromisoformat(self.timestamp_utc.replace("Z", "+00:00"))
        return self


def _source_records() -> dict[str, FreshRecord]:
    _, records, _, _ = build_experiment()
    return {record.record_id: record for record in records}


def _live_state() -> tuple[dict[str, Any], dict[str, Any]]:
    events = AppendOnlyEventLog(M531_SESSION / "execution_events.jsonl").read()
    state = _event_state(events)
    response_timestamps = {
        str(event.payload["action_id"]): event.timestamp
        for event in events
        if event.event_type == "provider_response_persisted"
    }
    return state, response_timestamps


def reconstruct_disagreements() -> list[dict[str, Any]]:
    records, coverage = load_fresh_evidence(M531_SESSION)
    if coverage["fully_paired_records"] != 300 or coverage["session_status"] != "COMPLETE":
        raise RuntimeError("M5.3.1 source session is not a complete 300-record session")
    disagreements = [record for record in records if record.predicate_disagreement_count]
    if (
        len(disagreements) != 8
        or sum(record.query_disagreement for record in disagreements) != 2
        or sum(record.false_negative for record in disagreements) != 0
    ):
        raise RuntimeError("reconstructed M5.3.1 disagreement counts differ from committed report")
    config, _, universe, plan = build_experiment()
    actions = {action.action_id: action for action in universe.actions}
    roles = {row["action_id"]: row for row in plan}
    sources = _source_records()
    state, timestamps = _live_state()
    output: list[dict[str, Any]] = []
    for record in sorted(disagreements, key=lambda item: item.record_id):
        source = sources[record.record_id]
        disagreeing = [
            predicate
            for predicate in record.predicate_ids
            if record.separate_decisions[predicate] != record.batch_decisions[predicate]
        ]
        request_details = []
        for request_id in record.request_ids:
            action = actions[request_id]
            response = state["responses"][request_id]
            receipt = state["receipts"][request_id]
            request_details.append(
                {
                    "action_id": request_id,
                    "role": roles[request_id]["role"],
                    "predicate_ids": list(action.predicate_ids),
                    "operator": action.physical_operator.value,
                    "response_identity": response["response_identity"],
                    "raw_response_reference": (
                        "results/milestone_5_3_1/live_validation_session_01/"
                        f"execution_events.jsonl#action_id={request_id}"
                    ),
                    "raw_provider_response": response["raw_provider_response"],
                    "probabilities": receipt["probabilities"],
                    "decisions": receipt["decisions"],
                    "input_tokens": receipt["input_tokens"],
                    "output_tokens": receipt["output_tokens"],
                    "token_priced_cost_usd": receipt["token_priced_cost_usd"],
                    "provider_response_timestamp_utc": timestamps[request_id],
                }
            )
        output.append(
            {
                "schema_version": "m5.3.2-reconstructed-disagreement-v1",
                "record_id": record.record_id,
                "dataset": record.dataset,
                "workload_id": record.workload_id,
                "source_stratum": record.partition,
                "source_text_sha256": source.text_sha256,
                "original_text": source.text,
                "threshold": THRESHOLD,
                "model": MODEL,
                "predicate_ids": list(record.predicate_ids),
                "predicate_instructions": {
                    predicate: next(
                        action.predicate_instructions[0]
                        for action in actions.values()
                        if action.record_id == record.record_id
                        and action.predicate_ids == (predicate,)
                    )
                    for predicate in record.predicate_ids
                },
                "separate_probabilities": record.separate_probabilities,
                "batched_probabilities": record.batch_probabilities,
                "separate_decisions": record.separate_decisions,
                "batched_decisions": record.batch_decisions,
                "separate_query_positive": record.separate_query_positive,
                "batched_query_positive": record.batch_query_positive,
                "disagreeing_predicates": disagreeing,
                "predicate_disagreement_count": record.predicate_disagreement_count,
                "complete_query_disagreement": record.query_disagreement,
                "batching_false_negative_relative_to_separate": record.false_negative,
                "batching_false_positive_relative_to_separate": record.false_positive,
                "decision_margins": {
                    predicate: {
                        "separate": record.separate_probabilities[predicate] - THRESHOLD,
                        "batched": record.batch_probabilities[predicate] - THRESHOLD,
                    }
                    for predicate in record.predicate_ids
                },
                "prompt_configuration_hash": canonical_hash(
                    {
                        "threshold": THRESHOLD,
                        "model": MODEL,
                        "instructions": [
                            actions[request_id].predicate_instructions
                            for request_id in record.request_ids
                        ],
                    }
                ),
                "m531_configuration_fingerprint": config["configuration_fingerprint"],
                "m531_action_universe_fingerprint": universe.universe_fingerprint,
                "requests": request_details,
            }
        )
    return output


def disagreement_characteristics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    characteristics = []
    for row in rows:
        text = str(row["original_text"])
        all_margins = [
            abs(float(margin))
            for values in row["decision_margins"].values()
            for margin in values.values()
        ]
        lowered = text.lower()
        characteristics.append(
            {
                "record_id": row["record_id"],
                "workload_id": row["workload_id"],
                "source_stratum": row["source_stratum"],
                "text_length_characters": len(text),
                "minimum_operator_margin": min(all_margins),
                "all_disagreements_within_0_10_of_threshold": all(
                    abs(float(row[f"{operator}_probabilities"][predicate]) - THRESHOLD) <= 0.10
                    for predicate in row["disagreeing_predicates"]
                    for operator in ("separate", "batched")
                ),
                "contains_negation_marker": any(
                    token in lowered for token in (" not ", "n't", " no ", "never", "don't")
                ),
                "contains_conditional_marker": any(
                    token in lowered for token in (" if ", "maybe", "unless", "would")
                ),
                "multi_clause_marker": any(token in text for token in (",", ";", " but ", " and ")),
                "query_membership_changed": row["complete_query_disagreement"],
                "candidate_explanation": (
                    "threshold crossing under small probability shift; "
                    "semantic cause requires review"
                ),
            }
        )
    return characteristics


def make_review_packages(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    packages: list[dict[str, Any]] = []
    templates: list[dict[str, Any]] = []
    reveals: list[dict[str, Any]] = []
    for row in rows:
        alternatives = {}
        reveal_key = {}
        for predicate in row["predicate_ids"]:
            separate = bool(row["separate_decisions"][predicate])
            batched = bool(row["batched_decisions"][predicate])
            digest = hashlib.sha256(f"{row['record_id']}:{predicate}".encode()).hexdigest()
            swap = int(digest, 16) % 2
            alternatives[predicate] = {
                "alternative_A": batched if swap else separate,
                "alternative_B": separate if swap else batched,
            }
            reveal_key[predicate] = {
                "alternative_A": "batched" if swap else "separate",
                "alternative_B": "separate" if swap else "batched",
            }
        packages.append(
            {
                "schema_version": "m5.3.2-blind-review-package-v1",
                "record_id": row["record_id"],
                "workload_id": row["workload_id"],
                "source_stratum": row["source_stratum"],
                "original_text": row["original_text"],
                "semantic_query": " AND ".join(row["predicate_ids"]),
                "predicate_instructions": row["predicate_instructions"],
                "blind_conflicting_alternatives": alternatives,
                "disagreeing_predicates": row["disagreeing_predicates"],
                "task_instructions": (
                    "Judge every predicate from the text and rubric before opening "
                    "the separately stored operator reveal. "
                    "TRUE requires probability semantics at or above the frozen 0.50 threshold."
                ),
                "operator_identity_included": False,
            }
        )
        reveals.append(
            {
                "record_id": row["record_id"],
                "open_only_after_initial_review": True,
                "mapping": reveal_key,
                "separate_probabilities": row["separate_probabilities"],
                "batched_probabilities": row["batched_probabilities"],
                "separate_query_positive": row["separate_query_positive"],
                "batched_query_positive": row["batched_query_positive"],
                "full_persisted_requests": row["requests"],
            }
        )
        templates.append(HumanReviewDecision(record_id=row["record_id"]).model_dump(mode="json"))
    return packages, templates, reveals


def import_human_reviews(
    decisions: list[dict[str, Any]], disagreement_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    known = {row["record_id"]: row for row in disagreement_rows}
    seen: set[tuple[str, str]] = set()
    output = []
    for raw in decisions:
        decision = HumanReviewDecision.model_validate(raw)
        if decision.record_id not in known:
            raise ValueError("review refers to a record outside the reconstructed disagreement set")
        key = (decision.reviewer_id, decision.record_id)
        if decision.reviewer_id and key in seen:
            raise ValueError("duplicate reviewer/record decision")
        seen.add(key)
        expected = set(known[decision.record_id]["predicate_ids"])
        if decision.review_status == "REVIEWED" and set(decision.predicate_judgments) != expected:
            raise ValueError("completed review does not cover the exact predicate group")
        output.append(decision.model_dump(mode="json"))
    return output


def derive_human_classifications(
    decisions: list[dict[str, Any]], disagreement_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    validated = import_human_reviews(decisions, disagreement_rows)
    evidence = {row["record_id"]: row for row in disagreement_rows}
    output = []
    for decision in validated:
        row = evidence[decision["record_id"]]
        if decision["review_status"] == "PENDING_REVIEW":
            classification = "unresolved"
        elif decision["review_status"] == "INSUFFICIENT_CONTEXT":
            classification = "insufficient_evidence"
        elif decision["review_status"] == "NEEDS_ADJUDICATION":
            classification = "unresolved"
        else:
            predicate_classes = []
            for predicate in row["disagreeing_predicates"]:
                judgment = decision["predicate_judgments"][predicate]
                if judgment == "AMBIGUOUS":
                    predicate_classes.append("both_acceptable_rubric_ambiguous")
                    continue
                human = judgment == "TRUE"
                separate = bool(row["separate_decisions"][predicate])
                batched = bool(row["batched_decisions"][predicate])
                if separate == human and batched != human:
                    predicate_classes.append("separate_correct_batch_incorrect")
                elif batched == human and separate != human:
                    predicate_classes.append("batch_correct_separate_incorrect")
                elif separate != human and batched != human:
                    predicate_classes.append("both_incorrect")
                else:
                    predicate_classes.append("unresolved")
            classification = (
                predicate_classes[0]
                if len(set(predicate_classes)) == 1
                else "mixed_predicate_classifications"
            )
        output.append(
            {
                "reviewer_id": decision["reviewer_id"],
                "record_id": decision["record_id"],
                "review_status": decision["review_status"],
                "derived_classification": classification,
                "human_complete_query_judgment": decision["complete_query_judgment"],
                "query_membership_disagreement": row["complete_query_disagreement"],
            }
        )
    return output


def _records_by_id() -> dict[str, EvidenceRecord]:
    records, _ = load_fresh_evidence(M531_SESSION)
    return {record.record_id: record for record in records}


def select_repeatability_sample() -> tuple[RepeatabilityRecord, ...]:
    evidence = _records_by_id()
    sources = _source_records()
    disagreements = [record for record in evidence.values() if record.predicate_disagreement_count]
    wanted = Counter(record.workload_id for record in disagreements)
    selected: list[RepeatabilityRecord] = []
    used: set[str] = set()

    def add(record: EvidenceRecord, group: str, score: float) -> None:
        source = sources[record.record_id]
        selected.append(
            RepeatabilityRecord(
                workload_id=record.workload_id,
                dataset=record.dataset,
                record_id=record.record_id,
                text=source.text,
                text_sha256=source.text_sha256,
                stratum=record.partition,
                repeatability_group=group,
                selection_score=score,
            )
        )
        used.add(record.record_id)

    for record in sorted(disagreements, key=lambda item: item.record_id):
        add(record, "observed_disagreement", record.predicate_disagreement_count)

    agreements = [record for record in evidence.values() if not record.predicate_disagreement_count]
    for group in ("near_threshold_agreement", "high_confidence_agreement"):
        for workload_id, count in sorted(wanted.items()):
            candidates = [
                record
                for record in agreements
                if record.workload_id == workload_id and record.record_id not in used
            ]

            def margin(record: EvidenceRecord) -> float:
                return min(
                    abs(probability - THRESHOLD)
                    for probability in (
                        *record.separate_probabilities.values(),
                        *record.batch_probabilities.values(),
                    )
                )

            candidates.sort(
                key=lambda record: (
                    margin(record) if group == "near_threshold_agreement" else -margin(record),
                    record.partition,
                    record.record_id,
                )
            )
            for record in candidates[:count]:
                add(record, group, margin(record))

    positive_candidates = [
        record
        for record in evidence.values()
        if record.separate_query_positive and record.record_id not in used
    ]
    allocation = {
        "m51_banking_card_unauthorized_refund": 2,
        "m51_beauty_failure_usability": 3,
        "m51_sms_prize_urgency_contact": 3,
    }
    for workload_id, count in allocation.items():
        candidates = sorted(
            (record for record in positive_candidates if record.workload_id == workload_id),
            key=lambda record: (
                min(record.separate_probabilities.values()),
                record.partition,
                record.record_id,
            ),
        )
        if len(candidates) < count:
            raise RuntimeError(f"insufficient disjoint complete-query positives for {workload_id}")
        for record in candidates[:count]:
            add(record, "complete_query_positive", min(record.separate_probabilities.values()))
    if len(selected) != 4 * TARGET_PER_GROUP or len(used) != len(selected):
        raise RuntimeError("repeatability sample does not contain 32 unique records")
    return tuple(selected)


def _historical_action_costs() -> dict[tuple[str, str], dict[str, float]]:
    _, _, universe, plan = build_experiment()
    roles = {row["action_id"]: row["role"] for row in plan}
    actions = {action.action_id: action for action in universe.actions}
    state, _ = _live_state()
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for action_id, receipt in state["receipts"].items():
        role = "batch" if roles[action_id] == "complete_multi_predicate" else "single"
        grouped[(actions[action_id].workload_id, role)].append(receipt)
    output = {}
    for key, receipts in grouped.items():
        output[key] = {
            "input_tokens": sum(row["input_tokens"] for row in receipts) / len(receipts),
            "output_tokens": sum(row["output_tokens"] for row in receipts) / len(receipts),
            "cost_usd": sum(row["token_priced_cost_usd"] for row in receipts) / len(receipts),
            "maximum_cost_usd": max(row["token_priced_cost_usd"] for row in receipts),
        }
    return output


def build_repeatability_experiment() -> tuple[
    dict[str, Any], tuple[RepeatabilityRecord, ...], AuthorizedActionUniverse, list[dict[str, Any]]
]:
    sample = select_repeatability_sample()
    instructions = _predicate_instructions()
    workloads = {str(row["id"]): row for row in _workloads()}
    historical_costs = _historical_action_costs()
    actions: list[AuthorizedLiveAction] = []
    plan: list[dict[str, Any]] = []
    for record_index, record in enumerate(sample):
        predicates = tuple(map(str, workloads[record.workload_id]["predicate_ids"]))
        for repetition in range(1, REPETITIONS + 1):
            batch_first = (record_index + repetition) % 2 == 0
            operators = ["batch", *predicates] if batch_first else [*predicates, "batch"]
            for order_index, operator in enumerate(operators):
                is_batch = operator == "batch"
                predicate_ids = predicates if is_batch else (operator,)
                role = "repeat_batch" if is_batch else "repeat_separate"
                identity = action_identity(
                    {
                        "experiment": EXPERIMENT_ID,
                        "record": record.record_id,
                        "repetition": repetition,
                        "role": role,
                        "predicates": predicate_ids,
                    }
                )
                estimate = historical_costs[(record.workload_id, "batch" if is_batch else "single")]
                action = AuthorizedLiveAction(
                    action_id=identity,
                    workload_id=record.workload_id,
                    dataset=record.dataset,
                    source_partition=f"{record.repeatability_group}|{record.stratum}",
                    record_id=record.record_id,
                    record_text_sha256=record.text_sha256,
                    measurement_type=(
                        LiveMeasurementType.REPRESENTATIVE_CANDIDATE
                        if is_batch
                        else LiveMeasurementType.REPRESENTATIVE_REFERENCE
                    ),
                    physical_operator=(
                        PhysicalOperatorType.MULTI_DECISION
                        if is_batch
                        else PhysicalOperatorType.SINGLE
                    ),
                    track=EvidenceTrack.CERTIFICATION,
                    predicate_ids=predicate_ids,
                    predicate_instructions=tuple(
                        instructions[record.dataset][predicate] for predicate in predicate_ids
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
                        "action_id": identity,
                        "repeatability_group": record.repeatability_group,
                        "original_stratum": record.stratum,
                        "repetition": repetition,
                        "execution_order": len(plan),
                        "within_record_order": order_index,
                        "role": role,
                        "predicate_group": "|".join(predicate_ids),
                        "maximum_reserved_cost_usd": float(estimate["maximum_cost_usd"]) * 1.15,
                    }
                )
    universe = AuthorizedActionUniverse(
        experiment_id=EXPERIMENT_ID,
        actions=tuple(actions),
        maximum_actions_per_record=12,
        universe_fingerprint=universe_fingerprint(EXPERIMENT_ID, actions),
    )
    forecast = sum(action.predicted_cost_usd for action in actions)
    reserved = sum(row["maximum_reserved_cost_usd"] for row in plan)
    hard_cost = math.ceil(max(forecast * 1.25, reserved) * 1_000_000_000) / 1_000_000_000
    m531_config = json.loads((M531_SESSION / "frozen_experiment_config.json").read_text("utf-8"))
    config: dict[str, Any] = {
        "schema_version": "m5.3.2-frozen-repeatability-v1",
        "experiment_id": EXPERIMENT_ID,
        "model": MODEL,
        "threshold": THRESHOLD,
        "selection_seed": REPEATABILITY_SEED,
        "repetitions_per_operator": REPETITIONS,
        "maximum_retries_per_request": MAX_RETRIES,
        "selected_records": len(sample),
        "group_counts": dict(Counter(record.repeatability_group for record in sample)),
        "request_count": len(actions),
        "maximum_unique_requests": len(actions),
        "maximum_http_attempts": len(actions) * (MAX_RETRIES + 1),
        "forecast_input_tokens": sum(action.predicted_input_tokens for action in actions),
        "forecast_output_tokens": sum(action.predicted_output_tokens for action in actions),
        "forecast_token_priced_cost_usd": forecast,
        "maximum_reserved_cost_usd": reserved,
        "default_hard_cost_usd": hard_cost,
        "execution_order": "deterministic counterbalanced separate-first/batch-first",
        "action_universe_fingerprint": universe.universe_fingerprint,
        "m531_configuration_fingerprint": m531_config["configuration_fingerprint"],
        "m531_action_universe_fingerprint": m531_config["action_universe_fingerprint"],
        "source_code_sha256": {
            "src/semanticflow/optimizer/m532_protocol.py": file_hash(Path(__file__)),
            "src/semanticflow/optimizer/m522_live_acquisition.py": file_hash(
                ROOT / "src/semanticflow/optimizer/m522_live_acquisition.py"
            ),
            "configs/milestone_5_1/workloads.yaml": file_hash(
                ROOT / "configs/milestone_5_1/workloads.yaml"
            ),
        },
    }
    config["configuration_fingerprint"] = canonical_hash(config)
    action_index = {action.action_id: action for action in actions}
    plan_rows = [
        {
            **row,
            "workload_id": action_index[row["action_id"]].workload_id,
            "dataset": action_index[row["action_id"]].dataset,
            "record_id": action_index[row["action_id"]].record_id,
            "record_text_sha256": action_index[row["action_id"]].record_text_sha256,
            "physical_operator": action_index[row["action_id"]].physical_operator.value,
            "predicted_input_tokens": action_index[row["action_id"]].predicted_input_tokens,
            "predicted_output_tokens": action_index[row["action_id"]].predicted_output_tokens,
            "predicted_cost_usd": action_index[row["action_id"]].predicted_cost_usd,
            "maximum_attempts": action_index[row["action_id"]].maximum_attempts,
        }
        for row in plan
    ]
    return config, sample, universe, plan_rows


def _load_text(record_id: str) -> str:
    dataset = record_id.split(":", 1)[0]
    for path in sorted((ROOT / "data").glob(f"milestone_*/{dataset}.parquet")):
        table = pq.read_table(path)
        for row in table.to_pylist():
            if str(row["review_id"]) == record_id:
                return str(row["review_text"])
    raise KeyError(record_id)


def historical_false_negatives() -> list[dict[str, Any]]:
    rows = []
    for record in load_stage_d_evidence():
        if not record.false_negative:
            continue
        disagreeing = [
            predicate
            for predicate in record.predicate_ids
            if record.separate_decisions[predicate] != record.batch_decisions[predicate]
        ]
        rows.append(
            {
                "schema_version": "m5.3.2-historical-false-negative-v1",
                "evidence_category": "historical_m5.1_evaluation",
                "workload_id": record.workload_id,
                "dataset": record.dataset,
                "record_id": record.record_id,
                "original_text": _load_text(record.record_id),
                "predicate_ids": list(record.predicate_ids),
                "causal_predicates": disagreeing,
                "separate_probabilities": record.separate_probabilities,
                "batched_probabilities": record.batch_probabilities,
                "separate_decisions": record.separate_decisions,
                "batched_decisions": record.batch_decisions,
                "separate_query_positive": True,
                "batched_query_positive": False,
                "model": MODEL,
                "threshold": THRESHOLD,
                "prompt_template_version": "m5-conjunction-v1",
                "m531_configuration_compatibility": (
                    "compatible model, threshold, predicate group, and prompt template"
                ),
                "request_ids": list(record.request_ids),
            }
        )
    if len(rows) != 2 or len({row["record_id"] for row in rows}) != 2:
        raise RuntimeError("expected two unique historical M5.1 batching false negatives")
    return rows


def risk_score(screen_probability: float, followup_cost_usd: float) -> float:
    positive_necessity = max(0.0, min(1.0, screen_probability))
    threshold_vulnerability = max(0.0, 1.0 - abs(screen_probability - THRESHOLD) / 0.5)
    return (
        positive_necessity * (0.35 + 0.65 * threshold_vulnerability) / max(followup_cost_usd, 1e-12)
    )


def compare_false_negative_policies() -> list[dict[str, Any]]:
    records = tuple(load_stage_d_evidence())
    budgets = (10, 20, 50, 100)
    seeds = tuple(range(53201, 53251))
    rows: list[dict[str, Any]] = []
    for workload_id in sorted({record.workload_id for record in records}):
        pool = tuple(record for record in records if record.workload_id == workload_id)
        for seed in seeds:
            shuffled = list(pool)
            random.Random(seed).shuffle(shuffled)
            rankings = {
                "uniform_random": shuffled,
                "uncertainty": sorted(
                    pool,
                    key=lambda item: (
                        abs(item.screen_probability - THRESHOLD),
                        item.record_id,
                    ),
                ),
                "positive_oriented": sorted(
                    pool, key=lambda item: (-item.screen_probability, item.record_id)
                ),
                "weighted_hybrid": sorted(
                    pool,
                    key=lambda item: (
                        -(
                            0.5 * (1 - 2 * abs(item.screen_probability - THRESHOLD))
                            + 0.5 * item.screen_probability
                        )
                        / max(item.followup_usage.cost_usd, 1e-12),
                        item.record_id,
                    ),
                ),
                "false_negative_risk": sorted(
                    pool,
                    key=lambda item: (
                        -risk_score(item.screen_probability, item.followup_usage.cost_usd),
                        item.record_id,
                    ),
                ),
            }
            for policy, ordered in rankings.items():
                for budget in budgets:
                    selected = ordered[:budget]
                    rows.append(
                        {
                            "evidence_category": (
                                "historical_m5.1_evaluation_repurposed_for_development"
                            ),
                            "workload_id": workload_id,
                            "policy": policy,
                            "seed": seed,
                            "record_budget": budget,
                            "selected_records": len(selected),
                            "false_negatives_found": sum(
                                record.false_negative for record in selected
                            ),
                            "query_disagreements_found": sum(
                                record.query_disagreement for record in selected
                            ),
                            "predicate_disagreement_records_found": sum(
                                bool(record.predicate_disagreement_count) for record in selected
                            ),
                            "separate_query_positives_found": sum(
                                record.separate_query_positive for record in selected
                            ),
                            "observed_followup_cost_usd": sum(
                                record.followup_usage.cost_usd for record in selected
                            ),
                        }
                    )
    return rows


def _prior_m531_identities() -> tuple[set[str], set[str]]:
    _, records, _, _ = build_experiment()
    return {record.record_id for record in records}, {record.text_sha256 for record in records}


def select_independent_targeted_candidates() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prior_ids, prior_hashes, _ = historical_provider_identities()
    m531_ids, m531_hashes = _prior_m531_identities()
    excluded_ids = prior_ids | m531_ids
    excluded_hashes = prior_hashes | m531_hashes
    selected: list[dict[str, Any]] = []
    eligibility = {}
    for workload in _workloads():
        workload_id = str(workload["id"])
        dataset = str(workload["dataset"])
        candidates = [
            row
            for row in pq.read_table(DATA_DIRECTORY / f"{dataset}.parquet").to_pylist()
            if str(row["review_id"]) not in excluded_ids
            and str(row["text_sha256"]) not in excluded_hashes
        ]
        rng = random.Random(TARGETED_SELECTION_SEED + sum(map(ord, workload_id)))
        ordered = sorted(candidates, key=lambda row: str(row["review_id"]))
        rng.shuffle(ordered)
        representative = ordered[:TARGETED_REPRESENTATIVE_PER_WORKLOAD]
        used = {str(row["review_id"]) for row in representative}
        remaining = [row for row in candidates if str(row["review_id"]) not in used]
        targeted = sorted(
            remaining,
            key=lambda row: (
                -_enrichment_score(workload_id, str(row["review_text"])),
                str(row["text_sha256"]),
            ),
        )[:TARGETED_RISK_PER_WORKLOAD]
        for stratum, rows in (
            ("representative_random", representative),
            ("risk_targeted", targeted),
        ):
            for row in rows:
                selected.append(
                    {
                        "workload_id": workload_id,
                        "dataset": dataset,
                        "record_id": str(row["review_id"]),
                        "source_record_id": str(row["source_record_id"]),
                        "text_sha256": str(row["text_sha256"]),
                        "source_partition": str(row["partition"]),
                        "sampling_stratum": stratum,
                        "selection_score": (
                            0.0
                            if stratum == "representative_random"
                            else _enrichment_score(workload_id, str(row["review_text"]))
                        ),
                        "selection_uses_provider_outcome": False,
                        "planned_initial_action": "screen_first_predicate",
                        "planned_confirmation_rule": (
                            "apply frozen false-negative risk score after paid screen; "
                            "confirm separate remaining predicates plus exact batch"
                        ),
                    }
                )
        eligibility[workload_id] = len(candidates)
    if len(selected) != 3 * TARGETED_PER_WORKLOAD:
        raise RuntimeError("independent targeted design did not select 300 records")
    if len({row["record_id"] for row in selected}) != len(selected):
        raise RuntimeError("targeted selection contains duplicate stable identities")
    if len({row["text_sha256"] for row in selected}) != len(selected):
        raise RuntimeError("targeted selection contains duplicate content hashes")
    return selected, {
        "eligible_by_workload": eligibility,
        "excluded_stable_ids": len(excluded_ids),
        "excluded_content_hashes": len(excluded_hashes),
        "selection_seed": TARGETED_SELECTION_SEED,
        "representative_records": 150,
        "risk_targeted_records": 150,
        "selected_records": len(selected),
    }


def build_targeted_validation_experiment() -> tuple[
    dict[str, Any], AuthorizedActionUniverse, list[dict[str, Any]]
]:
    records, independence = select_independent_targeted_candidates()
    instructions = _predicate_instructions()
    workloads = {str(row["id"]): row for row in _workloads()}
    historical_costs = _historical_action_costs()
    actions: list[AuthorizedLiveAction] = []
    roles: dict[str, dict[str, Any]] = {}
    for record in records:
        workload_id = str(record["workload_id"])
        dataset = str(record["dataset"])
        predicates = tuple(map(str, workloads[workload_id]["predicate_ids"]))
        is_representative = record["sampling_stratum"] == "representative_random"
        for index, predicate in enumerate(predicates):
            role = "screen" if index == 0 else "separate_predicate"
            identity = action_identity(
                {
                    "experiment": TARGETED_EXPERIMENT_ID,
                    "record": record["record_id"],
                    "role": role,
                    "predicates": [predicate],
                }
            )
            estimate = historical_costs[(workload_id, "single")]
            action = AuthorizedLiveAction(
                action_id=identity,
                workload_id=workload_id,
                dataset=dataset,
                source_partition=str(record["sampling_stratum"]),
                record_id=str(record["record_id"]),
                record_text_sha256=str(record["text_sha256"]),
                measurement_type=(
                    LiveMeasurementType.REPRESENTATIVE_REFERENCE
                    if is_representative
                    else (
                        LiveMeasurementType.DISCOVERY_SCREEN
                        if index == 0
                        else LiveMeasurementType.DISCOVERY_FOLLOWUP
                    )
                ),
                physical_operator=PhysicalOperatorType.SINGLE,
                track=EvidenceTrack.CERTIFICATION if is_representative else EvidenceTrack.DISCOVERY,
                predicate_ids=(predicate,),
                predicate_instructions=(instructions[dataset][predicate],),
                threshold=THRESHOLD,
                requested_model=MODEL,
                maximum_attempts=MAX_RETRIES + 1,
                predicted_input_tokens=math.ceil(estimate["input_tokens"]),
                predicted_output_tokens=math.ceil(estimate["output_tokens"]),
                predicted_cost_usd=float(estimate["cost_usd"]),
            )
            actions.append(action)
            roles[identity] = {
                "role": role,
                "predicate_group": predicate,
                "maximum_reserved_cost_usd": float(estimate["maximum_cost_usd"]) * 1.15,
            }
        identity = action_identity(
            {
                "experiment": TARGETED_EXPERIMENT_ID,
                "record": record["record_id"],
                "role": "complete_multi_predicate",
                "predicates": predicates,
            }
        )
        estimate = historical_costs[(workload_id, "batch")]
        action = AuthorizedLiveAction(
            action_id=identity,
            workload_id=workload_id,
            dataset=dataset,
            source_partition=str(record["sampling_stratum"]),
            record_id=str(record["record_id"]),
            record_text_sha256=str(record["text_sha256"]),
            measurement_type=(
                LiveMeasurementType.REPRESENTATIVE_CANDIDATE
                if is_representative
                else LiveMeasurementType.DISCOVERY_FOLLOWUP
            ),
            physical_operator=PhysicalOperatorType.MULTI_DECISION,
            track=EvidenceTrack.CERTIFICATION if is_representative else EvidenceTrack.DISCOVERY,
            predicate_ids=predicates,
            predicate_instructions=tuple(instructions[dataset][item] for item in predicates),
            threshold=THRESHOLD,
            requested_model=MODEL,
            maximum_attempts=MAX_RETRIES + 1,
            predicted_input_tokens=math.ceil(estimate["input_tokens"]),
            predicted_output_tokens=math.ceil(estimate["output_tokens"]),
            predicted_cost_usd=float(estimate["cost_usd"]),
        )
        actions.append(action)
        roles[identity] = {
            "role": "complete_multi_predicate",
            "predicate_group": "|".join(predicates),
            "maximum_reserved_cost_usd": float(estimate["maximum_cost_usd"]) * 1.15,
        }
    actions.sort(
        key=lambda action: (
            action.workload_id,
            action.source_partition,
            action.record_id,
            len(action.predicate_ids),
            action.predicate_ids,
        )
    )
    universe = AuthorizedActionUniverse(
        experiment_id=TARGETED_EXPERIMENT_ID,
        actions=tuple(actions),
        maximum_actions_per_record=4,
        universe_fingerprint=universe_fingerprint(TARGETED_EXPERIMENT_ID, actions),
    )
    plan = [
        {
            "action_id": action.action_id,
            "workload_id": action.workload_id,
            "dataset": action.dataset,
            "record_id": action.record_id,
            "sampling_stratum": action.source_partition,
            "record_text_sha256": action.record_text_sha256,
            "physical_operator": action.physical_operator.value,
            "track": action.track.value,
            "predicted_input_tokens": action.predicted_input_tokens,
            "predicted_output_tokens": action.predicted_output_tokens,
            "predicted_cost_usd": action.predicted_cost_usd,
            "maximum_attempts": action.maximum_attempts,
            **roles[action.action_id],
        }
        for action in actions
    ]
    forecast = sum(action.predicted_cost_usd for action in actions)
    reserved = sum(row["maximum_reserved_cost_usd"] for row in plan)
    config: dict[str, Any] = {
        "schema_version": "m5.3.2-frozen-targeted-validation-v1",
        "experiment_id": TARGETED_EXPERIMENT_ID,
        "model": MODEL,
        "threshold": THRESHOLD,
        "selection_seed": TARGETED_SELECTION_SEED,
        "selected_records": len(records),
        "strata": {"representative_random": 150, "risk_targeted": 150},
        "selection_policy": {
            "representative": "uniform_without_replacement_before_ranking",
            "targeted_pre_screen": "frozen_lexical_partial_coverage_enrichment",
            "post_screen_confirmation": (
                "positive necessity times threshold vulnerability divided by follow-up cost"
            ),
            "fingerprint": canonical_hash(
                {
                    "seed": TARGETED_SELECTION_SEED,
                    "score": "p*(0.35+0.65*(1-|p-0.5|/0.5))/cost",
                    "representative": 150,
                    "targeted": 150,
                }
            ),
        },
        "request_count": len(actions),
        "maximum_unique_requests": len(actions),
        "maximum_http_attempts": len(actions) * (MAX_RETRIES + 1),
        "maximum_retries_per_request": MAX_RETRIES,
        "forecast_input_tokens": sum(action.predicted_input_tokens for action in actions),
        "forecast_output_tokens": sum(action.predicted_output_tokens for action in actions),
        "forecast_token_priced_cost_usd": forecast,
        "maximum_reserved_cost_usd": reserved,
        "proposed_hard_cost_usd": math.ceil(max(forecast * 1.25, reserved) * 1e9) / 1e9,
        "action_universe_fingerprint": universe.universe_fingerprint,
        "independence": independence,
        "population_interpretation": (
            "representative and targeted strata remain separate; targeted yield is not prevalence"
        ),
    }
    config["configuration_fingerprint"] = canonical_hash(config)
    return config, universe, plan


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    lower = 0.0 if successes == 0 else max(0.0, center - radius)
    upper = 1.0 if successes == total else min(1.0, center + radius)
    return lower, upper


def feasibility_analysis() -> dict[str, Any]:
    m531_records, _ = load_fresh_evidence(M531_SESSION)
    historical = load_stage_d_evidence()
    mean_record_cost = sum(record.full_usage.cost_usd for record in m531_records) / len(
        m531_records
    )
    mean_requests = sum(record.full_usage.requests for record in m531_records) / len(m531_records)
    scenarios = []
    for event_rate in (0.001, 0.002, 2 / 1200, 0.005, 0.01):
        required = math.ceil(math.log(0.05) / math.log(1 - event_rate))
        scenarios.append(
            {
                "assumed_record_false_negative_rate": event_rate,
                "records_for_95pct_chance_of_at_least_one": required,
                "estimated_requests": math.ceil(required * mean_requests),
                "estimated_token_priced_cost_usd": required * mean_record_cost,
            }
        )
    sizes = []
    for records in (100, 300, 600, 1200):
        sizes.append(
            {
                "records": records,
                "estimated_requests": math.ceil(records * mean_requests),
                "estimated_token_priced_cost_usd": records * mean_record_cost,
                "chance_at_least_one_if_rate_0_001": 1 - (1 - 0.001) ** records,
                "chance_at_least_one_if_rate_0_002": 1 - (1 - 0.002) ** records,
                "chance_at_least_one_if_rate_historical_2_of_1200": (1 - (1 - 2 / 1200) ** records),
            }
        )
    return {
        "m531_zero_false_negatives": {
            "events": 0,
            "records": len(m531_records),
            "wilson_95pct_interval": wilson_interval(0, len(m531_records)),
            "exact_one_sided_95pct_upper": 1 - 0.05 ** (1 / len(m531_records)),
        },
        "historical_m51_false_negatives": {
            "events": sum(record.false_negative for record in historical),
            "records": len(historical),
            "wilson_95pct_interval": wilson_interval(
                sum(record.false_negative for record in historical), len(historical)
            ),
            "not_pooled_with_m531": True,
        },
        "observed_m531_mean_fully_paired_record_cost_usd": mean_record_cost,
        "observed_m531_mean_requests_per_record": mean_requests,
        "detection_scenarios": scenarios,
        "candidate_experiment_sizes": sizes,
        "interpretation": (
            "Targeted samples estimate discovery yield, not population prevalence. Representative "
            "records are required for population-risk inference; none of these sizes provides "
            "formal "
            "quality certification by itself."
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def analyze_repeatability_session(session: Path) -> dict[str, Any]:
    config, sample, universe, plan = build_repeatability_experiment()
    persisted = json.loads((session / "frozen_experiment_config.json").read_text("utf-8"))
    if persisted["configuration_fingerprint"] != config["configuration_fingerprint"]:
        raise ValueError("repeatability session configuration fingerprint differs")
    state = _event_state(AppendOnlyEventLog(session / "execution_events.jsonl").read())
    if state["status"] != "COMPLETE" or len(state["receipts"]) != len(universe.actions):
        raise ValueError("repeatability analysis requires a complete reconciled session")
    action_index = {action.action_id: action for action in universe.actions}
    plan_index = {row["action_id"]: row for row in plan}
    observations: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    matched: dict[tuple[str, int, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for action_id, receipt in state["receipts"].items():
        action = action_index[action_id]
        row = plan_index[action_id]
        operator = (
            "batch"
            if action.physical_operator == PhysicalOperatorType.MULTI_DECISION
            else "separate"
        )
        for predicate in action.predicate_ids:
            observation = {
                "repetition": row["repetition"],
                "probability": float(receipt["probabilities"][predicate]),
                "decision": bool(receipt["decisions"][predicate]),
                "input_tokens": int(receipt["input_tokens"]),
                "output_tokens": int(receipt["output_tokens"]),
                "cost_usd": float(receipt["token_priced_cost_usd"]),
            }
            observations[(action.record_id, predicate, operator)].append(observation)
            matched[(action.record_id, int(row["repetition"]), predicate)][operator] = observation
    within = []
    for (record_id, predicate, operator), values in sorted(observations.items()):
        decisions = [bool(row["decision"]) for row in values]
        probabilities = [float(row["probability"]) for row in values]
        majority = max(sum(decisions), len(decisions) - sum(decisions))
        within.append(
            {
                "record_id": record_id,
                "predicate_id": predicate,
                "operator": operator,
                "repetitions": len(values),
                "majority_decision_agreement": majority / len(decisions),
                "all_decisions_identical": len(set(decisions)) == 1,
                "threshold_crossing_observed": len(set(decisions)) > 1,
                "minimum_probability": min(probabilities),
                "maximum_probability": max(probabilities),
                "probability_range": max(probabilities) - min(probabilities),
                "total_input_tokens": sum(row["input_tokens"] for row in values),
                "total_output_tokens": sum(row["output_tokens"] for row in values),
                "total_cost_usd": sum(row["cost_usd"] for row in values),
            }
        )
    between = []
    for (record_id, repetition, predicate), operators in sorted(matched.items()):
        if set(operators) != {"separate", "batch"}:
            raise ValueError("repeatability evidence lacks a matched operator observation")
        between.append(
            {
                "record_id": record_id,
                "repetition": repetition,
                "predicate_id": predicate,
                "separate_probability": operators["separate"]["probability"],
                "batch_probability": operators["batch"]["probability"],
                "probability_difference": (
                    operators["batch"]["probability"] - operators["separate"]["probability"]
                ),
                "predicate_disagreement": (
                    operators["separate"]["decision"] != operators["batch"]["decision"]
                ),
            }
        )
    sample_index = {record.record_id: record for record in sample}
    return {
        "configuration_fingerprint": config["configuration_fingerprint"],
        "action_universe_fingerprint": config["action_universe_fingerprint"],
        "records": len(sample),
        "physical_requests": len(state["receipts"]),
        "http_attempts": state["attempts"],
        "token_priced_cost_usd": state["cost_usd"],
        "within_operator_metrics": within,
        "between_operator_metrics": between,
        "record_groups": {
            record_id: sample_index[record_id].repeatability_group for record_id in sample_index
        },
        "provider_repetitions_are_not_independent_records": True,
    }
