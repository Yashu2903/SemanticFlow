from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from statistics import mean
from types import MappingProxyType
from typing import Any

from pydantic import ValidationError

from semanticflow.optimizer.m522_action_universe import (
    AuthorizedActionUniverse,
    AuthorizedLiveAction,
    PhysicalOperatorType,
)
from semanticflow.optimizer.m522_live_acquisition import (
    INPUT_PRICE_PER_MILLION,
    AcquisitionReceipt,
    LiveAcquisitionAdapter,
    ProviderResponseRecord,
)
from semanticflow.optimizer.m522_session import AppendOnlyEventLog, SessionEvent
from semanticflow.optimizer.m531_live import _event_state
from semanticflow.optimizer.m531_protocol import _workloads, canonical_hash, file_hash
from semanticflow.optimizer.m533_stability import (
    ActionObservation,
    DevelopmentProfile,
    PolicySpec,
    ReplayBudget,
    ReplayTrial,
    UnavailableCounterfactualError,
    empirical_cvar,
    frozen_policy_specs,
    replay_trial,
)
from semanticflow.optimizer.m534_review import (
    BlindedReviewItem,
    HumanJudgment,
    QueryTruth,
    derive_conjunctive_truth,
    validate_frozen_gold_ledger,
)

ALLOWED_COHORTS = ("representative_evaluation", "targeted_stress_test")
ALLOWED_REPLAY_STATUSES = {
    "REPLAYED_OBSERVED_COUNTERFACTUAL",
    "COMPLETE_VALID",
}
VISIBLE_FAILURE_STATUSES = {
    "PARTIAL",
    "FAILED",
    "AMBIGUOUS",
    "INVALID_EVIDENCE",
    "BUDGET_EXCEEDED",
    "NOT_VERIFIABLE",
    "UNSUPPORTED_COUNTERFACTUAL",
    "ABSTAINED",
}
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
REPO_ROOT = Path(__file__).resolve().parents[3]
M533_V2_REPLAY_AUTHORITY = (
    REPO_ROOT / "results/milestone_5_3_3/offline_analysis_v2/frozen_experiment_config.json"
)
M533_V2_REPLAY_AUTHORITY_SHA256 = "83596306621ecd5ad47360defb763a3ef0d9b715f351774723f5521575e123e5"
M533_V2_EXPERIMENT_FINGERPRINT = "a0533ba0a392fe3d433eaa442221b9153c57508474f450fc61ebcfa0a88bf700"
M532_REPLAY_EXPERIMENT_ID = "semanticflow-m5.3.2-repeatability-v1"
M532_ARTIFACT_MANIFEST_SHA256 = "91469c60469536405c005d6fe882aa30348c43b83fa3f85ab2c82da8ab579807"
_TRUST_TOKEN = object()


class EvidenceValidationStatus(StrEnum):
    COMPLETE_VALID = "COMPLETE_VALID"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    AMBIGUOUS = "AMBIGUOUS"
    INVALID_EVIDENCE = "INVALID_EVIDENCE"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    NOT_VERIFIABLE = "NOT_VERIFIABLE"


@dataclass(frozen=True)
class DurableEventLogVerification:
    session_id: str
    event_log_path: str
    event_log_sha256: str
    last_event_hash: str
    provider_response_events: Mapping[str, SessionEvent]
    receipt_events: Mapping[str, SessionEvent]


@dataclass(frozen=True)
class TrustedGoldLabels:
    labels: Mapping[str, Mapping[str, HumanJudgment]]
    ledger_fingerprint: str
    review_items_fingerprint: str
    rubric_version: str
    research_evidence: bool = True
    _validation_token: object = None

    def __post_init__(self) -> None:
        if self._validation_token is not _TRUST_TOKEN:
            raise ValueError("trusted gold labels must be created by ledger validation")


@dataclass(frozen=True)
class TrustedExecutionOutcomes:
    rows: tuple[Mapping[str, Any], ...]
    experiment_id: str
    configuration_fingerprint: str
    evidence_manifest_fingerprint: str
    evidence_kind: str
    research_evidence: bool = True
    _validation_token: object = None

    def __post_init__(self) -> None:
        if self._validation_token is not _TRUST_TOKEN:
            raise ValueError("trusted execution outcomes must be created by evidence ingestion")


@dataclass(frozen=True)
class TrustedProviderValidation:
    report: Mapping[str, Any]
    durable_event_log: DurableEventLogVerification
    _validation_token: object = None

    def __post_init__(self) -> None:
        if self._validation_token is not _TRUST_TOKEN:
            raise ValueError("trusted provider validation must be created from durable evidence")


@dataclass(frozen=True)
class VerifiedReplayObservation:
    action: AuthorizedLiveAction
    response: ProviderResponseRecord
    receipt: AcquisitionReceipt
    repetition: int
    reserved_cost_usd: float
    response_event_hash: str
    receipt_event_hash: str
    observation_fingerprint: str


@dataclass(frozen=True)
class VerifiedReplayAuthority:
    source_experiment_id: str
    source_configuration_fingerprint: str
    source_action_universe_fingerprint: str
    source_session_identity: str
    authority_anchor_sha256: str
    action_universe: AuthorizedActionUniverse
    observations: Mapping[str, VerifiedReplayObservation]
    _validation_token: object = None

    def __post_init__(self) -> None:
        if self._validation_token is not _TRUST_TOKEN:
            raise ValueError("replay authority must be created from verified source artifacts")

    def trial(self, record_id: str, repetition: int) -> ReplayTrial:
        matching = [
            observation
            for observation in self.observations.values()
            if observation.action.record_id == record_id and observation.repetition == repetition
        ]
        batches = [
            observation
            for observation in matching
            if observation.action.physical_operator == PhysicalOperatorType.MULTI_DECISION
        ]
        separates = [
            observation
            for observation in matching
            if observation.action.physical_operator == PhysicalOperatorType.SINGLE
        ]
        if len(batches) != 1:
            raise UnavailableCounterfactualError(
                f"expected one batch observation for {record_id}/{repetition}"
            )
        batch = batches[0]
        separate_by_predicate = {
            observation.action.predicate_ids[0]: observation for observation in separates
        }
        if len(separate_by_predicate) != len(separates):
            raise ValueError("source observations contain duplicate separate predicates")
        if set(separate_by_predicate) != set(batch.action.predicate_ids):
            raise UnavailableCounterfactualError(
                f"incomplete exact source observations for {record_id}/{repetition}"
            )

        def replay_observation(observation: VerifiedReplayObservation) -> ActionObservation:
            return ActionObservation(
                action_id=observation.action.action_id,
                predicate_ids=observation.action.predicate_ids,
                probabilities=dict(observation.receipt.probabilities),
                decisions=dict(observation.receipt.decisions),
                input_tokens=observation.receipt.input_tokens,
                output_tokens=observation.receipt.output_tokens,
                cost_usd=observation.receipt.token_priced_cost_usd,
                reserved_cost_usd=observation.reserved_cost_usd,
            )

        source_parts = batch.action.source_partition.split("|", 1)
        group = source_parts[0]
        stratum = source_parts[1] if len(source_parts) == 2 else batch.action.source_partition
        return ReplayTrial(
            record_id=record_id,
            workload_id=batch.action.workload_id,
            group=group,
            source_stratum=stratum,
            repetition=repetition,
            predicate_ids=batch.action.predicate_ids,
            batch=replay_observation(batch),
            separate={
                predicate: replay_observation(observation)
                for predicate, observation in separate_by_predicate.items()
            },
        )


@dataclass(frozen=True)
class TrustedEvaluationInput:
    gold: TrustedGoldLabels
    execution: TrustedExecutionOutcomes

    def __post_init__(self) -> None:
        if not isinstance(self.gold, TrustedGoldLabels) or not isinstance(
            self.execution, TrustedExecutionOutcomes
        ):
            raise ValueError("trusted evaluation input requires validated evidence objects")


def verify_durable_event_log(
    path: Path, *, expected_session_id: str
) -> DurableEventLogVerification:
    events = AppendOnlyEventLog(path).read()
    if not events:
        raise ValueError("durable execution event log is empty")
    creation = events[0]
    if creation.event_type != "session_created":
        raise ValueError("durable event log lacks a session creation event")
    if creation.payload.get("session_id") != expected_session_id:
        raise ValueError("durable event log session identity mismatch")
    provider_events: dict[str, SessionEvent] = {}
    receipt_events: dict[str, SessionEvent] = {}
    for event in events:
        if event.event_type == "provider_response_persisted":
            payload = event.payload.get("response")
            action_id = str(payload.get("action_id", "")) if isinstance(payload, Mapping) else ""
            if not action_id or action_id in provider_events:
                raise ValueError("durable log has missing or duplicate provider response action")
            provider_events[action_id] = event
        elif event.event_type == "receipt_persisted":
            payload = event.payload.get("receipt")
            action_id = str(payload.get("action_id", "")) if isinstance(payload, Mapping) else ""
            if not action_id or action_id in receipt_events:
                raise ValueError("durable log has missing or duplicate receipt action")
            receipt_events[action_id] = event
    return DurableEventLogVerification(
        session_id=expected_session_id,
        event_log_path=str(path.resolve()),
        event_log_sha256=file_hash(path),
        last_event_hash=events[-1].event_hash,
        provider_response_events=provider_events,
        receipt_events=receipt_events,
    )


def _validated_configuration(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("source experiment configuration is missing or unreadable") from error
    if not isinstance(config, dict):
        raise ValueError("source experiment configuration must be a JSON object")
    fingerprint = str(config.get("configuration_fingerprint", ""))
    payload = dict(config)
    payload.pop("configuration_fingerprint", None)
    if not _is_sha256(fingerprint) or canonical_hash(payload) != fingerprint:
        raise ValueError("source configuration fingerprint mismatch")
    return config


def verify_replay_source_session(
    session: Path,
    *,
    authority_config: Path = M533_V2_REPLAY_AUTHORITY,
) -> VerifiedReplayAuthority:
    """Independently bind replay actions to a frozen universe and durable observations."""

    authority_config = authority_config.resolve()
    if authority_config != M533_V2_REPLAY_AUTHORITY.resolve():
        raise ValueError("unrecognized replay authority anchor")
    if file_hash(authority_config) != M533_V2_REPLAY_AUTHORITY_SHA256:
        raise ValueError("frozen replay authority anchor hash mismatch")
    try:
        authority = json.loads(authority_config.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("frozen replay authority anchor is unreadable") from error
    if (
        authority.get("schema_version") != "m5.3.3-offline-experiment-corrected-v2"
        or authority.get("experiment_fingerprint") != M533_V2_EXPERIMENT_FINGERPRINT
    ):
        raise ValueError("frozen replay authority anchor identity mismatch")
    expected_experiment_id = M532_REPLAY_EXPERIMENT_ID
    expected_configuration_fingerprint = str(authority["source_configuration_fingerprint"])
    expected_action_universe_fingerprint = str(authority["source_action_universe_fingerprint"])
    source_evidence_fingerprints = authority.get("source_evidence_fingerprints")
    if not isinstance(source_evidence_fingerprints, Mapping):
        raise ValueError("frozen replay authority lacks source evidence fingerprints")

    session = session.resolve()
    config_path = session / "frozen_experiment_config.json"
    universe_path = session / "authorized_action_universe.json"
    plan_path = session / "request_plan.csv"
    events_path = session / "execution_events.jsonl"
    integrity_path = session / "artifact_integrity_manifest.json"
    config = _validated_configuration(config_path)
    if file_hash(integrity_path) != M532_ARTIFACT_MANIFEST_SHA256:
        raise ValueError("replay source integrity manifest differs from the frozen authority")
    try:
        integrity = json.loads(integrity_path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("replay source integrity manifest is unreadable") from error
    if (
        integrity.get("schema_version") != "m5.3.1-artifact-integrity-v1"
        or integrity.get("configuration_fingerprint") != expected_configuration_fingerprint
        or not isinstance(integrity.get("artifacts"), Mapping)
    ):
        raise ValueError("replay source integrity manifest has invalid lineage")
    source_paths = {
        "frozen_experiment_config.json": config_path,
        "authorized_action_universe.json": universe_path,
        "execution_events.jsonl": events_path,
        "request_plan.csv": plan_path,
    }
    for name, path in source_paths.items():
        artifact = integrity["artifacts"].get(name)
        expected_hash = artifact.get("sha256") if isinstance(artifact, Mapping) else None
        if not _is_sha256(expected_hash) or file_hash(path) != expected_hash:
            raise ValueError(f"replay source {name} differs from the frozen authority")
    m533_names = {
        "frozen_experiment_config.json": "frozen_experiment_config_sha256",
        "authorized_action_universe.json": "authorized_action_universe_sha256",
        "execution_events.jsonl": "execution_events_sha256",
    }
    for name, identity in m533_names.items():
        if integrity["artifacts"][name]["sha256"] != source_evidence_fingerprints.get(identity):
            raise ValueError("M5.3.2 and M5.3.3 frozen source authorities disagree")
    if config.get("schema_version") != "m5.3.2-frozen-repeatability-v1":
        raise ValueError("unsupported replay source configuration schema")
    if config.get("experiment_id") != expected_experiment_id:
        raise ValueError("replay source experiment identity mismatch")
    if config.get("configuration_fingerprint") != expected_configuration_fingerprint:
        raise ValueError("replay source configuration differs from trusted authority")
    try:
        universe = AuthorizedActionUniverse.model_validate_json(universe_path.read_text("utf-8"))
    except (OSError, ValidationError, ValueError) as error:
        raise ValueError("authorized replay action universe is missing or invalid") from error
    if universe.schema_version != "m5.2.2-authorized-action-universe-v1":
        raise ValueError("unsupported authorized action-universe schema")
    if universe.experiment_id != expected_experiment_id:
        raise ValueError("action universe belongs to another experiment")
    if universe.universe_fingerprint != expected_action_universe_fingerprint:
        raise ValueError("action universe differs from trusted authority")
    if config.get("action_universe_fingerprint") != universe.universe_fingerprint:
        raise ValueError("source configuration and action universe disagree")

    try:
        with plan_path.open("r", encoding="utf-8", newline="") as handle:
            plan_rows = list(csv.DictReader(handle))
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise ValueError("replay request plan is missing or unreadable") from error
    plan_by_action: dict[str, dict[str, str]] = {}
    action_by_id = {action.action_id: action for action in universe.actions}
    for row in plan_rows:
        action_id = str(row.get("action_id", ""))
        if not action_id or action_id in plan_by_action:
            raise ValueError("replay request plan has a missing or duplicate action")
        action = action_by_id.get(action_id)
        if action is None:
            raise ValueError("replay request plan contains an unauthorized action")
        try:
            repetition = int(row["repetition"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("replay request plan has an invalid repetition") from error
        if repetition < 1 or str(repetition) != str(row["repetition"]):
            raise ValueError("replay request plan has a noncanonical repetition")
        expected_predicates = "|".join(action.predicate_ids)
        if (
            row.get("record_id") != action.record_id
            or row.get("workload_id") != action.workload_id
            or row.get("physical_operator") != action.physical_operator.value
            or row.get("predicate_group") != expected_predicates
            or row.get("record_text_sha256") != action.record_text_sha256
        ):
            raise ValueError("replay request plan metadata differs from its authorized action")
        try:
            reserved_cost = _strict_finite_cost(
                float(row["maximum_reserved_cost_usd"]),
                "maximum_reserved_cost_usd",
            )
        except (KeyError, ValueError) as error:
            raise ValueError("replay request plan has an invalid cost reservation") from error
        assert reserved_cost is not None
        plan_by_action[action_id] = {**row, "_repetition": str(repetition)}
    if set(plan_by_action) != set(action_by_id):
        raise ValueError("replay request plan does not cover the exact action universe")

    events = AppendOnlyEventLog(events_path).read()
    if not events or events[0].event_type != "session_created":
        raise ValueError("replay source lacks a durable session creation event")
    creation = events[0].payload
    if (
        creation.get("experiment_id") != expected_experiment_id
        or creation.get("configuration_fingerprint") != expected_configuration_fingerprint
        or creation.get("action_universe_fingerprint") != expected_action_universe_fingerprint
    ):
        raise ValueError("replay source session is not authorized for the trusted scope")
    state = _event_state(events)
    expected_actions = set(action_by_id)
    if state["status"] != "COMPLETE" or state["pending"]:
        raise ValueError("replay source session is incomplete or ambiguous")
    if (
        state["completed"] != expected_actions
        or set(state["responses"]) != expected_actions
        or set(state["receipts"]) != expected_actions
    ):
        raise ValueError("replay source observations do not exactly cover the action universe")
    response_events: dict[str, SessionEvent] = {}
    receipt_events: dict[str, SessionEvent] = {}
    for event in events:
        if event.event_type not in {"provider_response_persisted", "receipt_persisted"}:
            continue
        action_id = str(event.payload.get("action_id", ""))
        target = (
            response_events if event.event_type == "provider_response_persisted" else receipt_events
        )
        if not action_id or action_id in target:
            raise ValueError("replay source contains a duplicate durable observation")
        target[action_id] = event

    observations: dict[str, VerifiedReplayObservation] = {}
    for action_id, action in action_by_id.items():
        try:
            response = ProviderResponseRecord.model_validate(state["responses"][action_id])
            receipt = AcquisitionReceipt.model_validate(state["receipts"][action_id])
        except ValidationError as error:
            raise ValueError("replay source response or receipt schema is invalid") from error
        if _response_identity(response) != response.response_identity:
            raise ValueError("replay source provider response hash is invalid")
        expected_receipt = LiveAcquisitionAdapter.validate_response(action, response)
        if expected_receipt.model_dump(mode="json") != receipt.model_dump(mode="json"):
            raise ValueError("replay source receipt differs from its provider response")
        plan_row = plan_by_action[action_id]
        repetition = int(plan_row["_repetition"])
        reserved_cost = float(plan_row["maximum_reserved_cost_usd"])
        observation_payload = {
            "action": action.model_dump(mode="json"),
            "action_content_fingerprint": action.content_fingerprint,
            "response": response.model_dump(mode="json"),
            "receipt": receipt.model_dump(mode="json"),
            "repetition": repetition,
            "reserved_cost_usd": reserved_cost,
            "response_event_hash": response_events[action_id].event_hash,
            "receipt_event_hash": receipt_events[action_id].event_hash,
        }
        observations[action_id] = VerifiedReplayObservation(
            action=action,
            response=response,
            receipt=receipt,
            repetition=repetition,
            reserved_cost_usd=reserved_cost,
            response_event_hash=response_events[action_id].event_hash,
            receipt_event_hash=receipt_events[action_id].event_hash,
            observation_fingerprint=canonical_hash(observation_payload),
        )
    source_files = {
        path.name: file_hash(path)
        for path in (config_path, universe_path, plan_path, events_path, integrity_path)
    }
    source_session_identity = canonical_hash(
        {
            "source_experiment_id": expected_experiment_id,
            "configuration_fingerprint": expected_configuration_fingerprint,
            "action_universe_fingerprint": expected_action_universe_fingerprint,
            "source_files": source_files,
            "observation_fingerprints": {
                action_id: observation.observation_fingerprint
                for action_id, observation in sorted(observations.items())
            },
        }
    )
    return VerifiedReplayAuthority(
        source_experiment_id=expected_experiment_id,
        source_configuration_fingerprint=expected_configuration_fingerprint,
        source_action_universe_fingerprint=expected_action_universe_fingerprint,
        source_session_identity=source_session_identity,
        authority_anchor_sha256=M533_V2_REPLAY_AUTHORITY_SHA256,
        action_universe=universe,
        observations=MappingProxyType(observations),
        _validation_token=_TRUST_TOKEN,
    )


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None


def _response_identity(response: ProviderResponseRecord) -> str:
    payload = {
        "action_id": response.action_id,
        "model": response.resolved_model,
        "group_probability": response.group_probability,
        "predicate_probabilities": dict(response.predicate_probabilities),
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "attempts": response.http_attempts,
        "retries": response.retries,
        "raw_provider_response": response.raw_provider_response,
    }
    return canonical_hash(payload)


def _strict_nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def _strict_finite_cost(value: Any, field: str, *, allow_unknown: bool = False) -> float | None:
    if value is None and allow_unknown:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite nonnegative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")
    return result


def _strict_probability(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite probability")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"{field} must be a finite probability")
    return result


def _durable_event_payload(
    verification: DurableEventLogVerification | None,
    action_id: str,
    *,
    event_kind: str,
) -> Mapping[str, Any] | None:
    if verification is None:
        return None
    events = (
        verification.provider_response_events
        if event_kind == "response"
        else verification.receipt_events
    )
    event = events.get(action_id)
    if event is None:
        return None
    key = "response" if event_kind == "response" else "receipt"
    payload = event.payload.get(key)
    return payload if isinstance(payload, Mapping) else None


def validate_execution_records(
    records: Sequence[Mapping[str, Any]],
    planned_actions: Sequence[Mapping[str, Any]],
    *,
    expected_model: str,
    expected_experiment_id: str,
    expected_configuration_fingerprint: str,
    expected_session_id: str,
    maximum_physical_requests: int,
    maximum_http_attempts: int,
    hard_cost_limit_usd: float | None,
    durable_event_log: DurableEventLogVerification | None = None,
) -> dict[str, Any]:
    planned = {str(row["action_id"]): row for row in planned_actions}
    if len(planned) != len(planned_actions):
        raise ValueError("request plan contains duplicate action identities")
    _strict_nonnegative_int(maximum_physical_requests, "maximum_physical_requests")
    _strict_nonnegative_int(maximum_http_attempts, "maximum_http_attempts")
    if maximum_physical_requests <= 0 or maximum_http_attempts <= 0:
        raise ValueError("request and attempt ceilings must be positive")
    _strict_finite_cost(hard_cost_limit_usd, "hard_cost_limit_usd", allow_unknown=True)

    seen: set[str] = set()
    action_results: list[dict[str, Any]] = []
    totals = {
        "physical_requests": 0,
        "http_attempts": 0,
        "known_cost_usd": 0.0,
        "unknown_cost_actions": 0,
        "reserved_cost_usd": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    for record in records:
        action_id = str(record.get("action_id", ""))
        reasons: list[str] = []
        if action_id in seen:
            action_results.append(
                {
                    "action_id": action_id,
                    "status": EvidenceValidationStatus.INVALID_EVIDENCE,
                    "reasons": ["duplicate completed or attempted action"],
                }
            )
            continue
        seen.add(action_id)
        plan = planned.get(action_id)
        if plan is None:
            action_results.append(
                {
                    "action_id": action_id,
                    "status": EvidenceValidationStatus.INVALID_EVIDENCE,
                    "reasons": ["action is outside the frozen action universe"],
                }
            )
            continue
        raw_status = str(record.get("status", ""))
        if raw_status in {"FAILED", "AMBIGUOUS", "PARTIAL"}:
            accounting_reasons = []
            if record.get("experiment_id") != expected_experiment_id:
                accounting_reasons.append("experiment identity mismatch")
            if record.get("configuration_fingerprint") != expected_configuration_fingerprint:
                accounting_reasons.append("configuration fingerprint mismatch")
            if record.get("session_id") != expected_session_id:
                accounting_reasons.append("session identity mismatch")
            if record.get("record_id") != plan.get("record_id"):
                accounting_reasons.append("record identity mismatch")
            if record.get("workload_id") != plan.get("workload_id"):
                accounting_reasons.append("workload identity mismatch")
            try:
                attempts = _strict_nonnegative_int(record.get("http_attempts"), "http_attempts")
                input_tokens = _strict_nonnegative_int(
                    record.get("input_tokens", 0), "input_tokens"
                )
                output_tokens = _strict_nonnegative_int(
                    record.get("output_tokens", 0), "output_tokens"
                )
                cost = _strict_finite_cost(
                    record.get("token_priced_cost_usd"),
                    "token_priced_cost_usd",
                    allow_unknown=True,
                )
                reservation = _strict_finite_cost(
                    record.get("reserved_cost_usd", plan.get("maximum_reserved_cost_usd")),
                    "reserved_cost_usd",
                )
            except ValueError as error:
                action_results.append(
                    {
                        "action_id": action_id,
                        "status": EvidenceValidationStatus.INVALID_EVIDENCE,
                        "reasons": [str(error)],
                    }
                )
                continue
            if attempts < 1:
                accounting_reasons.append("dispatched failed/partial action has zero attempts")
            if attempts > int(plan.get("maximum_attempts", 0)):
                accounting_reasons.append("failed/partial action attempt limit exceeded")
            totals["physical_requests"] += 1
            totals["http_attempts"] += attempts
            totals["input_tokens"] += input_tokens
            totals["output_tokens"] += output_tokens
            totals["reserved_cost_usd"] += float(reservation)
            if cost is None:
                totals["unknown_cost_actions"] += 1
            else:
                totals["known_cost_usd"] += cost
            if accounting_reasons:
                status = EvidenceValidationStatus.INVALID_EVIDENCE
            elif raw_status == "AMBIGUOUS":
                status = EvidenceValidationStatus.AMBIGUOUS
                accounting_reasons.append("provider dispatch outcome is ambiguous")
            elif raw_status == "FAILED":
                status = EvidenceValidationStatus.FAILED
            else:
                status = EvidenceValidationStatus.PARTIAL
            action_results.append(
                {
                    "action_id": action_id,
                    "status": status,
                    "reasons": accounting_reasons,
                    "billing_known": cost is not None,
                }
            )
            continue
        if raw_status != "COMPLETE":
            action_results.append(
                {
                    "action_id": action_id,
                    "status": EvidenceValidationStatus.PARTIAL,
                    "reasons": ["action lacks a terminal complete, failed, or ambiguous state"],
                }
            )
            continue

        unverifiable = False
        if record.get("experiment_id") != expected_experiment_id:
            reasons.append("experiment identity mismatch")
        if record.get("configuration_fingerprint") != expected_configuration_fingerprint:
            reasons.append("configuration fingerprint mismatch")
        if record.get("session_id") != expected_session_id:
            reasons.append("session identity mismatch")
        if record.get("session_id") in {None, ""}:
            reasons.append("missing session identity")
        if durable_event_log is None:
            unverifiable = True
            reasons.append("durable append-only event log was not independently verified")
        elif durable_event_log.session_id != expected_session_id:
            reasons.append("durable event-log verification belongs to another session")
        if record.get("record_id") != plan.get("record_id"):
            reasons.append("record identity mismatch")
        if record.get("workload_id") != plan.get("workload_id"):
            reasons.append("workload identity mismatch")
        if record.get("physical_operator") != plan.get("physical_operator"):
            reasons.append("physical operator mismatch")
        if record.get("prompt_identity_sha256") != plan.get("prompt_identity_sha256"):
            reasons.append("prompt identity mismatch")
        if not _is_sha256(record.get("prompt_identity_sha256")):
            reasons.append("prompt identity is not a valid SHA-256")

        try:
            raw_response = record.get("response_record")
            raw_receipt = record.get("receipt")
            if not isinstance(raw_response, Mapping) or not isinstance(raw_receipt, Mapping):
                raise ValueError("provider response and receipt must be mappings")
            for field in ("input_tokens", "output_tokens", "http_attempts", "retries"):
                _strict_nonnegative_int(raw_receipt.get(field), f"receipt.{field}")
            _strict_finite_cost(
                raw_receipt.get("token_priced_cost_usd"), "receipt.token_priced_cost_usd"
            )
            response = ProviderResponseRecord.model_validate(record.get("response_record"))
            receipt = AcquisitionReceipt.model_validate(record.get("receipt"))
        except (ValidationError, ValueError) as error:
            message = error.errors()[0]["msg"] if isinstance(error, ValidationError) else str(error)
            action_results.append(
                {
                    "action_id": action_id,
                    "status": EvidenceValidationStatus.INVALID_EVIDENCE,
                    "reasons": [f"provider response or receipt schema invalid: {message}"],
                }
            )
            continue
        durable_response = _durable_event_payload(
            durable_event_log, action_id, event_kind="response"
        )
        durable_receipt = _durable_event_payload(durable_event_log, action_id, event_kind="receipt")
        if durable_event_log is not None and (durable_response is None or durable_receipt is None):
            unverifiable = True
            reasons.append("durable event log lacks the response or receipt event")
        elif durable_response is not None and durable_receipt is not None:
            if dict(durable_response) != response.model_dump(mode="json"):
                reasons.append("provider response differs from durable event-log evidence")
            if dict(durable_receipt) != receipt.model_dump(mode="json"):
                reasons.append("receipt differs from durable event-log evidence")
        predicates = tuple(map(str, plan.get("predicate_ids", ())))
        if not predicates:
            reasons.append("frozen plan lacks predicate identities")
        if response.action_id != action_id or receipt.action_id != action_id:
            reasons.append("response or receipt action identity mismatch")
        if response.resolved_model != expected_model or receipt.resolved_model != expected_model:
            reasons.append("provider model mismatch")
        if tuple(receipt.expected_question_ids) != predicates:
            reasons.append("receipt predicate identities or order mismatch")
        if set(receipt.probabilities) != set(predicates) or set(receipt.decisions) != set(
            predicates
        ):
            reasons.append("receipt has missing or extra predicate evidence")
        operator = str(plan.get("physical_operator", ""))
        if operator == "single":
            if len(predicates) != 1 or response.group_probability is None:
                reasons.append("single provider response has an invalid probability shape")
                response_probabilities: dict[str, float] = {}
            elif response.predicate_probabilities and set(response.predicate_probabilities) != set(
                predicates
            ):
                reasons.append("single response has unexpected named probabilities")
                response_probabilities = {}
            else:
                response_probabilities = {predicates[0]: float(response.group_probability)}
                if response.predicate_probabilities and not math.isclose(
                    float(response.predicate_probabilities[predicates[0]]),
                    float(response.group_probability),
                    rel_tol=0,
                    abs_tol=1e-12,
                ):
                    reasons.append("single response probability representations disagree")
        elif operator in {"multi_decision", "conjunctive_binary"}:
            if response.group_probability is not None:
                reasons.append("multi-decision response unexpectedly has a group probability")
            response_probabilities = dict(response.predicate_probabilities)
            if set(response_probabilities) != set(predicates):
                reasons.append("provider response has missing or extra predicate probabilities")
        else:
            response_probabilities = {}
            reasons.append("frozen action has an unsupported physical operator")
        threshold = float(plan.get("threshold", math.nan))
        if not 0 <= threshold <= 1:
            reasons.append("frozen action threshold is invalid")
        for predicate in predicates:
            try:
                probability = _strict_probability(
                    receipt.probabilities.get(predicate), f"receipt probability for {predicate}"
                )
            except ValueError:
                reasons.append(f"invalid probability for {predicate}")
                continue
            response_probability = response_probabilities.get(predicate)
            try:
                response_probability = _strict_probability(
                    response_probability, f"provider response probability for {predicate}"
                )
            except ValueError:
                response_probability = None
            if response_probability is None or not math.isclose(
                response_probability, probability, rel_tol=0, abs_tol=1e-12
            ):
                reasons.append(f"provider response and receipt probability differ for {predicate}")
            if receipt.decisions.get(predicate) != (probability >= threshold):
                reasons.append(f"decision does not match threshold for {predicate}")
        if response.input_tokens is None or response.output_tokens is None:
            reasons.append("provider response lacks complete token usage")
        elif (
            response.input_tokens != receipt.input_tokens
            or response.output_tokens != receipt.output_tokens
        ):
            reasons.append("provider response and receipt usage differ")
        if response.http_attempts != receipt.http_attempts or response.retries != receipt.retries:
            reasons.append("provider response and receipt retry metadata differ")
        maximum_attempts = int(plan.get("maximum_attempts", 0))
        if receipt.http_attempts < 1:
            reasons.append("completed request has zero attempts")
        if maximum_attempts < 1 or receipt.http_attempts > maximum_attempts:
            reasons.append("action attempt limit exceeded")
        if receipt.retries != receipt.http_attempts - 1:
            reasons.append("retry count is inconsistent with attempts")
        if not _is_sha256(response.response_identity):
            reasons.append("response identity is not a valid SHA-256")
        elif _response_identity(response) != response.response_identity:
            reasons.append("durable response content does not match response identity")
        if receipt.response_identity != response.response_identity:
            reasons.append("receipt does not reference the durable response")
        if response.raw_provider_response is None:
            unverifiable = True
            reasons.append("raw provider response is unavailable")
        expected_cost = receipt.input_tokens / 1_000_000 * INPUT_PRICE_PER_MILLION
        if not math.isclose(receipt.token_priced_cost_usd, expected_cost, rel_tol=0, abs_tol=1e-15):
            reasons.append("token-priced cost does not match frozen pricing")
        reservation = float(plan.get("maximum_reserved_cost_usd", -1))
        if reservation < 0:
            reasons.append("action lacks a valid cost reservation")
        budget_exceeded = receipt.token_priced_cost_usd > reservation + 1e-15

        totals["physical_requests"] += 1
        totals["http_attempts"] += receipt.http_attempts
        totals["known_cost_usd"] += receipt.token_priced_cost_usd
        totals["reserved_cost_usd"] += max(0.0, reservation)
        totals["input_tokens"] += receipt.input_tokens
        totals["output_tokens"] += receipt.output_tokens
        if budget_exceeded:
            status = EvidenceValidationStatus.BUDGET_EXCEEDED
            reasons.append("actual action cost exceeded its reservation")
        elif reasons:
            status = (
                EvidenceValidationStatus.NOT_VERIFIABLE
                if unverifiable
                and all(
                    "unavailable" in reason or "verified" in reason or "hash" in reason
                    for reason in reasons
                )
                else EvidenceValidationStatus.INVALID_EVIDENCE
            )
        else:
            status = EvidenceValidationStatus.COMPLETE_VALID
        action_results.append({"action_id": action_id, "status": status, "reasons": reasons})

    missing = sorted(set(planned) - seen)
    for action_id in missing:
        action_results.append(
            {
                "action_id": action_id,
                "status": EvidenceValidationStatus.PARTIAL,
                "reasons": ["planned action has no execution record"],
            }
        )
    global_budget_reasons = []
    if totals["physical_requests"] > maximum_physical_requests:
        global_budget_reasons.append("global physical request ceiling exceeded")
    if totals["http_attempts"] > maximum_http_attempts:
        global_budget_reasons.append("global HTTP attempt ceiling exceeded")
    if hard_cost_limit_usd is not None and totals["known_cost_usd"] > hard_cost_limit_usd + 1e-15:
        global_budget_reasons.append("global hard dollar limit exceeded")
    if hard_cost_limit_usd is not None and totals["unknown_cost_actions"]:
        global_budget_reasons.append("hard dollar compliance is unknown for unbilled actions")
    statuses = {str(row["status"]) for row in action_results}
    if global_budget_reasons or EvidenceValidationStatus.BUDGET_EXCEEDED in statuses:
        overall = EvidenceValidationStatus.BUDGET_EXCEEDED
    elif EvidenceValidationStatus.INVALID_EVIDENCE in statuses:
        overall = EvidenceValidationStatus.INVALID_EVIDENCE
    elif EvidenceValidationStatus.NOT_VERIFIABLE in statuses:
        overall = EvidenceValidationStatus.NOT_VERIFIABLE
    elif EvidenceValidationStatus.AMBIGUOUS in statuses:
        overall = EvidenceValidationStatus.AMBIGUOUS
    elif EvidenceValidationStatus.FAILED in statuses:
        overall = EvidenceValidationStatus.FAILED
    elif EvidenceValidationStatus.PARTIAL in statuses:
        overall = EvidenceValidationStatus.PARTIAL
    else:
        overall = EvidenceValidationStatus.COMPLETE_VALID
    result = {
        "schema_version": "m5.3.4-provider-evidence-validation-v3",
        "status": overall,
        "planned_actions": len(planned),
        "observed_records": len(records),
        "totals": totals,
        "global_budget_reasons": global_budget_reasons,
        "action_results": sorted(action_results, key=lambda row: str(row["action_id"])),
        "difficult_or_failed_examples_excluded_from_denominator": False,
        "durable_event_log": (
            {
                "session_id": durable_event_log.session_id,
                "event_log_sha256": durable_event_log.event_log_sha256,
                "last_event_hash": durable_event_log.last_event_hash,
            }
            if durable_event_log is not None
            else None
        ),
    }
    result["validation_fingerprint"] = canonical_hash(result)
    return result


def trusted_provider_validation_from_evidence(
    records: Sequence[Mapping[str, Any]],
    planned_actions: Sequence[Mapping[str, Any]],
    *,
    expected_model: str,
    expected_experiment_id: str,
    expected_configuration_fingerprint: str,
    expected_session_id: str,
    maximum_physical_requests: int,
    maximum_http_attempts: int,
    hard_cost_limit_usd: float | None,
    durable_event_log: DurableEventLogVerification,
) -> TrustedProviderValidation:
    report = validate_execution_records(
        records,
        planned_actions,
        expected_model=expected_model,
        expected_experiment_id=expected_experiment_id,
        expected_configuration_fingerprint=expected_configuration_fingerprint,
        expected_session_id=expected_session_id,
        maximum_physical_requests=maximum_physical_requests,
        maximum_http_attempts=maximum_http_attempts,
        hard_cost_limit_usd=hard_cost_limit_usd,
        durable_event_log=durable_event_log,
    )
    if str(report["status"]) != EvidenceValidationStatus.COMPLETE_VALID.value:
        raise ValueError("provider evidence did not pass durable execution validation")
    return TrustedProviderValidation(
        report=report,
        durable_event_log=durable_event_log,
        _validation_token=_TRUST_TOKEN,
    )


def prospective_policy_spec(policy_id: str) -> PolicySpec:
    specs = {
        "always_batch": PolicySpec("always_batch", "always_batch", max_verifications=0),
        "always_separate": PolicySpec("always_separate", "always_separate", max_verifications=None),
        "fixed_margin_0_05": PolicySpec(
            "fixed_margin_0_05", "selective", margin=0.05, max_verifications=2
        ),
        "fixed_margin_0_02": PolicySpec(
            "fixed_margin_0_02", "selective", margin=0.02, max_verifications=2
        ),
        "cost_risk_aware": next(
            spec for spec in frozen_policy_specs() if spec.name == "cost_risk_aware"
        ),
    }
    try:
        return specs[policy_id]
    except KeyError as error:
        raise ValueError(f"unknown frozen prospective policy: {policy_id}") from error


def _historical_replay_cohort(source_stratum: str) -> str:
    mapping = {
        "representative_random": "representative_evaluation",
        "lexical_enrichment": "targeted_stress_test",
        "risk_targeted": "targeted_stress_test",
    }
    try:
        return mapping[source_stratum]
    except KeyError as error:
        raise ValueError(f"unsupported historical replay stratum: {source_stratum}") from error


def replay_prospective_policies(
    trials: Sequence[ReplayTrial],
    profile: DevelopmentProfile,
    policy_ids: Sequence[str],
    *,
    experiment_id: str,
    configuration_fingerprint: str,
    record_content_sha256: Mapping[str, str],
    budget: ReplayBudget | None = None,
) -> list[dict[str, Any]]:
    if not experiment_id:
        raise ValueError("replay target experiment identity is required")
    if not _is_sha256(configuration_fingerprint):
        raise ValueError("replay target configuration fingerprint is invalid")
    budget = budget or ReplayBudget()
    rows: list[dict[str, Any]] = []
    for trial in trials:
        content_hash = record_content_sha256.get(trial.record_id)
        if not _is_sha256(content_hash):
            raise ValueError(f"missing content provenance for {trial.record_id}")
        for policy_id in policy_ids:
            spec = prospective_policy_spec(policy_id)
            common = {
                "experiment_id": experiment_id,
                "configuration_fingerprint": configuration_fingerprint,
                "record_id": trial.record_id,
                "record_content_sha256": content_hash,
                "workload_id": trial.workload_id,
                "cohort": _historical_replay_cohort(trial.source_stratum),
                "policy_id": policy_id,
                "repetition": trial.repetition,
                "expected_predicate_ids": list(trial.predicate_ids),
                "query_operator": "AND",
            }
            try:
                outcome = replay_trial(trial, spec, profile, budget=budget)
            except UnavailableCounterfactualError as error:
                rows.append(
                    {
                        **common,
                        "source_action_ids": [],
                        "source_evidence_fingerprint": canonical_hash(
                            {
                                "record_id": trial.record_id,
                                "repetition": trial.repetition,
                                "status": "UNSUPPORTED_COUNTERFACTUAL",
                            }
                        ),
                        "status": "UNSUPPORTED_COUNTERFACTUAL",
                        "reason": str(error),
                    }
                )
                continue
            selected = tuple(filter(None, str(outcome["selected_predicates"]).split("|")))
            if spec.mode == "always_separate":
                decisions: dict[str, bool] = {}
                source_action_ids = []
                for predicate in trial.predicate_ids:
                    action = trial.separate[predicate]
                    source_action_ids.append(action.action_id)
                    decision = action.decisions[predicate]
                    decisions[predicate] = decision
                    if not decision:
                        break
            else:
                source_action_ids = [
                    trial.batch.action_id,
                    *(trial.separate[predicate].action_id for predicate in selected),
                ]
                decisions = dict(trial.batch.decisions)
                for predicate in selected:
                    decisions[predicate] = trial.separate[predicate].decisions[predicate]
            changed = [
                predicate
                for predicate in decisions
                if decisions[predicate] != trial.batch.decisions[predicate]
            ]
            rows.append(
                {
                    **common,
                    "source_action_ids": source_action_ids,
                    "source_evidence_fingerprint": canonical_hash(
                        {
                            "record_id": trial.record_id,
                            "repetition": trial.repetition,
                            "source_action_ids": source_action_ids,
                        }
                    ),
                    "status": "REPLAYED_OBSERVED_COUNTERFACTUAL",
                    "predicate_decisions": decisions,
                    "query_decision": outcome["final_query"],
                    "batch_query_decision": trial.batch_query,
                    "verified_predicates": list(selected),
                    "changed_predicates": changed,
                    "verification_requests": outcome["verification_requests"],
                    "physical_requests": outcome["physical_requests"],
                    "http_attempts": outcome["physical_requests"],
                    "input_tokens": outcome["input_tokens"],
                    "output_tokens": outcome["output_tokens"],
                    "token_priced_cost_usd": outcome["cost_usd"],
                    "reserved_verification_requests": outcome["reserved_verification_requests"],
                    "reserved_verification_cost_usd": outcome["reserved_verification_cost_usd"],
                    "semantic_accuracy": None,
                }
            )
    return rows


def approved_gold_labels(
    ledger: Mapping[str, Any], items: Sequence[BlindedReviewItem]
) -> dict[str, dict[str, HumanJudgment]]:
    validate_frozen_gold_ledger(ledger, items)
    item_index = {item.review_item_id: item for item in items}
    output: dict[str, dict[str, HumanJudgment]] = defaultdict(dict)
    for row in ledger["labels"]:
        item = item_index[str(row["review_item_id"])]
        if item.predicate_id in output[item.source_record_id]:
            raise ValueError("duplicate approved predicate label")
        output[item.source_record_id][item.predicate_id] = HumanJudgment(row["final_judgment"])
    return dict(output)


def trusted_gold_from_ledger(
    ledger: Mapping[str, Any], items: Sequence[BlindedReviewItem]
) -> TrustedGoldLabels:
    labels = approved_gold_labels(ledger, items)
    return TrustedGoldLabels(
        labels=labels,
        ledger_fingerprint=str(ledger["ledger_fingerprint"]),
        review_items_fingerprint=str(ledger["review_items_fingerprint"]),
        rubric_version=str(ledger["rubric_version"]),
        _validation_token=_TRUST_TOKEN,
    )


def _validated_replay_row(
    row: Mapping[str, Any],
    authority: VerifiedReplayAuthority,
    profile: DevelopmentProfile,
    budget: ReplayBudget,
) -> set[str]:
    record_id = str(row["record_id"])
    repetition = int(row["repetition"])
    trial = authority.trial(record_id, repetition)
    if row["workload_id"] != trial.workload_id:
        raise ValueError("replay row workload differs from source observations")
    if tuple(row["expected_predicate_ids"]) != trial.predicate_ids:
        raise ValueError("replay row predicate group differs from source observations")
    policy = prospective_policy_spec(str(row["policy_id"]))
    try:
        outcome = replay_trial(trial, policy, profile, budget=budget)
    except UnavailableCounterfactualError as error:
        raise ValueError("replay row requires an unavailable counterfactual") from error
    selected = tuple(filter(None, str(outcome["selected_predicates"]).split("|")))
    if policy.mode == "always_separate":
        decisions: dict[str, bool] = {}
        source_action_ids = []
        for predicate in trial.predicate_ids:
            action = trial.separate[predicate]
            source_action_ids.append(action.action_id)
            decisions[predicate] = action.decisions[predicate]
            if not decisions[predicate]:
                break
    else:
        source_action_ids = [
            trial.batch.action_id,
            *(trial.separate[predicate].action_id for predicate in selected),
        ]
        decisions = dict(trial.batch.decisions)
        for predicate in selected:
            decisions[predicate] = trial.separate[predicate].decisions[predicate]
    claimed_source_ids = list(map(str, row.get("source_action_ids", ())))
    if claimed_source_ids != source_action_ids:
        raise ValueError("replay row does not use the exact policy-required source actions")
    expected_evidence_fingerprint = canonical_hash(
        {
            "record_id": record_id,
            "repetition": repetition,
            "source_action_ids": source_action_ids,
        }
    )
    if row.get("source_evidence_fingerprint") != expected_evidence_fingerprint:
        raise ValueError("replay row source-evidence fingerprint is invalid")
    observations = [authority.observations[action_id] for action_id in source_action_ids]
    if any(
        observation.action.record_id != record_id
        or observation.action.workload_id != trial.workload_id
        or observation.repetition != repetition
        for observation in observations
    ):
        raise ValueError("replay row mixes incompatible source observations")
    expected_values = {
        "predicate_decisions": decisions,
        "query_decision": outcome["final_query"],
        "batch_query_decision": trial.batch_query,
        "verified_predicates": list(selected),
        "physical_requests": len(observations),
        "http_attempts": sum(item.receipt.http_attempts for item in observations),
        "input_tokens": sum(item.receipt.input_tokens for item in observations),
        "output_tokens": sum(item.receipt.output_tokens for item in observations),
    }
    for field, expected in expected_values.items():
        if row.get(field) != expected:
            raise ValueError(f"replay row {field} differs from verified policy replay")
    expected_cost = sum(item.receipt.token_priced_cost_usd for item in observations)
    actual_cost = _strict_finite_cost(row.get("token_priced_cost_usd"), "token_priced_cost_usd")
    if actual_cost is None or not math.isclose(
        actual_cost, expected_cost, rel_tol=0, abs_tol=1e-15
    ):
        raise ValueError("replay row cost differs from verified source observations")
    return set(source_action_ids)


def _validate_development_profile(profile: DevelopmentProfile) -> None:
    payload = {
        "source_record_ids": sorted(profile.source_record_ids),
        "estimates": {
            key: estimate.__dict__ for key, estimate in sorted(profile.estimates.items())
        },
        "predicted_costs": {
            f"{key[0]}::{key[1]}": value for key, value in sorted(profile.predicted_costs.items())
        },
        "reserved_costs": {
            f"{key[0]}::{key[1]}": value for key, value in sorted(profile.reserved_costs.items())
        },
        "global_ordinal_risk": profile.global_ordinal_risk,
    }
    if canonical_hash(payload) != profile.fingerprint:
        raise ValueError("offline replay development profile fingerprint mismatch")


def trusted_execution_from_manifest(
    rows: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    *,
    provider_validation: TrustedProviderValidation | None = None,
    replay_authority: VerifiedReplayAuthority | None = None,
    replay_profile: DevelopmentProfile | None = None,
    replay_budget: ReplayBudget | None = None,
    workload_predicates: Mapping[str, Sequence[str]] | None = None,
) -> TrustedExecutionOutcomes:
    payload = dict(manifest)
    fingerprint = str(payload.pop("manifest_fingerprint", ""))
    if canonical_hash(payload) != fingerprint:
        raise ValueError("execution evidence manifest fingerprint mismatch")
    if payload.get("schema_version") != "m5.3.4-trusted-execution-manifest-v4":
        raise ValueError("unsupported trusted execution manifest schema")
    if payload.get("research_evidence") is not True or payload.get("synthetic") is True:
        raise ValueError("synthetic or nonresearch evidence cannot enter research evaluation")
    if canonical_hash(list(rows)) != payload.get("execution_rows_fingerprint"):
        raise ValueError("execution rows differ from the trusted evidence manifest")
    normalized = validate_evaluation_rows(rows, workload_predicates=workload_predicates)
    experiment_id = str(payload.get("experiment_id", ""))
    configuration_fingerprint = str(payload.get("configuration_fingerprint", ""))
    if not experiment_id or not _is_sha256(configuration_fingerprint):
        raise ValueError("trusted evidence manifest lacks experiment lineage")
    if any(row["experiment_id"] != experiment_id for row in normalized):
        raise ValueError("execution rows belong to another experiment")
    if any(row.get("configuration_fingerprint") != configuration_fingerprint for row in normalized):
        raise ValueError("execution rows belong to another frozen configuration")
    evidence_kind = str(payload.get("evidence_kind", ""))
    if evidence_kind == "provider":
        if not isinstance(provider_validation, TrustedProviderValidation):
            raise ValueError("provider evidence did not pass durable execution validation")
        validation_report = provider_validation.report
        if validation_report.get("validation_fingerprint") != payload.get(
            "provider_validation_fingerprint"
        ):
            raise ValueError("provider validation lineage differs from the evidence manifest")
    elif evidence_kind == "offline_replay":
        if not isinstance(replay_authority, VerifiedReplayAuthority):
            raise ValueError("offline replay lacks independently verified source authority")
        if not isinstance(replay_profile, DevelopmentProfile):
            raise ValueError("offline replay lacks its frozen development profile")
        _validate_development_profile(replay_profile)
        replay_budget = replay_budget or ReplayBudget()
        if payload.get("source_experiment_id") != replay_authority.source_experiment_id:
            raise ValueError("replay manifest names another source experiment")
        if (
            payload.get("source_configuration_fingerprint")
            != replay_authority.source_configuration_fingerprint
        ):
            raise ValueError("replay manifest source configuration is not trusted")
        if (
            payload.get("action_universe_fingerprint")
            != replay_authority.source_action_universe_fingerprint
        ):
            raise ValueError("replay manifest action universe is not trusted")
        if payload.get("source_session_identity") != replay_authority.source_session_identity:
            raise ValueError("replay manifest source session is not trusted")
        if payload.get("authority_anchor_sha256") != replay_authority.authority_anchor_sha256:
            raise ValueError("replay manifest authority anchor is not trusted")
        if payload.get("development_profile_fingerprint") != replay_profile.fingerprint:
            raise ValueError("replay manifest development profile differs")
        expected_budget = {
            "max_verification_requests": replay_budget.max_verification_requests,
            "max_reserved_verification_cost_usd": (
                replay_budget.max_reserved_verification_cost_usd
            ),
        }
        if payload.get("replay_budget") != expected_budget:
            raise ValueError("replay manifest budget differs from the frozen replay budget")
        claimed_actions = set(map(str, payload.get("authorized_action_ids", ())))
        if not claimed_actions:
            raise ValueError("replay manifest does not claim its source actions")
        used_actions: set[str] = set()
        for row in normalized:
            used_actions.update(
                _validated_replay_row(row, replay_authority, replay_profile, replay_budget)
            )
        if claimed_actions != used_actions:
            raise ValueError("replay manifest action claims differ from exact replay evidence")
        if not used_actions <= set(replay_authority.observations):
            raise ValueError("replay outcome uses an unauthorized source observation")
    else:
        raise ValueError("unknown trusted execution evidence kind")
    return TrustedExecutionOutcomes(
        rows=tuple(normalized),
        experiment_id=experiment_id,
        configuration_fingerprint=configuration_fingerprint,
        evidence_manifest_fingerprint=fingerprint,
        evidence_kind=evidence_kind,
        _validation_token=_TRUST_TOKEN,
    )


def evaluate_trusted_research(
    trusted: TrustedEvaluationInput,
    *,
    cvar_alpha: float = 0.90,
    workload_predicates: Mapping[str, Sequence[str]] | None = None,
    bootstrap_seed: int = 53411,
    bootstrap_iterations: int = 2000,
) -> dict[str, Any]:
    if not isinstance(trusted, TrustedEvaluationInput):
        raise TypeError("authoritative evaluation requires TrustedEvaluationInput")
    if not trusted.gold.research_evidence or not trusted.execution.research_evidence:
        raise ValueError("nonresearch evidence cannot enter authoritative evaluation")
    result = evaluate_human_grounded(
        trusted.execution.rows,
        trusted.gold.labels,
        cvar_alpha=cvar_alpha,
        workload_predicates=workload_predicates,
        bootstrap_seed=bootstrap_seed,
        bootstrap_iterations=bootstrap_iterations,
    )
    return {
        **result,
        "schema_version": "m5.3.4-human-grounded-evaluation-v3",
        "research_evidence": True,
        "gold_ledger_fingerprint": trusted.gold.ledger_fingerprint,
        "review_items_fingerprint": trusted.gold.review_items_fingerprint,
        "execution_manifest_fingerprint": (trusted.execution.evidence_manifest_fingerprint),
        "configuration_fingerprint": trusted.execution.configuration_fingerprint,
    }


def _default_workload_predicates() -> dict[str, tuple[str, ...]]:
    return {
        str(workload["id"]): tuple(map(str, workload["predicate_ids"])) for workload in _workloads()
    }


def validate_evaluation_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    workload_predicates: Mapping[str, Sequence[str]] | None = None,
) -> list[dict[str, Any]]:
    predicates_by_workload = {
        key: tuple(value)
        for key, value in (workload_predicates or _default_workload_predicates()).items()
    }
    allowed_policies = {
        "always_batch",
        "always_separate",
        "fixed_margin_0_05",
        "fixed_margin_0_02",
        "cost_risk_aware",
    }
    seen: set[tuple[str, str, str, int]] = set()
    record_provenance: dict[str, tuple[str, str, str]] = {}
    normalized = []
    for raw in rows:
        row = dict(raw)
        experiment_id = str(row.get("experiment_id", ""))
        policy = str(row.get("policy_id", ""))
        record_id = str(row.get("record_id", ""))
        workload = str(row.get("workload_id", ""))
        cohort = str(row.get("cohort", ""))
        repetition = row.get("repetition")
        if not experiment_id or not record_id:
            raise ValueError("evaluation row lacks experiment or record identity")
        if policy not in allowed_policies:
            raise ValueError(f"evaluation row uses unknown frozen policy: {policy}")
        if workload not in predicates_by_workload:
            raise ValueError(f"evaluation row uses unknown workload: {workload}")
        if cohort not in ALLOWED_COHORTS:
            raise ValueError(f"evaluation row uses invalid cohort: {cohort}")
        if isinstance(repetition, bool) or not isinstance(repetition, int) or repetition < 1:
            raise ValueError("evaluation repetition identity must be a positive integer")
        key = (experiment_id, policy, record_id, repetition)
        if key in seen:
            raise ValueError("duplicate experiment/policy/record/repetition evaluation row")
        seen.add(key)
        content_hash = row.get("record_content_sha256")
        evidence_hash = row.get("source_evidence_fingerprint")
        if not _is_sha256(content_hash) or not _is_sha256(evidence_hash):
            raise ValueError("evaluation row lacks valid record or evidence provenance")
        provenance = (workload, cohort, str(content_hash))
        if record_id in record_provenance and record_provenance[record_id] != provenance:
            raise ValueError("record provenance differs across policy executions")
        record_provenance[record_id] = provenance
        status = str(row.get("status", ""))
        if status not in ALLOWED_REPLAY_STATUSES | VISIBLE_FAILURE_STATUSES:
            raise ValueError(f"unknown execution evidence status: {status}")
        expected = predicates_by_workload[workload]
        supplied_expected = tuple(map(str, row.get("expected_predicate_ids", ())))
        if supplied_expected != expected:
            raise ValueError("execution row predicate group differs from frozen workload")
        if row.get("query_operator") != "AND":
            raise ValueError("evaluation row lacks the frozen AND query composition contract")
        if status in ALLOWED_REPLAY_STATUSES:
            decisions = _bool_mapping(row.get("predicate_decisions", {}))
            if not decisions or not set(decisions).issubset(expected):
                raise ValueError("execution row contains invalid predicate observations")
            if policy != "always_separate" and tuple(decisions) != expected:
                raise ValueError("non-sequential policy lacks complete predicate decisions")
            if policy == "always_separate" and tuple(decisions) != expected[: len(decisions)]:
                raise ValueError("short-circuit predicate observations are out of order")
            query = row.get("query_decision")
            if not isinstance(query, bool):
                raise ValueError("execution row has invalid query decision")
            if (
                policy == "always_separate"
                and len(decisions) < len(expected)
                and (query is not False or all(decisions.values()))
            ):
                raise ValueError("partial sequential evidence is inconsistent with short-circuit")
            if len(decisions) == len(expected) and query != all(decisions.values()):
                raise ValueError("completed query decision contradicts frozen AND semantics")
            for field in ("physical_requests", "http_attempts", "input_tokens", "output_tokens"):
                _strict_nonnegative_int(row.get(field), field)
            _strict_finite_cost(row.get("token_priced_cost_usd"), "token_priced_cost_usd")
        elif status == "ABSTAINED":
            if row.get("query_decision") != "ABSTAIN":
                raise ValueError("abstention status requires an explicit ABSTAIN query decision")
        else:
            for field in ("physical_requests", "http_attempts", "input_tokens", "output_tokens"):
                if field in row:
                    _strict_nonnegative_int(row[field], field)
            if "token_priced_cost_usd" in row:
                _strict_finite_cost(
                    row["token_priced_cost_usd"],
                    "token_priced_cost_usd",
                    allow_unknown=True,
                )
        normalized.append(row)
    return normalized


def evaluate_human_grounded(
    execution_rows: Sequence[Mapping[str, Any]],
    gold: Mapping[str, Mapping[str, HumanJudgment]],
    *,
    cvar_alpha: float = 0.90,
    workload_predicates: Mapping[str, Sequence[str]] | None = None,
    bootstrap_seed: int = 53411,
    bootstrap_iterations: int = 2000,
) -> dict[str, Any]:
    if not execution_rows:
        return {
            "status": "BLOCKED_NO_EXECUTION_EVIDENCE",
            "results_by_cohort": {},
            "approved_records": len(gold),
        }
    predicates_by_workload = {
        key: tuple(value)
        for key, value in (workload_predicates or _default_workload_predicates()).items()
    }
    rows = validate_evaluation_rows(execution_rows, workload_predicates=predicates_by_workload)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    by_policy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["cohort"], row["workload_id"], row["policy_id"])].append(row)
        by_policy[row["policy_id"]].append(row)
    results: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    for (cohort, workload, policy), values in sorted(grouped.items()):
        results[cohort][workload][policy] = _evaluate_group(
            values,
            gold,
            required_predicates=predicates_by_workload[workload],
            cvar_alpha=cvar_alpha,
            bootstrap_seed=bootstrap_seed,
            bootstrap_iterations=bootstrap_iterations,
        )
    descriptive = {
        policy: {
            "interpretation": "DESCRIPTIVE_FIXED_MIXTURE_NOT_POPULATION_ESTIMATE",
            **_evaluate_group(
                values,
                gold,
                required_predicates=None,
                cvar_alpha=cvar_alpha,
                bootstrap_seed=bootstrap_seed,
                bootstrap_iterations=bootstrap_iterations,
                workload_predicates=predicates_by_workload,
            ),
        }
        for policy, values in sorted(by_policy.items())
    }
    evaluable = any(
        metrics["query_evaluable_records"]
        for workloads in results.values()
        for policies in workloads.values()
        for metrics in policies.values()
    )
    return {
        "schema_version": "m5.3.4-human-grounded-evaluation-v2",
        "status": "COMPLETE" if evaluable else "BLOCKED_MISSING_APPROVED_LABELS",
        "approved_records": len(gold),
        "results_by_cohort": {
            cohort: {workload: dict(policies) for workload, policies in workloads.items()}
            for cohort, workloads in results.items()
        },
        "descriptive_fixed_mixture": descriptive,
        "representative_sampling_caveat": (
            "equal records per workload do not imply production-traffic weighting"
        ),
        "targeted_and_representative_cohorts_pooled_for_population_estimate": False,
    }


def _evaluate_group(
    rows: Sequence[Mapping[str, Any]],
    gold: Mapping[str, Mapping[str, HumanJudgment]],
    *,
    required_predicates: tuple[str, ...] | None,
    cvar_alpha: float,
    bootstrap_seed: int,
    bootstrap_iterations: int,
    workload_predicates: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    eligible_records = {str(row["record_id"]) for row in rows}
    valid_rows = [row for row in rows if row["status"] in ALLOWED_REPLAY_STATUSES]
    covered_records = {str(row["record_id"]) for row in valid_rows}
    failure_counts = defaultdict(int)
    for row in rows:
        if row["status"] not in ALLOWED_REPLAY_STATUSES:
            failure_counts[str(row["status"])] += 1

    predicate_tp = predicate_tn = predicate_fp = predicate_fn = 0
    predicate_unresolved = 0
    predicate_observed = 0
    predicate_expected_slots = 0
    record_losses: dict[str, list[float]] = defaultdict(list)
    query_fp = query_fn = query_correct_observations = query_unresolved = 0
    corrections = harmful = 0
    gold_any_records: set[str] = set()
    expected_label_keys_records: set[str] = set()
    reviewed_label_records: set[str] = set()
    approved_label_records: set[str] = set()
    fully_binary_gold_records: set[str] = set()
    logically_identifiable_gold_records: set[str] = set()
    verified_rows = 0
    physical_requests = http_attempts = input_tokens = output_tokens = 0
    known_cost = 0.0
    unknown_cost_rows = 0
    for row in rows:
        row_cost = row.get("token_priced_cost_usd")
        if row_cost is None:
            unknown_cost_rows += 1
        else:
            known_cost += float(row_cost)
        physical_requests += int(row.get("physical_requests", 0))
        http_attempts += int(row.get("http_attempts", 0))
        input_tokens += int(row.get("input_tokens", 0))
        output_tokens += int(row.get("output_tokens", 0))
        if row["status"] not in ALLOWED_REPLAY_STATUSES:
            continue
        record_id = str(row["record_id"])
        expected = (
            required_predicates
            if required_predicates is not None
            else workload_predicates[str(row["workload_id"])]
        )
        decisions = _bool_mapping(row["predicate_decisions"])
        human = gold.get(record_id, {})
        if human:
            gold_any_records.add(record_id)
        if set(human) == set(expected):
            expected_label_keys_records.add(record_id)
            reviewed_label_records.add(record_id)
            approved_label_records.add(record_id)
            if all(value in {HumanJudgment.TRUE, HumanJudgment.FALSE} for value in human.values()):
                fully_binary_gold_records.add(record_id)
        predicate_expected_slots += len(expected)
        predicate_observed += len(decisions)
        for predicate, predicted in decisions.items():
            truth = human.get(predicate)
            if truth not in {HumanJudgment.TRUE, HumanJudgment.FALSE}:
                predicate_unresolved += 1
                continue
            actual = HumanJudgment(truth) == HumanJudgment.TRUE
            predicate_tp += int(predicted and actual)
            predicate_tn += int((not predicted) and (not actual))
            predicate_fp += int(predicted and not actual)
            predicate_fn += int((not predicted) and actual)
        query_truth = derive_conjunctive_truth(expected, human, query_operator="AND")
        if query_truth != QueryTruth.UNRESOLVED:
            logically_identifiable_gold_records.add(record_id)
        predicted_query = row.get("query_decision")
        if query_truth == QueryTruth.UNRESOLVED or not isinstance(predicted_query, bool):
            query_unresolved += 1
        else:
            actual_query = query_truth == QueryTruth.TRUE
            error = predicted_query != actual_query
            record_losses[record_id].append(float(error))
            query_correct_observations += int(not error)
            query_fp += int(predicted_query and not actual_query)
            query_fn += int((not predicted_query) and actual_query)
            batch_query = row.get("batch_query_decision")
            if isinstance(batch_query, bool) and batch_query != predicted_query:
                corrections += int(batch_query != actual_query and predicted_query == actual_query)
                harmful += int(batch_query == actual_query and predicted_query != actual_query)
        verified_rows += int(bool(row.get("verified_predicates")))

    predicate_evaluable = predicate_tp + predicate_tn + predicate_fp + predicate_fn
    predicted_positives = predicate_tp + predicate_fp
    actual_positives = predicate_tp + predicate_fn
    precision, precision_reason = _defined_rate(
        predicate_tp, predicted_positives, "NO_POSITIVE_PREDICTIONS"
    )
    recall, recall_reason = _defined_rate(predicate_tp, actual_positives, "NO_POSITIVE_REFERENCES")
    if predicate_tp == 0 and (predicted_positives > 0 or actual_positives > 0):
        f1, f1_reason = 0.0, None
    elif predicted_positives == 0 and actual_positives == 0:
        f1, f1_reason = None, "NO_POSITIVE_EXAMPLES_OR_PREDICTIONS"
    elif precision is None or recall is None:
        f1, f1_reason = None, precision_reason or recall_reason
    else:
        f1, f1_reason = 2 * precision * recall / (precision + recall), None

    record_loss_values = [mean(values) for values in record_losses.values()]
    query_accuracy = 1 - mean(record_loss_values) if record_loss_values else None
    query_interval = _record_bootstrap_accuracy_interval(
        record_loss_values, seed=bootstrap_seed, iterations=bootstrap_iterations
    )
    query_evaluable_observations = sum(len(values) for values in record_losses.values())
    return {
        "eligible_records": len(eligible_records),
        "execution_covered_records": len(covered_records),
        "execution_coverage": _safe_rate(len(covered_records), len(eligible_records)),
        "execution_failure_status_counts": dict(sorted(failure_counts.items())),
        "gold_label_covered_records": len(gold_any_records),
        "all_expected_label_keys_present_records": len(expected_label_keys_records),
        "all_expected_labels_reviewed_records": len(reviewed_label_records),
        "all_expected_labels_approved_records": len(approved_label_records),
        "fully_binary_adjudicated_records": len(fully_binary_gold_records),
        "logically_identifiable_query_truth_records": len(logically_identifiable_gold_records),
        "query_evaluable_records": len(record_losses),
        "query_evaluable_observations": query_evaluable_observations,
        "query_unresolved_observations": query_unresolved,
        "query_accuracy": query_accuracy,
        "query_accuracy_record_bootstrap_95pct": query_interval,
        "query_false_positives": query_fp,
        "query_false_negatives": query_fn,
        "query_correct_observations": query_correct_observations,
        "predicate_observed_decisions": predicate_observed,
        "predicate_expected_decision_slots": predicate_expected_slots,
        "predicate_observation_coverage": _safe_rate(predicate_observed, predicate_expected_slots),
        "predicate_evaluable_judgments": predicate_evaluable,
        "predicate_unsupported_or_ambiguous": predicate_unresolved,
        "predicate_accuracy": _safe_rate(predicate_tp + predicate_tn, predicate_evaluable),
        "predicate_precision": precision,
        "predicate_precision_undefined_reason": precision_reason,
        "predicate_recall": recall,
        "predicate_recall_undefined_reason": recall_reason,
        "predicate_f1": f1,
        "predicate_f1_undefined_reason": f1_reason,
        "predicate_false_positive_rate": _safe_rate(predicate_fp, predicate_fp + predicate_tn),
        "predicate_false_negative_rate": _safe_rate(predicate_fn, predicate_fn + predicate_tp),
        "predicate_confusion": {
            "true_positive": predicate_tp,
            "true_negative": predicate_tn,
            "false_positive": predicate_fp,
            "false_negative": predicate_fn,
        },
        "human_confirmed_corrections": corrections,
        "human_confirmed_harmful_changes": harmful,
        "verification_trigger_rate": _safe_rate(verified_rows, len(valid_rows)),
        "physical_requests": physical_requests,
        "http_attempts": http_attempts,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "known_token_priced_cost_usd": known_cost,
        "unknown_cost_rows": unknown_cost_rows,
        "token_priced_cost_usd": known_cost if unknown_cost_rows == 0 else None,
        "cost_per_evaluable_query_usd": (
            _safe_rate(known_cost, query_evaluable_observations) if unknown_cost_rows == 0 else None
        ),
        "cost_total_is_complete": unknown_cost_rows == 0,
        "record_level_error_cvar_90": (
            empirical_cvar(record_loss_values, cvar_alpha) if record_loss_values else None
        ),
        "independent_unit": "record",
        "failed_or_unsupported_rows_retained_in_eligibility_denominator": True,
    }


def paired_policy_comparison(
    execution_rows: Sequence[Mapping[str, Any]],
    gold: Mapping[str, Mapping[str, HumanJudgment]],
    left_policy: str,
    right_policy: str,
    *,
    cohort: str,
    workload_id: str | None = None,
    workload_predicates: Mapping[str, Sequence[str]] | None = None,
    seed: int = 53401,
    iterations: int = 2000,
) -> dict[str, Any]:
    predicates = {
        key: tuple(value)
        for key, value in (workload_predicates or _default_workload_predicates()).items()
    }
    rows = validate_evaluation_rows(execution_rows, workload_predicates=predicates)
    if cohort not in ALLOWED_COHORTS:
        raise ValueError("paired comparison requires an explicit valid cohort")
    filtered = [
        row
        for row in rows
        if row["cohort"] == cohort
        and row["policy_id"] in {left_policy, right_policy}
        and (workload_id is None or row["workload_id"] == workload_id)
    ]
    by_record: dict[str, dict[str, dict[int, Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in filtered:
        by_record[row["record_id"]][row["policy_id"]][row["repetition"]] = row
    differences = []
    unevaluable = 0
    for record_id, policies in by_record.items():
        left = policies.get(left_policy, {})
        right = policies.get(right_policy, {})
        common_repetitions = sorted(set(left) & set(right))
        if not common_repetitions:
            unevaluable += 1
            continue
        sample_row = left[common_repetitions[0]]
        truth = derive_conjunctive_truth(
            predicates[sample_row["workload_id"]],
            gold.get(record_id, {}),
            query_operator="AND",
        )
        if truth == QueryTruth.UNRESOLVED:
            unevaluable += 1
            continue
        actual = truth == QueryTruth.TRUE
        paired_errors = []
        for repetition in common_repetitions:
            left_row, right_row = left[repetition], right[repetition]
            if (
                left_row["status"] not in ALLOWED_REPLAY_STATUSES
                or right_row["status"] not in ALLOWED_REPLAY_STATUSES
                or left_row["source_evidence_fingerprint"]
                != right_row["source_evidence_fingerprint"]
                or not isinstance(left_row.get("query_decision"), bool)
                or not isinstance(right_row.get("query_decision"), bool)
            ):
                continue
            paired_errors.append(
                float(right_row["query_decision"] != actual)
                - float(left_row["query_decision"] != actual)
            )
        if not paired_errors:
            unevaluable += 1
            continue
        differences.append(mean(paired_errors))
    if not differences:
        return {
            "status": "NOT_IDENTIFIABLE",
            "cohort": cohort,
            "evaluable_record_pairs": 0,
            "unevaluable_record_pairs": unevaluable,
        }
    rng = random.Random(seed)
    draws = sorted(mean(rng.choice(differences) for _ in differences) for _ in range(iterations))
    return {
        "status": "DESCRIPTIVE_PAIRED_COMPARISON",
        "cohort": cohort,
        "workload_id": workload_id or "all_workloads_stratified_only",
        "left_policy": left_policy,
        "right_policy": right_policy,
        "evaluable_record_pairs": len(differences),
        "unevaluable_record_pairs": unevaluable,
        "mean_error_difference_right_minus_left": mean(differences),
        "record_bootstrap_95pct_interval": [
            draws[int(0.025 * (iterations - 1))],
            draws[int(0.975 * (iterations - 1))],
        ],
        "dependent_repetitions_aggregated_within_record": True,
    }


def randomized_group_comparison(
    execution_rows: Sequence[Mapping[str, Any]],
    gold: Mapping[str, Mapping[str, HumanJudgment]],
    left_policy: str,
    right_policy: str,
    *,
    cohort: str,
    assignment_manifest: Mapping[str, Any] | None,
    workload_id: str | None = None,
    workload_predicates: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    if assignment_manifest is None:
        return {
            "status": "NOT_IDENTIFIABLE_NO_FROZEN_RANDOM_ASSIGNMENT",
            "cohort": cohort,
        }
    predicates = {
        key: tuple(value)
        for key, value in (workload_predicates or _default_workload_predicates()).items()
    }
    rows = validate_evaluation_rows(execution_rows, workload_predicates=predicates)
    manifest = dict(assignment_manifest)
    fingerprint = str(manifest.pop("assignment_fingerprint", ""))
    if canonical_hash(manifest) != fingerprint:
        raise ValueError("randomized assignment fingerprint mismatch")
    if manifest.get("schema_version") != "m5.3.4-randomized-assignment-v1":
        raise ValueError("unsupported randomized assignment schema")
    if not isinstance(manifest.get("assignment_seed"), int):
        raise ValueError("randomized assignment seed is missing")
    if manifest.get("allocation_algorithm") != "stratified_seeded_shuffle_round_robin_v1":
        raise ValueError("randomized assignment algorithm is missing or unsupported")
    allowed_arms = set(map(str, manifest.get("allowed_treatment_arms", ())))
    if {left_policy, right_policy} - allowed_arms:
        raise ValueError("comparison policies are outside randomized treatment arms")
    assignments = list(manifest.get("assignments", ()))
    sampling_frame = list(manifest.get("sampling_frame", ()))
    recomputed = _recompute_randomized_assignments(
        sampling_frame,
        tuple(map(str, manifest.get("allowed_treatment_arms", ()))),
        int(manifest["assignment_seed"]),
    )
    recorded_assignment_rows = sorted(
        (
            str(row.get("record_id", "")),
            str(row.get("policy_id", "")),
            str(row.get("cohort", "")),
            str(row.get("workload_id", "")),
        )
        for row in assignments
    )
    if recorded_assignment_rows != recomputed:
        raise ValueError("recorded assignments differ from the frozen randomization algorithm")
    assigned: dict[str, str] = {}
    for assignment in assignments:
        record_id = str(assignment.get("record_id", ""))
        policy = str(assignment.get("policy_id", ""))
        if not record_id or record_id in assigned:
            raise ValueError("randomized manifest has missing or duplicate record assignment")
        if policy not in allowed_arms:
            raise ValueError("randomized manifest uses an unknown treatment arm")
        if assignment.get("cohort") != cohort:
            raise ValueError("randomized assignment violates cohort stratification")
        assigned[record_id] = policy
    relevant = [
        row
        for row in rows
        if row["record_id"] in assigned
        and row["cohort"] == cohort
        and (workload_id is None or row["workload_id"] == workload_id)
    ]
    for row in relevant:
        if row["policy_id"] != assigned[row["record_id"]]:
            raise ValueError("execution policy differs from frozen randomized assignment")
    by_record: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in relevant:
        by_record[row["record_id"]].append(row)
    group_errors: dict[str, list[float]] = {left_policy: [], right_policy: []}
    missing_outcomes = 0
    unresolved_gold = 0
    for record_id, policy in assigned.items():
        if policy not in group_errors:
            continue
        record_rows = by_record.get(record_id, [])
        valid = [row for row in record_rows if row["status"] in ALLOWED_REPLAY_STATUSES]
        if not valid:
            missing_outcomes += 1
            continue
        sample = valid[0]
        if workload_id is not None and sample["workload_id"] != workload_id:
            continue
        truth = derive_conjunctive_truth(
            predicates[sample["workload_id"]], gold.get(record_id, {}), query_operator="AND"
        )
        if truth == QueryTruth.UNRESOLVED:
            unresolved_gold += 1
            continue
        actual = truth == QueryTruth.TRUE
        decisions = [row["query_decision"] for row in valid]
        if any(not isinstance(decision, bool) for decision in decisions):
            missing_outcomes += 1
            continue
        group_errors[policy].append(mean(float(decision != actual) for decision in decisions))
    if not group_errors[left_policy] or not group_errors[right_policy]:
        status = "NOT_IDENTIFIABLE_INSUFFICIENT_RANDOMIZED_OUTCOMES"
    else:
        status = "DESCRIPTIVE_RANDOMIZED_GROUP_COMPARISON"
    return {
        "status": status,
        "cohort": cohort,
        "assignment_seed": manifest["assignment_seed"],
        "assignment_fingerprint": fingerprint,
        "intention_to_treat_records": len(
            [policy for policy in assigned.values() if policy in group_errors]
        ),
        "missing_outcomes": missing_outcomes,
        "unresolved_gold_records": unresolved_gold,
        "left_policy": left_policy,
        "right_policy": right_policy,
        "left_evaluable_records": len(group_errors[left_policy]),
        "right_evaluable_records": len(group_errors[right_policy]),
        "left_error_rate": mean(group_errors[left_policy]) if group_errors[left_policy] else None,
        "right_error_rate": (
            mean(group_errors[right_policy]) if group_errors[right_policy] else None
        ),
        "not_a_paired_comparison": True,
    }


def _recompute_randomized_assignments(
    sampling_frame: Sequence[Mapping[str, Any]],
    treatment_arms: tuple[str, ...],
    seed: int,
) -> list[tuple[str, str, str, str]]:
    if len(treatment_arms) < 2 or len(set(treatment_arms)) != len(treatment_arms):
        raise ValueError("randomized assignment requires unique treatment arms")
    seen: set[str] = set()
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in sampling_frame:
        record_id = str(row.get("record_id", ""))
        cohort = str(row.get("cohort", ""))
        workload = str(row.get("workload_id", ""))
        if not record_id or record_id in seen:
            raise ValueError("randomized sampling frame has missing or duplicate records")
        if cohort not in ALLOWED_COHORTS or not workload:
            raise ValueError("randomized sampling frame has invalid stratum identity")
        seen.add(record_id)
        strata[(cohort, workload)].append(record_id)
    output = []
    for stratum_index, ((cohort, workload), record_ids) in enumerate(sorted(strata.items())):
        ordered = sorted(record_ids)
        random.Random(seed + stratum_index).shuffle(ordered)
        for index, record_id in enumerate(ordered):
            output.append(
                (record_id, treatment_arms[index % len(treatment_arms)], cohort, workload)
            )
    return sorted(output)


def _record_bootstrap_accuracy_interval(
    record_losses: Sequence[float], *, seed: int, iterations: int
) -> list[float] | None:
    if not record_losses:
        return None
    rng = random.Random(seed)
    draws = sorted(
        1 - mean(rng.choice(record_losses) for _ in record_losses) for _ in range(iterations)
    )
    return [
        draws[int(0.025 * (iterations - 1))],
        draws[int(0.975 * (iterations - 1))],
    ]


def _bool_mapping(value: Any) -> dict[str, bool]:
    if not isinstance(value, Mapping):
        raise ValueError("predicate_decisions must be a mapping")
    output = {}
    for key, item in value.items():
        if not isinstance(item, bool):
            raise ValueError("predicate decisions must be booleans")
        output[str(key)] = item
    return output


def _defined_rate(
    numerator: float, denominator: float, undefined_reason: str
) -> tuple[float | None, str | None]:
    if denominator == 0:
        return None, undefined_reason
    return numerator / denominator, None


def _safe_rate(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else numerator / denominator
