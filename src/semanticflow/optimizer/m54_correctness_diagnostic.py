"""Post-calibration correctness diagnostic with a hard label/inference boundary.

This module has four deliberately separate stages:

* ``prepare`` validates the user-supplied adjudication record and writes blinded inputs;
* ``execute`` reads only those blinded inputs and an authorized action universe;
* ``materialize_predictions`` writes predictions without opening the label file; and
* ``score`` joins the already-persisted predictions to human labels.

The diagnostic is calibration-only and exploratory.  It does not modify or pool with the
representative, pilot, or stress cohorts and it cannot establish correctness preservation.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from semanticflow.optimizer.m52_evidence import EvidenceTrack
from semanticflow.optimizer.m522_action_universe import (
    AuthorizedActionUniverse,
    AuthorizedLiveAction,
    LiveMeasurementType,
    PhysicalOperatorType,
    action_identity,
    universe_fingerprint,
)
from semanticflow.optimizer.m522_live_acquisition import (
    INPUT_PRICE_PER_MILLION,
    AmbiguousDispatchError,
    LiveAcquisitionAdapter,
    ProviderResponseRecord,
)
from semanticflow.optimizer.m522_session import AppendOnlyEventLog
from semanticflow.optimizer.m531_live import _event_state, _validate_session_creation
from semanticflow.optimizer.m531_protocol import (
    MODEL,
    THRESHOLD,
    _predicate_instructions,
    _workloads,
    canonical_hash,
    file_hash,
    historical_provider_identities,
)
from semanticflow.optimizer.m532_protocol import ROOT, _historical_action_costs
from semanticflow.optimizer.m533_stability import (
    ActionObservation,
    ReconciliationRule,
    ReplayTrial,
    frozen_policy_specs,
    replay_trial,
)
from semanticflow.optimizer.m541_evidence import (
    PRIMARY_POLICY,
    frozen_replay_inputs,
)
from semanticflow.optimizer.m541_statistics import tango_interval

SCHEMA_VERSION = "m5.4-post-calibration-correctness-diagnostic-v1"
EXPERIMENT_ID = "semanticflow-m5.4-calibration-correctness-diagnostic-v1"
DEFAULT_INPUT = Path("SemanticFlow_Calibration_Adjudication.json")
DEFAULT_OUTPUT = Path(
    "results/milestone_5_4/post_calibration_correctness_diagnostic_v1"
)
RUBRIC_PATH = Path("results/milestone_5_4/offline_preparation_v1/rubric/rubric_v4_draft.json")
CALIBRATION_PROVENANCE = Path(
    "results/milestone_5_4/calibration_preparation_v1/calibration_provenance_manifest.json"
)
CALIBRATION_INTEGRITY = Path(
    "results/milestone_5_4/calibration_preparation_v1/artifact_integrity_manifest.json"
)
PROTOCOL_PATH = Path(
    "results/milestone_5_4/offline_preparation_v2/revised_prospective_protocol_draft.json"
)
PROTOCOL_V1_PATH = Path(
    "results/milestone_5_4/offline_preparation_v1/prospective_evaluation_protocol.json"
)
FROZEN_POLICY_CONFIG = Path(
    "results/milestone_5_3_3/offline_analysis_v2/frozen_experiment_config.json"
)
MAX_RETRIES = 2
MAX_ATTEMPTS_PER_ACTION = MAX_RETRIES + 1
RESERVATION_FACTOR = 1.15
EXECUTION_ORDER_SEED = 54701
PROMPT_TEMPLATE_VERSION = "m5-conjunction-v1"
QUESTION_TYPE = "noul"
PRIMARY_RECONCILIATION = ReconciliationRule.TRUST_VERIFIED_SEPARATE


@dataclass(frozen=True)
class DiagnosticRecord:
    evaluation_id: str
    workload_id: str
    dataset: str
    text: str
    content_sha256: str
    predicate_ids: tuple[str, ...]
    predicate_instructions: tuple[str, ...]
    calibration_item_ids: tuple[str, ...]
    first_review_order: int


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(value))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("", "utf-8")
        return
    stream = io.StringIO(newline="")
    fieldnames = list(rows[0])
    fieldnames.extend(
        key for row in rows for key in row if key not in fieldnames
    )
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(stream.getvalue(), "utf-8", newline="")


def _canonical_sha256(value: Any) -> str:
    return canonical_hash(value)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _project_rubric() -> dict[str, Any]:
    rubric = _read_json(ROOT / RUBRIC_PATH)
    expected = canonical_hash({k: v for k, v in rubric.items() if k != "rubric_fingerprint"})
    if rubric.get("rubric_fingerprint") != expected:
        raise ValueError("project rubric fingerprint does not verify")
    return rubric


def _recorded_workloads() -> dict[str, dict[str, Any]]:
    return {str(row["id"]): row for row in _workloads()}


def validate_adjudication(path: Path = DEFAULT_INPUT) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate the supplied record without changing it or manufacturing approvals."""

    path = _resolve(path)
    before = file_hash(path)
    document = _read_json(path)
    items = list(document.get("items", []))
    queries = list(document.get("queries", []))
    item_ids = [str(row.get("calibration_item_id", "")) for row in items]
    evaluation_ids = [str(row.get("evaluation_id", "")) for row in items]
    review_orders = [int(row.get("review_order", 0)) for row in items]
    predicate_counts = Counter(str(row.get("calibration_reference_label")) for row in items)
    query_counts = Counter(str(row.get("calibration_query_label")) for row in queries)
    workloads = _recorded_workloads()
    instructions = _predicate_instructions()

    checks: dict[str, bool] = {
        "schema_recognized": document.get("schema")
        == "semanticflow-calibration-adjudication-record-v1",
        "items_160": len(items) == 160,
        "calibration_item_ids_distinct_160": len(set(item_ids)) == 160,
        "evaluation_ids_distinct_60": len(set(evaluation_ids)) == 60,
        "query_rows_60": len(queries) == 60,
        "query_evaluation_ids_distinct_60": len(
            {str(row.get("evaluation_id", "")) for row in queries}
        )
        == 60,
        "predicate_label_counts_52_true_108_false": predicate_counts
        == Counter({"TRUE": 52, "FALSE": 108}),
        "query_label_counts_10_true_50_false": query_counts
        == Counter({"TRUE": 10, "FALSE": 50}),
        "review_order_unique_and_complete": sorted(review_orders) == list(range(1, 161)),
    }

    content_mismatches: list[str] = []
    instruction_mismatches: list[str] = []
    by_evaluation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in items:
        evaluation_id = str(row["evaluation_id"])
        by_evaluation[evaluation_id].append(row)
        actual = __import__("hashlib").sha256(str(row["original_content"]).encode()).hexdigest()
        if actual != row.get("content_sha256"):
            content_mismatches.append(str(row["calibration_item_id"]))
        dataset = str(row["dataset"])
        predicate = str(row["predicate_id"])
        if row.get("predicate_instruction") != instructions.get(dataset, {}).get(predicate):
            instruction_mismatches.append(str(row["calibration_item_id"]))
    checks["all_original_content_sha256_values_verify"] = not content_mismatches
    checks["all_model_predicate_instructions_match_frozen_workloads"] = not instruction_mismatches

    query_index = {str(row["evaluation_id"]): row for row in queries}
    query_set_mismatches: list[str] = []
    query_truth_mismatches: list[str] = []
    record_text_mismatches: list[str] = []
    workload_mismatches: list[str] = []
    for evaluation_id, rows in by_evaluation.items():
        query = query_index.get(evaluation_id)
        if query is None:
            query_set_mismatches.append(evaluation_id)
            continue
        predicate_ids = tuple(str(value) for value in rows[0]["query_predicate_ids"])
        item_predicates = {str(row["predicate_id"]) for row in rows}
        query_predicates = set(map(str, query.get("predicate_labels", {})))
        if item_predicates != set(predicate_ids) or query_predicates != set(predicate_ids):
            query_set_mismatches.append(evaluation_id)
        if any(tuple(map(str, row["query_predicate_ids"])) != predicate_ids for row in rows):
            query_set_mismatches.append(evaluation_id)
        workload_id = str(rows[0]["workload_id"])
        configured = tuple(map(str, workloads.get(workload_id, {}).get("predicate_ids", ())))
        if predicate_ids != configured or query.get("workload_id") != workload_id:
            workload_mismatches.append(evaluation_id)
        labels = [str(query["predicate_labels"][predicate]) for predicate in predicate_ids]
        expected_query = "TRUE" if labels and all(value == "TRUE" for value in labels) else "FALSE"
        if query.get("calibration_query_label") != expected_query:
            query_truth_mismatches.append(evaluation_id)
        if len({(row["original_content"], row["content_sha256"]) for row in rows}) != 1:
            record_text_mismatches.append(evaluation_id)
    checks["all_records_contain_complete_query_predicate_sets"] = not query_set_mismatches
    checks["query_predicate_order_matches_frozen_workload_order"] = not workload_mismatches
    checks["query_labels_equal_and_over_predicate_labels"] = not query_truth_mismatches
    checks["record_text_is_identical_across_predicate_items"] = not record_text_mismatches

    item_set = canonical_hash(
        sorted((str(row["calibration_item_id"]), str(row["item_fingerprint"])) for row in items)
    )
    checks["submitted_item_set_fingerprint_verifies"] = (
        item_set == document.get("item_set_fingerprint_as_submitted")
    )
    checks["package_id_matches_item_set"] = document.get("package_id") == (
        f"m542cal_B_{item_set[:16]}"
    )

    rubric = _project_rubric()
    checks["submitted_rubric_fingerprint_matches_project_v4"] = (
        document.get("rubric_fingerprint_as_submitted") == rubric["rubric_fingerprint"]
    )
    freeze = document.get("rubric_freeze_decision") or {}
    snapshot = freeze.get("snapshot") or {}
    snapshot_sha = canonical_hash(snapshot)
    checks["recorded_rubric_snapshot_hash_verifies"] = snapshot_sha == freeze.get(
        "snapshot_sha256"
    )
    checks["snapshot_hash_contract_is_documented"] = bool(freeze.get("snapshot_hash_contract"))
    checks["freeze_keeps_rubric_content_unchanged"] = freeze.get("rubric_content_changed") is False
    checks["freeze_source_fingerprint_matches_submitted_rubric"] = freeze.get(
        "source_rubric_fingerprint_as_submitted"
    ) == document.get("rubric_fingerprint_as_submitted")
    checks["freeze_status_records_coverage_limitations"] = freeze.get("status") == (
        "FROZEN_WITH_DOCUMENTED_COVERAGE_LIMITATIONS"
    ) and bool(freeze.get("coverage_limitations"))

    provenance = _read_json(ROOT / CALIBRATION_PROVENANCE)
    variant = provenance["variants"]["B_revised_calibration_candidate"]
    checks["matches_project_variant_b_item_set"] = (
        variant["item_set_fingerprint"] == item_set
    )
    checks["matches_project_variant_b_package"] = variant["package_id"] == document.get(
        "package_id"
    )

    integrity = _read_json(ROOT / CALIBRATION_INTEGRITY)
    native_required = {
        "decision",
        "actor_id",
        "decided_at_utc",
        "attestation",
        "rubric_fingerprint",
        "agreement_report_fingerprint",
        "adjudication_fingerprint",
    }
    native_missing = sorted(native_required - set(freeze))
    freeze_assessment = {
        "uploaded_decision_contract": (
            "VALID_USER_SUPPLIED_METHODOLOGICAL_DECISION"
            if all(
                checks[name]
                for name in (
                    "recorded_rubric_snapshot_hash_verifies",
                    "freeze_keeps_rubric_content_unchanged",
                    "freeze_source_fingerprint_matches_submitted_rubric",
                    "freeze_status_records_coverage_limitations",
                )
            )
            else "INVALID"
        ),
        "project_native_freeze_validator_status": "NOT_A_PROJECT_NATIVE_EVENT",
        "project_native_fields_missing": native_missing,
        "existing_project_manifest_human_approvals_recorded": integrity.get(
            "human_approvals_recorded"
        ),
        "existing_project_manifest_rubric_frozen": integrity.get("rubric_frozen"),
        "interpretation": (
            "The uploaded decision is usable as the explicit methodological freeze supplied "
            "for this calibration diagnostic. It is not rewritten as a project-native approval, "
            "and no frozen project artifact is changed."
        ),
    }

    checks["uploaded_file_unchanged_during_validation"] = file_hash(path) == before
    report = {
        "schema_version": f"{SCHEMA_VERSION}-input-validation",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "input_path": path.relative_to(ROOT).as_posix(),
        "input_sha256": before,
        "checks": checks,
        "counts": {
            "items": len(items),
            "distinct_calibration_item_ids": len(set(item_ids)),
            "distinct_evaluation_ids": len(set(evaluation_ids)),
            "predicate_labels": dict(sorted(predicate_counts.items())),
            "query_labels": dict(sorted(query_counts.items())),
        },
        "hashes": {
            "item_set_computed": item_set,
            "rubric_fingerprint_verified": rubric["rubric_fingerprint"],
            "snapshot_sha256_computed": snapshot_sha,
        },
        "freeze_assessment": freeze_assessment,
        "mismatches": {
            "content": content_mismatches,
            "instructions": instruction_mismatches,
            "query_sets": sorted(set(query_set_mismatches)),
            "query_truth": query_truth_mismatches,
            "workloads": workload_mismatches,
            "record_text": record_text_mismatches,
        },
        "claim_boundary": (
            "Exploratory calibration diagnostic only; not representative, confirmatory, "
            "pilot, or stress evidence and not proof of correctness preservation."
        ),
    }
    if report["status"] != "PASS":
        raise ValueError(f"adjudication input validation failed: {report['mismatches']}")
    return document, report


def _records(document: Mapping[str, Any]) -> tuple[DiagnosticRecord, ...]:
    items: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in document["items"]:
        items[str(row["evaluation_id"])].append(row)
    result = []
    for evaluation_id, rows in items.items():
        ordered_rows = sorted(rows, key=lambda row: int(row["review_order"]))
        predicate_ids = tuple(map(str, ordered_rows[0]["query_predicate_ids"]))
        by_predicate = {str(row["predicate_id"]): row for row in ordered_rows}
        first = ordered_rows[0]
        result.append(
            DiagnosticRecord(
                evaluation_id=evaluation_id,
                workload_id=str(first["workload_id"]),
                dataset=str(first["dataset"]),
                text=str(first["original_content"]),
                content_sha256=str(first["content_sha256"]),
                predicate_ids=predicate_ids,
                predicate_instructions=tuple(
                    str(by_predicate[predicate]["predicate_instruction"])
                    for predicate in predicate_ids
                ),
                calibration_item_ids=tuple(
                    str(by_predicate[predicate]["calibration_item_id"])
                    for predicate in predicate_ids
                ),
                first_review_order=min(int(row["review_order"]) for row in ordered_rows),
            )
        )
    return tuple(sorted(result, key=lambda row: (row.first_review_order, row.evaluation_id)))


def blinded_manifest(records: Sequence[DiagnosticRecord], input_sha256: str) -> dict[str, Any]:
    manifest = {
        "schema_version": f"{SCHEMA_VERSION}-blinded-input-v1",
        "scope": "reviewer_calibration_exploratory_diagnostic_only",
        "source_input_sha256": input_sha256,
        "records": [
            {
                "evaluation_id": row.evaluation_id,
                "workload_id": row.workload_id,
                "dataset": row.dataset,
                "original_content": row.text,
                "content_sha256": row.content_sha256,
                "query_semantics": "AND",
                "predicates": [
                    {
                        "calibration_item_id": item_id,
                        "predicate_id": predicate,
                        "predicate_instruction": instruction,
                    }
                    for item_id, predicate, instruction in zip(
                        row.calibration_item_ids,
                        row.predicate_ids,
                        row.predicate_instructions,
                        strict=True,
                    )
                ],
            }
            for row in records
        ],
    }
    forbidden = (
        "label",
        "rationale",
        "reviewer",
        "adjudicat",
        "expected_answer",
        "case_rules",
    )

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                if any(token in str(key).lower() for token in forbidden):
                    raise ValueError(f"blinded manifest contains forbidden key {key!r}")
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(manifest)
    manifest["manifest_sha256"] = canonical_hash(manifest)
    return manifest


def prompt_identity(action: AuthorizedLiveAction) -> str:
    return canonical_hash(
        {
            "provider": "jev",
            "model": action.requested_model,
            "question_type": QUESTION_TYPE,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "physical_operator": action.physical_operator.value,
            "predicate_ids": list(action.predicate_ids),
            "predicate_instructions": list(action.predicate_instructions),
            "threshold": action.threshold,
        }
    )


def build_action_plan(
    records: Sequence[DiagnosticRecord],
) -> tuple[AuthorizedActionUniverse, list[dict[str, Any]]]:
    costs = _historical_action_costs()
    record_order = list(records)
    random.Random(EXECUTION_ORDER_SEED).shuffle(record_order)
    position = {row.evaluation_id: index for index, row in enumerate(record_order)}
    actions: list[AuthorizedLiveAction] = []
    plan: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda row: position[row.evaluation_id]):
        batch_first = position[record.evaluation_id] % 2 == 0
        operators: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
            ("batch", record.predicate_ids, record.predicate_instructions),
            *[
                ("single", (predicate,), (instruction,))
                for predicate, instruction in zip(
                    record.predicate_ids, record.predicate_instructions, strict=True
                )
            ],
        ]
        if not batch_first:
            operators = operators[1:] + operators[:1]
        for order_index, (kind, predicate_ids, predicate_instructions) in enumerate(operators):
            estimate = costs[(record.workload_id, kind)]
            physical_operator = (
                PhysicalOperatorType.MULTI_DECISION
                if kind == "batch"
                else PhysicalOperatorType.SINGLE
            )
            action = AuthorizedLiveAction(
                action_id=action_identity(
                    {
                        "experiment": EXPERIMENT_ID,
                        "evaluation_id": record.evaluation_id,
                        "operator": kind,
                        "predicates": list(predicate_ids),
                        "content_sha256": record.content_sha256,
                    }
                ),
                workload_id=record.workload_id,
                dataset=record.dataset,
                source_partition="reviewer_calibration_diagnostic",
                record_id=record.evaluation_id,
                record_text_sha256=record.content_sha256,
                measurement_type=(
                    LiveMeasurementType.DISCOVERY_FOLLOWUP
                    if kind == "batch"
                    else LiveMeasurementType.DISCOVERY_SCREEN
                ),
                physical_operator=physical_operator,
                track=EvidenceTrack.DISCOVERY,
                predicate_ids=predicate_ids,
                predicate_instructions=predicate_instructions,
                threshold=THRESHOLD,
                requested_model=MODEL,
                maximum_attempts=MAX_ATTEMPTS_PER_ACTION,
                predicted_input_tokens=math.ceil(float(estimate["input_tokens"])),
                predicted_output_tokens=math.ceil(float(estimate["output_tokens"])),
                predicted_cost_usd=float(estimate["cost_usd"]),
            )
            actions.append(action)
            plan.append(
                {
                    "action_id": action.action_id,
                    "evaluation_id": record.evaluation_id,
                    "content_sha256": record.content_sha256,
                    "workload_id": record.workload_id,
                    "operator_type": physical_operator.value,
                    "predicate_ids": "|".join(predicate_ids),
                    "record_execution_position": position[record.evaluation_id],
                    "operator_order_within_record": order_index,
                    "batch_first": batch_first,
                    "prompt_identity_sha256": prompt_identity(action),
                    "request_input_sha256": canonical_hash(
                        {
                            "model": MODEL,
                            "state_sha256": record.content_sha256,
                            "questions": [
                                {
                                    "name": predicate,
                                    "type": QUESTION_TYPE,
                                    "instructions": instruction,
                                }
                                for predicate, instruction in zip(
                                    predicate_ids, predicate_instructions, strict=True
                                )
                            ],
                        }
                    ),
                    "predicted_input_tokens": action.predicted_input_tokens,
                    "predicted_output_tokens": action.predicted_output_tokens,
                    "predicted_cost_usd": action.predicted_cost_usd,
                    "maximum_attempts": action.maximum_attempts,
                    "maximum_reserved_cost_usd": float(estimate["maximum_cost_usd"])
                    * RESERVATION_FACTOR,
                    "reuse_status": "NEW_ACTION_UNLESS_EXACT_DURABLE_MATCH",
                    "authorization_status": "NOT_AUTHORIZED",
                }
            )
    universe = AuthorizedActionUniverse(
        experiment_id=EXPERIMENT_ID,
        actions=tuple(actions),
        maximum_actions_per_record=4,
        universe_fingerprint=universe_fingerprint(EXPERIMENT_ID, actions),
    )
    return universe, plan


def _event_log_for_universe(path: Path) -> Path:
    return path.parent / "execution_events.jsonl"


def find_reusable_outputs(
    universe: AuthorizedActionUniverse, *, exclude_output: Path | None = None
) -> dict[str, Any]:
    """Find only exact durable matches; similar records and summary tables never qualify."""

    wanted_hashes = {action.record_text_sha256 for action in universe.actions}
    prior_ids, registry_hashes, registry_sources = historical_provider_identities()
    sources: list[dict[str, Any]] = [
        {
            "kind": "m5.1_and_m5.2.3_historical_provider_registry",
            "record_ids": len(prior_ids),
            "content_hashes": len(registry_hashes),
            "matching_content_hashes": sorted(wanted_hashes & registry_hashes),
            "provenance_files": len(registry_sources),
        }
    ]
    matches: list[dict[str, Any]] = []
    wanted = {
        (
            action.record_text_sha256,
            action.requested_model,
            action.physical_operator.value,
            action.predicate_ids,
            action.predicate_instructions,
            action.threshold,
        ): action
        for action in universe.actions
    }
    excluded = exclude_output.resolve() if exclude_output is not None else None
    for path in sorted((ROOT / "results").rglob("authorized_action_universe.json")):
        if excluded is not None and path.resolve().is_relative_to(excluded):
            continue
        try:
            payload = _read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        actions = list(payload.get("actions", []))
        overlap = {
            str(row.get("record_text_sha256", "")) for row in actions
        } & wanted_hashes
        event_path = _event_log_for_universe(path)
        state = None
        if event_path.exists():
            state = _event_state(AppendOnlyEventLog(event_path).read())
        sources.append(
            {
                "kind": "authorized_action_universe",
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": file_hash(path),
                "actions": len(actions),
                "matching_content_hashes": sorted(overlap),
                "event_log": (
                    event_path.relative_to(ROOT).as_posix() if event_path.exists() else None
                ),
            }
        )
        if not overlap or state is None:
            continue
        for old in actions:
            key = (
                str(old.get("record_text_sha256", "")),
                str(old.get("requested_model", "")),
                str(old.get("physical_operator", "")),
                tuple(map(str, old.get("predicate_ids", ()))),
                tuple(map(str, old.get("predicate_instructions", ()))),
                float(old.get("threshold", -1)),
            )
            target = wanted.get(key)
            action_id = str(old.get("action_id", ""))
            if target is None or action_id not in state["receipts"] or action_id not in state[
                "responses"
            ]:
                continue
            matches.append(
                {
                    "target_action_id": target.action_id,
                    "source_action_id": action_id,
                    "source_universe": path.relative_to(ROOT).as_posix(),
                    "source_event_log": event_path.relative_to(ROOT).as_posix(),
                    "source_event_log_sha256": file_hash(event_path),
                    "response_identity": state["responses"][action_id]["response_identity"],
                    "match_contract": (
                        "content hash, exact predicate IDs/instructions/order, operator type, "
                        "model, threshold, and durable response/receipt"
                    ),
                }
            )
    target_counts = Counter(row["target_action_id"] for row in matches)
    ambiguous = sorted(action for action, count in target_counts.items() if count > 1)
    eligible = [row for row in matches if row["target_action_id"] not in ambiguous]
    return {
        "schema_version": f"{SCHEMA_VERSION}-reuse-match-v1",
        "match_contract": {
            "required": [
                "original text content_sha256",
                "exact predicate IDs, instructions, and order",
                "prompt identity components",
                "physical operator type",
                "requested and resolved model",
                "threshold and question type",
                "durable raw response and validated receipt",
            ],
            "similar_records_or_aggregate_tables_are_ineligible": True,
        },
        "sources_scanned": sources,
        "exact_matches": matches,
        "ambiguous_target_actions_not_reused": ambiguous,
        "eligible_reusable_actions": eligible,
        "eligible_count": len(eligible),
        "finding": (
            "No exact reusable observations were found."
            if not eligible
            else f"{len(eligible)} exact durable observations are reusable."
        ),
    }


def _configuration(
    input_sha256: str,
    blinded: Mapping[str, Any],
    universe: AuthorizedActionUniverse,
    plan: Sequence[Mapping[str, Any]],
    reuse: Mapping[str, Any],
) -> dict[str, Any]:
    protocol = _read_json(ROOT / PROTOCOL_PATH)
    protocol_v1 = _read_json(ROOT / PROTOCOL_V1_PATH)
    _, _, profile = frozen_replay_inputs()
    selected = next(spec for spec in frozen_policy_specs() if spec.name == PRIMARY_POLICY)
    reusable = {str(row["target_action_id"]) for row in reuse["eligible_reusable_actions"]}
    new_rows = [row for row in plan if row["action_id"] not in reusable]
    forecast = sum(float(row["predicted_cost_usd"]) for row in new_rows)
    reservation = sum(float(row["maximum_reserved_cost_usd"]) for row in new_rows)
    proposed_cap = math.ceil(reservation * 1_000_000) / 1_000_000
    config: dict[str, Any] = {
        "schema_version": f"{SCHEMA_VERSION}-frozen-configuration-v1",
        "experiment_id": EXPERIMENT_ID,
        "scope": "reviewer_calibration_exploratory_diagnostic_only",
        "claim_limit": (
            "Not representative or confirmatory; equal observed accuracy is not proof of "
            "non-inferiority or correctness preservation."
        ),
        "input": {
            "adjudication_sha256": input_sha256,
            "blinded_manifest_sha256": blinded["manifest_sha256"],
            "records": 60,
            "predicate_items": 160,
        },
        "provider": {
            "name": "jev",
            "model": MODEL,
            "question_type": QUESTION_TYPE,
            "threshold": THRESHOLD,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "cache": False,
            "maximum_retries_per_action": MAX_RETRIES,
            "maximum_attempts_per_action": MAX_ATTEMPTS_PER_ACTION,
            "execution_concurrency": 1,
        },
        "policy": {
            "name": PRIMARY_POLICY,
            "role": "adaptive_primary",
            "specification": selected.__dict__,
            "reconciliation": PRIMARY_RECONCILIATION.value,
            "development_profile_fingerprint": profile.fingerprint,
            "recorded_development_profile_fingerprint": protocol["development_profile"][
                "development_profile_fingerprint"
            ],
            "policy_specification_fingerprint": protocol[
                "policy_specification_fingerprint"
            ],
            "implementation": protocol_v1["policy_implementation"],
            "refit_on_calibration_labels": False,
        },
        "actions": {
            "universe_fingerprint": universe.universe_fingerprint,
            "planned_logical_actions": len(universe.actions),
            "reused_exact_actions": len(reusable),
            "planned_new_physical_requests": len(new_rows),
            "maximum_http_attempts": sum(int(row["maximum_attempts"]) for row in new_rows),
            "all_singleton_actions": sum(row["operator_type"] == "single" for row in plan),
            "all_batch_actions": sum(row["operator_type"] == "multi_decision" for row in plan),
            "singleton_calls_after_a_short_circuit": (
                "diagnostic-only; identified from observed singleton predictions after execution"
            ),
        },
        "cost": {
            "pricing_basis": (
                f"${INPUT_PRICE_PER_MILLION:.3f} per million provider-reported input tokens; "
                "the existing project contract assigns no output-token tariff, but output "
                "tokens remain reported"
            ),
            "forecast_token_priced_cost_usd": forecast,
            "maximum_reserved_cost_usd": reservation,
            "proposed_hard_spending_cap_usd": proposed_cap,
            "uncertainty": (
                "Forecasts use historical same-model/workload/operator mean input tokens; the "
                "cap uses 1.15 times historical maximum per action. Actual text length, retries, "
                "provider-side tokenization, and future pricing can differ."
            ),
        },
        "source_pins": {
            str(path.as_posix()): file_hash(ROOT / path)
            for path in (
                RUBRIC_PATH,
                CALIBRATION_PROVENANCE,
                CALIBRATION_INTEGRITY,
                PROTOCOL_PATH,
                PROTOCOL_V1_PATH,
                FROZEN_POLICY_CONFIG,
                Path("configs/milestone_5_1/workloads.yaml"),
                Path("src/semanticflow/providers/jev.py"),
                Path("src/semanticflow/optimizer/m522_live_acquisition.py"),
                Path("src/semanticflow/optimizer/m522_session.py"),
                Path("src/semanticflow/optimizer/m533_stability.py"),
                Path("src/semanticflow/optimizer/m54_correctness_diagnostic.py"),
                Path(
                    "experiments/milestone_5_4/"
                    "run_post_calibration_correctness_diagnostic.py"
                ),
            )
        },
        "authorization": {
            "paid_provider_requests_authorized": False,
            "required": "explicit --authorize-paid after approval of this concrete plan",
        },
    }
    config["configuration_fingerprint"] = canonical_hash(config)
    return config


def _artifact_manifest(output: Path, *, exclude: Sequence[str] = ()) -> dict[str, Any]:
    excluded = {"artifact_integrity_manifest.json", *exclude}
    hashes = {
        path.relative_to(output).as_posix(): file_hash(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.relative_to(output).as_posix() not in excluded
    }
    manifest = {
        "schema_version": f"{SCHEMA_VERSION}-artifact-integrity-v1",
        "artifact_sha256": hashes,
        "provider_requests_made_during_preparation": 0,
    }
    manifest["manifest_fingerprint"] = canonical_hash(manifest)
    return manifest


def _pre_execution_markdown(
    validation: Mapping[str, Any],
    config: Mapping[str, Any],
    reuse: Mapping[str, Any],
) -> str:
    actions = config["actions"]
    cost = config["cost"]
    return f"""# SemanticFlow post-calibration correctness diagnostic: offline preparation

Status: **READY FOR EXPLICIT EXECUTION APPROVAL; NO PROVIDER REQUESTS MADE**

This is an exploratory diagnostic on the 60 calibration records and 160 predicate items in
`SemanticFlow_Calibration_Adjudication.json`. It is separate from the representative, pilot, and
stress cohorts. It cannot establish confirmatory correctness preservation or non-inferiority.

## Validated input

- Input SHA-256: `{validation['input_sha256']}`
- 160 distinct `calibration_item_id` values and 60 distinct `evaluation_id` values.
- Predicate labels: 52 TRUE / 108 FALSE; query labels: 10 TRUE / 50 FALSE.
- Every query has its complete frozen predicate set; all original-content hashes verify.
- Rubric snapshot hash and its documented canonical-JSON contract verify.
- Uploaded freeze decision: `{validation['freeze_assessment']['uploaded_decision_contract']}`.
- Project-native status:
  `{validation['freeze_assessment']['project_native_freeze_validator_status']}`;
  no project-native approval was fabricated and no frozen artifact was modified.

## Frozen execution identity

- Provider/model: `jev` / `{MODEL}`; threshold `{THRESHOLD}`; question type `{QUESTION_TYPE}`.
- Prompt template: `{PROMPT_TEMPLATE_VERSION}` with unchanged frozen predicate instructions.
- Selective policy: `{PRIMARY_POLICY}` / `{config['policy']['reconciliation']}`.
- Development profile: `{config['policy']['development_profile_fingerprint']}`.
- Policy specification: `{config['policy']['policy_specification_fingerprint']}`.

## Reuse and new collection

- Exact reusable observations: {reuse['eligible_count']} — {reuse['finding']}
- Planned new physical requests: {actions['planned_new_physical_requests']}
  ({actions['all_batch_actions']}
  named-question batches plus {actions['all_singleton_actions']} singleton observations).
- Maximum HTTP attempts: {actions['maximum_http_attempts']} ({MAX_ATTEMPTS_PER_ACTION} per action).
- Separate execution will be replayed with normal AND short-circuiting. Singleton calls after the
  first FALSE are diagnostic-only and will be reported and costed separately.
- The selective policy is replayed from shared observations; it is charged only for its batch plus
  the singleton verifications it selects.

## Cost plan

- Forecast: `${cost['forecast_token_priced_cost_usd']:.9f}`.
- Maximum reserved cost: `${cost['maximum_reserved_cost_usd']:.9f}`.
- Proposed hard spending cap: `${cost['proposed_hard_spending_cap_usd']:.6f}`.
- Basis: {cost['pricing_basis']}.
- Uncertainty: {cost['uncertainty']}

No paid request is authorized by these files. Use the exact command printed by the preparation
runner only after explicit approval.
"""


def prepare(
    input_path: Path = DEFAULT_INPUT, output: Path = DEFAULT_OUTPUT
) -> dict[str, Any]:
    input_path, output = _resolve(input_path), _resolve(output)
    if (output / "execution_events.jsonl").exists():
        raise FileExistsError("refusing to rewrite preparation after execution evidence exists")
    document, validation = validate_adjudication(input_path)
    records = _records(document)
    blinded = blinded_manifest(records, validation["input_sha256"])
    universe, plan = build_action_plan(records)
    reuse = find_reusable_outputs(universe, exclude_output=output)
    config = _configuration(validation["input_sha256"], blinded, universe, plan, reuse)

    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "input_validation.json", validation)
    _write_json(output / "blinded_input_manifest.json", blinded)
    _write_json(
        output / "blinded_input_hashes.json",
        {
            "manifest_sha256": blinded["manifest_sha256"],
            "record_content_sha256": {
                row.evaluation_id: row.content_sha256 for row in records
            },
            "request_input_sha256": {
                str(row["action_id"]): str(row["request_input_sha256"]) for row in plan
            },
        },
    )
    _write_json(output / "frozen_configuration_manifest.json", config)
    _write_json(output / "authorized_action_universe.json", universe.model_dump(mode="json"))
    _write_csv(output / "request_plan.csv", plan)
    _write_json(output / "reusable_observation_report.json", reuse)
    (output / "PRE_EXECUTION_FINDINGS.md").write_text(
        _pre_execution_markdown(validation, config, reuse), "utf-8"
    )
    _write_json(output / "artifact_integrity_manifest.json", _artifact_manifest(output))
    if file_hash(input_path) != validation["input_sha256"]:
        raise RuntimeError("uploaded adjudication file changed during preparation")
    return {
        "status": "READY_FOR_EXPLICIT_EXECUTION_APPROVAL",
        "provider_requests_made": 0,
        "output": _display_path(output),
        "configuration_fingerprint": config["configuration_fingerprint"],
        "model": MODEL,
        "provider": "jev",
        "policy": PRIMARY_POLICY,
        "reusable_actions": reuse["eligible_count"],
        "planned_new_physical_requests": config["actions"]["planned_new_physical_requests"],
        "maximum_http_attempts": config["actions"]["maximum_http_attempts"],
        "forecast_cost_usd": config["cost"]["forecast_token_priced_cost_usd"],
        "proposed_hard_spending_cap_usd": config["cost"][
            "proposed_hard_spending_cap_usd"
        ],
    }


def _load_prepared(
    output: Path,
) -> tuple[dict[str, Any], dict[str, Any], AuthorizedActionUniverse, list[dict[str, str]]]:
    output = _resolve(output)
    config = _read_json(output / "frozen_configuration_manifest.json")
    fingerprint = config.pop("configuration_fingerprint")
    if canonical_hash(config) != fingerprint:
        raise ValueError("prepared configuration fingerprint is invalid")
    config["configuration_fingerprint"] = fingerprint
    blinded = _read_json(output / "blinded_input_manifest.json")
    manifest_hash = blinded.pop("manifest_sha256")
    if canonical_hash(blinded) != manifest_hash:
        raise ValueError("blinded input manifest fingerprint is invalid")
    blinded["manifest_sha256"] = manifest_hash
    if manifest_hash != config["input"]["blinded_manifest_sha256"]:
        raise ValueError("blinded input differs from frozen configuration")
    universe = AuthorizedActionUniverse.model_validate(
        _read_json(output / "authorized_action_universe.json")
    )
    if universe.universe_fingerprint != config["actions"]["universe_fingerprint"]:
        raise ValueError("action universe differs from frozen configuration")
    plan = list(csv.DictReader((output / "request_plan.csv").open("r", encoding="utf-8")))
    if len(plan) != len(universe.actions):
        raise ValueError("request plan and action universe differ")
    return config, blinded, universe, plan


async def execute(
    output: Path = DEFAULT_OUTPUT,
    *,
    authorize_paid: bool,
    provider_factory: Callable[[], Any] | None = None,
    hard_request_limit: int,
    hard_attempt_limit: int,
    hard_cost_usd: float,
) -> dict[str, Any]:
    """Execute only the prepared blinded action universe under exact hard caps."""

    output = _resolve(output)
    if not authorize_paid:
        raise PermissionError("live execution requires explicit --authorize-paid")
    config, blinded, universe, plan = _load_prepared(output)
    expected_requests = int(config["actions"]["planned_new_physical_requests"])
    expected_attempts = int(config["actions"]["maximum_http_attempts"])
    maximum_cost = float(config["cost"]["proposed_hard_spending_cap_usd"])
    if hard_request_limit != expected_requests:
        raise PermissionError("hard request limit differs from the prepared exact scope")
    if hard_attempt_limit != expected_attempts:
        raise PermissionError("hard attempt limit differs from the prepared exact scope")
    if hard_cost_usd <= 0 or hard_cost_usd > maximum_cost + 1e-15:
        raise PermissionError("hard spending cap must be positive and no larger than the plan")
    reuse = _read_json(output / "reusable_observation_report.json")
    if reuse["eligible_count"]:
        raise NotImplementedError(
            "this prepared run found reusable outputs; import must be explicitly audited first"
        )
    if provider_factory is None:
        raise RuntimeError("authorized live execution requires a provider factory")

    text_by_id = {
        str(row["evaluation_id"]): str(row["original_content"])
        for row in blinded["records"]
    }
    plan_by_id = {str(row["action_id"]): row for row in plan}
    event_log = AppendOnlyEventLog(output / "execution_events.jsonl")
    events = event_log.read()
    _validate_session_creation(events, config, universe)
    if not events:
        event_log.append(
            "session_created",
            {
                "experiment_id": EXPERIMENT_ID,
                "configuration_fingerprint": config["configuration_fingerprint"],
                "action_universe_fingerprint": universe.universe_fingerprint,
                "hard_request_limit": hard_request_limit,
                "hard_attempt_limit": hard_attempt_limit,
                "hard_cost_usd": hard_cost_usd,
                "authorization_method": "explicit_cli_flag_--authorize-paid",
                "input_surface": "blinded_input_manifest.json_only",
            },
        )
    state = _event_state(event_log.read())
    if state["status"] == "FAILED_CLOSED":
        raise PermissionError("FAILED_CLOSED sessions cannot resume automatically")
    unresolved = state["pending"] - set(state["responses"])
    if unresolved:
        event_log.append(
            "status_changed",
            {
                "status": "FAILED_CLOSED",
                "reason": "ambiguous_pending_dispatch",
                "actions": sorted(unresolved),
            },
        )
        raise RuntimeError("ambiguous prior dispatch requires external reconciliation")
    for action_id in sorted(state["pending"] & set(state["responses"])):
        action = universe.action(action_id)
        response = ProviderResponseRecord.model_validate(state["responses"][action_id])
        receipt = LiveAcquisitionAdapter.validate_response(action, response)
        if action_id not in state["receipts"]:
            event_log.append(
                "receipt_persisted",
                {"action_id": action_id, "receipt": receipt.model_dump(mode="json")},
            )
        event_log.append("action_completed", {"action_id": action_id})
    state = _event_state(event_log.read())
    if len(state["completed"]) == len(universe.actions):
        return _finalize_execution(output, config, universe, plan, event_log)

    provider = provider_factory()
    adapter = LiveAcquisitionAdapter(provider)
    event_log.append("status_changed", {"status": "EXECUTING"})
    try:
        for action in universe.actions:
            state = _event_state(event_log.read())
            if action.action_id in state["completed"]:
                continue
            if len(state["completed"]) + 1 > hard_request_limit:
                raise RuntimeError("hard physical-request limit reached")
            if state["attempts"] + action.maximum_attempts > hard_attempt_limit:
                raise RuntimeError("hard HTTP-attempt reservation limit reached")
            reservation = float(plan_by_id[action.action_id]["maximum_reserved_cost_usd"])
            if state["cost_usd"] + reservation > hard_cost_usd + 1e-15:
                raise RuntimeError("hard token-priced cost reservation limit reached")
            event_log.append(
                "action_started",
                {
                    "action_id": action.action_id,
                    "completed_requests_before": len(state["completed"]),
                    "attempts_before": state["attempts"],
                    "cost_before_usd": state["cost_usd"],
                    "reserved_cost_usd": reservation,
                },
            )
            try:
                response = await adapter.dispatch(action, text_by_id[action.record_id])
            except AmbiguousDispatchError as error:
                event_log.append(
                    "ambiguous_attempt",
                    {
                        "action_id": action.action_id,
                        "attempts": error.attempts,
                        "error": type(error).__name__,
                    },
                )
                raise
            except Exception as error:
                event_log.append(
                    "action_failed",
                    {
                        "action_id": action.action_id,
                        "error_type": type(error).__name__,
                        "message": str(error),
                        "attempts": int(getattr(error, "attempts", 0)),
                        "retries": int(getattr(error, "retries", 0)),
                        "replacement_record_used": False,
                    },
                )
                raise
            event_log.append(
                "provider_response_persisted",
                {"action_id": action.action_id, "response": response.model_dump(mode="json")},
            )
            receipt = adapter.validate_response(action, response)
            event_log.append(
                "receipt_persisted",
                {"action_id": action.action_id, "receipt": receipt.model_dump(mode="json")},
            )
            event_log.append("action_completed", {"action_id": action.action_id})
            if _event_state(event_log.read())["cost_usd"] > hard_cost_usd + 1e-15:
                raise RuntimeError("actual token-priced cost exceeded hard limit")
        event_log.append("status_changed", {"status": "COMPLETE"})
    except Exception as error:
        event_log.append(
            "status_changed",
            {"status": "FAILED_CLOSED", "reason": type(error).__name__, "message": str(error)},
        )
        raise
    finally:
        close = getattr(provider, "aclose", None)
        if close is not None:
            await close()
    return _finalize_execution(output, config, universe, plan, event_log)


def _finalize_execution(
    output: Path,
    config: Mapping[str, Any],
    universe: AuthorizedActionUniverse,
    plan: Sequence[Mapping[str, Any]],
    event_log: AppendOnlyEventLog,
) -> dict[str, Any]:
    state = _event_state(event_log.read())
    event_times: dict[tuple[str, str], str] = {}
    failures = []
    for event in event_log.read():
        action_id = str(event.payload.get("action_id", ""))
        if event.event_type in {"action_started", "action_completed"}:
            event_times[(action_id, event.event_type)] = event.timestamp
        if event.event_type in {"action_failed", "ambiguous_attempt"}:
            failures.append({"timestamp": event.timestamp, **event.payload})
    action_index = {action.action_id: action for action in universe.actions}
    plan_index = {str(row["action_id"]): row for row in plan}
    rows = []
    for action_id, receipt in sorted(state["receipts"].items()):
        action = action_index[action_id]
        rows.append(
            {
                "action_id": action_id,
                "evaluation_id": action.record_id,
                "content_sha256": action.record_text_sha256,
                "operator_type": action.physical_operator.value,
                "predicate_ids": "|".join(action.predicate_ids),
                "prompt_identity_sha256": plan_index[action_id]["prompt_identity_sha256"],
                "resolved_model": receipt["resolved_model"],
                "input_tokens": receipt["input_tokens"],
                "output_tokens": receipt["output_tokens"],
                "http_attempts": receipt["http_attempts"],
                "retries": receipt["retries"],
                "latency_seconds": receipt["latency_seconds"],
                "token_priced_cost_usd": receipt["token_priced_cost_usd"],
                "response_identity": receipt["response_identity"],
                "execution_started_at_utc": event_times.get((action_id, "action_started"), ""),
                "execution_completed_at_utc": event_times.get(
                    (action_id, "action_completed"), ""
                ),
            }
        )
    _write_csv(output / "per_request_execution_records.csv", rows)
    _write_json(output / "failures_and_retries.json", {"failures": failures, "requests": rows})
    summary = {
        "schema_version": f"{SCHEMA_VERSION}-execution-summary-v1",
        "status": "COMPLETE" if len(state["completed"]) == len(universe.actions) else state[
            "status"
        ],
        "configuration_fingerprint": config["configuration_fingerprint"],
        "planned_physical_requests": len(universe.actions),
        "completed_physical_requests": len(state["completed"]),
        "missing_physical_requests": len(universe.actions) - len(state["completed"]),
        "http_attempts": state["attempts"],
        "input_tokens": sum(int(row["input_tokens"]) for row in rows),
        "output_tokens": sum(int(row["output_tokens"]) for row in rows),
        "summed_latency_seconds": sum(float(row["latency_seconds"]) for row in rows),
        "token_priced_cost_usd": state["cost_usd"],
        "failed_or_ambiguous_actions": failures,
        "replacement_records_used": 0,
        "event_log_sha256": file_hash(output / "execution_events.jsonl"),
        "event_log_head": event_log.read()[-1].event_hash,
    }
    _write_json(output / "execution_summary.json", summary)
    _write_json(
        output / "artifact_integrity_manifest.json",
        _artifact_manifest(output, exclude=("execution_events.jsonl",)),
    )
    return summary


def run_execute(**kwargs: Any) -> dict[str, Any]:
    return asyncio.run(execute(**kwargs))


def _receipt_observations(
    universe: AuthorizedActionUniverse, state: Mapping[str, Any]
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    action_index = {action.action_id: action for action in universe.actions}
    observations: dict[str, dict[str, Any]] = {}
    rows = []
    for action_id, receipt in sorted(state["receipts"].items()):
        action = action_index[action_id]
        values = {str(k): float(v) for k, v in receipt["probabilities"].items()}
        observation = {
            "action": action,
            "probabilities": values,
            "decisions": {key: value >= action.threshold for key, value in values.items()},
            "receipt": receipt,
        }
        observations[action_id] = observation
        for predicate in action.predicate_ids:
            rows.append(
                {
                    "evaluation_id": action.record_id,
                    "predicate_id": predicate,
                    "content_sha256": action.record_text_sha256,
                    "operator_type": action.physical_operator.value,
                    "prediction": str(observation["decisions"][predicate]).upper(),
                    "probability": values[predicate],
                    "request_provenance": action_id,
                    "response_identity": receipt["response_identity"],
                    "resolved_model": receipt["resolved_model"],
                }
            )
    return observations, rows


def _usage(observation: Mapping[str, Any]) -> tuple[int, int, int, float, float]:
    receipt = observation["receipt"]
    return (
        1,
        int(receipt["input_tokens"]),
        int(receipt["output_tokens"]),
        float(receipt["token_priced_cost_usd"]),
        float(receipt["latency_seconds"]),
    )


def _sum_usage(
    action_ids: Sequence[str], observations: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    values = [
        _usage(observations[action_id])
        for action_id in action_ids
        if action_id in observations
    ]
    return {
        "physical_requests": sum(row[0] for row in values),
        "input_tokens": sum(row[1] for row in values),
        "output_tokens": sum(row[2] for row in values),
        "token_priced_cost_usd": sum(row[3] for row in values),
        "summed_latency_seconds": sum(row[4] for row in values),
        "http_attempts": sum(
            int(observations[action_id]["receipt"]["http_attempts"])
            for action_id in action_ids
            if action_id in observations
        ),
    }


def _prediction_row(
    record: Mapping[str, Any],
    predicate: Mapping[str, Any],
    strategy: str,
    *,
    prediction: bool | None,
    probability: float | None,
    provenance: str,
    observed: bool,
    reason: str = "",
    diagnostic_only: bool = False,
) -> dict[str, Any]:
    return {
        "evaluation_id": record["evaluation_id"],
        "calibration_item_id": predicate["calibration_item_id"],
        "predicate_id": predicate["predicate_id"],
        "content_sha256": record["content_sha256"],
        "strategy": strategy,
        "prediction": "" if prediction is None else str(prediction).upper(),
        "probability": "" if probability is None else probability,
        "observed": observed,
        "unobserved_reason": reason,
        "request_provenance": provenance,
        "diagnostic_only_call": diagnostic_only,
    }


def materialize_predictions(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    """Persist model-only predictions.  This function never opens the adjudication file."""

    output = _resolve(output)
    config, blinded, universe, _ = _load_prepared(output)
    event_log = AppendOnlyEventLog(output / "execution_events.jsonl")
    state = _event_state(event_log.read())
    observations, raw_rows = _receipt_observations(universe, state)
    _write_csv(output / "raw_observations.csv", raw_rows)
    by_record: dict[str, dict[str, str]] = defaultdict(dict)
    batch_by_record: dict[str, str] = {}
    action_index = {action.action_id: action for action in universe.actions}
    for action in universe.actions:
        if action.physical_operator == PhysicalOperatorType.SINGLE:
            by_record[action.record_id][action.predicate_ids[0]] = action.action_id
        else:
            batch_by_record[action.record_id] = action.action_id

    _, _, profile = frozen_replay_inputs()
    policy = next(spec for spec in frozen_policy_specs() if spec.name == PRIMARY_POLICY)
    predicate_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for record in blinded["records"]:
        evaluation_id = str(record["evaluation_id"])
        predicates = list(record["predicates"])
        predicate_ids = tuple(str(row["predicate_id"]) for row in predicates)
        single_ids = by_record[evaluation_id]
        batch_id = batch_by_record[evaluation_id]

        normal_separate_ids: list[str] = []
        separate_final: bool | None = None
        short_circuited = False
        for predicate in predicates:
            predicate_id = str(predicate["predicate_id"])
            action_id = single_ids[predicate_id]
            observation = observations.get(action_id)
            if short_circuited:
                predicate_rows.append(
                    _prediction_row(
                        record,
                        predicate,
                        "separate_short_circuit",
                        prediction=None,
                        probability=None,
                        provenance="",
                        observed=False,
                        reason="short_circuit_after_false",
                    )
                )
                if observation is not None:
                    predicate_rows.append(
                        _prediction_row(
                            record,
                            predicate,
                            "separate_full_singleton_diagnostic",
                            prediction=observation["decisions"][predicate_id],
                            probability=observation["probabilities"][predicate_id],
                            provenance=action_id,
                            observed=True,
                            diagnostic_only=True,
                        )
                    )
                else:
                    predicate_rows.append(
                        _prediction_row(
                            record,
                            predicate,
                            "separate_full_singleton_diagnostic",
                            prediction=None,
                            probability=None,
                            provenance="",
                            observed=False,
                            reason="singleton_action_unavailable",
                            diagnostic_only=True,
                        )
                    )
                continue
            if observation is None:
                predicate_rows.append(
                    _prediction_row(
                        record,
                        predicate,
                        "separate_short_circuit",
                        prediction=None,
                        probability=None,
                        provenance="",
                        observed=False,
                        reason="required_singleton_action_unavailable",
                    )
                )
                predicate_rows.append(
                    _prediction_row(
                        record,
                        predicate,
                        "separate_full_singleton_diagnostic",
                        prediction=None,
                        probability=None,
                        provenance="",
                        observed=False,
                        reason="singleton_action_unavailable",
                    )
                )
                continue
            prediction = bool(observation["decisions"][predicate_id])
            normal_separate_ids.append(action_id)
            for strategy in ("separate_short_circuit", "separate_full_singleton_diagnostic"):
                predicate_rows.append(
                    _prediction_row(
                        record,
                        predicate,
                        strategy,
                        prediction=prediction,
                        probability=observation["probabilities"][predicate_id],
                        provenance=action_id,
                        observed=True,
                    )
                )
            if not prediction:
                short_circuited = True
                separate_final = False
        if not short_circuited and len(normal_separate_ids) == len(predicate_ids):
            separate_final = True
        separate_usage = _sum_usage(normal_separate_ids, observations)
        query_rows.append(
            {
                "evaluation_id": evaluation_id,
                "workload_id": record["workload_id"],
                "content_sha256": record["content_sha256"],
                "strategy": "separate_short_circuit",
                "prediction": "" if separate_final is None else str(separate_final).upper(),
                "available": separate_final is not None,
                "unavailable_reason": (
                    "" if separate_final is not None else "missing_required_prefix"
                ),
                "request_provenance": "|".join(normal_separate_ids),
                "execution_mode": "replayed_from_shared_singleton_observations",
                **separate_usage,
            }
        )

        batch_observation = observations.get(batch_id)
        if batch_observation is None:
            batch_final = None
            batch_usage = _sum_usage([], observations)
            for predicate in predicates:
                predicate_rows.append(
                    _prediction_row(
                        record,
                        predicate,
                        "named_question_batch",
                        prediction=None,
                        probability=None,
                        provenance="",
                        observed=False,
                        reason="batch_action_unavailable",
                    )
                )
        else:
            batch_final = all(batch_observation["decisions"][p] for p in predicate_ids)
            batch_usage = _sum_usage([batch_id], observations)
            for predicate in predicates:
                predicate_id = str(predicate["predicate_id"])
                predicate_rows.append(
                    _prediction_row(
                        record,
                        predicate,
                        "named_question_batch",
                        prediction=batch_observation["decisions"][predicate_id],
                        probability=batch_observation["probabilities"][predicate_id],
                        provenance=batch_id,
                        observed=True,
                    )
                )
        query_rows.append(
            {
                "evaluation_id": evaluation_id,
                "workload_id": record["workload_id"],
                "content_sha256": record["content_sha256"],
                "strategy": "named_question_batch",
                "prediction": "" if batch_final is None else str(batch_final).upper(),
                "available": batch_final is not None,
                "unavailable_reason": "" if batch_final is not None else "batch_action_unavailable",
                "request_provenance": batch_id if batch_observation is not None else "",
                "execution_mode": "replayed_from_shared_live_observation",
                **batch_usage,
            }
        )

        policy_final: bool | None = None
        policy_reason = ""
        selected: tuple[str, ...] = ()
        policy_ids: list[str] = []
        try:
            if batch_observation is None:
                raise ValueError("batch action unavailable")
            separate_observations = {
                predicate: observations[single_ids[predicate]] for predicate in predicate_ids
            }

            def action_observation(
                action_id: str, value: Mapping[str, Any]
            ) -> ActionObservation:
                action = action_index[action_id]
                receipt = value["receipt"]
                return ActionObservation(
                    action_id=action_id,
                    predicate_ids=action.predicate_ids,
                    probabilities=dict(value["probabilities"]),
                    decisions=dict(value["decisions"]),
                    input_tokens=int(receipt["input_tokens"]),
                    output_tokens=int(receipt["output_tokens"]),
                    cost_usd=float(receipt["token_priced_cost_usd"]),
                    reserved_cost_usd=float(receipt["token_priced_cost_usd"]),
                )

            trial = ReplayTrial(
                record_id=evaluation_id,
                workload_id=str(record["workload_id"]),
                group="reviewer_calibration_diagnostic",
                source_stratum="reviewer_calibration",
                repetition=1,
                predicate_ids=predicate_ids,
                batch=action_observation(batch_id, batch_observation),
                separate={
                    predicate: action_observation(single_ids[predicate], value)
                    for predicate, value in separate_observations.items()
                },
            )
            outcome = replay_trial(
                trial, policy, profile, reconciliation=PRIMARY_RECONCILIATION
            )
            selected = tuple(
                value for value in str(outcome["selected_predicates"]).split("|") if value
            )
            final_predicates = dict(batch_observation["decisions"])
            for predicate in selected:
                final_predicates[predicate] = separate_observations[predicate]["decisions"][
                    predicate
                ]
            policy_final = all(final_predicates.values())
            policy_ids = [batch_id, *(single_ids[predicate] for predicate in selected)]
            for predicate in predicates:
                predicate_id = str(predicate["predicate_id"])
                provenance = batch_id
                if predicate_id in selected:
                    provenance += "|" + single_ids[predicate_id]
                predicate_rows.append(
                    _prediction_row(
                        record,
                        predicate,
                        PRIMARY_POLICY,
                        prediction=final_predicates[predicate_id],
                        probability=(
                            separate_observations[predicate_id]["probabilities"][predicate_id]
                            if predicate_id in selected
                            else batch_observation["probabilities"][predicate_id]
                        ),
                        provenance=provenance,
                        observed=True,
                    )
                )
        except (KeyError, RuntimeError, ValueError) as error:
            policy_reason = f"{type(error).__name__}: {error}"
            for predicate in predicates:
                predicate_rows.append(
                    _prediction_row(
                        record,
                        predicate,
                        PRIMARY_POLICY,
                        prediction=None,
                        probability=None,
                        provenance="",
                        observed=False,
                        reason=policy_reason,
                    )
                )
        policy_usage = _sum_usage(policy_ids, observations)
        query_rows.append(
            {
                "evaluation_id": evaluation_id,
                "workload_id": record["workload_id"],
                "content_sha256": record["content_sha256"],
                "strategy": PRIMARY_POLICY,
                "prediction": "" if policy_final is None else str(policy_final).upper(),
                "available": policy_final is not None,
                "unavailable_reason": policy_reason,
                "request_provenance": "|".join(policy_ids),
                "execution_mode": "frozen_policy_replayed_from_shared_live_observations",
                "selected_verifications": "|".join(selected),
                **policy_usage,
            }
        )
        diagnostics.append(
            {
                "evaluation_id": evaluation_id,
                "separate_normal_action_ids": normal_separate_ids,
                "separate_diagnostic_only_action_ids": [
                    action_id
                    for predicate, action_id in single_ids.items()
                    if action_id not in normal_separate_ids and action_id in observations
                ],
                "selective_selected_verifications": list(selected),
                "selective_available": policy_final is not None,
                "selective_unavailable_reason": policy_reason,
            }
        )

    _write_csv(output / "predicate_predictions.csv", predicate_rows)
    _write_csv(output / "final_query_predictions.csv", query_rows)
    _write_json(output / "policy_replay_and_short_circuit_ledger.json", diagnostics)
    prediction_manifest = {
        "schema_version": f"{SCHEMA_VERSION}-prediction-manifest-v1",
        "labels_opened": False,
        "source_event_log_sha256": file_hash(output / "execution_events.jsonl"),
        "configuration_fingerprint": config["configuration_fingerprint"],
        "files": {
            name: file_hash(output / name)
            for name in (
                "raw_observations.csv",
                "predicate_predictions.csv",
                "final_query_predictions.csv",
                "policy_replay_and_short_circuit_ledger.json",
            )
        },
        "join_to_human_labels_performed": False,
    }
    prediction_manifest["manifest_fingerprint"] = canonical_hash(prediction_manifest)
    _write_json(output / "prediction_manifest.json", prediction_manifest)
    return {
        "status": "PREDICTIONS_MATERIALIZED_WITHOUT_LABEL_ACCESS",
        "predicate_rows": len(predicate_rows),
        "query_rows": len(query_rows),
        "available_query_predictions": sum(bool(row["available"]) for row in query_rows),
        "prediction_manifest_fingerprint": prediction_manifest["manifest_fingerprint"],
    }


def _bool(value: Any) -> bool:
    text = str(value).strip().upper()
    if text not in {"TRUE", "FALSE"}:
        raise ValueError(f"expected binary value, got {value!r}")
    return text == "TRUE"


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _confusion(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    observed = [row for row in rows if str(row.get("prediction", "")).strip()]
    tp = sum(_bool(row["prediction"]) and _bool(row["reference"]) for row in observed)
    tn = sum(not _bool(row["prediction"]) and not _bool(row["reference"]) for row in observed)
    fp = sum(_bool(row["prediction"]) and not _bool(row["reference"]) for row in observed)
    fn = sum(not _bool(row["prediction"]) and _bool(row["reference"]) for row in observed)
    positive = tp + fn
    negative = tn + fp
    return {
        "support": len(rows),
        "observed": len(observed),
        "missing": len(rows) - len(observed),
        "coverage": _safe_ratio(len(observed), len(rows)),
        "true_support": positive,
        "false_support": negative,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": _safe_ratio(tp + tn, len(observed)),
        "precision": _safe_ratio(tp, tp + fp),
        "recall_sensitivity": _safe_ratio(tp, positive),
        "recall_sensitivity_display": "N/A" if positive == 0 else _safe_ratio(tp, positive),
        "specificity": _safe_ratio(tn, negative),
    }


def _group_confusions(
    rows: Sequence[Mapping[str, Any]], keys: Sequence[str]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row[key]) for key in keys)].append(row)
    return [
        {**dict(zip(keys, values, strict=True)), **_confusion(group)}
        for values, group in sorted(grouped.items())
    ]


def _paired_rows(query_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_strategy: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in query_rows:
        if str(row.get("prediction", "")).strip():
            by_strategy[str(row["strategy"])][str(row["evaluation_id"])] = row
    reference_name = "separate_short_circuit"
    output = []
    for strategy in ("named_question_batch", PRIMARY_POLICY):
        common = sorted(set(by_strategy[reference_name]) & set(by_strategy[strategy]))
        policy_only = reference_only = both_correct = both_wrong = 0
        introduced = []
        corrected = []
        for evaluation_id in common:
            left = by_strategy[reference_name][evaluation_id]
            right = by_strategy[strategy][evaluation_id]
            left_correct = _bool(left["prediction"]) == _bool(left["reference"])
            right_correct = _bool(right["prediction"]) == _bool(right["reference"])
            if right_correct and not left_correct:
                policy_only += 1
                corrected.append(evaluation_id)
            elif left_correct and not right_correct:
                reference_only += 1
                introduced.append(evaluation_id)
            elif left_correct:
                both_correct += 1
            else:
                both_wrong += 1
        lower, upper = tango_interval(policy_only, reference_only, len(common))
        output.append(
            {
                "strategy": strategy,
                "reference_strategy": reference_name,
                "independent_unit": "record",
                "matched_records": len(common),
                "policy_only_correct": policy_only,
                "reference_only_correct": reference_only,
                "both_correct": both_correct,
                "both_wrong": both_wrong,
                "paired_accuracy_difference": (
                    (policy_only - reference_only) / len(common) if common else None
                ),
                "tango_score_interval_95": [lower, upper],
                "errors_corrected_relative_to_separate": corrected,
                "errors_introduced_relative_to_separate": introduced,
                "interpretation": (
                    "Exploratory paired interval only; calibration records are the independent "
                    "units. Equal accuracy or an interval containing zero is not proof of "
                    "non-inferiority."
                ),
            }
        )
    return output


def _cost_accounting(
    output: Path,
    query_rows: Sequence[Mapping[str, Any]],
    ledger: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    execution = _read_json(output / "execution_summary.json")
    per_strategy: dict[str, dict[str, float | int]] = {}
    for strategy in sorted({str(row["strategy"]) for row in query_rows}):
        selected = [row for row in query_rows if row["strategy"] == strategy]
        per_strategy[strategy] = {
            "matched_records": sum(bool(row["prediction"]) for row in selected),
            "physical_requests_consumed": sum(int(row["physical_requests"]) for row in selected),
            "http_attempts_consumed": sum(int(row["http_attempts"]) for row in selected),
            "input_tokens_consumed": sum(int(row["input_tokens"]) for row in selected),
            "output_tokens_consumed": sum(int(row["output_tokens"]) for row in selected),
            "summed_latency_seconds": sum(
                float(row["summed_latency_seconds"]) for row in selected
            ),
            "token_priced_cost_usd": sum(
                float(row["token_priced_cost_usd"]) for row in selected
            ),
        }
    diagnostics = [
        action
        for row in ledger
        for action in row["separate_diagnostic_only_action_ids"]
    ]
    request_rows = {
        row["action_id"]: row
        for row in csv.DictReader(
            (output / "per_request_execution_records.csv").open("r", encoding="utf-8")
        )
    }
    diagnostic_rows = [request_rows[action] for action in diagnostics if action in request_rows]
    return {
        "pricing_basis": (
            f"${INPUT_PRICE_PER_MILLION:.3f} per million provider-reported input tokens; "
            "output tokens reported separately with no tariff in the existing project contract"
        ),
        "actual_shared_collection_counted_once": {
            key: execution[key]
            for key in (
                "completed_physical_requests",
                "http_attempts",
                "input_tokens",
                "output_tokens",
                "summed_latency_seconds",
                "token_priced_cost_usd",
            )
        },
        "logical_policy_consumption": per_strategy,
        "separate_full_predicate_diagnostic_overhead": {
            "diagnostic_only_singleton_requests": len(diagnostic_rows),
            "http_attempts": sum(int(row["http_attempts"]) for row in diagnostic_rows),
            "input_tokens": sum(int(row["input_tokens"]) for row in diagnostic_rows),
            "output_tokens": sum(int(row["output_tokens"]) for row in diagnostic_rows),
            "token_priced_cost_usd": sum(
                float(row["token_priced_cost_usd"]) for row in diagnostic_rows
            ),
            "not_charged_to_normal_separate_short_circuit": True,
        },
        "accounting_rule": (
            "Shared live observations are counted once physically. Each replayed strategy is "
            "charged only for actions it would consume; selective verification is not charged "
            "for unselected singleton observations."
        ),
    }


def _findings_markdown(summary: Mapping[str, Any]) -> str:
    shared_requests = summary["cost_accounting"]["actual_shared_collection_counted_once"][
        "completed_physical_requests"
    ]
    lines = [
        "# SemanticFlow post-calibration correctness diagnostic",
        "",
        "> Exploratory calibration-only diagnostic. These 60 records are not representative,",
        "> confirmatory, pilot, or stress evidence. Equal observed accuracy is not proof of",
        "> non-inferiority or correctness preservation.",
        "",
        "## Query accuracy",
        "",
        "| Strategy | Matched | Accuracy | TP | TN | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["query_overall"]:
        accuracy = "N/A" if row["accuracy"] is None else f"{row['accuracy']:.3f}"
        lines.append(
            f"| {row['strategy']} | {row['observed']}/{row['support']} | {accuracy} | "
            f"{row['tp']} | {row['tn']} | {row['fp']} | {row['fn']} |"
        )
    lines.extend(["", "## Paired differences versus separate short-circuit", ""])
    for row in summary["paired_query_differences"]:
        interval = row["tango_score_interval_95"]
        lines.append(
            f"- `{row['strategy']}`: difference {row['paired_accuracy_difference']:.3f}; "
            f"95% Tango score interval [{interval[0]:.3f}, {interval[1]:.3f}]; "
            f"{len(row['errors_introduced_relative_to_separate'])} introduced and "
            f"{len(row['errors_corrected_relative_to_separate'])} corrected errors."
        )
    lines.extend(
        [
            "",
            "## Coverage limitations",
            "",
            "- `beauty_hard_to_use` and `banking_unauthorized_activity` have zero positive "
            "calibration labels; recall/sensitivity is reported as N/A.",
            "- Banking and Beauty have zero positive full-query calibration examples; "
            "query-level recall/sensitivity is N/A for those workloads.",
            "- Missing or failed model outputs remain missing. No record is replaced and no "
            "probability is invented.",
            "",
            "## Cost accounting",
            "",
            f"The shared collection used {shared_requests} "
            "physical requests. Strategy ledgers charge only the observations each strategy "
            "would consume. Diagnostic singleton calls after normal separate short-circuiting "
            "are reported separately.",
            "",
        ]
    )
    return "\n".join(lines)


def score(
    input_path: Path = DEFAULT_INPUT, output: Path = DEFAULT_OUTPUT
) -> dict[str, Any]:
    """Join persisted predictions to labels only after verifying the prediction manifest."""

    input_path, output = _resolve(input_path), _resolve(output)
    prediction_manifest = _read_json(output / "prediction_manifest.json")
    recorded_fingerprint = prediction_manifest.pop("manifest_fingerprint")
    if canonical_hash(prediction_manifest) != recorded_fingerprint:
        raise ValueError("prediction manifest fingerprint is invalid")
    prediction_manifest["manifest_fingerprint"] = recorded_fingerprint
    for name, digest in prediction_manifest["files"].items():
        if file_hash(output / name) != digest:
            raise ValueError(f"prediction artifact changed before scoring: {name}")

    # This is the first label-file access in the scoring path.
    document, validation = validate_adjudication(input_path)
    if validation["input_sha256"] != _read_json(
        output / "frozen_configuration_manifest.json"
    )["input"]["adjudication_sha256"]:
        raise ValueError("adjudication input differs from the prepared pin")
    predicate_truth = {
        (str(row["evaluation_id"]), str(row["predicate_id"])): str(
            row["calibration_reference_label"]
        )
        for row in document["items"]
    }
    query_truth = {
        str(row["evaluation_id"]): str(row["calibration_query_label"])
        for row in document["queries"]
    }

    predicate_rows = list(
        csv.DictReader((output / "predicate_predictions.csv").open("r", encoding="utf-8"))
    )
    scored_predicates = []
    for row in predicate_rows:
        reference = predicate_truth[(row["evaluation_id"], row["predicate_id"])]
        scored_predicates.append(
            {
                **row,
                "reference": reference,
                "correct": (
                    "" if not row["prediction"] else _bool(row["prediction"]) == _bool(reference)
                ),
            }
        )
    _write_csv(output / "scored_predicate_comparisons.csv", scored_predicates)

    query_rows = list(
        csv.DictReader((output / "final_query_predictions.csv").open("r", encoding="utf-8"))
    )
    scored_queries = []
    for row in query_rows:
        reference = query_truth[row["evaluation_id"]]
        scored_queries.append(
            {
                **row,
                "reference": reference,
                "correct": (
                    "" if not row["prediction"] else _bool(row["prediction"]) == _bool(reference)
                ),
            }
        )
    _write_csv(output / "scored_query_comparisons.csv", scored_queries)

    predicate_overall = _group_confusions(scored_predicates, ("strategy",))
    predicate_by_predicate = _group_confusions(
        scored_predicates, ("strategy", "predicate_id")
    )
    predicate_by_workload = _group_confusions(
        [
            {
                **row,
                "workload_id": next(
                    item["workload_id"]
                    for item in document["items"]
                    if item["evaluation_id"] == row["evaluation_id"]
                ),
            }
            for row in scored_predicates
        ],
        ("strategy", "workload_id"),
    )
    query_overall = _group_confusions(scored_queries, ("strategy",))
    query_by_workload = _group_confusions(scored_queries, ("strategy", "workload_id"))
    paired = _paired_rows(scored_queries)
    ledger = _read_json(output / "policy_replay_and_short_circuit_ledger.json")
    cost = _cost_accounting(output, scored_queries, ledger)
    summary = {
        "schema_version": f"{SCHEMA_VERSION}-scored-summary-v1",
        "scope": "reviewer_calibration_exploratory_diagnostic_only",
        "claim_limit": (
            "No confirmatory correctness-preservation or non-inferiority claim. Equal observed "
            "accuracy is not proof of non-inferiority."
        ),
        "independent_unit_for_uncertainty": "record, not predicate item",
        "predicate_overall": predicate_overall,
        "predicate_by_predicate": predicate_by_predicate,
        "predicate_by_workload": predicate_by_workload,
        "query_overall": query_overall,
        "query_by_workload": query_by_workload,
        "paired_query_differences": paired,
        "unsupported_metrics": [
            {
                "scope": "predicate",
                "id": "beauty_hard_to_use",
                "metric": "positive recall/sensitivity",
                "value": None,
                "display": "N/A",
                "reason": "zero TRUE calibration labels",
            },
            {
                "scope": "predicate",
                "id": "banking_unauthorized_activity",
                "metric": "positive recall/sensitivity",
                "value": None,
                "display": "N/A",
                "reason": "zero TRUE calibration labels",
            },
            {
                "scope": "workload_query",
                "id": "m51_beauty_failure_usability",
                "metric": "positive recall/sensitivity",
                "value": None,
                "display": "N/A",
                "reason": "zero TRUE full-query calibration labels",
            },
            {
                "scope": "workload_query",
                "id": "m51_banking_card_unauthorized_refund",
                "metric": "positive recall/sensitivity",
                "value": None,
                "display": "N/A",
                "reason": "zero TRUE full-query calibration labels",
            },
        ],
        "cost_accounting": cost,
        "input_sha256": validation["input_sha256"],
        "prediction_manifest_fingerprint": recorded_fingerprint,
    }
    _write_json(output / "scored_summary.json", summary)
    (output / "FINDINGS.md").write_text(_findings_markdown(summary), "utf-8")
    _write_json(output / "artifact_integrity_manifest.json", _artifact_manifest(output))
    return {
        "status": "SCORED_EXPLORATORY_CALIBRATION_DIAGNOSTIC",
        "output": _display_path(output),
        "query_strategies": len(query_overall),
        "paired_comparisons": len(paired),
        "provider_requests_made_during_scoring": 0,
    }


__all__ = [
    "DEFAULT_INPUT",
    "DEFAULT_OUTPUT",
    "build_action_plan",
    "execute",
    "find_reusable_outputs",
    "materialize_predictions",
    "prepare",
    "run_execute",
    "score",
    "validate_adjudication",
]
