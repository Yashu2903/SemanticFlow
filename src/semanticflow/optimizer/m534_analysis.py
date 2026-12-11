from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from semanticflow.optimizer.m522_live_acquisition import (
    INPUT_PRICE_PER_MILLION,
    AcquisitionReceipt,
    ProviderResponseRecord,
)
from semanticflow.optimizer.m522_session import SessionEvent, _event_hash
from semanticflow.optimizer.m531_protocol import canonical_hash, file_hash
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m534_evaluation import (
    approved_gold_labels,
    evaluate_human_grounded,
    validate_execution_records,
    verify_durable_event_log,
)
from semanticflow.optimizer.m534_protocol import (
    build_draft_experiment,
    cost_scenarios,
    dry_run_report,
    prospective_policies,
)
from semanticflow.optimizer.m534_review import (
    ApprovalDecision,
    HumanJudgment,
    ReviewSubmission,
    build_historical_review_items,
    build_prospective_review_items,
    freeze_gold_ledger,
    semantic_rubric,
    submission_fingerprint,
    write_blinded_review_artifacts,
)

DEFAULT_OUTPUT = ROOT / "results" / "milestone_5_3_4" / "offline_preparation_v3"
V1_OUTPUT = ROOT / "results" / "milestone_5_3_4" / "offline_preparation_v1"
V2_OUTPUT = ROOT / "results" / "milestone_5_3_4" / "offline_preparation_v2"


def generate(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    if output.exists():
        raise ValueError(f"refusing to overwrite versioned M5.3.4 output: {output}")
    historical_before = _historical_source_hashes()
    v1_before = _directory_hashes(V1_OUTPUT)
    v2_before = _directory_hashes(V2_OUTPUT)
    output.mkdir(parents=True)

    config, universe, plan, selected, overlap = build_draft_experiment()
    rubric = semantic_rubric()
    historical_items, historical_provenance = build_historical_review_items()
    prospective_items = build_prospective_review_items(selected)
    historical_review = write_blinded_review_artifacts(
        output / "historical_human_review",
        historical_items,
        historical_provenance,
        rubric=rubric,
    )
    prospective_review = write_blinded_review_artifacts(
        output / "prospective_human_review",
        prospective_items,
        [
            {
                "review_item_id": item.review_item_id,
                "source_record_id": item.source_record_id,
                "predicate_id": item.predicate_id,
                "selection_reasons": ["prospective_human_ground_truth"],
                "historical_action_ids": [],
                "contains_model_outputs": False,
                "restricted_from_blinded_reviewer": True,
            }
            for item in prospective_items
        ],
        rubric=rubric,
    )

    _write_json(output / "semantic_labeling_rubric.json", rubric)
    _write_json(output / "frozen_draft_experiment_config.json", config)
    _write_json(output / "draft_action_universe.json", universe.model_dump(mode="json"))
    _write_csv(output / "prospective_cohort_manifest.csv", selected)
    _write_csv(output / "dry_run_request_plan.csv", plan)
    _write_json(output / "overlap_audit_report.json", overlap)
    _write_json(
        output / "per_record_eligibility_decisions.json",
        overlap["per_record_eligibility"],
    )
    _write_json(output / "source_registry_coverage.json", overlap["source_registry_coverage"])
    _write_json(
        output / "trusted_evaluation_contract.json",
        {
            "schema_version": "m5.3.4-trusted-evaluation-contract-v3",
            "authoritative_entry_point": "evaluate_trusted_research",
            "requires_frozen_gold_ledger": True,
            "requires_trusted_execution_manifest": True,
            "raw_gold_mappings_authoritative": False,
            "raw_complete_valid_strings_authoritative": False,
            "synthetic_evidence_research_evidence": False,
        },
    )
    _write_json(
        output / "research_evaluation_status.json",
        {
            "schema_version": "m5.3.4-research-evaluation-status-v3",
            "status": "BLOCKED_MISSING_APPROVED_LABELS_AND_LIVE_EVIDENCE",
            "authoritative_results_generated": False,
            "trusted_entry_point_required": True,
        },
    )
    dry_run = dry_run_report()
    _write_json(output / "dry_run_report.json", dry_run)
    budgets = cost_scenarios()
    _write_json(output / "sample_size_and_budget_scenarios.json", budgets)
    self_check = _synthetic_pipeline_self_check(prospective_items, plan, config)
    _write_json(output / "synthetic_pipeline_self_check.json", self_check)

    readiness = _readiness_report(
        config,
        selected,
        plan,
        overlap,
        historical_review,
        prospective_review,
        dry_run,
    )
    _write_json(output / "evaluation_readiness_report.json", readiness)
    comparison = _v2_v3_comparison(
        config, selected, plan, overlap, historical_items, prospective_items
    )
    _write_json(output / "v2_v3_comparison.json", comparison)

    if historical_before != _historical_source_hashes():
        raise RuntimeError("historical source evidence changed during M5.3.4.1 generation")
    if v1_before != _directory_hashes(V1_OUTPUT):
        raise RuntimeError("M5.3.4 v1 artifacts changed during v3 generation")
    if v2_before != _directory_hashes(V2_OUTPUT):
        raise RuntimeError("M5.3.4 v2 artifacts changed during v3 generation")
    manifest = _artifact_manifest(output, historical_before, v1_before, v2_before, config)
    _write_json(output / "artifact_integrity_manifest.json", manifest)
    return {
        "output": str(output.resolve()),
        "configuration_fingerprint": config["configuration_fingerprint"],
        "action_universe_fingerprint": universe.universe_fingerprint,
        "artifact_manifest_fingerprint": manifest["manifest_fingerprint"],
        "selected_records": len(selected),
        "planned_requests": len(plan),
        "historical_review_items": len(historical_items),
        "prospective_review_items": len(prospective_items),
        "status": "M5342_ENGINEERING_CORRECTED_HUMAN_REVIEW_READY_LIVE_DISABLED",
    }


def _readiness_report(
    config: Mapping[str, Any],
    selected: Sequence[Mapping[str, Any]],
    plan: Sequence[Mapping[str, Any]],
    overlap: Mapping[str, Any],
    historical_review: Mapping[str, Any],
    prospective_review: Mapping[str, Any],
    dry_run: Mapping[str, Any],
) -> dict[str, Any]:
    independence = str(overlap["confirmatory_independence_status"])
    return {
        "schema_version": "m5.3.4-evaluation-readiness-v3",
        "experiment_status": "DRAFT_NOT_AUTHORIZED",
        "engineering_corrected": True,
        "human_review_ready": True,
        "human_adjudication_completed": False,
        "cohort_independently_qualified": independence == "PASS",
        "experimental_protocol_frozen": False,
        "live_validation_authorized": False,
        "live_validation_completed": False,
        "semantic_accuracy_improvement_established": False,
        "dry_run_validated": dry_run["status"].startswith("DRY_RUN_VALIDATED"),
        "independence_audit": independence,
        "prospective_records": len(selected),
        "records_by_cohort": {
            cohort: sum(row["cohort"] == cohort for row in selected)
            for cohort in ("representative_evaluation", "targeted_stress_test")
        },
        "planned_physical_requests": len(plan),
        "planned_maximum_attempts": config["planning_maximum_http_attempts_including_retries"],
        "forecast_token_priced_cost_usd": config["forecast_token_priced_cost_usd"],
        "maximum_reserved_cost_usd": config["maximum_reserved_cost_usd"],
        "authorized_hard_limits": False,
        "historical_review": dict(historical_review),
        "prospective_review": dict(prospective_review),
        "human_approved_labels": 0,
        "trusted_evaluation_ingestion": "READY_FOR_VALIDATED_LEDGER_AND_EVIDENCE_MANIFEST",
        "provider_evidence_validation": (
            "OFFLINE_CONTRACT_READY_LIVE_EVENT_LOG_INTEGRATION_UNVALIDATED"
        ),
        "semantic_correctness_evaluation": ("BLOCKED_MISSING_APPROVED_LABELS_AND_LIVE_EVIDENCE"),
        "live_execution": "DISABLED_REQUIRES_SEPARATE_AUTHORIZATION_AND_DURABLE_GATE",
        "primary_policy_ids": [
            policy.policy_id for policy in prospective_policies() if policy.primary
        ],
        "scientific_blockers": [
            "no approved human gold labels",
            "no M5.3.4 provider execution evidence",
            *(
                ["confirmatory independence is blocked by incomplete historical registries"]
                if independence != "PASS"
                else []
            ),
            "the 300-record diagnostic design is not established as statistically powered",
            "targeted stress-test results cannot estimate population prevalence",
            "equal-per-workload representative sampling is not production-traffic weighting",
        ],
    }


def _synthetic_pipeline_self_check(items, plan, config) -> dict[str, Any]:
    record_id = items[0].source_record_id
    record_items = [item for item in items if item.source_record_id == record_id]
    timestamp = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
    submissions = []
    approvals = []
    for index, item in enumerate(record_items):
        submission = ReviewSubmission(
            review_item_id=item.review_item_id,
            evidence_reference_sha256=item.evidence_reference_sha256,
            reviewer_id="synthetic-reviewer",
            timestamp_utc=timestamp,
            protocol_version=item.rubric_version,
            judgment=HumanJudgment.TRUE,
            rationale="Synthetic fixture judgment; not a human research label.",
            evidence_reference=item.review_item_id,
        )
        submission_id = submission_fingerprint(submission)
        submissions.append(submission)
        approvals.append(
            ApprovalDecision(
                adjudication_id=f"synthetic-adjudication-{index}",
                review_item_id=item.review_item_id,
                adjudicator_id="synthetic-adjudicator",
                timestamp_utc=timestamp,
                final_judgment=HumanJudgment.TRUE,
                rationale="Synthetic validation only.",
                supporting_submission_ids=(submission_id,),
            )
        )
    ledger = freeze_gold_ledger(submissions, approvals, items=record_items, frozen_at_utc=timestamp)
    gold = approved_gold_labels(ledger, record_items)
    first = record_items[0]
    predicates = tuple(first.query_predicate_ids)
    evaluation_row = {
        "experiment_id": "synthetic-nonresearch",
        "record_id": record_id,
        "record_content_sha256": first.content_sha256,
        "workload_id": first.workload_id,
        "cohort": "representative_evaluation",
        "policy_id": "always_batch",
        "repetition": 1,
        "expected_predicate_ids": list(predicates),
        "query_operator": "AND",
        "source_evidence_fingerprint": canonical_hash("synthetic-provider-evidence"),
        "status": "COMPLETE_VALID",
        "predicate_decisions": {predicate: True for predicate in predicates},
        "query_decision": True,
        "batch_query_decision": True,
        "verified_predicates": [],
        "physical_requests": 1,
        "http_attempts": 1,
        "input_tokens": 100,
        "output_tokens": 10,
        "token_priced_cost_usd": 100 / 1_000_000 * INPUT_PRICE_PER_MILLION,
    }
    evaluation = evaluate_human_grounded([evaluation_row], gold)
    provider_validation = _synthetic_provider_validation(plan[0], config)
    return {
        "schema_version": "m5.3.4-synthetic-self-check-v3",
        "not_research_evidence": True,
        "does_not_represent_actual_human_or_jev_observations": True,
        "validated_frozen_ledger": ledger["status"] == "FROZEN",
        "evaluation": evaluation,
        "provider_evidence_validation": provider_validation,
    }


def _synthetic_provider_validation(plan_row, config) -> dict[str, Any]:
    predicates = tuple(plan_row["predicate_ids"])
    probabilities = {predicate: 0.75 for predicate in predicates}
    group_probability = 0.75 if plan_row["physical_operator"] == "single" else None
    named_probabilities = probabilities if group_probability is None else {}
    payload = {
        "action_id": plan_row["action_id"],
        "model": config["model"],
        "group_probability": group_probability,
        "predicate_probabilities": named_probabilities,
        "input_tokens": 100,
        "output_tokens": 10,
        "attempts": 1,
        "retries": 0,
        "raw_provider_response": {"synthetic_fixture": True},
    }
    identity = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    response = ProviderResponseRecord(
        action_id=plan_row["action_id"],
        response_identity=identity,
        resolved_model=config["model"],
        group_probability=group_probability,
        predicate_probabilities=named_probabilities,
        input_tokens=100,
        output_tokens=10,
        http_attempts=1,
        retries=0,
        latency_seconds=0.1,
        raw_provider_response={"synthetic_fixture": True},
    )
    receipt = AcquisitionReceipt(
        action_id=plan_row["action_id"],
        request_identity=plan_row["action_id"],
        response_identity=identity,
        workload_id=plan_row["workload_id"],
        record_id=plan_row["record_id"],
        measurement_type=plan_row["role"],
        track=plan_row["track"],
        expected_question_ids=predicates,
        probabilities=probabilities,
        decisions={predicate: True for predicate in predicates},
        resolved_model=config["model"],
        input_tokens=100,
        output_tokens=10,
        http_attempts=1,
        retries=0,
        latency_seconds=0.1,
        token_priced_cost_usd=100 / 1_000_000 * INPUT_PRICE_PER_MILLION,
    )
    record = {
        "action_id": plan_row["action_id"],
        "status": "COMPLETE",
        "experiment_id": config["experiment_id"],
        "configuration_fingerprint": config["configuration_fingerprint"],
        "session_id": "synthetic-session",
        "record_id": plan_row["record_id"],
        "workload_id": plan_row["workload_id"],
        "physical_operator": plan_row["physical_operator"],
        "prompt_identity_sha256": plan_row["prompt_identity_sha256"],
        "response_record": response.model_dump(mode="json"),
        "receipt": receipt.model_dump(mode="json"),
    }
    with tempfile.TemporaryDirectory() as temporary:
        event_path = Path(temporary) / "events.jsonl"
        _write_synthetic_event_log(event_path, response, receipt)
        durable = verify_durable_event_log(event_path, expected_session_id="synthetic-session")
        return validate_execution_records(
            [record],
            [plan_row],
            expected_model=config["model"],
            expected_experiment_id=config["experiment_id"],
            expected_configuration_fingerprint=config["configuration_fingerprint"],
            expected_session_id="synthetic-session",
            maximum_physical_requests=1,
            maximum_http_attempts=3,
            hard_cost_limit_usd=0.001,
            durable_event_log=durable,
        )


def _write_synthetic_event_log(
    path: Path, response: ProviderResponseRecord, receipt: AcquisitionReceipt
) -> None:
    entries = [
        ("session_created", {"session_id": "synthetic-session"}),
        ("provider_response_persisted", {"response": response.model_dump(mode="json")}),
        ("receipt_persisted", {"receipt": receipt.model_dump(mode="json")}),
    ]
    previous = "GENESIS"
    lines = []
    for sequence, (event_type, payload) in enumerate(entries):
        event = SessionEvent(
            sequence=sequence,
            timestamp=f"2026-11-24T12:00:0{sequence}+00:00",
            event_type=event_type,
            payload=payload,
            previous_event_hash=previous,
            event_hash=_event_hash(sequence, event_type, payload, previous),
        )
        lines.append(event.model_dump_json())
        previous = event.event_hash
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _v2_v3_comparison(
    config, selected, plan, overlap, historical_items, prospective_items
) -> dict[str, Any]:
    v2_config = json.loads((V2_OUTPUT / "frozen_draft_experiment_config.json").read_text("utf-8"))
    with (V2_OUTPUT / "prospective_cohort_manifest.csv").open(encoding="utf-8") as handle:
        v2_selected = list(csv.DictReader(handle))
    v2_ids = {row["record_id"] for row in v2_selected}
    v3_ids = {str(row["record_id"]) for row in selected}
    v2_review_ids = set()
    for relative in (
        "historical_human_review/reviewer_distribution_package/blinded_human_review_sheet.csv",
        "prospective_human_review/reviewer_distribution_package/blinded_human_review_sheet.csv",
    ):
        with (V2_OUTPUT / relative).open(encoding="utf-8") as handle:
            v2_review_ids.update(row["review_item_id"] for row in csv.DictReader(handle))
    v3_review_ids = {item.review_item_id for item in [*historical_items, *prospective_items]}
    return {
        "schema_version": "m5.3.4-v2-v3-comparison-v1",
        "v1_preserved": True,
        "v2_preserved": True,
        "records": {"v2": len(v2_selected), "v3": len(selected)},
        "cohorts_v3": {
            cohort: sum(row["cohort"] == cohort for row in selected)
            for cohort in ("representative_evaluation", "targeted_stress_test")
        },
        "removed_record_ids": sorted(v2_ids - v3_ids),
        "replacement_record_ids": sorted(v3_ids - v2_ids),
        "review_item_identity": {
            "v2_count": len(v2_review_ids),
            "v3_count": len(v3_review_ids),
            "unchanged_ids": len(v2_review_ids & v3_review_ids),
            "v2_ids_rejected_by_v3_contract": len(v2_review_ids - v3_review_ids),
        },
        "actions": {"v2": int(v2_config["request_count"]), "v3": len(plan)},
        "attempts": {
            "v2": int(v2_config["planning_maximum_http_attempts_including_retries"]),
            "v3": int(config["planning_maximum_http_attempts_including_retries"]),
        },
        "forecast_cost_usd": {
            "v2": v2_config["forecast_token_priced_cost_usd"],
            "v3": config["forecast_token_priced_cost_usd"],
        },
        "reservation_usd": {
            "v2": v2_config["maximum_reserved_cost_usd"],
            "v3": config["maximum_reserved_cost_usd"],
        },
        "configuration_fingerprint": {
            "v2": v2_config["configuration_fingerprint"],
            "v3": config["configuration_fingerprint"],
        },
        "action_universe_fingerprint": {
            "v2": v2_config["action_universe_fingerprint"],
            "v3": config["action_universe_fingerprint"],
        },
        "independence_status": {
            "v2": "BLOCKED_INCOMPLETE_EXPOSURE_REGISTRIES",
            "v3": overlap["confirmatory_independence_status"],
        },
        "policy_definitions_changed": False,
        "evaluation_logic_changes": [
            "exact reviewer-visible content and trusted source binding",
            "logical query-decision validation",
            "trusted research-evidence ingestion boundary",
            "response-receipt-event-log consistency",
            "strict numeric and failed-action accounting",
            "independently reproducible randomized assignment",
            "non-silent historical registry parsing",
        ],
        "semantic_metrics_changed": "NO_REAL_LABELS_OR_EXECUTIONS_EXIST_TO_COMPARE",
    }


def _historical_source_hashes() -> dict[str, str]:
    paths = {
        "m532_repeatability_execution_events": ROOT
        / "results/milestone_5_3_2/repeatability_session_01/execution_events.jsonl",
        "m532_repeatability_config": ROOT
        / "results/milestone_5_3_2/repeatability_session_01/frozen_experiment_config.json",
        "m533_v2_integrity_manifest": ROOT
        / "results/milestone_5_3_3/offline_analysis_v2/artifact_integrity_manifest.json",
    }
    return {name: file_hash(path) for name, path in paths.items()}


def _directory_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): file_hash(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _artifact_manifest(output, historical_hashes, v1_hashes, v2_hashes, config) -> dict[str, Any]:
    hashes = {
        path.relative_to(output).as_posix(): file_hash(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "artifact_integrity_manifest.json"
    }
    payload = {
        "schema_version": "m5.3.4-artifact-integrity-v3",
        "configuration_fingerprint": config["configuration_fingerprint"],
        "action_universe_fingerprint": config["action_universe_fingerprint"],
        "historical_source_sha256": dict(historical_hashes),
        "m534_v1_source_sha256": dict(v1_hashes),
        "m534_v2_source_sha256": dict(v2_hashes),
        "generated_artifact_sha256": hashes,
        "historical_sources_unchanged": True,
        "v1_unchanged": True,
        "v2_unchanged": True,
        "provider_requests_made": 0,
        "human_approvals_fabricated": 0,
    }
    payload["manifest_fingerprint"] = canonical_hash(payload)
    return payload


def verify_artifacts(output: Path) -> dict[str, Any]:
    manifest = json.loads((output / "artifact_integrity_manifest.json").read_text("utf-8"))
    mismatches = [
        relative
        for relative, expected in manifest["generated_artifact_sha256"].items()
        if not (output / relative).exists() or file_hash(output / relative) != expected
    ]
    historical_match = _historical_source_hashes() == manifest["historical_source_sha256"]
    v1_match = _directory_hashes(V1_OUTPUT) == manifest["m534_v1_source_sha256"]
    v2_match = _directory_hashes(V2_OUTPUT) == manifest["m534_v2_source_sha256"]
    return {
        "status": (
            "PASS" if not mismatches and historical_match and v1_match and v2_match else "FAIL"
        ),
        "generated_artifact_mismatches": mismatches,
        "historical_sources_match": historical_match,
        "m534_v1_matches": v1_match,
        "m534_v2_matches": v2_match,
        "manifest_fingerprint": manifest["manifest_fingerprint"],
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
