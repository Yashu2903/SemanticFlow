from __future__ import annotations

import math
import re
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean
from typing import Any

import pyarrow.parquet as pq

from semanticflow.optimizer.m522_action_universe import (
    AuthorizedActionUniverse,
    AuthorizedLiveAction,
    action_identity,
    universe_fingerprint,
)
from semanticflow.optimizer.m531_protocol import (
    DATA_DIRECTORY,
    MODEL,
    THRESHOLD,
    _workloads,
    build_experiment,
    canonical_hash,
    file_hash,
    historical_provider_identities,
)
from semanticflow.optimizer.m532_protocol import (
    ROOT,
    build_targeted_validation_experiment,
    select_independent_targeted_candidates,
)

EXPERIMENT_ID = "semanticflow-m5.3.4-human-grounded-prospective-corrected-draft-v3"
PROTOCOL_VERSION = "m5.3.4-prospective-protocol-corrected-draft-v3"
EVALUATION_SCHEMA_VERSION = "m5.3.4-human-grounded-evaluation-v3"
SELECTION_SEED = 53202
MAX_RETRIES = 2
NEAR_DUPLICATE_THRESHOLD = 0.92


@dataclass(frozen=True)
class ProspectivePolicy:
    policy_id: str
    execution_mode: str
    verification_margin: float | None
    reconciliation: str
    primary: bool
    exploratory: bool


def prospective_policies() -> tuple[ProspectivePolicy, ...]:
    return (
        ProspectivePolicy("always_batch", "batch", None, "accept_batch", True, False),
        ProspectivePolicy(
            "always_separate",
            "sequential_short_circuit",
            None,
            "accept_separate",
            True,
            False,
        ),
        ProspectivePolicy(
            "fixed_margin_0_05",
            "batch_then_selective_separate",
            0.05,
            "trust_verified_separate",
            True,
            False,
        ),
        ProspectivePolicy(
            "fixed_margin_0_02",
            "batch_then_selective_separate",
            0.02,
            "trust_verified_separate",
            True,
            False,
        ),
        ProspectivePolicy(
            "cost_risk_aware",
            "batch_then_cost_risk_selective_separate",
            0.10,
            "trust_verified_separate",
            False,
            True,
        ),
    )


def _normalized_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _shingles(text: str, width: int = 3) -> set[tuple[str, ...]]:
    words = _normalized_text(text).split()
    if len(words) < width:
        return {tuple(words)} if words else set()
    return {tuple(words[index : index + width]) for index in range(len(words) - width + 1)}


def _jaccard(left: set[tuple[str, ...]], right: set[tuple[str, ...]]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _dataset_rows() -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for workload in _workloads():
        dataset = str(workload["dataset"])
        for row in pq.read_table(DATA_DIRECTORY / f"{dataset}.parquet").to_pylist():
            rows[str(row["review_id"])] = row
    return rows


RECORD_ID_PATTERN = re.compile(r"(?:amazon_all_beauty|banking77_queries|sms_spam):[0-9a-f]{24}")


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _record_ids_in_file(path: Path) -> tuple[set[str], dict[str, Any]]:
    try:
        text = path.read_text("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        return set(), {
            "path": _display_path(path),
            "readable": False,
            "parser": "utf8-regex-record-id-v1",
            "records_scanned": None,
            "ids_extracted": 0,
            "parse_error": f"{type(error).__name__}: {error}",
        }
    identities = set(RECORD_ID_PATTERN.findall(text))
    return identities, {
        "path": _display_path(path),
        "readable": True,
        "parser": "utf8-regex-record-id-v1",
        "records_scanned": len(text.splitlines()),
        "ids_extracted": len(identities),
        "parse_error": None,
    }


def _registry_entry(
    name: str,
    paths: Sequence[Path],
    *,
    expected: bool = True,
    coverage_complete: bool = True,
) -> dict[str, Any]:
    existing = [path for path in paths if path.exists()]
    identities: set[str] = set()
    file_reports = []
    for path in existing:
        found, report = _record_ids_in_file(path)
        identities.update(found)
        file_reports.append(report)
    missing = [_display_path(path) for path in paths if not path.exists()]
    readable = bool(existing) and all(report["readable"] for report in file_reports)
    parser_valid = readable and not any(report["parse_error"] for report in file_reports)
    verified_empty = parser_valid and not identities
    return {
        "registry_name": name,
        "expected": expected,
        "available": bool(existing),
        "readable": readable,
        "parser_valid": parser_valid,
        "coverage_complete": coverage_complete and bool(existing) and parser_valid and not missing,
        "coverage_status": (
            "COMPLETE"
            if coverage_complete and bool(existing) and parser_valid and not missing
            else "INCOMPLETE_OR_UNAVAILABLE"
        ),
        "source_files": [_display_path(path) for path in existing],
        "missing_expected_files": missing,
        "source_file_sha256": {_display_path(path): file_hash(path) for path in existing},
        "file_reports": file_reports,
        "verified_empty": verified_empty,
        "parse_errors": [report["parse_error"] for report in file_reports if report["parse_error"]],
        "record_ids": identities,
    }


def _historical_exposure_registries() -> dict[str, dict[str, Any]]:
    m53_coverage = (
        ROOT / "results/milestone_5_3/offline_evidence_acquisition_v1/evidence_coverage_records.csv"
    )
    m531_manifest = (
        ROOT
        / "results/milestone_5_3_1/live_validation_session_01/fresh_record_selection_manifest.csv"
    )
    m532_repeatability = (
        ROOT / "results/milestone_5_3_2/offline_analysis/repeatability_sample_manifest.csv"
    )
    m532_targeted = (
        ROOT
        / "results/milestone_5_3_2/offline_analysis/independent_candidate_selection_manifest.csv"
    )
    m533_partition = (
        ROOT / "results/milestone_5_3_3/offline_analysis_v2/record_partition_manifest.csv"
    )
    m523_roots = [
        path
        for path in (ROOT / "results/milestone_5_2_3").rglob("*")
        if path.is_file() and path.suffix.lower() in {".csv", ".json", ".jsonl"}
    ]
    provider_paths = [m531_manifest, *m523_roots]
    prompt_development_candidates = [
        ROOT / "docs/milestone_5_experimental_protocol.md",
        ROOT / "docs/milestone_5_1_selection_stage_protocol.md",
        ROOT / "docs/milestone_5_3_experimental_design.md",
        ROOT / "src/semanticflow/optimizer/m51_selection_preflight.py",
        ROOT / "src/semanticflow/optimizer/m53_analysis.py",
    ]
    return {
        "historical_provider_execution": _registry_entry(
            "historical_provider_execution", provider_paths
        ),
        "offline_optimizer_development": _registry_entry(
            "offline_optimizer_development", [m53_coverage, m533_partition]
        ),
        "policy_threshold_selection": _registry_entry(
            "policy_threshold_selection", [m53_coverage, m533_partition]
        ),
        "m531_disagreement_discovery": _registry_entry(
            "m531_disagreement_discovery", [m531_manifest]
        ),
        "m532_repeatability_diagnostics": _registry_entry(
            "m532_repeatability_diagnostics", [m532_repeatability]
        ),
        "m533_development_and_evaluation": _registry_entry(
            "m533_development_and_evaluation", [m533_partition]
        ),
        "prior_m532_targeted_design_exposure": _registry_entry(
            "prior_m532_targeted_design_exposure", [m532_targeted], coverage_complete=False
        ),
        "prompt_development_examples": _registry_entry(
            "prompt_development_examples",
            prompt_development_candidates,
            coverage_complete=False,
        ),
        "manual_inspection_log": _registry_entry(
            "manual_inspection_log",
            [ROOT / "results/milestone_5_3_4/manual_inspection_log.jsonl"],
            coverage_complete=False,
        ),
    }


def build_overlap_audit(
    selected: Sequence[Mapping[str, Any]],
    near_duplicate_threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> dict[str, Any]:
    prior_ids, prior_hashes, registry_sources = historical_provider_identities()
    _, prior_m531_records, _, _ = build_experiment()
    prior_ids |= {record.record_id for record in prior_m531_records}
    prior_hashes |= {record.text_sha256 for record in prior_m531_records}
    all_rows = _dataset_rows()
    selected_ids = {str(row["record_id"]) for row in selected}
    selected_hashes = {str(row["text_sha256"]) for row in selected}
    exact_ids = sorted(selected_ids & prior_ids)
    exact_hashes = sorted(selected_hashes & prior_hashes)

    historical_texts = {
        record_id: str(all_rows[record_id]["review_text"])
        for record_id in prior_ids
        if record_id in all_rows
    }
    historical_normalized: dict[str, list[str]] = {}
    for record_id, text in historical_texts.items():
        historical_normalized.setdefault(_normalized_text(text), []).append(record_id)
    near_matches: list[dict[str, Any]] = []
    historical_shingles = {
        record_id: _shingles(text) for record_id, text in historical_texts.items()
    }
    for row in selected:
        record_id = str(row["record_id"])
        text = str(all_rows[record_id]["review_text"])
        normalized = _normalized_text(text)
        if normalized in historical_normalized:
            for matched in historical_normalized[normalized]:
                near_matches.append(
                    {
                        "selected_record_id": record_id,
                        "historical_record_id": matched,
                        "similarity": 1.0,
                        "kind": "normalized_exact",
                    }
                )
            continue
        candidate_shingles = _shingles(text)
        # Length filtering prevents unrelated short messages from becoming expensive comparisons.
        for historical_id, shingles in historical_shingles.items():
            if not candidate_shingles or not shingles:
                continue
            ratio = len(candidate_shingles) / len(shingles)
            if ratio < 0.5 or ratio > 2.0:
                continue
            similarity = _jaccard(candidate_shingles, shingles)
            if similarity >= near_duplicate_threshold:
                near_matches.append(
                    {
                        "selected_record_id": record_id,
                        "historical_record_id": historical_id,
                        "similarity": similarity,
                        "kind": "word_trigram_jaccard",
                    }
                )
    registries = _historical_exposure_registries()
    confirmed_categories = {
        "historical_provider_execution",
        "offline_optimizer_development",
        "policy_threshold_selection",
        "m531_disagreement_discovery",
        "m532_repeatability_diagnostics",
        "m533_development_and_evaluation",
    }
    unavailable_registries = sorted(
        name for name, registry in registries.items() if not registry["coverage_complete"]
    )
    decisions = []
    for row in selected:
        record_id = str(row["record_id"])
        matches = sorted(
            name for name, registry in registries.items() if record_id in registry["record_ids"]
        )
        confirmed = sorted(set(matches) & confirmed_categories)
        potential = sorted(set(matches) - confirmed_categories)
        source_partition = str(row.get("source_partition", "unknown"))
        if source_partition != "evaluation":
            potential.append(f"source_partition:{source_partition}")
        if confirmed or record_id in exact_ids or str(row["text_sha256"]) in exact_hashes:
            decision = "EXCLUDE_CONFIRMED_PRIOR_USE"
        elif unavailable_registries:
            decision = "PROVISIONALLY_ELIGIBLE_BLOCKED_BY_REGISTRY_GAPS"
        else:
            decision = "AUDITED_AND_ELIGIBLE"
        decisions.append(
            {
                "record_id": record_id,
                "text_sha256": str(row["text_sha256"]),
                "workload_id": str(row.get("workload_id", "UNKNOWN")),
                "cohort": (
                    "representative_evaluation"
                    if row.get("sampling_stratum") == "representative_random"
                    else "targeted_stress_test"
                ),
                "source_partition": source_partition,
                "confirmed_prior_use_categories": confirmed,
                "potential_exposure_categories": sorted(set(potential)),
                "missing_registry_checks": unavailable_registries,
                "independence_state": (
                    "CONFIRMED_CONTAMINATED"
                    if decision == "EXCLUDE_CONFIRMED_PRIOR_USE"
                    else (
                        "INDEPENDENCE_UNKNOWN"
                        if unavailable_registries
                        else "INDEPENDENTLY_QUALIFIED"
                    )
                ),
                "eligibility_decision": decision,
            }
        )
    excluded = [row for row in decisions if row["eligibility_decision"].startswith("EXCLUDE")]
    status = (
        "FAIL_CONFIRMED_OVERLAP"
        if excluded or exact_ids or exact_hashes or near_matches
        else (
            "BLOCKED_INCOMPLETE_EXPOSURE_REGISTRIES"
            if unavailable_registries
            else "PASS_AUDITED_INDEPENDENT"
        )
    )
    return {
        "schema_version": "m5.3.4-independence-audit-v3",
        "selected_records": len(selected),
        "historical_record_ids": len(prior_ids),
        "historical_content_hashes": len(prior_hashes),
        "exact_id_overlaps": exact_ids,
        "exact_content_hash_overlaps": exact_hashes,
        "near_duplicate_threshold": near_duplicate_threshold,
        "near_duplicate_matches": near_matches,
        "legacy_provider_registry_source_count": len(registry_sources),
        "source_registry_coverage": {
            name: {key: value for key, value in registry.items() if key != "record_ids"}
            | {"record_id_count": len(registry["record_ids"])}
            for name, registry in sorted(registries.items())
        },
        "unavailable_registries": unavailable_registries,
        "source_partition_counts": dict(
            sorted(Counter(str(row.get("source_partition", "unknown")) for row in selected).items())
        ),
        "eligibility_decision_counts": dict(
            sorted(Counter(row["eligibility_decision"] for row in decisions).items())
        ),
        "records_removed": [row["record_id"] for row in excluded],
        "replacement_records": [],
        "per_record_eligibility": decisions,
        "confirmatory_independence_status": status,
        "affected_cohort_suitable_for_confirmatory_evaluation": (
            status == "PASS_AUDITED_INDEPENDENT"
        ),
        "remaining_limitation": (
            "prompt-development and manual-inspection registries are unavailable; absence of an "
            "exact provider/outcome overlap does not establish confirmatory independence"
        ),
        "audit_fingerprint": canonical_hash(
            {
                "selected_ids": sorted(selected_ids),
                "selected_hashes": sorted(selected_hashes),
                "prior_ids": sorted(prior_ids),
                "prior_hashes": sorted(prior_hashes),
                "near_matches": near_matches,
                "per_record_eligibility": decisions,
                "registry_sources": {
                    name: {
                        "source_file_sha256": registry["source_file_sha256"],
                        "coverage_complete": registry["coverage_complete"],
                        "readable": registry["readable"],
                        "parse_errors": registry["parse_errors"],
                    }
                    for name, registry in sorted(registries.items())
                },
            }
        ),
    }


def _new_action(source: AuthorizedLiveAction) -> AuthorizedLiveAction:
    new_id = action_identity(
        {
            "experiment": EXPERIMENT_ID,
            "record": source.record_id,
            "operator": source.physical_operator.value,
            "predicates": source.predicate_ids,
        }
    )
    return source.model_copy(update={"action_id": new_id, "prerequisite_action_ids": ()})


def build_draft_experiment() -> tuple[
    dict[str, Any],
    AuthorizedActionUniverse,
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    selected, source_summary = select_independent_targeted_candidates()
    source_config, source_universe, source_plan = build_targeted_validation_experiment()
    source_plan_index = {str(row["action_id"]): row for row in source_plan}
    source_actions = sorted(
        source_universe.actions,
        key=lambda action: (
            action.workload_id,
            action.source_partition,
            action.record_id,
            len(action.predicate_ids),
            action.predicate_ids,
        ),
    )
    actions = tuple(_new_action(action) for action in source_actions)
    universe = AuthorizedActionUniverse(
        experiment_id=EXPERIMENT_ID,
        actions=actions,
        maximum_actions_per_record=4,
        universe_fingerprint=universe_fingerprint(EXPERIMENT_ID, actions),
    )
    plan = []
    for source, action in zip(source_actions, actions, strict=True):
        row = source_plan_index[source.action_id]
        prompt_identity = canonical_hash(
            {
                "model": action.requested_model,
                "threshold": action.threshold,
                "physical_operator": action.physical_operator.value,
                "predicate_ids": list(action.predicate_ids),
                "predicate_instructions": list(action.predicate_instructions),
            }
        )
        plan.append(
            {
                **{key: value for key, value in row.items() if key != "action_id"},
                "action_id": action.action_id,
                "source_m532_action_id": source.action_id,
                "cohort": (
                    "representative_evaluation"
                    if action.source_partition == "representative_random"
                    else "targeted_stress_test"
                ),
                "authorization_status": "NOT_AUTHORIZED",
                "experiment_id": EXPERIMENT_ID,
                "requested_model": action.requested_model,
                "threshold": action.threshold,
                "predicate_ids": list(action.predicate_ids),
                "predicate_instructions_sha256": canonical_hash(
                    list(action.predicate_instructions)
                ),
                "prompt_identity_sha256": prompt_identity,
            }
        )
    overlap = build_overlap_audit(selected)
    if overlap["confirmatory_independence_status"] == "FAIL_CONFIRMED_OVERLAP":
        raise ValueError("prospective cohort contains confirmed prior-use overlap")
    policies = [policy.__dict__ for policy in prospective_policies()]
    config: dict[str, Any] = {
        "schema_version": PROTOCOL_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "status": "DRAFT_NOT_AUTHORIZED",
        "dry_run_only": True,
        "live_execution_enabled": False,
        "model": MODEL,
        "threshold": THRESHOLD,
        "selection_seed": SELECTION_SEED,
        "selected_records": len(selected),
        "cohorts": {
            "representative_evaluation": sum(
                row["sampling_stratum"] == "representative_random" for row in selected
            ),
            "targeted_stress_test": sum(
                row["sampling_stratum"] != "representative_random" for row in selected
            ),
        },
        "population_interpretation": (
            "cohorts are analyzed separately; targeted stress-test yield is not prevalence"
        ),
        "design": "paired counterfactual evidence collection with record-level units",
        "policies": policies,
        "primary_policies": [row["policy_id"] for row in policies if row["primary"]],
        "exploratory_policies": [row["policy_id"] for row in policies if row["exploratory"]],
        "request_count": len(actions),
        "planning_maximum_unique_requests": len(actions),
        "planning_maximum_http_attempts_including_retries": len(actions) * (MAX_RETRIES + 1),
        "maximum_retries_per_request": MAX_RETRIES,
        "forecast_input_tokens": sum(action.predicted_input_tokens for action in actions),
        "forecast_output_tokens": sum(action.predicted_output_tokens for action in actions),
        "forecast_token_priced_cost_usd": sum(action.predicted_cost_usd for action in actions),
        "maximum_reserved_cost_usd": sum(float(row["maximum_reserved_cost_usd"]) for row in plan),
        "authorized_hard_request_limit": None,
        "authorized_hard_attempt_limit": None,
        "authorized_hard_cost_limit_usd": None,
        "human_execution_gate": "REQUIRED_AND_NOT_GRANTED",
        "gold_label_version": "PENDING_HUMAN_ADJUDICATION",
        "action_universe_fingerprint": universe.universe_fingerprint,
        "record_partition_fingerprint": canonical_hash(
            [
                {
                    "record_id": row["record_id"],
                    "text_sha256": row["text_sha256"],
                    "sampling_stratum": row["sampling_stratum"],
                }
                for row in selected
            ]
        ),
        "policy_configuration_fingerprint": canonical_hash(policies),
        "overlap_audit_fingerprint": overlap["audit_fingerprint"],
        "confirmatory_independence_status": overlap["confirmatory_independence_status"],
        "confirmatory_independence_blockers": overlap["unavailable_registries"],
        "source_m532_configuration_fingerprint": source_config["configuration_fingerprint"],
        "source_m532_action_universe_fingerprint": source_config["action_universe_fingerprint"],
        "source_summary": source_summary,
        "source_code_sha256": source_code_hashes(),
        "git_commit_sha": git_commit_sha(),
        "git_commit_does_not_capture_uncommitted_changes": True,
    }
    config["configuration_fingerprint"] = canonical_hash(config)
    for row in plan:
        row["configuration_fingerprint"] = config["configuration_fingerprint"]
        row["action_universe_fingerprint"] = universe.universe_fingerprint
    selected_rows = [
        {
            **row,
            "cohort": (
                "representative_evaluation"
                if row["sampling_stratum"] == "representative_random"
                else "targeted_stress_test"
            ),
            "confirmatory_population_role": (
                "population_estimation"
                if row["sampling_stratum"] == "representative_random"
                else "stress_test_only"
            ),
        }
        for row in selected
    ]
    return config, universe, plan, selected_rows, overlap


def source_code_hashes() -> dict[str, str]:
    paths = (
        "src/semanticflow/optimizer/m534_review.py",
        "src/semanticflow/optimizer/m534_protocol.py",
        "src/semanticflow/optimizer/m534_evaluation.py",
        "src/semanticflow/optimizer/m534_analysis.py",
        "experiments/milestone_5_3_4/run_offline.py",
    )
    return {
        relative: file_hash(ROOT / relative) for relative in paths if (ROOT / relative).exists()
    }


def git_commit_sha() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


class BudgetExceededError(RuntimeError):
    pass


def _strict_budget_count(value: Any, field_name: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer and cannot be Boolean")
    if value < 0 or (positive and value == 0):
        boundary = "positive" if positive else "nonnegative"
        raise ValueError(f"{field_name} must be {boundary}")
    return value


def _strict_budget_money(
    value: Any, field_name: str, *, allow_unknown: bool = False
) -> Decimal | None:
    if value is None and allow_unknown:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{field_name} must be a finite nonnegative number")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"{field_name} must be a finite nonnegative number") from error
    if not result.is_finite() or result < 0:
        raise ValueError(f"{field_name} must be a finite nonnegative number")
    return result


def _strict_action_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("action_id must be a nonempty canonical string")
    return value


def _validate_request_attempt_pair(
    physical_requests: int, maximum_attempts: int, *, field_prefix: str = ""
) -> None:
    if maximum_attempts < physical_requests:
        prefix = f"{field_prefix}." if field_prefix else ""
        raise ValueError(
            f"{prefix}maximum_attempts must be at least {prefix}physical_requests"
        )


@dataclass(frozen=True)
class ActionBudgetReservation:
    action_id: str
    physical_requests: int
    maximum_attempts: int
    reserved_cost_usd: float
    status: str = "RESERVED"
    actual_physical_requests: int = 0
    actual_attempts: int = 0
    actual_input_tokens: int = 0
    actual_output_tokens: int = 0
    actual_cost_usd: float | None = None


@dataclass
class RequestBudgetController:
    maximum_requests: int
    maximum_attempts: int
    maximum_cost_usd: float
    reserved_requests: int = 0
    attempts: int = 0
    reserved_cost_usd: float = 0.0
    actual_cost_usd: float = 0.0
    reservations: dict[str, ActionBudgetReservation] = field(default_factory=dict)
    ambiguous_action_ids: set[str] = field(default_factory=set)
    unknown_billing_action_ids: set[str] = field(default_factory=set)
    budget_exceeded_action_ids: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.maximum_requests = _strict_budget_count(self.maximum_requests, "maximum_requests")
        self.maximum_attempts = _strict_budget_count(self.maximum_attempts, "maximum_attempts")
        maximum_cost = _strict_budget_money(self.maximum_cost_usd, "maximum_cost_usd")
        assert maximum_cost is not None
        self.maximum_cost_usd = float(maximum_cost)
        self.reserved_requests = _strict_budget_count(self.reserved_requests, "reserved_requests")
        self.attempts = _strict_budget_count(self.attempts, "attempts")
        reserved_cost = _strict_budget_money(self.reserved_cost_usd, "reserved_cost_usd")
        actual_cost = _strict_budget_money(self.actual_cost_usd, "actual_cost_usd")
        assert reserved_cost is not None and actual_cost is not None
        self.reserved_cost_usd = float(reserved_cost)
        self.actual_cost_usd = float(actual_cost)
        if self.reserved_requests > self.maximum_requests:
            raise ValueError("reserved requests exceed the configured ceiling")
        if self.attempts > self.maximum_attempts:
            raise ValueError("actual attempts exceed the configured ceiling")
        if reserved_cost > maximum_cost:
            raise ValueError("reserved cost exceeds the configured ceiling")
        if actual_cost > maximum_cost and not self.budget_exceeded_action_ids:
            raise ValueError("actual cost exceeds the ceiling without an overrun record")
        for action_id, reservation in self.reservations.items():
            _strict_action_id(action_id)
            if action_id != reservation.action_id:
                raise ValueError("reservation index differs from its action identity")
            self._validate_reservation(reservation)
        aggregate_requests = sum(item.physical_requests for item in self.reservations.values())
        aggregate_reserved_attempts = sum(
            item.maximum_attempts for item in self.reservations.values()
        )
        aggregate_reserved_cost = sum(
            (Decimal(str(item.reserved_cost_usd)) for item in self.reservations.values()),
            Decimal(0),
        )
        terminal = [item for item in self.reservations.values() if item.status != "RESERVED"]
        aggregate_actual_attempts = sum(item.actual_attempts for item in terminal)
        aggregate_actual_cost = sum(
            (
                Decimal(str(item.actual_cost_usd))
                for item in terminal
                if item.actual_cost_usd is not None
            ),
            Decimal(0),
        )
        if aggregate_requests != self.reserved_requests:
            raise ValueError("reserved request aggregate differs from durable reservations")
        if aggregate_reserved_attempts > self.maximum_attempts:
            raise ValueError("reserved attempt aggregate exceeds the configured ceiling")
        if aggregate_reserved_cost != reserved_cost:
            raise ValueError("reserved cost aggregate differs from durable reservations")
        if aggregate_actual_attempts != self.attempts:
            raise ValueError("actual attempt aggregate differs from reconciled reservations")
        if aggregate_actual_cost != actual_cost:
            raise ValueError("actual cost aggregate differs from reconciled reservations")
        known = set(self.reservations)
        if (
            not (
                self.ambiguous_action_ids
                | self.unknown_billing_action_ids
                | self.budget_exceeded_action_ids
            )
            <= known
        ):
            raise ValueError("controller status set references an unknown reservation")

    @staticmethod
    def _validate_reservation(reservation: ActionBudgetReservation) -> None:
        _strict_action_id(reservation.action_id)
        physical_requests = _strict_budget_count(
            reservation.physical_requests, "reservation.physical_requests", positive=True
        )
        maximum_attempts = _strict_budget_count(
            reservation.maximum_attempts, "reservation.maximum_attempts", positive=True
        )
        _validate_request_attempt_pair(
            physical_requests, maximum_attempts, field_prefix="reservation"
        )
        _strict_budget_money(reservation.reserved_cost_usd, "reservation.reserved_cost_usd")
        _strict_budget_count(
            reservation.actual_physical_requests,
            "reservation.actual_physical_requests",
        )
        _strict_budget_count(reservation.actual_attempts, "reservation.actual_attempts")
        _strict_budget_count(reservation.actual_input_tokens, "reservation.actual_input_tokens")
        _strict_budget_count(reservation.actual_output_tokens, "reservation.actual_output_tokens")
        _strict_budget_money(
            reservation.actual_cost_usd,
            "reservation.actual_cost_usd",
            allow_unknown=True,
        )
        if reservation.status not in {
            "RESERVED",
            "COMPLETE",
            "FAILED",
            "AMBIGUOUS",
            "BUDGET_EXCEEDED",
        }:
            raise ValueError("reservation has an invalid status")
        if reservation.status == "RESERVED":
            if (
                reservation.actual_physical_requests
                or reservation.actual_attempts
                or reservation.actual_input_tokens
                or reservation.actual_output_tokens
                or reservation.actual_cost_usd not in {None, 0.0}
            ):
                raise ValueError("unreconciled reservation contains actual accounting")
        elif (
            reservation.actual_physical_requests != reservation.physical_requests
            or reservation.actual_attempts < reservation.actual_physical_requests
            or reservation.actual_attempts > reservation.maximum_attempts
        ):
            raise ValueError("reconciled reservation violates its request or attempt bounds")

    def reserve(self, requests: int, attempts: int, cost_usd: float) -> None:
        self.reserve_action(
            f"legacy-reservation-{len(self.reservations):06d}",
            physical_requests=requests,
            maximum_attempts=attempts,
            reserved_cost_usd=cost_usd,
        )

    def reserve_action(
        self,
        action_id: str,
        *,
        physical_requests: int,
        maximum_attempts: int,
        reserved_cost_usd: float,
    ) -> None:
        action_id = _strict_action_id(action_id)
        physical_requests = _strict_budget_count(
            physical_requests, "physical_requests", positive=True
        )
        maximum_attempts = _strict_budget_count(maximum_attempts, "maximum_attempts", positive=True)
        _validate_request_attempt_pair(physical_requests, maximum_attempts)
        cost = _strict_budget_money(reserved_cost_usd, "reserved_cost_usd")
        assert cost is not None
        if action_id in self.reservations:
            raise ValueError("action already has a durable budget reservation")
        new_requests = self.reserved_requests + physical_requests
        if new_requests > self.maximum_requests:
            raise BudgetExceededError("physical request limit would be exceeded")
        reserved_attempts = sum(
            reservation.maximum_attempts for reservation in self.reservations.values()
        )
        new_reserved_attempts = reserved_attempts + maximum_attempts
        if new_reserved_attempts > self.maximum_attempts:
            raise BudgetExceededError("HTTP attempt limit would be exceeded")
        new_cost = Decimal(str(self.reserved_cost_usd)) + cost
        if new_cost > Decimal(str(self.maximum_cost_usd)):
            raise BudgetExceededError("token-priced cost limit would be exceeded")
        reservation = ActionBudgetReservation(
            action_id=action_id,
            physical_requests=physical_requests,
            maximum_attempts=maximum_attempts,
            reserved_cost_usd=float(cost),
        )
        self._validate_reservation(reservation)
        self.reservations[action_id] = reservation
        self.reserved_requests = new_requests
        self.reserved_cost_usd = float(new_cost)

    def reconcile_action(
        self,
        action_id: str,
        *,
        actual_attempts: int,
        actual_cost_usd: float | None,
        status: str,
        actual_physical_requests: int = 1,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        action_id = _strict_action_id(action_id)
        actual_physical_requests = _strict_budget_count(
            actual_physical_requests, "actual_physical_requests", positive=True
        )
        actual_attempts = _strict_budget_count(actual_attempts, "actual_attempts", positive=True)
        input_tokens = _strict_budget_count(input_tokens, "input_tokens")
        output_tokens = _strict_budget_count(output_tokens, "output_tokens")
        actual_cost = _strict_budget_money(actual_cost_usd, "actual_cost_usd", allow_unknown=True)
        if status not in {"COMPLETE", "FAILED", "AMBIGUOUS"}:
            raise ValueError("unknown action reconciliation status")
        reservation = self.reservations.get(action_id)
        if reservation is None:
            raise ValueError("cannot reconcile an action without a reservation")
        if reservation.status != "RESERVED":
            raise ValueError("action reservation already reached a terminal state")
        if actual_physical_requests != reservation.physical_requests:
            raise BudgetExceededError("actual physical requests violate the reservation")
        if (
            actual_attempts < actual_physical_requests
            or actual_attempts > reservation.maximum_attempts
        ):
            raise BudgetExceededError("actual attempts violate the action reservation")
        new_attempts = self.attempts + actual_attempts
        if new_attempts > self.maximum_attempts:
            raise BudgetExceededError("global attempt ceiling exceeded during reconciliation")
        current_cost = Decimal(str(self.actual_cost_usd))
        new_cost = current_cost if actual_cost is None else current_cost + actual_cost
        overrun = actual_cost is not None and (
            actual_cost > Decimal(str(reservation.reserved_cost_usd))
            or new_cost > Decimal(str(self.maximum_cost_usd))
        )
        terminal_status = "BUDGET_EXCEEDED" if overrun else status
        reconciled = ActionBudgetReservation(
            **{
                **asdict(reservation),
                "status": terminal_status,
                "actual_physical_requests": actual_physical_requests,
                "actual_attempts": actual_attempts,
                "actual_input_tokens": input_tokens,
                "actual_output_tokens": output_tokens,
                "actual_cost_usd": None if actual_cost is None else float(actual_cost),
            }
        )
        self._validate_reservation(reconciled)
        self.reservations[action_id] = reconciled
        self.attempts = new_attempts
        self.actual_cost_usd = float(new_cost)
        if status == "AMBIGUOUS":
            self.ambiguous_action_ids.add(action_id)
        if actual_cost is None:
            self.unknown_billing_action_ids.add(action_id)
        if overrun:
            self.budget_exceeded_action_ids.add(action_id)
            raise BudgetExceededError(
                "actual charge exceeded its reservation or the global cost ceiling"
            )

    @property
    def resumable(self) -> bool:
        return not (
            self.ambiguous_action_ids
            or self.unknown_billing_action_ids
            or self.budget_exceeded_action_ids
        )

    def snapshot(self) -> dict[str, Any]:
        payload = {
            "schema_version": "m5.3.4-budget-controller-snapshot-v3",
            "maximum_requests": self.maximum_requests,
            "maximum_attempts": self.maximum_attempts,
            "maximum_cost_usd": self.maximum_cost_usd,
            "reserved_requests": self.reserved_requests,
            "attempts": self.attempts,
            "reserved_cost_usd": self.reserved_cost_usd,
            "actual_cost_usd": self.actual_cost_usd,
            "ambiguous_action_ids": sorted(self.ambiguous_action_ids),
            "unknown_billing_action_ids": sorted(self.unknown_billing_action_ids),
            "budget_exceeded_action_ids": sorted(self.budget_exceeded_action_ids),
            "reservations": [asdict(value) for _, value in sorted(self.reservations.items())],
        }
        payload["snapshot_fingerprint"] = canonical_hash(payload)
        return payload

    @classmethod
    def restore(cls, snapshot: Mapping[str, Any]) -> RequestBudgetController:
        payload = dict(snapshot)
        fingerprint = str(payload.pop("snapshot_fingerprint", ""))
        if canonical_hash(payload) != fingerprint:
            raise ValueError("budget snapshot fingerprint mismatch")
        if payload.get("schema_version") not in {
            "m5.3.4-budget-controller-snapshot-v2",
            "m5.3.4-budget-controller-snapshot-v3",
        }:
            raise ValueError("unsupported budget snapshot schema")
        schema_version = payload["schema_version"]
        reservation_rows = []
        for source_row in payload["reservations"]:
            row = dict(source_row)
            if schema_version == "m5.3.4-budget-controller-snapshot-v2":
                terminal = row.get("status") != "RESERVED"
                row.setdefault(
                    "actual_physical_requests", row["physical_requests"] if terminal else 0
                )
                row.setdefault("actual_input_tokens", 0)
                row.setdefault("actual_output_tokens", 0)
            reservation_rows.append(row)
        controller = cls(
            maximum_requests=payload["maximum_requests"],
            maximum_attempts=payload["maximum_attempts"],
            maximum_cost_usd=payload["maximum_cost_usd"],
            reserved_requests=payload["reserved_requests"],
            attempts=payload["attempts"],
            reserved_cost_usd=payload["reserved_cost_usd"],
            actual_cost_usd=payload["actual_cost_usd"],
            reservations={
                str(row["action_id"]): ActionBudgetReservation(**row) for row in reservation_rows
            },
            ambiguous_action_ids=set(map(str, payload["ambiguous_action_ids"])),
            unknown_billing_action_ids=set(map(str, payload.get("unknown_billing_action_ids", ()))),
            budget_exceeded_action_ids=set(map(str, payload.get("budget_exceeded_action_ids", ()))),
        )
        return controller


def dry_run_report() -> dict[str, Any]:
    config, universe, plan, selected, overlap = build_draft_experiment()
    role_counts = Counter(str(row["role"]) for row in plan)
    workload_counts = Counter(str(row["workload_id"]) for row in selected)
    return {
        "schema_version": "m5.3.4-dry-run-report-v1",
        "status": (
            "DRY_RUN_VALIDATED_WITH_INDEPENDENCE_BLOCKER_LIVE_DISABLED"
            if overlap["confirmatory_independence_status"] != "PASS_AUDITED_INDEPENDENT"
            else "DRY_RUN_VALIDATED_LIVE_DISABLED"
        ),
        "provider_initialized": False,
        "credentials_loaded": False,
        "paid_requests_made": 0,
        "experiment_id": config["experiment_id"],
        "configuration_fingerprint": config["configuration_fingerprint"],
        "action_universe_fingerprint": universe.universe_fingerprint,
        "record_partition_fingerprint": config["record_partition_fingerprint"],
        "selected_records": len(selected),
        "records_by_workload": dict(sorted(workload_counts.items())),
        "planned_actions": len(plan),
        "actions_by_role": dict(sorted(role_counts.items())),
        "planning_request_ceiling": config["planning_maximum_unique_requests"],
        "planning_attempt_ceiling": config["planning_maximum_http_attempts_including_retries"],
        "forecast_token_priced_cost_usd": config["forecast_token_priced_cost_usd"],
        "maximum_reserved_cost_usd": config["maximum_reserved_cost_usd"],
        "hard_spend_limit": "NOT_AUTHORIZED_OR_SET",
        "overlap_status": overlap["confirmatory_independence_status"],
        "gold_labels": "PENDING_HUMAN_ADJUDICATION",
        "correctness_evaluation": "BLOCKED_MISSING_APPROVED_LABELS",
    }


def live_execution_disabled(*_: Any, **__: Any) -> None:
    raise PermissionError(
        "M5.3.4 live validation is disabled in this development build; a separate immutable "
        "authorized configuration and human-controlled execution gate are required"
    )


def cost_scenarios() -> dict[str, Any]:
    config, _, _, _, _ = build_draft_experiment()
    mean_action_cost = config["forecast_token_priced_cost_usd"] / config["request_count"]
    workload_predicates = {str(row["id"]): len(row["predicate_ids"]) for row in _workloads()}
    average_predicates = mean(workload_predicates.values())
    scenarios = []
    for baseline_error in (0.01, 0.03, 0.05):
        for absolute_reduction in (0.005, 0.01, 0.02):
            for trigger_rate in (0.05, 0.15, 0.30):
                paired_records = _paired_sample_size(
                    baseline_error,
                    absolute_reduction,
                    discordance=max(baseline_error, absolute_reduction * 2),
                )
                full_requests = math.ceil(paired_records * (1 + average_predicates))
                selective_requests = math.ceil(
                    paired_records * (1 + trigger_rate * average_predicates)
                )
                scenarios.append(
                    {
                        "baseline_semantic_error_rate": baseline_error,
                        "target_absolute_error_reduction": absolute_reduction,
                        "verification_trigger_rate": trigger_rate,
                        "paired_records_approximate": paired_records,
                        "full_counterfactual_requests_approximate": full_requests,
                        "full_counterfactual_cost_usd_approximate": full_requests
                        * mean_action_cost,
                        "selective_policy_requests_approximate": selective_requests,
                        "selective_policy_cost_usd_approximate": selective_requests
                        * mean_action_cost,
                    }
                )
    return {
        "schema_version": "m5.3.4-sample-size-budget-scenarios-v1",
        "method": (
            "normal-approximation sensitivity analysis for paired binary outcomes; planning only, "
            "not a declaration that any sample is adequate"
        ),
        "alpha_two_sided": 0.05,
        "power": 0.80,
        "observed_mean_action_cost_usd": mean_action_cost,
        "draft_300_record_paired_plan": {
            "records": config["selected_records"],
            "requests": config["request_count"],
            "forecast_cost_usd": config["forecast_token_priced_cost_usd"],
            "conservative_reservation_usd": config["maximum_reserved_cost_usd"],
            "adequacy": "not established; depends on the unknown human-grounded event rate",
        },
        "scenarios": scenarios,
        "costs_are_token_priced_forecasts_not_provider_invoices": True,
        "no_hard_budget_authorized": True,
    }


def _paired_sample_size(baseline: float, reduction: float, discordance: float) -> int:
    # McNemar-style planning approximation with z(0.975)=1.96 and z(0.8)=0.84.
    if reduction <= 0 or discordance <= 0:
        raise ValueError("reduction and discordance must be positive")
    return math.ceil(((1.9599639845 + 0.8416212336) ** 2 * discordance) / reduction**2)
