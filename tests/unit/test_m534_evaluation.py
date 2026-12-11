from __future__ import annotations

import copy
import csv
import hashlib
import json
import shutil
import tempfile
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest

from semanticflow.optimizer.m522_live_acquisition import (
    INPUT_PRICE_PER_MILLION,
    AcquisitionReceipt,
    ProviderResponseRecord,
)
from semanticflow.optimizer.m522_session import SessionEvent, _event_hash
from semanticflow.optimizer.m531_protocol import canonical_hash
from semanticflow.optimizer.m533_stability import (
    SESSION as M532_SESSION,
)
from semanticflow.optimizer.m533_stability import (
    ReplayBudget,
    fit_development_profile,
    load_replay_trials,
    split_manifest,
)
from semanticflow.optimizer.m534_evaluation import (
    TrustedExecutionOutcomes,
    TrustedGoldLabels,
    _recompute_randomized_assignments,
    evaluate_human_grounded,
    evaluate_trusted_research,
    paired_policy_comparison,
    randomized_group_comparison,
    replay_prospective_policies,
    trusted_execution_from_manifest,
    trusted_provider_validation_from_evidence,
    validate_evaluation_rows,
    validate_execution_records,
    verify_durable_event_log,
    verify_replay_source_session,
)
from semanticflow.optimizer.m534_review import (
    HumanJudgment,
)
from tests.committed_evidence import frozen_v3_draft_plan

PREDICATES = {"w": ("p1",)}


@cache
def _verified_historical_replay_fixture():
    authority = verify_replay_source_session(M532_SESSION)
    trials, _ = load_replay_trials(M532_SESSION)
    split_rows, _ = split_manifest(M532_SESSION)
    development_ids = {row["record_id"] for row in split_rows if row["partition"] == "development"}
    profile = fit_development_profile(trials, development_ids)
    return authority, trials, profile


def _trusted_replay_manifest(rows, authority, profile, budget, *, actions=None):
    action_ids = sorted(
        set(actions)
        if actions is not None
        else {action_id for row in rows for action_id in row["source_action_ids"]}
    )
    manifest = {
        "schema_version": "m5.3.4-trusted-execution-manifest-v4",
        "research_evidence": True,
        "synthetic": False,
        "execution_rows_fingerprint": canonical_hash(list(rows)),
        "experiment_id": rows[0]["experiment_id"],
        "configuration_fingerprint": rows[0]["configuration_fingerprint"],
        "evidence_kind": "offline_replay",
        "authorized_action_ids": action_ids,
        "action_universe_fingerprint": authority.source_action_universe_fingerprint,
        "source_experiment_id": authority.source_experiment_id,
        "source_configuration_fingerprint": authority.source_configuration_fingerprint,
        "source_session_identity": authority.source_session_identity,
        "authority_anchor_sha256": authority.authority_anchor_sha256,
        "development_profile_fingerprint": profile.fingerprint,
        "replay_budget": {
            "max_verification_requests": budget.max_verification_requests,
            "max_reserved_verification_cost_usd": budget.max_reserved_verification_cost_usd,
        },
    }
    manifest["manifest_fingerprint"] = canonical_hash(manifest)
    return manifest


def _row(
    record: str,
    policy: str,
    decision: bool,
    *,
    cohort: str = "representative_evaluation",
    status: str = "COMPLETE_VALID",
    repetition: int = 1,
) -> dict:
    return {
        "experiment_id": "experiment",
        "record_id": record,
        "record_content_sha256": canonical_hash(record),
        "workload_id": "w",
        "cohort": cohort,
        "policy_id": policy,
        "repetition": repetition,
        "expected_predicate_ids": ["p1"],
        "query_operator": "AND",
        "source_evidence_fingerprint": canonical_hash(f"evidence:{record}:{repetition}"),
        "status": status,
        "predicate_decisions": {"p1": decision},
        "query_decision": decision,
        "batch_query_decision": False,
        "verified_predicates": ["p1"] if policy != "always_batch" else [],
        "physical_requests": 2 if policy != "always_batch" else 1,
        "http_attempts": 2 if policy != "always_batch" else 1,
        "input_tokens": 20,
        "output_tokens": 4,
        "token_priced_cost_usd": 0.000002,
    }


def test_cohorts_and_workloads_are_not_pooled_for_primary_metrics() -> None:
    gold = {
        "rep": {"p1": HumanJudgment.TRUE},
        "target": {"p1": HumanJudgment.TRUE},
    }
    rows = [
        _row("rep", "always_batch", True),
        _row(
            "target",
            "always_batch",
            False,
            cohort="targeted_stress_test",
        ),
    ]
    result = evaluate_human_grounded(
        rows, gold, workload_predicates=PREDICATES, bootstrap_iterations=20
    )
    rep = result["results_by_cohort"]["representative_evaluation"]["w"]["always_batch"]
    target = result["results_by_cohort"]["targeted_stress_test"]["w"]["always_batch"]
    assert rep["query_accuracy"] == 1.0
    assert target["query_accuracy"] == 0.0
    assert result["descriptive_fixed_mixture"]["always_batch"]["interpretation"] == (
        "DESCRIPTIVE_FIXED_MIXTURE_NOT_POPULATION_ESTIMATE"
    )


def test_missing_and_failed_evidence_remain_in_coverage_denominator() -> None:
    rows = [
        _row("ok", "always_batch", True),
        _row("failed", "always_batch", False, status="FAILED"),
    ]
    result = evaluate_human_grounded(
        rows,
        {"ok": {"p1": HumanJudgment.TRUE}},
        workload_predicates=PREDICATES,
        bootstrap_iterations=20,
    )
    group = result["results_by_cohort"]["representative_evaluation"]["w"]["always_batch"]
    assert group["eligible_records"] == 2
    assert group["execution_covered_records"] == 1
    assert group["execution_failure_status_counts"] == {"FAILED": 1}


def test_failed_usage_and_unknown_billing_remain_visible() -> None:
    failed = _row("failed", "always_batch", False, status="FAILED")
    failed.update(
        physical_requests=1,
        http_attempts=2,
        input_tokens=30,
        output_tokens=2,
        token_priced_cost_usd=None,
    )
    result = evaluate_human_grounded(
        [failed], {}, workload_predicates=PREDICATES, bootstrap_iterations=20
    )
    group = result["results_by_cohort"]["representative_evaluation"]["w"]["always_batch"]
    assert group["physical_requests"] == 1
    assert group["http_attempts"] == 2
    assert group["input_tokens"] == 30
    assert group["unknown_cost_rows"] == 1
    assert group["token_priced_cost_usd"] is None
    assert group["cost_total_is_complete"] is False


def test_f1_zero_and_undefined_cases_are_distinct() -> None:
    false_negative = evaluate_human_grounded(
        [_row("r", "always_batch", False)],
        {"r": {"p1": HumanJudgment.TRUE}},
        workload_predicates=PREDICATES,
        bootstrap_iterations=20,
    )["results_by_cohort"]["representative_evaluation"]["w"]["always_batch"]
    assert false_negative["predicate_f1"] == 0.0
    no_positives = evaluate_human_grounded(
        [_row("r", "always_batch", False)],
        {"r": {"p1": HumanJudgment.FALSE}},
        workload_predicates=PREDICATES,
        bootstrap_iterations=20,
    )["results_by_cohort"]["representative_evaluation"]["w"]["always_batch"]
    assert no_positives["predicate_f1"] is None
    assert no_positives["predicate_f1_undefined_reason"]


def test_duplicate_and_wrong_predicate_evaluation_rows_are_rejected() -> None:
    row = _row("r", "always_batch", True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_evaluation_rows([row, row], workload_predicates=PREDICATES)
    wrong = {**row, "expected_predicate_ids": ["other"]}
    with pytest.raises(ValueError, match="predicate group"):
        validate_evaluation_rows([wrong], workload_predicates=PREDICATES)


def _multi_row(
    decisions: dict[str, bool],
    query,
    *,
    policy="always_batch",
    status="COMPLETE_VALID",
):
    return {
        "experiment_id": "experiment",
        "record_id": "multi",
        "record_content_sha256": canonical_hash("multi"),
        "workload_id": "multi-workload",
        "cohort": "representative_evaluation",
        "policy_id": policy,
        "repetition": 1,
        "expected_predicate_ids": ["a", "b"],
        "query_operator": "AND",
        "source_evidence_fingerprint": canonical_hash("multi-evidence"),
        "status": status,
        "predicate_decisions": decisions,
        "query_decision": query,
        "physical_requests": 1,
        "http_attempts": 1,
        "input_tokens": 1,
        "output_tokens": 1,
        "token_priced_cost_usd": 0.0,
    }


@pytest.mark.parametrize(
    ("decisions", "query"),
    [({"a": True, "b": True}, True), ({"a": True, "b": False}, False)],
)
def test_completed_and_query_semantics_accept_valid_decisions(decisions, query) -> None:
    assert validate_evaluation_rows(
        [_multi_row(decisions, query)], workload_predicates={"multi-workload": ("a", "b")}
    )


@pytest.mark.parametrize(
    ("decisions", "query"),
    [({"a": True, "b": True}, False), ({"a": True, "b": False}, True)],
)
def test_completed_and_query_semantics_reject_contradictions(decisions, query) -> None:
    with pytest.raises(ValueError, match="contradicts"):
        validate_evaluation_rows(
            [_multi_row(decisions, query)],
            workload_predicates={"multi-workload": ("a", "b")},
        )


def test_short_circuit_and_abstention_contracts() -> None:
    valid_short = _multi_row({"a": False}, False, policy="always_separate")
    assert validate_evaluation_rows(
        [valid_short], workload_predicates={"multi-workload": ("a", "b")}
    )
    premature = _multi_row({"a": True}, True, policy="always_separate")
    with pytest.raises(ValueError, match="short-circuit"):
        validate_evaluation_rows([premature], workload_predicates={"multi-workload": ("a", "b")})
    abstained = _multi_row({}, "ABSTAIN", status="ABSTAINED")
    assert validate_evaluation_rows([abstained], workload_predicates={"multi-workload": ("a", "b")})


def test_query_contract_rejects_order_extra_and_fractional_counts() -> None:
    wrong_order = _multi_row({"b": True, "a": True}, True)
    with pytest.raises(ValueError, match="complete predicate"):
        validate_evaluation_rows([wrong_order], workload_predicates={"multi-workload": ("a", "b")})
    extra = _multi_row({"a": True, "b": True, "c": True}, True)
    with pytest.raises(ValueError, match="invalid predicate"):
        validate_evaluation_rows([extra], workload_predicates={"multi-workload": ("a", "b")})
    fractional = _multi_row({"a": True, "b": True}, True)
    fractional["physical_requests"] = 1.5
    with pytest.raises(ValueError, match="integer"):
        validate_evaluation_rows([fractional], workload_predicates={"multi-workload": ("a", "b")})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("physical_requests", -1),
        ("http_attempts", True),
        ("input_tokens", 1.5),
        ("output_tokens", -1),
        ("token_priced_cost_usd", float("nan")),
        ("token_priced_cost_usd", float("inf")),
        ("token_priced_cost_usd", -0.1),
    ],
)
def test_evaluation_numeric_contract_rejects_invalid_values(field, value) -> None:
    row = _multi_row({"a": True, "b": True}, True)
    row[field] = value
    with pytest.raises(ValueError, match="nonnegative|finite"):
        validate_evaluation_rows([row], workload_predicates={"multi-workload": ("a", "b")})


def test_gold_coverage_distinguishes_binary_from_logically_identifiable() -> None:
    row = _multi_row({"a": False, "b": False}, False)
    result = evaluate_human_grounded(
        [row],
        {"multi": {"a": HumanJudgment.FALSE, "b": HumanJudgment.AMBIGUOUS}},
        workload_predicates={"multi-workload": ("a", "b")},
        bootstrap_iterations=20,
    )
    group = result["results_by_cohort"]["representative_evaluation"]["multi-workload"][
        "always_batch"
    ]
    assert group["all_expected_label_keys_present_records"] == 1
    assert group["fully_binary_adjudicated_records"] == 0
    assert group["logically_identifiable_query_truth_records"] == 1


def test_trusted_types_cannot_be_constructed_from_arbitrary_inputs() -> None:
    with pytest.raises(ValueError, match="ledger validation"):
        TrustedGoldLabels({}, "a" * 64, "b" * 64, "rubric")
    with pytest.raises(ValueError, match="evidence ingestion"):
        TrustedExecutionOutcomes((), "experiment", "a" * 64, "b" * 64, "provider")


def test_trusted_execution_rejects_synthetic_and_unsupported_replay() -> None:
    row = _row("r", "always_batch", True)
    row["configuration_fingerprint"] = canonical_hash("configuration")
    row["source_action_ids"] = ["action-1"]
    manifest = {
        "schema_version": "m5.3.4-trusted-execution-manifest-v4",
        "research_evidence": False,
        "synthetic": True,
        "execution_rows_fingerprint": canonical_hash([row]),
        "experiment_id": "experiment",
        "configuration_fingerprint": canonical_hash("configuration"),
        "evidence_kind": "offline_replay",
        "authorized_action_ids": ["action-1"],
        "action_universe_fingerprint": canonical_hash("universe"),
    }
    manifest["manifest_fingerprint"] = canonical_hash(manifest)
    with pytest.raises(ValueError, match="nonresearch"):
        trusted_execution_from_manifest([row], manifest, workload_predicates=PREDICATES)
    manifest["research_evidence"] = True
    manifest["synthetic"] = False
    manifest["authorized_action_ids"] = ["another-action"]
    manifest.pop("manifest_fingerprint")
    manifest["manifest_fingerprint"] = canonical_hash(manifest)
    with pytest.raises(ValueError, match="independently verified source authority"):
        trusted_execution_from_manifest([row], manifest, workload_predicates=PREDICATES)


def test_authoritative_evaluation_requires_validated_objects() -> None:
    with pytest.raises(TypeError, match="TrustedEvaluationInput"):
        evaluate_trusted_research({})


@pytest.mark.controlled_evidence("m532_replay")
def test_authoritative_offline_replay_entrypoint_accepts_validated_lineage() -> None:
    authority, trials, profile = _verified_historical_replay_fixture()
    trial = trials[0]
    configuration = canonical_hash("trusted-target-configuration")
    budget = ReplayBudget()
    rows = replay_prospective_policies(
        [trial],
        profile,
        ["always_batch"],
        experiment_id="trusted-target-experiment",
        configuration_fingerprint=configuration,
        record_content_sha256={
            trial.record_id: authority.observations[trial.batch.action_id].action.record_text_sha256
        },
        budget=budget,
    )
    manifest = _trusted_replay_manifest(rows, authority, profile, budget)
    trusted_execution = trusted_execution_from_manifest(
        rows,
        manifest,
        replay_authority=authority,
        replay_profile=profile,
        replay_budget=budget,
        workload_predicates={trial.workload_id: trial.predicate_ids},
    )
    assert trusted_execution.evidence_kind == "offline_replay"
    assert trusted_execution.rows[0]["record_id"] == trial.record_id


@pytest.mark.controlled_evidence("m532_replay")
def test_forged_self_consistent_replay_manifest_is_rejected() -> None:
    authority, trials, profile = _verified_historical_replay_fixture()
    trial = trials[0]
    configuration = canonical_hash("trusted-target-configuration")
    budget = ReplayBudget()
    rows = replay_prospective_policies(
        [trial],
        profile,
        ["always_batch"],
        experiment_id="trusted-target-experiment",
        configuration_fingerprint=configuration,
        record_content_sha256={
            trial.record_id: authority.observations[trial.batch.action_id].action.record_text_sha256
        },
        budget=budget,
    )
    forged = copy.deepcopy(rows)
    forged[0]["source_action_ids"] = ["attacker-invented-action"]
    forged[0]["source_evidence_fingerprint"] = canonical_hash(
        {
            "record_id": trial.record_id,
            "repetition": trial.repetition,
            "source_action_ids": forged[0]["source_action_ids"],
        }
    )
    manifest = _trusted_replay_manifest(
        forged, authority, profile, budget, actions=["attacker-invented-action"]
    )
    with pytest.raises(ValueError, match="exact policy-required source actions"):
        trusted_execution_from_manifest(
            forged,
            manifest,
            replay_authority=authority,
            replay_profile=profile,
            replay_budget=budget,
            workload_predicates={trial.workload_id: trial.predicate_ids},
        )


@pytest.mark.controlled_evidence("m532_replay")
@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("record_id", "invented-record"),
        ("workload_id", "wrong-workload"),
        ("expected_predicate_ids", ["wrong-predicate"]),
        ("repetition", 999),
        ("input_tokens", 999999),
        ("output_tokens", 999999),
        ("token_priced_cost_usd", 0.5),
    ],
)
def test_replay_rows_must_exactly_match_verified_source_observations(field, replacement) -> None:
    authority, trials, profile = _verified_historical_replay_fixture()
    trial = trials[0]
    configuration = canonical_hash("trusted-target-configuration")
    budget = ReplayBudget()
    rows = replay_prospective_policies(
        [trial],
        profile,
        ["always_batch"],
        experiment_id="trusted-target-experiment",
        configuration_fingerprint=configuration,
        record_content_sha256={
            trial.record_id: authority.observations[trial.batch.action_id].action.record_text_sha256
        },
        budget=budget,
    )
    rows[0][field] = replacement
    manifest = _trusted_replay_manifest(rows, authority, profile, budget)
    with pytest.raises(ValueError):
        trusted_execution_from_manifest(
            rows,
            manifest,
            replay_authority=authority,
            replay_profile=profile,
            replay_budget=budget,
            workload_predicates={trial.workload_id: trial.predicate_ids},
        )


@pytest.mark.controlled_evidence("m532_replay")
@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("record_id", "wrong-record"),
        ("workload_id", "wrong-workload"),
        ("physical_operator", "invalid-operator"),
        ("predicate_group", "wrong-predicate"),
        ("repetition", "999"),
    ],
)
def test_source_request_plan_metadata_must_match_authorized_universe(
    tmp_path, field, replacement
) -> None:
    session = tmp_path / "source-session"
    shutil.copytree(M532_SESSION, session)
    plan_path = session / "request_plan.csv"
    with plan_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fieldnames = list(rows[0])
    rows[0][field] = replacement
    with plan_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="request_plan.csv|request plan"):
        verify_replay_source_session(session)


@pytest.mark.controlled_evidence("m532_replay")
@pytest.mark.parametrize(
    "source_file",
    [
        "frozen_experiment_config.json",
        "authorized_action_universe.json",
        "execution_events.jsonl",
    ],
)
def test_frozen_source_artifact_tampering_is_rejected(tmp_path, source_file) -> None:
    session = tmp_path / "source-session"
    shutil.copytree(M532_SESSION, session)
    path = session / source_file
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="fingerprint|frozen authority"):
        verify_replay_source_session(session)


def test_arbitrary_authority_anchor_cannot_authorize_replay(tmp_path) -> None:
    fake_authority = tmp_path / "authority.json"
    fake_authority.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized replay authority"):
        verify_replay_source_session(M532_SESSION, authority_config=fake_authority)


@pytest.mark.controlled_evidence("m532_replay")
def test_verified_replay_authority_is_immutable_and_profile_tampering_is_rejected() -> None:
    authority, trials, profile = _verified_historical_replay_fixture()
    with pytest.raises(TypeError):
        authority.observations["invented"] = authority.observations[trials[0].batch.action_id]

    trial = trials[0]
    configuration = canonical_hash("trusted-target-configuration")
    budget = ReplayBudget()
    rows = replay_prospective_policies(
        [trial],
        profile,
        ["always_batch"],
        experiment_id="trusted-target-experiment",
        configuration_fingerprint=configuration,
        record_content_sha256={
            trial.record_id: authority.observations[trial.batch.action_id].action.record_text_sha256
        },
        budget=budget,
    )
    manifest = _trusted_replay_manifest(rows, authority, profile, budget)
    changed_costs = dict(profile.predicted_costs)
    first_key = next(iter(changed_costs))
    changed_costs[first_key] *= 100
    tampered_profile = replace(profile, predicted_costs=changed_costs)
    with pytest.raises(ValueError, match="profile fingerprint"):
        trusted_execution_from_manifest(
            rows,
            manifest,
            replay_authority=authority,
            replay_profile=tampered_profile,
            replay_budget=budget,
            workload_predicates={trial.workload_id: trial.predicate_ids},
        )


@pytest.mark.controlled_evidence("m532_replay")
def test_replay_authority_verification_is_deterministic() -> None:
    first, _, _ = _verified_historical_replay_fixture()
    second = verify_replay_source_session(M532_SESSION)
    assert first.source_session_identity == second.source_session_identity
    assert {
        action_id: observation.observation_fingerprint
        for action_id, observation in first.observations.items()
    } == {
        action_id: observation.observation_fingerprint
        for action_id, observation in second.observations.items()
    }


def test_paired_comparison_aggregates_repetitions_at_record_level() -> None:
    rows = []
    for repetition in (1, 2, 3):
        rows.extend(
            [
                _row("r", "always_batch", False, repetition=repetition),
                _row("r", "fixed_margin_0_05", True, repetition=repetition),
            ]
        )
    result = paired_policy_comparison(
        rows,
        {"r": {"p1": HumanJudgment.TRUE}},
        "always_batch",
        "fixed_margin_0_05",
        cohort="representative_evaluation",
        workload_predicates=PREDICATES,
        iterations=20,
    )
    assert result["evaluable_record_pairs"] == 1
    assert result["mean_error_difference_right_minus_left"] == -1.0
    assert result["dependent_repetitions_aggregated_within_record"] is True


def test_randomized_comparison_requires_and_validates_frozen_assignment() -> None:
    rows = [
        _row("left", "always_batch", False),
        _row("right", "fixed_margin_0_05", True),
    ]
    missing = randomized_group_comparison(
        rows,
        {},
        "always_batch",
        "fixed_margin_0_05",
        cohort="representative_evaluation",
        assignment_manifest=None,
        workload_predicates=PREDICATES,
    )
    assert missing["status"] == "NOT_IDENTIFIABLE_NO_FROZEN_RANDOM_ASSIGNMENT"
    manifest = {
        "schema_version": "m5.3.4-randomized-assignment-v1",
        "assignment_seed": 7,
        "allocation_algorithm": "stratified_seeded_shuffle_round_robin_v1",
        "allowed_treatment_arms": ["always_batch", "fixed_margin_0_05"],
        "sampling_frame": [
            {
                "record_id": "left",
                "cohort": "representative_evaluation",
                "workload_id": "w",
            },
            {
                "record_id": "right",
                "cohort": "representative_evaluation",
                "workload_id": "w",
            },
        ],
    }
    computed = _recompute_randomized_assignments(
        manifest["sampling_frame"], tuple(manifest["allowed_treatment_arms"]), 7
    )
    manifest["assignments"] = [
        {
            "record_id": record,
            "policy_id": policy,
            "cohort": cohort,
            "workload_id": workload,
        }
        for record, policy, cohort, workload in computed
    ]
    rows = [
        _row(
            assignment["record_id"],
            assignment["policy_id"],
            assignment["record_id"] == "right",
        )
        for assignment in manifest["assignments"]
    ]
    manifest["assignment_fingerprint"] = canonical_hash(manifest)
    result = randomized_group_comparison(
        rows,
        {
            "left": {"p1": HumanJudgment.TRUE},
            "right": {"p1": HumanJudgment.TRUE},
        },
        "always_batch",
        "fixed_margin_0_05",
        cohort="representative_evaluation",
        assignment_manifest=manifest,
        workload_predicates=PREDICATES,
    )
    assert result["status"] == "DESCRIPTIVE_RANDOMIZED_GROUP_COMPARISON"
    tampered = copy.deepcopy(manifest)
    tampered["assignments"][0]["policy_id"] = "fixed_margin_0_05"
    with pytest.raises(ValueError, match="fingerprint"):
        randomized_group_comparison(
            rows,
            {},
            "always_batch",
            "fixed_margin_0_05",
            cohort="representative_evaluation",
            assignment_manifest=tampered,
            workload_predicates=PREDICATES,
        )


def _verified_log_for_record(record: dict):
    event_path = Path(tempfile.mkdtemp(prefix="m534-test-log-")) / "events.jsonl"
    entries = [
        ("session_created", {"session_id": record["session_id"]}),
        ("provider_response_persisted", {"response": record["response_record"]}),
        ("receipt_persisted", {"receipt": record["receipt"]}),
    ]
    previous = "GENESIS"
    events = []
    for sequence, (event_type, payload) in enumerate(entries):
        event = SessionEvent(
            sequence=sequence,
            timestamp=f"2026-11-24T12:00:0{sequence}+00:00",
            event_type=event_type,
            payload=payload,
            previous_event_hash=previous,
            event_hash=_event_hash(sequence, event_type, payload, previous),
        )
        events.append(event.model_dump_json())
        previous = event.event_hash
    event_path.write_text("\n".join(events) + "\n", encoding="utf-8")
    return verify_durable_event_log(event_path, expected_session_id=record["session_id"])


@cache
def _cached_provider_fixture(operator: str = "single"):
    # The committed, manifest-pinned M5.3.4 v3 draft plan: identical rows to
    # build_draft_experiment() without rebuilding them from historical sessions.
    config, plan = frozen_v3_draft_plan()
    action = next(row for row in plan if row["physical_operator"] == operator)
    predicates = tuple(action["predicate_ids"])
    probabilities = {predicate: 0.75 for predicate in predicates}
    single = action["physical_operator"] == "single"
    raw = {"fixture": True}
    payload = {
        "action_id": action["action_id"],
        "model": config["model"],
        "group_probability": 0.75 if single else None,
        "predicate_probabilities": {} if single else probabilities,
        "input_tokens": 100,
        "output_tokens": 10,
        "attempts": 1,
        "retries": 0,
        "raw_provider_response": raw,
    }
    identity = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    response = ProviderResponseRecord(
        action_id=action["action_id"],
        response_identity=identity,
        resolved_model=config["model"],
        group_probability=0.75 if single else None,
        predicate_probabilities={} if single else probabilities,
        input_tokens=100,
        output_tokens=10,
        http_attempts=1,
        retries=0,
        latency_seconds=0.1,
        raw_provider_response=raw,
    )
    receipt = AcquisitionReceipt(
        action_id=action["action_id"],
        request_identity=action["action_id"],
        response_identity=identity,
        workload_id=action["workload_id"],
        record_id=action["record_id"],
        measurement_type=action["role"],
        track=action["track"],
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
        "action_id": action["action_id"],
        "status": "COMPLETE",
        "experiment_id": config["experiment_id"],
        "configuration_fingerprint": config["configuration_fingerprint"],
        "session_id": "session",
        "event_chain_verified": True,
        "provider_response_event_hash": canonical_hash("provider-event"),
        "receipt_event_hash": canonical_hash("receipt-event"),
        "record_id": action["record_id"],
        "workload_id": action["workload_id"],
        "physical_operator": action["physical_operator"],
        "prompt_identity_sha256": action["prompt_identity_sha256"],
        "response_record": response.model_dump(mode="json"),
        "receipt": receipt.model_dump(mode="json"),
    }
    kwargs = {
        "expected_model": config["model"],
        "expected_experiment_id": config["experiment_id"],
        "expected_configuration_fingerprint": config["configuration_fingerprint"],
        "expected_session_id": "session",
        "maximum_physical_requests": 1,
        "maximum_http_attempts": 3,
        "hard_cost_limit_usd": 0.001,
    }
    kwargs["durable_event_log"] = _verified_log_for_record(record)
    return record, action, kwargs


def _valid_provider_fixture(operator: str = "single"):
    return copy.deepcopy(_cached_provider_fixture(operator))


def _rehash_response(record: dict) -> None:
    response = record["response_record"]
    payload = {
        "action_id": response["action_id"],
        "model": response["resolved_model"],
        "group_probability": response["group_probability"],
        "predicate_probabilities": response["predicate_probabilities"],
        "input_tokens": response["input_tokens"],
        "output_tokens": response["output_tokens"],
        "attempts": response["http_attempts"],
        "retries": response["retries"],
        "raw_provider_response": response["raw_provider_response"],
    }
    identity = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    response["response_identity"] = identity
    record["receipt"]["response_identity"] = identity


def test_valid_provider_evidence_is_complete_valid() -> None:
    record, action, kwargs = _valid_provider_fixture()
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] == "COMPLETE_VALID"


def test_valid_multi_decision_provider_evidence_is_complete_valid() -> None:
    record, action, kwargs = _valid_provider_fixture("multi_decision")
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] == "COMPLETE_VALID"


def test_response_and_receipt_probability_must_match() -> None:
    record, action, kwargs = _valid_provider_fixture()
    record["response_record"]["group_probability"] = 0.74
    _rehash_response(record)
    kwargs["durable_event_log"] = _verified_log_for_record(record)
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] == "INVALID_EVIDENCE"
    assert "provider response and receipt probability differ" in " ".join(
        result["action_results"][0]["reasons"]
    )


def test_multi_response_rejects_missing_extra_and_invalid_probabilities() -> None:
    for mutation in ("missing", "extra", "invalid"):
        record, action, kwargs = _valid_provider_fixture("multi_decision")
        probabilities = record["response_record"]["predicate_probabilities"]
        if mutation == "missing":
            probabilities.pop(next(iter(probabilities)))
        elif mutation == "extra":
            probabilities["unexpected"] = 0.5
        else:
            probabilities[next(iter(probabilities))] = 2.0
        _rehash_response(record)
        kwargs["durable_event_log"] = _verified_log_for_record(record)
        result = validate_execution_records([record], [action], **kwargs)
        assert result["status"] == "INVALID_EVIDENCE"


def test_decision_must_match_frozen_threshold() -> None:
    record, action, kwargs = _valid_provider_fixture()
    predicate = action["predicate_ids"][0]
    record["receipt"]["decisions"][predicate] = False
    kwargs["durable_event_log"] = _verified_log_for_record(record)
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] == "INVALID_EVIDENCE"
    assert "decision does not match threshold" in " ".join(result["action_results"][0]["reasons"])


def test_caller_verified_boolean_cannot_replace_durable_event_log() -> None:
    record, action, kwargs = _valid_provider_fixture()
    kwargs.pop("durable_event_log")
    assert record["event_chain_verified"] is True
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] == "NOT_VERIFIABLE"


def test_trusted_provider_validation_cannot_be_fabricated_from_report_dict() -> None:
    record, action, kwargs = _valid_provider_fixture()
    report = validate_execution_records([record], [action], **kwargs)
    row = _row("r", "always_batch", True)
    row["configuration_fingerprint"] = kwargs["expected_configuration_fingerprint"]
    manifest = {
        "schema_version": "m5.3.4-trusted-execution-manifest-v4",
        "research_evidence": True,
        "synthetic": False,
        "execution_rows_fingerprint": canonical_hash([row]),
        "experiment_id": "experiment",
        "configuration_fingerprint": kwargs["expected_configuration_fingerprint"],
        "evidence_kind": "provider",
        "provider_validation_fingerprint": report["validation_fingerprint"],
    }
    manifest["manifest_fingerprint"] = canonical_hash(manifest)
    with pytest.raises(ValueError, match="durable execution validation"):
        trusted_execution_from_manifest(
            [row], manifest, provider_validation=report, workload_predicates=PREDICATES
        )
    trusted = trusted_provider_validation_from_evidence([record], [action], **kwargs)
    assert trusted.report["status"] == "COMPLETE_VALID"


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        (lambda record: record.update(prompt_identity_sha256="a" * 64), "INVALID_EVIDENCE"),
        (lambda record: record.update(physical_operator="wrong"), "INVALID_EVIDENCE"),
        (
            lambda record: record["response_record"].update(resolved_model="wrong"),
            "INVALID_EVIDENCE",
        ),
        (lambda record: record["response_record"].update(response_identity=""), "INVALID_EVIDENCE"),
        (lambda record: record["receipt"].update(http_attempts=0), "INVALID_EVIDENCE"),
        (
            lambda record: record["response_record"].update(raw_provider_response=None),
            "INVALID_EVIDENCE",
        ),
        (lambda record: record["receipt"]["decisions"].clear(), "INVALID_EVIDENCE"),
        (lambda record: record["response_record"].update(input_tokens=None), "INVALID_EVIDENCE"),
        (
            lambda record: record["receipt"].update(token_priced_cost_usd=0.1),
            "BUDGET_EXCEEDED",
        ),
        (lambda record: record["receipt"].pop("probabilities"), "INVALID_EVIDENCE"),
        (lambda record: record["response_record"].update(output_tokens=999), "INVALID_EVIDENCE"),
        (lambda record: record["response_record"].update(retries=1), "INVALID_EVIDENCE"),
    ],
)
def test_provider_evidence_tampering_fails(mutation, expected) -> None:
    record, action, kwargs = _valid_provider_fixture()
    mutation(record)
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] == expected


def test_duplicate_unknown_and_global_attempt_violation_fail() -> None:
    record, action, kwargs = _valid_provider_fixture()
    duplicate = validate_execution_records([record, record], [action], **kwargs)
    assert duplicate["status"] == "INVALID_EVIDENCE"
    unknown = copy.deepcopy(record)
    unknown["action_id"] = "unknown"
    result = validate_execution_records([unknown], [action], **kwargs)
    assert result["status"] == "INVALID_EVIDENCE"
    kwargs["hard_cost_limit_usd"] = 0.0000001
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] == "BUDGET_EXCEEDED"


def test_validly_hashed_missing_raw_response_is_not_verifiable() -> None:
    record, action, kwargs = _valid_provider_fixture()
    record["response_record"]["raw_provider_response"] = None
    _rehash_response(record)
    kwargs.pop("durable_event_log")
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] == "NOT_VERIFIABLE"


def test_excessive_action_attempts_and_global_attempt_limit_fail() -> None:
    record, action, kwargs = _valid_provider_fixture()
    record["response_record"].update(http_attempts=4, retries=3)
    record["receipt"].update(http_attempts=4, retries=3)
    _rehash_response(record)
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] in {"BUDGET_EXCEEDED", "INVALID_EVIDENCE"}

    record, action, kwargs = _valid_provider_fixture()
    record["response_record"].update(http_attempts=2, retries=1)
    record["receipt"].update(http_attempts=2, retries=1)
    _rehash_response(record)
    kwargs["maximum_http_attempts"] = 1
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] == "BUDGET_EXCEEDED"


def test_ambiguous_dispatch_remains_visible_and_charged() -> None:
    valid, action, kwargs = _valid_provider_fixture()
    record = {
        "action_id": valid["action_id"],
        "status": "AMBIGUOUS",
        "experiment_id": kwargs["expected_experiment_id"],
        "configuration_fingerprint": kwargs["expected_configuration_fingerprint"],
        "session_id": kwargs["expected_session_id"],
        "record_id": action["record_id"],
        "workload_id": action["workload_id"],
        "http_attempts": 1,
        "input_tokens": 10,
        "output_tokens": 1,
        "token_priced_cost_usd": 0.000001,
        "reserved_cost_usd": action["maximum_reserved_cost_usd"],
    }
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] == "AMBIGUOUS"
    assert result["totals"]["http_attempts"] == 1


def test_failed_and_partial_dispatches_preserve_known_and_unknown_billing() -> None:
    valid, action, kwargs = _valid_provider_fixture()
    base = {
        "action_id": valid["action_id"],
        "experiment_id": kwargs["expected_experiment_id"],
        "configuration_fingerprint": kwargs["expected_configuration_fingerprint"],
        "session_id": kwargs["expected_session_id"],
        "record_id": action["record_id"],
        "workload_id": action["workload_id"],
        "http_attempts": 1,
        "input_tokens": 10,
        "output_tokens": 1,
        "reserved_cost_usd": action["maximum_reserved_cost_usd"],
    }
    failed = {**base, "status": "FAILED", "token_priced_cost_usd": 0.000001}
    known = validate_execution_records([failed], [action], **kwargs)
    assert known["status"] == "FAILED"
    assert known["totals"]["known_cost_usd"] == pytest.approx(0.000001)
    partial = {**base, "status": "PARTIAL", "token_priced_cost_usd": None}
    unknown = validate_execution_records([partial], [action], **kwargs)
    assert unknown["status"] == "BUDGET_EXCEEDED"
    assert unknown["totals"]["unknown_cost_actions"] == 1
    assert "hard dollar compliance is unknown" in unknown["global_budget_reasons"][0]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("http_attempts", 1.5),
        ("http_attempts", True),
        ("input_tokens", -1),
        ("token_priced_cost_usd", float("nan")),
        ("token_priced_cost_usd", float("inf")),
    ],
)
def test_failed_dispatch_rejects_invalid_numeric_accounting(field, value) -> None:
    valid, action, kwargs = _valid_provider_fixture()
    record = {
        "action_id": valid["action_id"],
        "status": "FAILED",
        "experiment_id": kwargs["expected_experiment_id"],
        "configuration_fingerprint": kwargs["expected_configuration_fingerprint"],
        "session_id": kwargs["expected_session_id"],
        "record_id": action["record_id"],
        "workload_id": action["workload_id"],
        "http_attempts": 1,
        "input_tokens": 0,
        "output_tokens": 0,
        "token_priced_cost_usd": 0.0,
        "reserved_cost_usd": action["maximum_reserved_cost_usd"],
    }
    record[field] = value
    result = validate_execution_records([record], [action], **kwargs)
    assert result["status"] == "INVALID_EVIDENCE"
