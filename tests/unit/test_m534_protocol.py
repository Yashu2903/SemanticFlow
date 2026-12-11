from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from semanticflow.optimizer.m531_protocol import build_experiment, canonical_hash
from semanticflow.optimizer.m532_protocol import select_independent_targeted_candidates
from semanticflow.optimizer.m534_protocol import (
    BudgetExceededError,
    RequestBudgetController,
    _registry_entry,
    build_draft_experiment,
    build_overlap_audit,
    live_execution_disabled,
    prospective_policies,
)
from semanticflow.optimizer.m534_review import (
    build_historical_review_items,
    semantic_rubric,
    write_blinded_review_artifacts,
)


def test_representative_selection_is_disjoint_from_targeted_ranking() -> None:
    rows, _ = select_independent_targeted_candidates()
    representative = {
        row["record_id"] for row in rows if row["sampling_stratum"] == "representative_random"
    }
    targeted = {row["record_id"] for row in rows if row["sampling_stratum"] == "risk_targeted"}
    assert len(representative) == len(targeted) == 150
    assert representative.isdisjoint(targeted)
    assert all(row["selection_score"] == 0 for row in rows if row["record_id"] in representative)


@pytest.mark.controlled_evidence("m532_replay")
def test_frozen_draft_retains_scope_but_reports_registry_blocker() -> None:
    config, universe, plan, selected, overlap = build_draft_experiment()
    assert len(selected) == 300
    assert len(plan) == len(universe.actions) == 1100
    assert config["status"] == "DRAFT_NOT_AUTHORIZED"
    assert config["live_execution_enabled"] is False
    assert config["authorized_hard_cost_limit_usd"] is None
    assert all(row["authorization_status"] == "NOT_AUTHORIZED" for row in plan)
    assert overlap["source_partition_counts"] == {
        "development": 29,
        "evaluation": 190,
        "pilot": 24,
        "selection": 57,
    }
    assert overlap["confirmatory_independence_status"] == ("BLOCKED_INCOMPLETE_EXPOSURE_REGISTRIES")
    assert overlap["unavailable_registries"]
    assert {row["independence_state"] for row in overlap["per_record_eligibility"]} <= {
        "CONFIRMED_CONTAMINATED",
        "INDEPENDENCE_UNKNOWN",
        "INDEPENDENTLY_QUALIFIED",
    }


def test_unreadable_registry_cannot_masquerade_as_verified_empty(tmp_path: Path) -> None:
    registry = tmp_path / "invalid-utf8.txt"
    registry.write_bytes(b"\xff\xfe\xfa")
    result = _registry_entry("fixture", [registry])
    assert result["available"] is True
    assert result["readable"] is False
    assert result["parser_valid"] is False
    assert result["coverage_complete"] is False
    assert result["verified_empty"] is False
    assert result["parse_errors"]


def test_missing_registry_is_explicitly_unavailable(tmp_path: Path) -> None:
    result = _registry_entry("missing", [tmp_path / "not-present.jsonl"])
    assert result["available"] is False
    assert result["coverage_status"] == "INCOMPLETE_OR_UNAVAILABLE"
    assert result["missing_expected_files"]


def test_policy_registry_is_unchanged() -> None:
    policies = prospective_policies()
    assert [policy.policy_id for policy in policies] == [
        "always_batch",
        "always_separate",
        "fixed_margin_0_05",
        "fixed_margin_0_02",
        "cost_risk_aware",
    ]
    assert policies[2].verification_margin == 0.05
    assert policies[3].verification_margin == 0.02


def test_overlap_audit_rejects_known_historical_record() -> None:
    _, records, _, _ = build_experiment()
    record = records[0]
    audit = build_overlap_audit(
        [{"record_id": record.record_id, "text_sha256": record.text_sha256}]
    )
    assert audit["confirmatory_independence_status"] == "FAIL_CONFIRMED_OVERLAP"
    assert record.record_id in audit["exact_id_overlaps"]


def test_durable_request_attempt_and_cost_reservations() -> None:
    budget = RequestBudgetController(2, 6, 0.003)
    budget.reserve_action("a", physical_requests=1, maximum_attempts=3, reserved_cost_usd=0.001)
    with pytest.raises(ValueError, match="already"):
        budget.reserve_action("a", physical_requests=1, maximum_attempts=1, reserved_cost_usd=0.001)
    with pytest.raises(BudgetExceededError, match="attempt"):
        budget.reserve_action("b", physical_requests=1, maximum_attempts=4, reserved_cost_usd=0.001)
    with pytest.raises(BudgetExceededError, match="cost"):
        budget.reserve_action("b", physical_requests=1, maximum_attempts=3, reserved_cost_usd=0.003)
    budget.reconcile_action("a", actual_attempts=2, actual_cost_usd=0.0008, status="COMPLETE")
    restored = RequestBudgetController.restore(budget.snapshot())
    assert restored.attempts == 2
    assert restored.actual_cost_usd == 0.0008
    assert restored.resumable is True


def test_ambiguous_reconciliation_blocks_resume_and_overruns_fail() -> None:
    budget = RequestBudgetController(1, 3, 0.001)
    budget.reserve_action("a", physical_requests=1, maximum_attempts=3, reserved_cost_usd=0.001)
    with pytest.raises(BudgetExceededError, match="cost"):
        budget.reconcile_action("a", actual_attempts=1, actual_cost_usd=0.002, status="COMPLETE")
    assert budget.reservations["a"].status == "BUDGET_EXCEEDED"
    assert budget.reservations["a"].actual_cost_usd == 0.002
    assert budget.actual_cost_usd == 0.002
    assert budget.budget_exceeded_action_ids == {"a"}
    assert budget.resumable is False
    with pytest.raises(ValueError, match="terminal"):
        budget.reconcile_action("a", actual_attempts=1, actual_cost_usd=0.0005, status="AMBIGUOUS")


def _budget_state(controller: RequestBudgetController) -> dict:
    return controller.snapshot()


def _rehash_snapshot(snapshot: dict) -> dict:
    payload = dict(snapshot)
    payload.pop("snapshot_fingerprint", None)
    payload["snapshot_fingerprint"] = canonical_hash(payload)
    return payload


@pytest.mark.parametrize(
    ("physical_requests", "maximum_attempts"),
    [(1, 1), (2, 2), (2, 3)],
)
def test_request_attempt_reservation_invariant_accepts_valid_pairs(
    physical_requests, maximum_attempts
) -> None:
    budget = RequestBudgetController(3, 6, 0.003)
    budget.reserve_action(
        "a",
        physical_requests=physical_requests,
        maximum_attempts=maximum_attempts,
        reserved_cost_usd=0.001,
    )
    assert budget.reservations["a"].physical_requests == physical_requests
    assert budget.reservations["a"].maximum_attempts == maximum_attempts


@pytest.mark.parametrize(
    ("physical_requests", "maximum_attempts"),
    [(2, 1), (3, 2), (1, 0)],
)
def test_request_attempt_reservation_invariant_rejects_impossible_pairs_atomically(
    physical_requests, maximum_attempts
) -> None:
    budget = RequestBudgetController(3, 6, 0.003)
    before = _budget_state(budget)
    with pytest.raises(ValueError, match="maximum_attempts must be"):
        budget.reserve_action(
            "a",
            physical_requests=physical_requests,
            maximum_attempts=maximum_attempts,
            reserved_cost_usd=0.001,
        )
    assert _budget_state(budget) == before


def test_valid_retry_reservation_and_snapshot_restore_remain_supported() -> None:
    budget = RequestBudgetController(2, 3, 0.003)
    budget.reserve_action("a", physical_requests=2, maximum_attempts=3, reserved_cost_usd=0.001)
    restored = RequestBudgetController.restore(budget.snapshot())
    assert restored.reservations["a"].physical_requests == 2
    assert restored.reservations["a"].maximum_attempts == 3
    restored.reconcile_action(
        "a",
        actual_physical_requests=2,
        actual_attempts=3,
        actual_cost_usd=0.0008,
        status="COMPLETE",
    )
    assert restored.attempts == 3


def test_snapshot_restore_rejects_impossible_reserved_attempt_pair() -> None:
    budget = RequestBudgetController(2, 3, 0.003)
    budget.reserve_action("a", physical_requests=2, maximum_attempts=2, reserved_cost_usd=0.001)
    corrupted = budget.snapshot()
    corrupted["reservations"][0]["maximum_attempts"] = 1
    corrupted = _rehash_snapshot(corrupted)
    with pytest.raises(ValueError, match="maximum_attempts must be at least"):
        RequestBudgetController.restore(corrupted)


def test_reconciliation_rejects_fewer_attempts_than_physical_requests_atomically() -> None:
    budget = RequestBudgetController(2, 3, 0.003)
    budget.reserve_action("a", physical_requests=2, maximum_attempts=3, reserved_cost_usd=0.001)
    before = _budget_state(budget)
    with pytest.raises(BudgetExceededError, match="attempt"):
        budget.reconcile_action(
            "a",
            actual_physical_requests=2,
            actual_attempts=1,
            actual_cost_usd=0.0005,
            status="FAILED",
        )
    assert _budget_state(budget) == before


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("physical_requests", 1.5),
        ("physical_requests", True),
        ("physical_requests", -1),
        ("physical_requests", 0),
        ("maximum_attempts", 1.5),
        ("maximum_attempts", True),
        ("maximum_attempts", -1),
        ("maximum_attempts", 0),
        ("reserved_cost_usd", float("nan")),
        ("reserved_cost_usd", float("inf")),
        ("reserved_cost_usd", float("-inf")),
        ("reserved_cost_usd", -0.001),
        ("reserved_cost_usd", True),
    ],
)
def test_invalid_reservation_inputs_are_rejected_atomically(field, value) -> None:
    budget = RequestBudgetController(2, 6, 0.003)
    before = _budget_state(budget)
    arguments = {
        "physical_requests": 1,
        "maximum_attempts": 3,
        "reserved_cost_usd": 0.001,
    }
    arguments[field] = value
    with pytest.raises(ValueError):
        budget.reserve_action("a", **arguments)
    assert _budget_state(budget) == before


@pytest.mark.parametrize(
    "arguments",
    [
        (1.5, 3, 0.001),
        (True, 3, 0.001),
        (-1, 3, 0.001),
        (1, 1.5, 0.001),
        (1, True, 0.001),
        (1, -1, 0.001),
        (1, 3, float("nan")),
        (1, 3, float("inf")),
        (1, 3, float("-inf")),
        (1, 3, -0.001),
        (1, 3, True),
    ],
)
def test_invalid_constructor_limits_fail_immediately(arguments) -> None:
    with pytest.raises(ValueError):
        RequestBudgetController(*arguments)


def test_zero_hard_limits_are_valid_but_cannot_reserve_a_request() -> None:
    budget = RequestBudgetController(0, 0, 0)
    with pytest.raises(BudgetExceededError, match="request"):
        budget.reserve_action("a", physical_requests=1, maximum_attempts=1, reserved_cost_usd=0)
    assert budget.reservations == {}


def test_each_budget_ceiling_rejects_without_partial_mutation() -> None:
    request_budget = RequestBudgetController(1, 10, 1)
    request_budget.reserve_action("a", physical_requests=1, maximum_attempts=1, reserved_cost_usd=0)
    before = _budget_state(request_budget)
    with pytest.raises(BudgetExceededError, match="request"):
        request_budget.reserve_action(
            "b", physical_requests=1, maximum_attempts=1, reserved_cost_usd=0
        )
    assert _budget_state(request_budget) == before

    attempt_budget = RequestBudgetController(10, 1, 1)
    attempt_budget.reserve_action("a", physical_requests=1, maximum_attempts=1, reserved_cost_usd=0)
    before = _budget_state(attempt_budget)
    with pytest.raises(BudgetExceededError, match="attempt"):
        attempt_budget.reserve_action(
            "b", physical_requests=1, maximum_attempts=1, reserved_cost_usd=0
        )
    assert _budget_state(attempt_budget) == before

    cost_budget = RequestBudgetController(10, 10, 0.001)
    cost_budget.reserve_action(
        "a", physical_requests=1, maximum_attempts=1, reserved_cost_usd=0.001
    )
    before = _budget_state(cost_budget)
    with pytest.raises(BudgetExceededError, match="cost"):
        cost_budget.reserve_action(
            "b", physical_requests=1, maximum_attempts=1, reserved_cost_usd=0.000001
        )
    assert _budget_state(cost_budget) == before


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("actual_physical_requests", 1.5),
        ("actual_physical_requests", True),
        ("actual_physical_requests", 0),
        ("actual_physical_requests", -1),
        ("actual_attempts", 1.5),
        ("actual_attempts", True),
        ("actual_attempts", 0),
        ("actual_attempts", -1),
        ("actual_cost_usd", float("nan")),
        ("actual_cost_usd", float("inf")),
        ("actual_cost_usd", float("-inf")),
        ("actual_cost_usd", -0.001),
        ("actual_cost_usd", True),
        ("input_tokens", 1.5),
        ("input_tokens", True),
        ("input_tokens", -1),
        ("output_tokens", 1.5),
        ("output_tokens", True),
        ("output_tokens", -1),
    ],
)
def test_invalid_reconciliation_inputs_are_rejected_atomically(field, value) -> None:
    budget = RequestBudgetController(2, 6, 0.003)
    budget.reserve_action("a", physical_requests=1, maximum_attempts=3, reserved_cost_usd=0.001)
    before = _budget_state(budget)
    arguments = {
        "actual_physical_requests": 1,
        "actual_attempts": 1,
        "actual_cost_usd": 0.0005,
        "input_tokens": 10,
        "output_tokens": 2,
        "status": "COMPLETE",
    }
    arguments[field] = value
    with pytest.raises(ValueError):
        budget.reconcile_action("a", **arguments)
    assert _budget_state(budget) == before


def test_reconciliation_identity_and_count_failures_are_atomic() -> None:
    budget = RequestBudgetController(2, 6, 0.003)
    budget.reserve_action("a", physical_requests=1, maximum_attempts=2, reserved_cost_usd=0.001)
    before = _budget_state(budget)
    with pytest.raises(ValueError, match="without a reservation"):
        budget.reconcile_action("unknown", actual_attempts=1, actual_cost_usd=0, status="FAILED")
    assert _budget_state(budget) == before
    with pytest.raises(BudgetExceededError, match="physical"):
        budget.reconcile_action(
            "a",
            actual_physical_requests=2,
            actual_attempts=2,
            actual_cost_usd=0,
            status="FAILED",
        )
    assert _budget_state(budget) == before
    with pytest.raises(BudgetExceededError, match="attempt"):
        budget.reconcile_action("a", actual_attempts=3, actual_cost_usd=0, status="FAILED")
    assert _budget_state(budget) == before


def test_unknown_billing_and_failed_usage_are_preserved() -> None:
    unknown = RequestBudgetController(1, 3, 0.001)
    unknown.reserve_action("a", physical_requests=1, maximum_attempts=3, reserved_cost_usd=0.001)
    unknown.reconcile_action(
        "a",
        actual_attempts=2,
        actual_cost_usd=None,
        input_tokens=120,
        output_tokens=7,
        status="AMBIGUOUS",
    )
    assert unknown.reservations["a"].actual_cost_usd is None
    assert unknown.unknown_billing_action_ids == {"a"}
    assert unknown.ambiguous_action_ids == {"a"}
    assert unknown.resumable is False

    failed = RequestBudgetController(1, 3, 0.001)
    failed.reserve_action("a", physical_requests=1, maximum_attempts=3, reserved_cost_usd=0.001)
    failed.reconcile_action(
        "a",
        actual_attempts=2,
        actual_cost_usd=0.0004,
        input_tokens=100,
        output_tokens=3,
        status="FAILED",
    )
    reservation = failed.reservations["a"]
    assert reservation.status == "FAILED"
    assert reservation.actual_input_tokens == 100
    assert reservation.actual_output_tokens == 3
    assert reservation.actual_cost_usd == 0.0004
    with pytest.raises(ValueError, match="terminal"):
        failed.reconcile_action("a", actual_attempts=1, actual_cost_usd=0, status="FAILED")


def test_snapshot_restore_rejects_inconsistent_aggregates_and_migrates_v2() -> None:
    budget = RequestBudgetController(2, 6, 0.003)
    budget.reserve_action("a", physical_requests=1, maximum_attempts=3, reserved_cost_usd=0.001)
    budget.reconcile_action(
        "a", actual_attempts=2, actual_cost_usd=0.0005, input_tokens=10, status="COMPLETE"
    )
    snapshot = budget.snapshot()
    tampered = dict(snapshot)
    tampered["reserved_requests"] = 0
    tampered.pop("snapshot_fingerprint")
    tampered["snapshot_fingerprint"] = canonical_hash(tampered)
    with pytest.raises(ValueError, match="aggregate"):
        RequestBudgetController.restore(tampered)

    v2 = budget.snapshot()
    v2["schema_version"] = "m5.3.4-budget-controller-snapshot-v2"
    v2["reservations"] = [
        {
            key: value
            for key, value in row.items()
            if key
            not in {
                "actual_physical_requests",
                "actual_input_tokens",
                "actual_output_tokens",
            }
        }
        for row in v2["reservations"]
    ]
    v2.pop("unknown_billing_action_ids")
    v2.pop("budget_exceeded_action_ids")
    v2.pop("snapshot_fingerprint")
    v2["snapshot_fingerprint"] = canonical_hash(v2)
    restored = RequestBudgetController.restore(v2)
    assert restored.reservations["a"].actual_physical_requests == 1
    assert restored.attempts == 2


@pytest.mark.controlled_evidence("m532_replay")
def test_reviewer_distribution_excludes_restricted_provenance(tmp_path) -> None:
    item = build_historical_review_items()[0][0]
    write_blinded_review_artifacts(
        tmp_path / "review",
        [item],
        [
            {
                "review_item_id": item.review_item_id,
                "selection_reasons": ["model_disagreement"],
                "historical_action_ids": ["secret-action"],
            }
        ],
        rubric=semantic_rubric(),
    )
    public = tmp_path / "review/reviewer_distribution_package"
    public_text = "\n".join(path.read_text("utf-8") for path in public.rglob("*") if path.is_file())
    assert "secret-action" not in public_text
    assert "model_disagreement" not in public_text
    restricted = json.loads(
        (
            tmp_path
            / "review/restricted_research_audit_package/review_provenance_manifest_restricted.json"
        ).read_text("utf-8")
    )
    assert restricted[0]["historical_action_ids"] == ["secret-action"]


def test_live_execution_is_disabled_and_does_not_read_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JEV_API_KEY", "sentinel-do-not-read")
    before = dict(os.environ)
    with pytest.raises(PermissionError, match="disabled"):
        live_execution_disabled()
    assert os.environ["JEV_API_KEY"] == before["JEV_API_KEY"]
