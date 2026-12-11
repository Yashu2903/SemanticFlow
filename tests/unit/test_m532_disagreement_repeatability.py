from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from semanticflow.optimizer.m531_protocol import build_experiment, file_hash
from semanticflow.optimizer.m532_analysis import generate
from semanticflow.optimizer.m532_live import prepare_repeatability_dry_run, run_repeatability
from semanticflow.optimizer.m532_protocol import (
    M531_SESSION,
    HumanReviewDecision,
    build_repeatability_experiment,
    build_targeted_validation_experiment,
    compare_false_negative_policies,
    derive_human_classifications,
    disagreement_characteristics,
    historical_false_negatives,
    import_human_reviews,
    make_review_packages,
    reconstruct_disagreements,
    risk_score,
    select_independent_targeted_candidates,
    select_repeatability_sample,
    wilson_interval,
)


@pytest.fixture(scope="module")
def disagreements() -> list[dict[str, object]]:
    return reconstruct_disagreements()


@pytest.fixture(scope="module")
def repeatability() -> tuple[dict, tuple, object, list[dict]]:
    return build_repeatability_experiment()


@pytest.mark.controlled_evidence("m532_replay")
def test_exact_disagreement_reconstruction(disagreements: list[dict[str, object]]) -> None:
    assert len(disagreements) == 8
    assert sum(bool(row["complete_query_disagreement"]) for row in disagreements) == 2
    assert not any(row["batching_false_negative_relative_to_separate"] for row in disagreements)
    assert (
        sum(bool(row["batching_false_positive_relative_to_separate"]) for row in disagreements) == 2
    )


@pytest.mark.controlled_evidence("m532_replay")
def test_predicate_and_query_aggregation_are_reconstructed(
    disagreements: list[dict[str, object]],
) -> None:
    for row in disagreements:
        separate = row["separate_decisions"]
        batched = row["batched_decisions"]
        predicates = row["predicate_ids"]
        assert row["separate_query_positive"] == all(separate[p] for p in predicates)
        assert row["batched_query_positive"] == all(batched[p] for p in predicates)
        changed = [p for p in predicates if separate[p] != batched[p]]
        assert changed == row["disagreeing_predicates"]


@pytest.mark.controlled_evidence("m532_replay")
def test_all_disagreements_are_small_threshold_crossings(
    disagreements: list[dict[str, object]],
) -> None:
    rows = disagreement_characteristics(disagreements)
    assert len(rows) == 8
    assert all(row["all_disagreements_within_0_10_of_threshold"] for row in rows)


@pytest.mark.controlled_evidence("m532_replay")
def test_review_packages_are_complete_and_blind(
    disagreements: list[dict[str, object]],
) -> None:
    packages, templates, reveals = make_review_packages(disagreements)
    assert len(packages) == len(templates) == len(reveals) == 8
    for package in packages:
        assert package["original_text"]
        assert package["predicate_instructions"]
        assert package["operator_identity_included"] is False
        serialized = json.dumps(package)
        assert "full_persisted_requests" not in serialized
        assert "separate_probabilities" not in serialized
    assert all(reveal["full_persisted_requests"] for reveal in reveals)


def test_incomplete_completed_review_is_rejected() -> None:
    with pytest.raises(ValueError, match="reviewer identifier"):
        HumanReviewDecision(record_id="x", review_status="REVIEWED")


@pytest.mark.controlled_evidence("m532_replay")
def test_review_rejects_unknown_record(disagreements: list[dict[str, object]]) -> None:
    with pytest.raises(ValueError, match="outside"):
        import_human_reviews(
            [HumanReviewDecision(record_id="unknown").model_dump(mode="json")],
            disagreements,
        )


@pytest.mark.controlled_evidence("m532_replay")
def test_ambiguous_human_judgment_is_not_forced_to_operator_error(
    disagreements: list[dict[str, object]],
) -> None:
    row = disagreements[0]
    decision = HumanReviewDecision(
        reviewer_id="reviewer-1",
        record_id=str(row["record_id"]),
        predicate_judgments={predicate: "AMBIGUOUS" for predicate in row["predicate_ids"]},
        complete_query_judgment="AMBIGUOUS",
        explanation="The rubric admits both readings.",
        confidence="MEDIUM",
        rubric_sufficient=True,
        timestamp_utc="2026-11-24T12:00:00+00:00",
        review_status="REVIEWED",
    )
    derived = derive_human_classifications([decision.model_dump(mode="json")], disagreements)
    assert derived[0]["derived_classification"] == "both_acceptable_rubric_ambiguous"


@pytest.mark.controlled_evidence("m532_replay")
def test_human_classification_uses_judgment_not_separate_as_truth(
    disagreements: list[dict[str, object]],
) -> None:
    row = disagreements[0]
    judgments = {
        predicate: "TRUE" if row["separate_decisions"][predicate] else "FALSE"
        for predicate in row["predicate_ids"]
    }
    decision = HumanReviewDecision(
        reviewer_id="reviewer-1",
        record_id=str(row["record_id"]),
        predicate_judgments=judgments,
        complete_query_judgment="TRUE" if row["separate_query_positive"] else "FALSE",
        explanation="Independent semantic judgment recorded for the synthetic test.",
        confidence="HIGH",
        rubric_sufficient=True,
        timestamp_utc="2026-11-24T12:00:00+00:00",
        review_status="REVIEWED",
    )
    derived = derive_human_classifications([decision.model_dump(mode="json")], disagreements)
    assert derived[0]["derived_classification"] == "separate_correct_batch_incorrect"


@pytest.mark.controlled_evidence("m532_replay")
def test_repeatability_sample_is_unique_and_stratified() -> None:
    sample = select_repeatability_sample()
    assert len(sample) == len({row.record_id for row in sample}) == 32
    assert Counter(row.repeatability_group for row in sample) == {
        "observed_disagreement": 8,
        "near_threshold_agreement": 8,
        "high_confidence_agreement": 8,
        "complete_query_positive": 8,
    }


@pytest.mark.controlled_evidence("m532_replay")
def test_repeatability_plan_counts_and_exact_operator_pairing(repeatability: tuple) -> None:
    config, sample, universe, plan = repeatability
    assert len(sample) == 32
    assert len(plan) == len(universe.actions) == config["maximum_unique_requests"] == 357
    assert config["maximum_http_attempts"] == 1071
    assert config["maximum_retries_per_request"] == 2
    by_record_repetition = defaultdict(list)
    for row in plan:
        by_record_repetition[(row["record_id"], row["repetition"])].append(row)
    assert all(
        sum(row["role"] == "repeat_batch" for row in rows) == 1
        for rows in by_record_repetition.values()
    )


@pytest.mark.controlled_evidence("m532_replay")
def test_execution_order_is_counterbalanced(repeatability: tuple) -> None:
    _, _, _, plan = repeatability
    first_roles = defaultdict(set)
    for row in plan:
        if row["within_record_order"] == 0:
            first_roles[row["record_id"]].add(row["role"])
    assert all(roles == {"repeat_batch", "repeat_separate"} for roles in first_roles.values())


@pytest.mark.controlled_evidence("m532_replay")
def test_repeatability_fingerprints_are_deterministic(repeatability: tuple) -> None:
    config, _, universe, _ = repeatability
    second = build_repeatability_experiment()
    assert config["configuration_fingerprint"] == second[0]["configuration_fingerprint"]
    assert universe.universe_fingerprint == second[2].universe_fingerprint


@pytest.mark.controlled_evidence("m532_replay")
def test_cost_forecast_and_reservations_fit_hard_cap(repeatability: tuple) -> None:
    config, _, _, plan = repeatability
    assert config["forecast_token_priced_cost_usd"] < config["default_hard_cost_usd"]
    assert sum(row["maximum_reserved_cost_usd"] for row in plan) <= config["default_hard_cost_usd"]


@pytest.mark.controlled_evidence("m532_replay")
def test_dry_run_never_constructs_provider(tmp_path: Path) -> None:
    called = False

    def forbidden_provider() -> object:
        nonlocal called
        called = True
        raise AssertionError("provider must not initialize")

    result = run_repeatability(
        output=tmp_path,
        authorize_paid=False,
        provider_factory=forbidden_provider,
    )
    assert result["provider_requests_made"] == 0
    assert result["paid_provider_initialized"] is False
    assert not called
    assert not (tmp_path / "execution_events.jsonl").exists()


@pytest.mark.controlled_evidence("m532_replay")
def test_paid_scope_mismatch_fails_before_provider_initialization(tmp_path: Path) -> None:
    config, _, _, _ = build_repeatability_experiment()
    called = False

    def forbidden_provider() -> object:
        nonlocal called
        called = True
        return object()

    with pytest.raises(PermissionError, match="request limit"):
        run_repeatability(
            output=tmp_path,
            authorize_paid=True,
            provider_factory=forbidden_provider,
            hard_request_limit=config["maximum_unique_requests"] - 1,
        )
    with pytest.raises(PermissionError, match="attempt limit"):
        run_repeatability(
            output=tmp_path,
            authorize_paid=True,
            provider_factory=forbidden_provider,
            hard_attempt_limit=config["maximum_http_attempts"] - 1,
        )
    with pytest.raises(PermissionError, match="cost limit"):
        run_repeatability(
            output=tmp_path,
            authorize_paid=True,
            provider_factory=forbidden_provider,
            hard_cost_usd=config["default_hard_cost_usd"] + 0.000001,
        )
    assert not called


@pytest.mark.controlled_evidence("m532_replay")
def test_historical_false_negatives_are_unique_and_compatible() -> None:
    rows = historical_false_negatives()
    assert len(rows) == len({row["record_id"] for row in rows}) == 2
    assert {row["model"] for row in rows} == {"jev-1.14.0"}
    assert {row["threshold"] for row in rows} == {0.5}
    assert all(row["causal_predicates"] for row in rows)


def test_risk_score_uses_only_visible_screen_and_cost() -> None:
    assert risk_score(0.5, 0.001) > risk_score(0.1, 0.001)
    assert risk_score(0.5, 0.001) > risk_score(0.5, 0.002)


@pytest.mark.controlled_evidence("m532_replay")
def test_risk_policy_comparison_is_reproducible() -> None:
    first = compare_false_negative_policies()
    second = compare_false_negative_policies()
    assert first == second
    assert {row["policy"] for row in first} == {
        "uniform_random",
        "uncertainty",
        "positive_oriented",
        "weighted_hybrid",
        "false_negative_risk",
    }


def test_independent_candidates_exclude_all_m531_identities() -> None:
    rows, summary = select_independent_targeted_candidates()
    _, m531_records, _, _ = build_experiment()
    prior_ids = {record.record_id for record in m531_records}
    prior_hashes = {record.text_sha256 for record in m531_records}
    assert len(rows) == summary["selected_records"] == 300
    assert not ({row["record_id"] for row in rows} & prior_ids)
    assert not ({row["text_sha256"] for row in rows} & prior_hashes)
    assert Counter(row["sampling_stratum"] for row in rows) == {
        "representative_random": 150,
        "risk_targeted": 150,
    }


@pytest.mark.controlled_evidence("m532_replay")
def test_targeted_validation_scope_is_frozen_and_separates_tracks() -> None:
    config, universe, plan = build_targeted_validation_experiment()
    assert config["selected_records"] == 300
    assert config["maximum_unique_requests"] == len(universe.actions) == len(plan) == 1100
    assert config["maximum_http_attempts"] == 3300
    assert config["maximum_retries_per_request"] == 2
    tracks = defaultdict(set)
    for action in universe.actions:
        tracks[action.source_partition].add(action.track.value)
    assert tracks == {
        "representative_random": {"certification"},
        "risk_targeted": {"discovery"},
    }
    assert config["forecast_token_priced_cost_usd"] < config["proposed_hard_cost_usd"]


def test_zero_event_interval_does_not_claim_zero_risk() -> None:
    low, high = wilson_interval(0, 300)
    assert low == 0
    assert 0.01 < high < 0.02


@pytest.mark.controlled_evidence("m532_replay")
def test_dry_run_artifact_manifest_is_consistent(tmp_path: Path) -> None:
    result = prepare_repeatability_dry_run(tmp_path)
    manifest = json.loads((tmp_path / "artifact_integrity_manifest.json").read_text("utf-8"))
    assert manifest["configuration_fingerprint"] == result["configuration_fingerprint"]
    assert "request_plan.csv" in manifest["artifacts"]


@pytest.mark.controlled_evidence("m532_replay")
def test_offline_generation_preserves_historical_evidence(tmp_path: Path) -> None:
    source = M531_SESSION / "execution_events.jsonl"
    before = file_hash(source)
    result = generate(tmp_path / "results", tmp_path / "docs")
    assert file_hash(source) == before
    assert result["disagreement_records"] == 8
    assert result["human_reviews_completed"] == 0
    assert (tmp_path / "results" / "artifact_integrity_manifest.json").exists()
