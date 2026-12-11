from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import shutil
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest

from semanticflow.optimizer.m534_evaluation import TrustedGoldLabels
from semanticflow.optimizer.m534_review import HumanJudgment, QueryTruth
from semanticflow.optimizer.m535_retrospective import (
    BASELINE_POLICY,
    HUMAN_REVIEW_CSV,
    JUDGMENT_COLUMN,
    LABEL_STATUS,
    M532_SOURCE,
    M533_SOURCE,
    M533_V2_OUTPUT,
    EvidenceIntegrityError,
    EvidenceJoinError,
    HumanReviewLabel,
    HumanReviewValidationError,
    MissingCounterfactualError,
    QueryObservation,
    ValidatedHumanReview,
    compute_results,
    derive_query_truths,
    join_m533_rows,
    label_coverage,
    load_frozen_review_source,
    load_m532_evidence,
    load_m533_evidence,
    m532_query_observations,
    paired_comparison,
    resolve_repo_path,
    summarize_policy,
    validate_human_review,
)

MODULE = Path("src/semanticflow/optimizer/m535_retrospective.py")


@cache
def frozen():
    return load_frozen_review_source()


@cache
def review() -> ValidatedHumanReview:
    return validate_human_review(HUMAN_REVIEW_CSV, frozen())


@cache
def m532():
    return load_m532_evidence()


@cache
def m533():
    return load_m533_evidence()


@cache
def joined():
    return tuple(join_m533_rows(m533().rows, m532().trials, review()))


def _sheet() -> tuple[list[str], list[dict[str, str]]]:
    text = resolve_repo_path(HUMAN_REVIEW_CSV).read_bytes().decode("utf-8")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    return list(reader.fieldnames or []), list(reader)


def _write_sheet(path: Path, header: list[str], rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _validate_rows(tmp_path: Path, rows: list[dict[str, str]], header: list[str] | None = None):
    original_header, _ = _sheet()
    path = _write_sheet(tmp_path / "sheet.csv", header or original_header, rows)
    return validate_human_review(path, frozen(), expected_sha256=None)


# ---------------------------------------------------------------------------
# Human review validation
# ---------------------------------------------------------------------------


def test_submitted_sheet_is_preserved_and_classified_unadjudicated() -> None:
    validated = review()
    raw = resolve_repo_path(HUMAN_REVIEW_CSV).read_bytes()
    assert validated.sha256 == hashlib.sha256(raw).hexdigest()
    assert validated.label_status == LABEL_STATUS == "HUMAN_REVIEWED_UNADJUDICATED"
    assert validated.items_fingerprint == frozen().items_fingerprint
    assert len(validated.labels) == 40
    counts = {
        value.value: sum(label.judgment == value for label in validated.labels)
        for value in (HumanJudgment.TRUE, HumanJudgment.FALSE, HumanJudgment.AMBIGUOUS)
    }
    assert counts == {"TRUE": 14, "FALSE": 19, "AMBIGUOUS": 7}
    assert len({label.record_id for label in validated.labels}) == 16
    assert all(label.label_status == LABEL_STATUS for label in validated.labels)


def test_pinned_hash_rejects_any_byte_change(tmp_path: Path) -> None:
    copy = tmp_path / "sheet.csv"
    copy.write_bytes(resolve_repo_path(HUMAN_REVIEW_CSV).read_bytes() + b"\r\n")
    with pytest.raises(HumanReviewValidationError, match="pinned SHA-256"):
        validate_human_review(copy, frozen())


def test_unchanged_rows_rewritten_still_validate_without_pin(tmp_path: Path) -> None:
    _, rows = _sheet()
    assert len(_validate_rows(tmp_path, rows).labels) == 40


def test_mismatched_review_identity_is_rejected(tmp_path: Path) -> None:
    _, rows = _sheet()
    rows[0]["review_item_id"] = "m534review_000000000000000000000000"
    with pytest.raises(HumanReviewValidationError, match="unknown review item"):
        _validate_rows(tmp_path, rows)


def test_tampered_review_content_is_rejected(tmp_path: Path) -> None:
    _, rows = _sheet()
    rows[3]["original_content"] = rows[3]["original_content"] + " (edited)"
    with pytest.raises(HumanReviewValidationError, match="differs from the frozen v3 sheet"):
        _validate_rows(tmp_path, rows)


def test_tampering_the_frozen_source_too_fails_trusted_content_check(tmp_path: Path) -> None:
    header, rows = _sheet()
    rows[3]["original_content"] = rows[3]["original_content"] + " (edited)"
    tampered_frozen = replace(
        frozen(),
        rows=tuple({key: row[key] for key in frozen().header} for row in rows),
    )
    path = _write_sheet(tmp_path / "sheet.csv", header, rows)
    with pytest.raises(HumanReviewValidationError, match="provenance failed"):
        validate_human_review(path, tampered_frozen, expected_sha256=None)


def test_duplicate_judgment_is_rejected(tmp_path: Path) -> None:
    _, rows = _sheet()
    with pytest.raises(HumanReviewValidationError, match="duplicate review item"):
        _validate_rows(tmp_path, [*rows, dict(rows[5])])


def test_missing_review_row_is_rejected(tmp_path: Path) -> None:
    _, rows = _sheet()
    with pytest.raises(HumanReviewValidationError, match="missing judgments for review items"):
        _validate_rows(tmp_path, rows[1:])


def test_blank_judgment_is_rejected(tmp_path: Path) -> None:
    _, rows = _sheet()
    rows[7][JUDGMENT_COLUMN] = ""
    with pytest.raises(HumanReviewValidationError, match="missing judgment for"):
        _validate_rows(tmp_path, rows)


@pytest.mark.parametrize("value", ["true", "YES", " TRUE", "TRUE ", "UNSURE", "APPROVED"])
def test_invalid_labels_are_rejected(tmp_path: Path, value: str) -> None:
    _, rows = _sheet()
    rows[2][JUDGMENT_COLUMN] = value
    with pytest.raises(HumanReviewValidationError, match="invalid judgment"):
        _validate_rows(tmp_path, rows)


def test_header_must_be_frozen_header_plus_judgment_column(tmp_path: Path) -> None:
    header, rows = _sheet()
    renamed = [*header[:-1], "My judgment"]
    renamed_rows = [
        {("My judgment" if key == JUDGMENT_COLUMN else key): value for key, value in row.items()}
        for row in rows
    ]
    with pytest.raises(HumanReviewValidationError, match="header"):
        _validate_rows(tmp_path, renamed_rows, renamed)


# ---------------------------------------------------------------------------
# Three-valued conjunction semantics
# ---------------------------------------------------------------------------


def _synthetic_review(judgments: dict[str, HumanJudgment]) -> ValidatedHumanReview:
    predicates = tuple(sorted(judgments))
    return ValidatedHumanReview(
        labels=tuple(
            HumanReviewLabel(
                review_item_id=f"item_{name}",
                record_id="dataset:record",
                dataset="dataset",
                workload_id="workload",
                predicate_id=name,
                query_predicate_ids=predicates,
                judgment=value,
            )
            for name, value in judgments.items()
        ),
        sha256="0" * 64,
        bytes=0,
        items_fingerprint="0" * 64,
    )


@pytest.mark.parametrize(
    ("judgments", "expected"),
    [
        ({"a": HumanJudgment.FALSE, "b": HumanJudgment.AMBIGUOUS}, QueryTruth.FALSE),
        ({"a": HumanJudgment.FALSE, "b": HumanJudgment.INSUFFICIENT_EVIDENCE}, QueryTruth.FALSE),
        ({"a": HumanJudgment.TRUE, "b": HumanJudgment.AMBIGUOUS}, QueryTruth.UNRESOLVED),
        ({"a": HumanJudgment.TRUE, "b": HumanJudgment.INVALID_ITEM}, QueryTruth.UNRESOLVED),
        ({"a": HumanJudgment.TRUE, "b": HumanJudgment.TRUE}, QueryTruth.TRUE),
        ({"a": HumanJudgment.TRUE, "b": HumanJudgment.FALSE}, QueryTruth.FALSE),
    ],
)
def test_false_dominant_three_valued_conjunction(
    judgments: dict[str, HumanJudgment], expected: QueryTruth
) -> None:
    assert derive_query_truths(_synthetic_review(judgments)) == {"dataset:record": expected}


@pytest.mark.controlled_evidence("m532_replay")
def test_real_labels_derive_expected_query_truth_and_coverage() -> None:
    truths = derive_query_truths(review())
    assert sum(truth == QueryTruth.TRUE for truth in truths.values()) == 2
    assert sum(truth == QueryTruth.FALSE for truth in truths.values()) == 9
    assert sum(truth == QueryTruth.UNRESOLVED for truth in truths.values()) == 5
    coverage = label_coverage(review(), truths, m533().partitions, joined())
    assert coverage["determinate_query_truth_records"] == 11
    assert coverage["inserted_into_approved_gold_ledger"] is False
    assert coverage["trusted_gold_labels_constructed"] is False
    for record_id in coverage["false_dominant_records_with_non_binary_co_predicates"]:
        assert truths[record_id] == QueryTruth.FALSE
    for record_id, predicates in coverage["unresolved_records_and_non_binary_predicates"].items():
        assert truths[record_id] == QueryTruth.UNRESOLVED
        assert predicates


@pytest.mark.controlled_evidence("m532_replay")
def test_ambiguous_query_outcomes_are_excluded_from_denominators_but_reported() -> None:
    results = compute_results(review(), m532().trials, joined())
    summary = {(row["source"], row["policy"]): row for row in results["policy_summary"]}
    batch = summary[(M532_SOURCE, BASELINE_POLICY)]
    assert batch["covered_records"] == 16
    assert batch["covered_observations"] == 48
    assert batch["scored_dependent_observations"] == 33
    assert batch["unresolved_observations_excluded"] == 15
    assert batch["observation_match_rate"] == batch["correct_observations"] / 33


# ---------------------------------------------------------------------------
# Evidence joins and counterfactual completeness
# ---------------------------------------------------------------------------


def _first_row(policy: str):
    return next(row for row in m533().rows if row.policy == policy)


def _with_replaced(original, changed):
    return [changed if row is original else row for row in m533().rows]


@pytest.mark.controlled_evidence("m532_replay")
@pytest.mark.parametrize(
    ("policy", "change", "message"),
    [
        ("always_batch", {"workload_id": "m51_sms_prize_urgency_contact"}, "workload"),
        ("fixed_margin_0_05", {"batch_query": None}, "batch decision differs"),
        ("always_batch", {"final_query": None}, "always_batch row"),
        ("always_separate", {"final_query": None}, "always_separate row"),
        ("stability_aware", {"record_id": "sms_spam:ffffffffffffffffffffffff"}, "no M5.3.2"),
        ("cost_risk_aware", {"policy": "oracle_policy"}, "unknown M5.3.3 policy"),
        ("stability_aware", {"selected_predicates": ("not_a_predicate",)}, "unknown predicates"),
    ],
)
def test_incorrect_policy_evidence_joins_are_rejected(
    policy: str, change: dict[str, object], message: str
) -> None:
    original = _first_row(policy)
    values = dict(change)
    for key in ("batch_query", "final_query"):
        if key in values and values[key] is None:
            values[key] = not getattr(original, key)
    rows = _with_replaced(original, replace(original, **values))
    with pytest.raises(EvidenceJoinError, match=message):
        join_m533_rows(rows, m532().trials, review())


@pytest.mark.controlled_evidence("m532_replay")
def test_duplicate_policy_observation_is_rejected() -> None:
    rows = [*m533().rows, m533().rows[0]]
    with pytest.raises(EvidenceJoinError, match="duplicate M5.3.3 policy observation"):
        join_m533_rows(rows, m532().trials, review())


@pytest.mark.controlled_evidence("m532_replay")
def test_missing_policy_counterfactual_is_rejected() -> None:
    target = _first_row("cost_risk_aware")
    rows = [row for row in m533().rows if row is not target]
    with pytest.raises(MissingCounterfactualError, match="lacks policies"):
        join_m533_rows(rows, m532().trials, review())


@pytest.mark.controlled_evidence("m532_replay")
def test_missing_repetition_is_rejected() -> None:
    record = m533().rows[0].record_id
    rows = [row for row in m533().rows if not (row.record_id == record and row.repetition == 3)]
    with pytest.raises(MissingCounterfactualError, match="lacks repetitions"):
        join_m533_rows(rows, m532().trials, review())


@pytest.mark.controlled_evidence("m532_replay")
def test_unsupported_counterfactual_row_is_rejected() -> None:
    original = _first_row("stability_aware")
    rows = _with_replaced(original, replace(original, unsupported_counterfactual=True))
    with pytest.raises(MissingCounterfactualError, match="unsupported counterfactual"):
        join_m533_rows(rows, m532().trials, review())


@pytest.mark.controlled_evidence("m532_replay")
def test_missing_m532_observation_is_rejected() -> None:
    trials = dict(m532().trials)
    record = review().labels[0].record_id
    del trials[(record, 2)]
    with pytest.raises(MissingCounterfactualError, match="lacks repetition 2"):
        m532_query_observations(review(), trials, derive_query_truths(review()))


@pytest.mark.controlled_evidence("m532_replay")
def test_native_replay_rejects_consistently_rehashed_frozen_rows(tmp_path: Path) -> None:
    source = resolve_repo_path(M533_V2_OUTPUT)
    copy = tmp_path / "offline_analysis_v2"
    shutil.copytree(source, copy)
    trial_path = copy / "primary_trial_results.csv"
    text = trial_path.read_text("utf-8")
    lines = text.splitlines(keepends=True)
    target = next(
        index
        for index, line in enumerate(lines)
        if ",fixed_margin_0_05," in line and ",False,False,False," in line
    )
    lines[target] = lines[target].replace(",False,False,False,", ",False,False,True,", 1)
    trial_path.write_text("".join(lines), "utf-8")
    manifest_path = copy / "artifact_integrity_manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["generated_artifact_hashes"]["primary_trial_results.csv"] = hashlib.sha256(
        trial_path.read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8")
    with pytest.raises(EvidenceIntegrityError, match="native M5.3.3 replay differs"):
        load_m533_evidence(copy, expected_manifest_sha256=None)


def test_unrehashed_frozen_rows_fail_manifest_check(tmp_path: Path) -> None:
    copy = tmp_path / "offline_analysis_v2"
    shutil.copytree(resolve_repo_path(M533_V2_OUTPUT), copy)
    with (copy / "primary_trial_results.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(EvidenceIntegrityError, match="differ from manifest"):
        load_m533_evidence(copy, expected_manifest_sha256=None)


# ---------------------------------------------------------------------------
# Paired arithmetic and dependent repetitions
# ---------------------------------------------------------------------------


def _observation(
    record: str,
    repetition: int,
    policy: str,
    decision: bool | None,
    truth: QueryTruth = QueryTruth.TRUE,
    cost: float = 1.0,
    requests: int = 1,
) -> QueryObservation:
    return QueryObservation(
        source="synthetic",
        record_id=record,
        dataset="dataset",
        workload_id="workload",
        diagnostic_group="group",
        repetition=repetition,
        policy=policy,
        human_query_truth=truth,
        model_query_decision=decision,
        physical_requests=requests,
        input_tokens=10,
        output_tokens=1,
        token_priced_cost_usd=cost,
    )


def test_paired_comparison_arithmetic() -> None:
    rows = [
        # record a: left wrong twice, right fixes one and keeps one error.
        _observation("a", 1, "left", False),
        _observation("a", 2, "left", False),
        _observation("a", 3, "left", True),
        _observation("a", 1, "right", True, cost=2.0, requests=2),
        _observation("a", 2, "right", False, cost=2.0, requests=2),
        _observation("a", 3, "right", True, cost=2.0, requests=2),
        # record b: right introduces an error on one repetition.
        _observation("b", 1, "left", False, QueryTruth.FALSE),
        _observation("b", 2, "left", False, QueryTruth.FALSE),
        _observation("b", 3, "left", False, QueryTruth.FALSE),
        _observation("b", 1, "right", True, QueryTruth.FALSE, cost=2.0, requests=2),
        _observation("b", 2, "right", False, QueryTruth.FALSE, cost=2.0, requests=2),
        _observation("b", 3, "right", False, QueryTruth.FALSE, cost=2.0, requests=2),
        # record c: unresolved truth, excluded from scoring but retained in pairing.
        _observation("c", 1, "left", True, QueryTruth.UNRESOLVED),
        _observation("c", 1, "right", False, QueryTruth.UNRESOLVED),
    ]
    result = paired_comparison(rows, "synthetic", "left", "right")
    assert result["paired_independent_records"] == 2
    assert result["paired_dependent_observations"] == 6
    assert result["unresolved_paired_observations_excluded"] == 1
    assert result["both_correct"] == 3
    assert result["left_only_correct"] == 1
    assert result["right_only_correct"] == 1
    assert result["both_incorrect"] == 1
    assert result["left_errors_corrected_by_right"] == 1
    assert result["new_errors_introduced_by_right"] == 1
    assert result["net_correct_observation_change"] == 0
    assert result["records_right_better"] == 1
    assert result["records_left_better"] == 1
    assert result["records_tied"] == 0
    assert result["record_clustered_match_rate_difference"] == pytest.approx(0.0)
    assert result["mean_cost_change_usd"] == pytest.approx(1.0)
    assert result["cost_change_pct"] == pytest.approx(100.0)
    assert result["right_mean_physical_requests"] == 2


def test_unpaired_observations_are_rejected() -> None:
    rows = [_observation("a", 1, "left", True), _observation("a", 2, "right", True)]
    with pytest.raises(MissingCounterfactualError, match="not paired"):
        paired_comparison(rows, "synthetic", "left", "right")


def test_dependent_repetitions_are_aggregated_within_records() -> None:
    rows = [
        _observation("a", 1, "p", True),
        _observation("a", 2, "p", True),
        _observation("a", 3, "p", True),
        _observation("b", 1, "p", True),
        _observation("b", 2, "p", False),
        _observation("b", 3, "p", False),
        _observation("c", 1, "p", True, QueryTruth.UNRESOLVED),
    ]
    (summary,) = summarize_policy(rows)
    assert summary["covered_records"] == 3
    assert summary["scored_records"] == 2
    assert summary["scored_dependent_observations"] == 6
    assert summary["unresolved_observations_excluded"] == 1
    assert summary["observation_match_rate"] == pytest.approx(4 / 6)
    assert summary["record_clustered_match_rate"] == pytest.approx((1 + 1 / 3) / 2)
    assert summary["false_negative_observations"] == 2


# ---------------------------------------------------------------------------
# Real-data diagnostics and label-trust boundaries
# ---------------------------------------------------------------------------


@pytest.mark.controlled_evidence("m532_replay")
def test_real_evidence_reproduces_reported_diagnostics() -> None:
    results = compute_results(review(), m532().trials, joined())
    summary = {(row["source"], row["policy"]): row for row in results["policy_summary"]}
    for policy in ("always_batch", "always_separate"):
        row = summary[(M532_SOURCE, policy)]
        assert (row["correct_observations"], row["scored_dependent_observations"]) == (27, 33)
        assert row["scored_records"] == 11
    m533_batch = summary[(M533_SOURCE, BASELINE_POLICY)]
    assert m533_batch["covered_records"] == 10
    assert m533_batch["scored_records"] == 6
    selective = [
        row
        for row in results["paired_comparisons"]
        if row["source"] == M533_SOURCE and row["right_policy"] != "always_separate"
    ]
    assert len(selective) == 3
    assert all(row["net_correct_observation_change"] <= 0 for row in selective)
    m532_pair = next(row for row in results["paired_comparisons"] if row["source"] == M532_SOURCE)
    assert (
        m532_pair["both_correct"],
        m532_pair["left_only_correct"],
        m532_pair["right_only_correct"],
        m532_pair["both_incorrect"],
    ) == (26, 1, 1, 5)


@pytest.mark.controlled_evidence("m532_replay")
def test_evidence_provenance_is_bound_to_trusted_anchors() -> None:
    assert m532().provenance["session_artifact_integrity"]["matched"] == 9
    assert m532().provenance["loader_matches_durable_authority_for_all_trials"] is True
    assert m533().provenance["native_replay_matches_frozen_rows_exactly"] is True
    assert m533().provenance["generated_artifact_integrity"]["matched"] == 17
    assert (
        m533().provenance["source_session_identity"]
        == (m532().provenance["replay_loader_session_identity"])
    )
    assert frozen().pending_ledger_status == "PENDING_HUMAN_ADJUDICATION"
    assert frozen().pending_ledger_approved_items == 0


def test_unadjudicated_labels_never_become_trusted_gold() -> None:
    with pytest.raises(ValueError, match="ledger validation"):
        TrustedGoldLabels(
            labels=review().judgments_by_record(),
            ledger_fingerprint="0" * 64,
            review_items_fingerprint=review().items_fingerprint,
            rubric_version="m5.3.4-semantic-rubric-v3",
        )
    imported, referenced = _module_names()
    for forbidden in (
        "TrustedGoldLabels",
        "TrustedEvaluationInput",
        "freeze_gold_ledger",
        "trusted_gold_from_ledger",
        "approved_gold_labels",
        "evaluate_trusted_research",
        "_TRUST_TOKEN",
        "ApprovalDecision",
        "ReviewSubmission",
    ):
        assert forbidden not in imported
        assert forbidden not in referenced


def _module_names() -> tuple[set[str], set[str]]:
    tree = ast.parse(resolve_repo_path(MODULE).read_text("utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    referenced = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    referenced |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    return imported, referenced


def test_module_has_no_provider_dependencies() -> None:
    imported, referenced = _module_names()
    assert not any(
        name == "httpx" or name.startswith(("semanticflow.providers", "semanticflow.optimizer.m52"))
        for name in imported
    )
    for forbidden in ("LiveAcquisitionAdapter", "JevProvider", "getenv", "environ"):
        assert forbidden not in imported
        assert forbidden not in referenced
