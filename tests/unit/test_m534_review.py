from __future__ import annotations

import copy
import hashlib
import unicodedata
from dataclasses import replace
from datetime import UTC, datetime
from functools import cache

import pytest
from pydantic import ValidationError

from semanticflow.optimizer.m531_protocol import canonical_hash
from semanticflow.optimizer.m534_evaluation import approved_gold_labels
from semanticflow.optimizer.m534_review import (
    GOLD_LEDGER_SCHEMA_VERSION,
    ApprovalDecision,
    HumanJudgment,
    QueryTruth,
    ReviewState,
    ReviewSubmission,
    build_historical_review_items,
    build_review_template,
    derive_conjunctive_truth,
    freeze_gold_ledger,
    submission_fingerprint,
    validate_frozen_gold_ledger,
    validate_review_item,
    validate_submissions,
)
from tests.committed_evidence import frozen_v3_historical_review_items


@cache
def _item():
    # First item of the committed, manifest-pinned M5.3.4 v3 historical review sheet; identical to
    # build_historical_review_items()[0][0] (see test_historical_review_items_match_committed_v3).
    return frozen_v3_historical_review_items()[0]


@pytest.mark.controlled_evidence("m532_replay")
def test_historical_review_items_match_committed_v3() -> None:
    assert tuple(build_historical_review_items()[0]) == frozen_v3_historical_review_items()


def _submission(item, reviewer: str = "reviewer-a", judgment: str = "TRUE") -> dict:
    return {
        "review_item_id": item.review_item_id,
        "evidence_reference_sha256": item.evidence_reference_sha256,
        "reviewer_id": reviewer,
        "timestamp_utc": "2026-11-24T12:00:00Z",
        "protocol_version": item.rubric_version,
        "judgment": judgment,
        "rationale": "The fixture entails the predicate.",
        "evidence_reference": item.review_item_id,
        "state": "SUBMITTED",
        "adjudication_status": "PENDING",
    }


def _frozen_ledger():
    item = _item()
    submission = ReviewSubmission.model_validate(_submission(item))
    approval = ApprovalDecision(
        adjudication_id="adjudication-1",
        review_item_id=item.review_item_id,
        adjudicator_id="adjudicator",
        timestamp_utc=datetime(2026, 11, 24, 13, tzinfo=UTC),
        final_judgment=HumanJudgment.TRUE,
        rationale="Approved after review.",
        supporting_submission_ids=(submission_fingerprint(submission),),
    )
    return item, freeze_gold_ledger([submission], [approval], items=[item])


def _refingerprint(ledger: dict) -> None:
    payload = dict(ledger)
    payload.pop("ledger_fingerprint", None)
    ledger["ledger_fingerprint"] = canonical_hash(payload)


def test_blinded_review_template_has_no_model_outputs() -> None:
    row = build_review_template([_item()])[0]
    forbidden = {"batch", "separate", "score", "probability", "policy_result"}
    assert not forbidden.intersection(row)
    assert row["state"] == ReviewState.DRAFT


def test_review_item_binds_exact_visible_content_and_trusted_source() -> None:
    item = _item()
    validate_review_item(item)
    for changed in (
        item.original_content + " altered",
        item.original_content[:-1],
        item.original_content + " ",
        unicodedata.normalize("NFD", item.original_content + "é"),
    ):
        with pytest.raises(ValueError, match="content"):
            validate_review_item(replace(item, original_content=changed))


@pytest.mark.parametrize(
    "changes",
    [
        {"source_record_id": "sms_spam:000000000000000000000000"},
        {"dataset": "not_a_dataset"},
        {"predicate_id": "unknown_predicate"},
        {"rubric_version": "stale-rubric"},
        {"content_sha256": "0" * 64},
        {"review_item_id": "m534review_stale"},
    ],
)
def test_review_item_rejects_identity_and_fingerprint_tampering(changes) -> None:
    with pytest.raises(ValueError):
        validate_review_item(replace(_item(), **changes))


def test_forged_content_hash_and_refingerprinted_text_still_fail_source_check() -> None:
    item = _item()
    changed = item.original_content + "x"
    forged = replace(
        item,
        original_content=changed,
        content_sha256=hashlib.sha256(changed.encode("utf-8")).hexdigest(),
    )
    with pytest.raises(ValueError, match="trusted source"):
        validate_review_item(forged)


def test_correct_content_from_another_dataset_cannot_change_source_identity() -> None:
    items = frozen_v3_historical_review_items()
    original = _item()
    other = next(item for item in items if item.dataset != original.dataset)
    hybrid = replace(
        original,
        source_record_id=other.source_record_id,
        original_content=other.original_content,
        content_sha256=other.content_sha256,
    )
    with pytest.raises(ValueError, match="declared dataset"):
        validate_review_item(hybrid)


def test_submission_schema_rejects_missing_rationale_and_approval() -> None:
    item = _item()
    row = _submission(item)
    row["rationale"] = ""
    with pytest.raises(ValidationError):
        ReviewSubmission.model_validate(row)
    row = _submission(item)
    row["state"] = "APPROVED"
    with pytest.raises(ValidationError):
        ReviewSubmission.model_validate(row)


def test_duplicate_submission_conflict_and_provenance_are_validated() -> None:
    item = _item()
    with pytest.raises(ValueError, match="duplicate"):
        validate_submissions([_submission(item), _submission(item)], [item])
    bad = _submission(item)
    bad["evidence_reference_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="provenance"):
        validate_submissions([bad], [item])
    _, conflicts = validate_submissions(
        [_submission(item, "a", "TRUE"), _submission(item, "b", "FALSE")], [item]
    )
    assert conflicts == {item.review_item_id: ["FALSE", "TRUE"]}


@pytest.mark.parametrize(
    ("required", "judgments", "expected"),
    [
        (("a", "b"), {"a": HumanJudgment.TRUE, "b": HumanJudgment.TRUE}, QueryTruth.TRUE),
        (("a", "b"), {"a": HumanJudgment.TRUE}, QueryTruth.UNRESOLVED),
        (
            ("a", "b", "c"),
            {"a": HumanJudgment.TRUE, "b": HumanJudgment.TRUE},
            QueryTruth.UNRESOLVED,
        ),
        (("a", "b"), {"a": HumanJudgment.FALSE}, QueryTruth.FALSE),
        (
            ("a", "b"),
            {"a": HumanJudgment.TRUE, "b": HumanJudgment.AMBIGUOUS},
            QueryTruth.UNRESOLVED,
        ),
        (("a", "b"), {"a": HumanJudgment.FALSE, "b": HumanJudgment.AMBIGUOUS}, QueryTruth.FALSE),
        (("a", "b"), {}, QueryTruth.UNRESOLVED),
        (
            ("a", "b", "c"),
            {"a": HumanJudgment.TRUE, "b": HumanJudgment.TRUE, "c": HumanJudgment.TRUE},
            QueryTruth.TRUE,
        ),
    ],
)
def test_three_valued_conjunctive_truth(required, judgments, expected) -> None:
    assert derive_conjunctive_truth(required, judgments, query_operator="AND") == expected


def test_query_truth_rejects_schema_and_identity_errors() -> None:
    with pytest.raises(ValueError, match="unexpected"):
        derive_conjunctive_truth(("a",), {"other": HumanJudgment.TRUE}, query_operator="AND")
    with pytest.raises(ValueError, match="schema"):
        derive_conjunctive_truth(("a",), {}, query_operator="OR")
    with pytest.raises(ValueError, match="nonempty"):
        derive_conjunctive_truth((), {}, query_operator="AND")


def test_valid_frozen_ledger_requires_full_adjudication_chain() -> None:
    item, ledger = _frozen_ledger()
    assert ledger["schema_version"] == GOLD_LEDGER_SCHEMA_VERSION
    assert approved_gold_labels(ledger, [item]) == {
        item.source_record_id: {item.predicate_id: HumanJudgment.TRUE}
    }


def test_tampered_judgment_without_updated_fingerprint_fails() -> None:
    item, ledger = _frozen_ledger()
    ledger["labels"][0]["final_judgment"] = "FALSE"
    with pytest.raises(ValueError, match="fingerprint"):
        validate_frozen_gold_ledger(ledger, [item])


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda ledger: ledger.update(status="PENDING_HUMAN_ADJUDICATION"), "not frozen"),
        (lambda ledger: ledger.update(rubric_version="other"), "rubric"),
        (lambda ledger: ledger["adjudications"].clear(), "adjudication"),
        (lambda ledger: ledger["validated_submissions"].clear(), "submission"),
        (lambda ledger: ledger["labels"].append(copy.deepcopy(ledger["labels"][0])), "duplicate"),
    ],
)
def test_refingerprinted_but_invalid_ledgers_fail(mutation, match) -> None:
    item, ledger = _frozen_ledger()
    mutation(ledger)
    _refingerprint(ledger)
    with pytest.raises(ValueError, match=match):
        validate_frozen_gold_ledger(ledger, [item])


def test_unknown_item_and_unknown_reviewer_submission_fail() -> None:
    item, ledger = _frozen_ledger()
    ledger["labels"][0]["review_item_id"] = "unknown"
    _refingerprint(ledger)
    with pytest.raises(ValueError, match="unknown"):
        validate_frozen_gold_ledger(ledger, [item])
    _, ledger = _frozen_ledger()
    ledger["validated_submissions"][0]["reviewer_id"] = "unknown-reviewer"
    _refingerprint(ledger)
    with pytest.raises(ValueError, match="submission fingerprint"):
        validate_frozen_gold_ledger(ledger, [item])
