from __future__ import annotations

import copy
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from semanticflow.optimizer.m54_rubric import (
    FOCUS_PREDICATES,
    V3_RUBRIC_PATH,
    V3_RUBRIC_SHA256,
    V4_RUBRIC_VERSION,
    CalibrationSubmissionError,
    RubricIntegrityError,
    build_calibration_items,
    build_v4_draft,
    calibration_agreement,
    calibration_template,
    load_v3_rubric,
    rubric_changes,
    validate_calibration_submission,
)
from semanticflow.optimizer.m54_sampling import (
    COHORT_CALIBRATION,
    COHORT_REPRESENTATIVE,
    HoldoutRecord,
)
from semanticflow.optimizer.m531_protocol import _predicate_instructions, file_hash
from semanticflow.optimizer.m532_protocol import ROOT

NOW = datetime(2026, 12, 6, tzinfo=UTC)


@pytest.fixture(scope="module")
def v3():
    return load_v3_rubric()


@pytest.fixture(scope="module")
def v4(v3):
    return build_v4_draft(v3)


def test_v3_rubric_is_pinned_and_unmodified(v3) -> None:
    before = copy.deepcopy(v3)
    build_v4_draft(v3)
    assert v3 == before
    assert file_hash(ROOT / V3_RUBRIC_PATH) == V3_RUBRIC_SHA256


def test_tampered_v3_rubric_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rubric.json"
    data = json.loads((ROOT / V3_RUBRIC_PATH).read_text("utf-8"))
    data["purpose"] = "edited"
    path.write_text(json.dumps(data), "utf-8")
    with pytest.raises(RubricIntegrityError):
        load_v3_rubric(path)


def test_v4_keeps_every_instruction_and_prompt(v3, v4) -> None:
    instructions = _predicate_instructions()
    for dataset, values in v4["datasets"].items():
        for predicate, spec in values["predicates"].items():
            assert (
                spec["instruction"]
                == v3["datasets"][dataset]["predicates"][predicate]["instruction"]
            )
            assert spec["instruction"] == instructions[dataset][predicate]
    changes = rubric_changes(v3, v4)
    assert changes["predicate_instruction_changes"] == []
    assert changes["model_prompt_identity_changed"] is False
    assert changes["query_semantics_changed"] is False
    assert set(changes["predicates_with_case_rules"]) == set(FOCUS_PREDICATES)


def test_v4_is_a_draft_that_changes_no_historical_label(v4) -> None:
    assert v4["schema_version"] == V4_RUBRIC_VERSION
    assert v4["status"] == "DRAFT_PENDING_CALIBRATION"
    assert v4["historical_labels_changed"] is False
    card = v4["datasets"]["banking77_queries"]["predicates"]["banking_card_related"]
    cases = {rule["case"]: rule["judgment"] for rule in card["v4_clarifications"]}
    assert any("fee" in case.lower() and judgment == "TRUE" for case, judgment in cases.items())
    assert any("not tied to a card" in case and j == "FALSE" for case, j in cases.items())
    assert all(example["source"] == "synthetic_v4" for example in card["boundary_examples"])


def _record(index: int, cohort: str = COHORT_CALIBRATION) -> HoldoutRecord:
    text = f"Is there a fee for a second card number {index}?"
    return HoldoutRecord(
        evaluation_id=f"m54eval_{index:024d}",
        record_id=f"banking77_queries:{index:024d}",
        dataset="banking77_queries",
        workload_id="m51_banking_card_unauthorized_refund",
        cohort=cohort,
        source_record_id=f"test:{index}",
        source_partition="test",
        source_path="x",
        source_sha256="0" * 64,
        exact_text_sha256=f"{index:064d}",
        normalized_text_sha256=f"{index:064d}",
        simhash64="0" * 16,
        rank_position=index,
        selection_rule="test",
        selection_score=0.0,
        primary_group=f"g{index}",
        secondary_group=None,
        text=text,
    )


@pytest.fixture(scope="module")
def items(v4):
    return build_calibration_items([_record(i) for i in range(6)], v4)


def test_calibration_items_only_from_calibration_cohort(v4, items) -> None:
    assert len(items) == 18  # 6 banking records x 3 predicates
    assert all(item.rubric_version == V4_RUBRIC_VERSION for item in items)
    with pytest.raises(ValueError, match="calibration cohort"):
        build_calibration_items([_record(1, COHORT_REPRESENTATIVE)], v4)


def _submission(items, reviewer="reviewer-a", judgment="TRUE", **override):
    rows = []
    for row in calibration_template(items):
        rows.append(
            {
                **row,
                "reviewer_id": reviewer,
                "submitted_at_utc": "2026-12-05T12:00:00Z",
                "judgment": judgment,
                "rationale": "The card is the subject of the question.",
                "state": "SUBMITTED",
                **override,
            }
        )
    return rows


def test_valid_submission_is_accepted(items) -> None:
    judgments = validate_calibration_submission(_submission(items), items, now=NOW)
    assert len(judgments) == 18 and {j.reviewer_id for j in judgments} == {"reviewer-a"}


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"rationale": " "}, "rationale missing"),
        ({"reviewer_id": "claude"}, "reserved"),
        ({"reviewer_id": ""}, "non-empty"),
        ({"state": "DRAFT"}, "SUBMITTED"),
        ({"submitted_at_utc": "2026-12-05T12:00:00"}, "UTC"),
        ({"submitted_at_utc": "2026-01-01T00:00:00Z"}, "calibration window"),
        ({"submitted_at_utc": "2027-01-01T00:00:00Z"}, "calibration window"),
        ({"judgment": "PROBABLY"}, "invalid judgment"),
        ({"item_fingerprint": "0" * 64}, "fingerprint"),
    ],
)
def test_invalid_submissions_are_rejected(items, override, message) -> None:
    with pytest.raises(CalibrationSubmissionError, match=message):
        validate_calibration_submission(_submission(items, **override), items, now=NOW)


def test_incomplete_or_mixed_submissions_are_rejected(items) -> None:
    rows = _submission(items)
    with pytest.raises(CalibrationSubmissionError, match="coverage"):
        validate_calibration_submission(rows[1:], items, now=NOW)
    rows[0] = {**rows[0], "reviewer_id": "reviewer-b"}
    with pytest.raises(CalibrationSubmissionError, match="exactly one reviewer"):
        validate_calibration_submission(rows, items, now=NOW)


def test_agreement_requires_two_genuine_reviewers(items) -> None:
    a = validate_calibration_submission(_submission(items, "reviewer-a"), items, now=NOW)
    with pytest.raises(CalibrationSubmissionError, match="two distinct reviewers"):
        calibration_agreement(a, a)


def test_agreement_gates_and_no_automatic_freeze(items) -> None:
    a = validate_calibration_submission(_submission(items, "reviewer-a"), items, now=NOW)
    b_rows = _submission(items, "reviewer-b")
    for index, row in enumerate(b_rows):
        if index % 2 == 0:
            row["judgment"] = "FALSE"
    b = validate_calibration_submission(b_rows, items, now=NOW)
    result = calibration_agreement(a, b)
    assert result["status"] == "REVISE_RUBRIC_AND_RECALIBRATE_ON_FRESH_RECORDS"
    assert result["rubric_frozen"] is False
    assert result["disagreements"]
    same = calibration_agreement(a, [replace(j, reviewer_id="reviewer-b") for j in a])
    assert same["raw_agreement"] == 1.0
    assert same["rubric_frozen"] is False
    # Single-category agreement leaves kappa undefined; gates fail closed.
    assert same["status"] == "REVISE_RUBRIC_AND_RECALIBRATE_ON_FRESH_RECORDS"


def test_window_is_relative_to_now(items) -> None:
    late = (NOW + timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    with pytest.raises(CalibrationSubmissionError):
        validate_calibration_submission(_submission(items, submitted_at_utc=late), items, now=NOW)
