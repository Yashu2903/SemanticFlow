from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime

import pytest

from semanticflow.optimizer import m54_calibration as calibration
from semanticflow.optimizer.m54_readiness import load_rubric
from semanticflow.optimizer.m54_rubric import CalibrationSubmissionError
from semanticflow.optimizer.m54_sampling import (
    COHORT_CALIBRATION,
    COHORT_REPRESENTATIVE,
    HoldoutRecord,
    exact_text_sha256,
)
from semanticflow.optimizer.m536_workbook import read_workbook

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
SUBMITTED = "2026-12-19T09:30:00Z"
WORKLOADS = {
    "m51_banking_card_unauthorized_refund": "banking77_queries",
    "m51_beauty_failure_usability": "amazon_all_beauty",
    "m51_sms_prize_urgency_contact": "sms_spam",
}


def _record(index: int, workload: str, text: str, cohort: str = COHORT_CALIBRATION):
    digest = exact_text_sha256(text)
    return HoldoutRecord(
        evaluation_id=f"synthetic_eval_{index:03d}",
        record_id=f"synthetic_record_{index:03d}",
        dataset=WORKLOADS[workload],
        workload_id=workload,
        cohort=cohort,
        source_record_id=str(index),
        source_partition="synthetic",
        source_path="synthetic",
        source_sha256="0" * 64,
        exact_text_sha256=digest,
        normalized_text_sha256=digest,
        simhash64="0" * 16,
        rank_position=index,
        selection_rule="seeded_sha256_rank_uniform",
        selection_score=0.0,
        primary_group=None,
        secondary_group=None,
        text=text,
    )


@pytest.fixture(scope="module")
def rubric():
    return load_rubric()


@pytest.fixture(scope="module")
def items(rubric):
    records = [
        _record(1, "m51_banking_card_unauthorized_refund", "My card was charged twice today."),
        _record(2, "m51_beauty_failure_usability", "The pump broke after one week & leaks."),
        _record(3, "m51_sms_prize_urgency_contact", "WIN a prize now!\r\nCall _x0041_ fast."),
    ]
    return calibration.build_variant_items(records, rubric)


@pytest.fixture(scope="module")
def blanks(items, rubric):
    return {
        slot: calibration.reviewer_workbook(calibration.VARIANT_CURRENT, slot, items, rubric)
        for slot in calibration.REVIEWER_SLOTS
    }


def _inline(reference: str, value: str) -> str:
    return (
        f'<c r="{reference}" s="3" t="inlineStr"><is><t xml:space="preserve">'
        f"{calibration.ooxml_text(value)}</t></is></c>"
    )


def _fill(
    blank: bytes,
    judgments: Mapping[int, str],
    *,
    rationale: str = "The text says so directly.",
    meta: Mapping[str, str] | None = None,
    raw_cells: Mapping[str, str] | None = None,
) -> bytes:
    meta = {
        "reviewer_id": "reviewer-ann",
        "submitted_at_utc": SUBMITTED,
        "independence_attestation": "I CONFIRM",
        **(meta or {}),
    }
    rows = {"reviewer_id": 10, "submitted_at_utc": 11, "independence_attestation": 12}
    output = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(blank)) as source, zipfile.ZipFile(output, "w") as target:
        for info in source.infolist():
            data = source.read(info).decode("utf-8") if info.filename.endswith(".xml") else None
            if info.filename == "xl/worksheets/sheet2.xml":
                for name, value in meta.items():
                    data = data.replace(
                        f'<c r="B{rows[name]}" s="3"/>', _inline(f"B{rows[name]}", value)
                    )
            if info.filename == "xl/worksheets/sheet3.xml":
                for row, value in judgments.items():
                    data = data.replace(f'<c r="H{row}" s="3"/>', _inline(f"H{row}", value))
                    data = data.replace(f'<c r="I{row}" s="3"/>', _inline(f"I{row}", rationale))
                for reference, cell in (raw_cells or {}).items():
                    data = re.sub(rf'<c r="{reference}"[^>]*?(/>|>.*?</c>)', cell, data, count=1)
            target.writestr(info, data.encode("utf-8") if data is not None else source.read(info))
    return output.getvalue()


def _all(items, value="TRUE") -> dict[int, str]:
    return {row: value for row in range(2, len(items) + 2)}


def _reference(blanks, slot="REVIEWER_1"):
    return calibration.read_package_reference(blanks[slot])


# --- XLSX writer ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["plain", "_x0041_", "_x0041_x0042_", "a\rb\r\nc", "tab\tand\x01ctrl", "<&>\"'", " lead "],
)
def test_ooxml_text_round_trips_through_the_reader(text) -> None:
    data = calibration.xlsx_bytes([calibration.SheetSpec("S", [["h"], [text]], [10])], title="t")
    assert read_workbook(io.BytesIO(data)).sheet("S").value(2, 0).text == text


def test_workbooks_are_deterministic_and_slot_specific(items, rubric, blanks) -> None:
    again = calibration.reviewer_workbook(calibration.VARIANT_CURRENT, "REVIEWER_1", items, rubric)
    assert again == blanks["REVIEWER_1"]
    assert blanks["REVIEWER_1"] != blanks["REVIEWER_2"]
    first, second = _reference(blanks), _reference(blanks, "REVIEWER_2")
    assert first.items == second.items
    assert first.fields["submission_identity"] != second.fields["submission_identity"]
    assert first.fields["package_id"] == second.fields["package_id"]


def test_workbook_preserves_item_identity_and_content(items, blanks) -> None:
    reference = _reference(blanks)
    assert list(reference.order) == [item.calibration_item_id for item in items]
    for item in items:
        values = reference.items[item.calibration_item_id]
        assert values["original_content"] == item.original_content
        assert exact_text_sha256(values["original_content"]) == values["content_sha256"]
        assert values["item_fingerprint"] == item.item_fingerprint


def test_blinding_check_passes_and_detects_leaks(items, blanks, monkeypatch, rubric) -> None:
    assert calibration.blinding_check(blanks["REVIEWER_1"], items)["passed"]
    monkeypatch.setattr(
        calibration, "_label_rows", lambda _: [["x"], ["always_separate prediction"]]
    )
    leaked = calibration.reviewer_workbook(calibration.VARIANT_CURRENT, "REVIEWER_1", items, rubric)
    check = calibration.blinding_check(leaked, items)
    assert not check["passed"] and "always_separate" in check["forbidden_terms_found"]
    prefilled = _fill(blanks["REVIEWER_1"], {2: "TRUE"})
    assert calibration.blinding_check(prefilled, items)["prefilled_judgments"] == 1


def test_calibration_items_refuse_other_cohorts(rubric) -> None:
    record = _record(9, "m51_sms_prize_urgency_contact", "Free entry now", COHORT_REPRESENTATIVE)
    with pytest.raises(ValueError, match="calibration cohort"):
        calibration.build_calibration_items([record], rubric)


# --- intake ---------------------------------------------------------------------


def test_complete_submission_is_accepted(items, blanks) -> None:
    filled = _fill(blanks["REVIEWER_1"], _all(items))
    result = calibration.validate_workbook_submission(filled, _reference(blanks), now=NOW)
    assert result.accepted, result.errors
    assert len(result.judgments) == len(items)
    assert result.reviewer_id == "reviewer-ann"
    assert result.summary()["items_accepted"] == len(items)


def test_excel_boolean_and_lowercase_judgments_are_normalized(items, blanks) -> None:
    judgments = _all(items, "false")
    judgments.pop(2)
    filled = _fill(
        blanks["REVIEWER_1"],
        judgments,
        raw_cells={
            "H2": '<c r="H2" s="3" t="b"><v>1</v></c>',
            "I2": _inline("I2", "Charged twice is a card payment."),
        },
    )
    result = calibration.validate_workbook_submission(filled, _reference(blanks), now=NOW)
    assert result.accepted, result.errors
    assert result.excel_boolean_judgments == 1
    assert result.judgments[0].judgment.value in {"TRUE", "FALSE"}


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"judgments": {2: "MAYBE"}}, "invalid judgment"),
        ({"rationale": "  "}, "rationale missing"),
        ({"meta": {"reviewer_id": "claude"}}, "reserved"),
        ({"meta": {"reviewer_id": "REVIEWER_1"}}, "own identifier"),
        ({"meta": {"submitted_at_utc": "2027-06-01T00:00:00Z"}}, "future"),
        ({"meta": {"submitted_at_utc": "2026-11-01T00:00:00Z"}}, "precedes"),
        ({"meta": {"submitted_at_utc": "2026-12-19 09:30"}}, "UTC"),
        ({"meta": {"independence_attestation": "yes"}}, "I CONFIRM"),
    ],
)
def test_invalid_submissions_are_rejected(items, blanks, mutation, message) -> None:
    judgments = _all(items)
    judgments.update(mutation.get("judgments", {}))
    filled = _fill(
        blanks["REVIEWER_1"],
        judgments,
        rationale=mutation.get("rationale", "Stated in the text."),
        meta=mutation.get("meta"),
    )
    result = calibration.validate_workbook_submission(filled, _reference(blanks), now=NOW)
    assert not result.accepted
    assert result.judgments == ()
    assert any(message in error for error in result.errors), result.errors


def test_missing_items_and_formulas_are_rejected(items, blanks) -> None:
    judgments = _all(items)
    judgments.pop(3)
    result = calibration.validate_workbook_submission(
        _fill(blanks["REVIEWER_1"], judgments), _reference(blanks), now=NOW
    )
    assert any("blank judgment" in error for error in result.errors)
    formula = _fill(
        blanks["REVIEWER_1"],
        _all(items),
        raw_cells={"H2": '<c r="H2" s="3" t="str"><f>"TRUE"</f><v>TRUE</v></c>'},
    )
    result = calibration.validate_workbook_submission(formula, _reference(blanks), now=NOW)
    assert any("formula" in error for error in result.errors)


def test_locked_cell_tampering_and_duplicates_are_rejected(items, blanks) -> None:
    tampered = _fill(
        blanks["REVIEWER_1"], _all(items), raw_cells={"G2": _inline("G2", "edited text")}
    )
    result = calibration.validate_workbook_submission(tampered, _reference(blanks), now=NOW)
    assert any("original_content was changed" in error for error in result.errors)
    item_id = items[0].calibration_item_id
    duplicated = _fill(blanks["REVIEWER_1"], _all(items), raw_cells={"B3": _inline("B3", item_id)})
    result = calibration.validate_workbook_submission(duplicated, _reference(blanks), now=NOW)
    assert any("duplicate items" in error for error in result.errors)
    assert any("missing items" in error for error in result.errors)


def test_a_workbook_for_the_other_slot_is_rejected(items, blanks) -> None:
    filled = _fill(blanks["REVIEWER_2"], _all(items))
    result = calibration.validate_workbook_submission(filled, _reference(blanks), now=NOW)
    assert any("reviewer_slot differs" in error for error in result.errors)


def test_unreadable_file_is_rejected(blanks) -> None:
    result = calibration.validate_workbook_submission(b"not a zip", _reference(blanks), now=NOW)
    assert not result.accepted and "unreadable" in result.errors[0]


def _csv_rows(items, slot="REVIEWER_1", **overrides):
    rows = calibration.import_template_rows(calibration.VARIANT_CURRENT, slot, items)
    for row in rows:
        row.update(
            reviewer_id="reviewer-bo",
            submitted_at_utc=SUBMITTED,
            independence_attestation="I CONFIRM",
            judgment="AMBIGUOUS",
            rationale="Two readings are possible.",
            state="SUBMITTED",
        )
        row.update(overrides)
    return rows


def test_csv_import_template_intake(items, blanks) -> None:
    reference = _reference(blanks)
    accepted = calibration.validate_csv_submission(
        _csv_rows(items), reference, source_sha256="a" * 64, now=NOW
    )
    assert accepted.accepted, accepted.errors
    rows = _csv_rows(items)
    rows[0]["item_fingerprint"] = "f" * 64
    rows[1]["reviewer_id"] = "someone-else"
    rejected = calibration.validate_csv_submission(
        rows + [dict(rows[2])], reference, source_sha256="a" * 64, now=NOW
    )
    assert not rejected.accepted
    assert any("item_fingerprint" in error for error in rejected.errors)
    assert any("identical on every row" in error for error in rejected.errors)
    assert any("duplicate items" in error for error in rejected.errors)


# --- pairs and agreement --------------------------------------------------------


def _accepted(blanks, slot, judgments, reviewer, rationale="Stated in the text."):
    filled = _fill(blanks[slot], judgments, rationale=rationale, meta={"reviewer_id": reviewer})
    result = calibration.validate_workbook_submission(filled, _reference(blanks, slot), now=NOW)
    assert result.accepted, result.errors
    return result


def test_pair_validation_requires_distinct_reviewers_and_slots(items, blanks) -> None:
    first = _accepted(blanks, "REVIEWER_1", _all(items), "ann")
    second = _accepted(blanks, "REVIEWER_2", _all(items), "ANN")
    pair = calibration.validate_submission_pair(first, second)
    assert pair["status"] == "INVALID_PAIR"
    assert "the two submissions name the same reviewer" in pair["problems"]
    assert calibration.validate_submission_pair(first, first)["status"] == "INVALID_PAIR"
    with pytest.raises(CalibrationSubmissionError):
        calibration.agreement_report(first, second, _reference(blanks))


def test_identical_long_rationales_are_flagged_not_rejected(items, blanks) -> None:
    text = "The message plainly offers a cash prize to the reader."
    first = _accepted(blanks, "REVIEWER_1", _all(items), "ann", text)
    second = _accepted(blanks, "REVIEWER_2", _all(items), "bo", text)
    pair = calibration.validate_submission_pair(first, second)
    assert pair["status"] == "VALID_PAIR"
    assert pair["independence_flags"]["identical_rationales_of_20_or_more_characters"] == len(items)


def test_agreement_report_counts_and_never_freezes(items, blanks) -> None:
    reference = _reference(blanks)
    left = {2: "TRUE", 3: "FALSE", 4: "TRUE", 5: "AMBIGUOUS"}
    right = {2: "TRUE", 3: "TRUE", 4: "TRUE", 5: "INSUFFICIENT_EVIDENCE"}
    for row in range(6, len(items) + 2):
        left[row] = right[row] = "FALSE"
    first = _accepted(blanks, "REVIEWER_1", left, "ann")
    second = _accepted(blanks, "REVIEWER_2", right, "bo")
    report = calibration.agreement_report(first, second, reference)
    pairs = [(left[r], right[r]) for r in range(2, len(items) + 2)]
    assert report["overall"]["items"] == len(items)
    assert report["overall"]["agreements"] == sum(a == b for a, b in pairs)
    assert report["disagreement_kinds"] == {
        "DIRECT_TRUE_FALSE": 1,
        "INVOLVES_AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE": 1,
    }
    assert report["direct_true_false_conflicts"] == [reference.order[1]]
    assert report["unresolved_judgment_rates"]["REVIEWER_1"]["by_judgment"]["AMBIGUOUS"] == 1
    assert report["rubric_frozen"] is False
    assert report["freeze_requires_recorded_human_decision"] is True
    assert set(report["by_workload"]) == {item.workload_id for item in items}
    assert len(report["disagreements_requiring_adjudication"]) == 2
    low, high = report["overall"]["raw_agreement_exact_95_interval"]
    assert low <= report["overall"]["raw_agreement"] <= high


def test_failed_gates_produce_a_calibration_report(items, blanks) -> None:
    reference = _reference(blanks)
    left = {row: "TRUE" for row in range(2, len(items) + 2)}
    right = {row: ("FALSE" if row % 2 else "TRUE") for row in range(2, len(items) + 2)}
    report = calibration.agreement_report(
        _accepted(blanks, "REVIEWER_1", left, "ann"),
        _accepted(blanks, "REVIEWER_2", right, "bo"),
        reference,
    )
    assert report["gates"]["met"] is False
    assert report["status"] == "REVISE_RUBRIC_AND_RECALIBRATE_ON_FRESH_RECORDS"
    assert report["rubric_calibration_report"]["failed_gates"]


def _decision(report, adjudication, **overrides):
    decision = {
        "decision": "FREEZE_RUBRIC_V4",
        "actor_id": "researcher-vk",
        "decided_at_utc": "2026-12-20T10:00:00Z",
        "attestation": calibration.FREEZE_ATTESTATION,
        "rubric_fingerprint": report["rubric_fingerprint"],
        "agreement_report_fingerprint": report["report_fingerprint"],
        "adjudication_fingerprint": adjudication["adjudication_fingerprint"],
    }
    decision.update(overrides)
    return decision


def test_freeze_requires_gates_adjudication_and_a_human_decision(items, blanks) -> None:
    reference = _reference(blanks)
    left = {row: "TRUE" for row in range(2, len(items) + 2)}
    right = dict(left)
    right[2] = "FALSE"
    report = calibration.agreement_report(
        _accepted(blanks, "REVIEWER_1", left, "ann"),
        _accepted(blanks, "REVIEWER_2", right, "bo"),
        reference,
    )
    empty = calibration.validate_calibration_adjudications([], report, now=NOW)
    assert empty["status"] == "INVALID"
    rows = [
        {
            "calibration_item_id": reference.order[0],
            "adjudicator_id": "researcher-vk",
            "decided_at_utc": "2026-12-19T12:00:00Z",
            "final_judgment": "TRUE",
            "rationale": "Card payment is a listed example.",
        }
    ]
    adjudication = calibration.validate_calibration_adjudications(rows, report, now=NOW)
    assert adjudication["status"] == "VALID", adjudication["problems"]
    early = dict(rows[0], decided_at_utc="2026-12-19T09:00:00Z")
    assert (
        calibration.validate_calibration_adjudications([early], report, now=NOW)["status"]
        == "INVALID"
    )
    valid = calibration.validate_freeze_decision(
        _decision(report, adjudication), report, adjudication, now=NOW
    )
    assert report["gates"]["met"] is (valid["status"] == "VALID_RECORDED_HUMAN_DECISION")
    for overrides in (
        {"actor_id": "assistant"},
        {"attestation": "ok"},
        {"rubric_fingerprint": "0" * 64},
        {"decided_at_utc": "2030-01-01T00:00:00Z"},
    ):
        result = calibration.validate_freeze_decision(
            _decision(report, adjudication, **overrides), report, adjudication, now=NOW
        )
        assert result["status"] == "INVALID" and result["rubric_frozen"] is False
    revise = calibration.validate_freeze_decision(
        _decision(report, empty, decision="REVISE_RUBRIC_AND_RECALIBRATE"),
        report,
        empty,
        now=NOW,
    )
    assert revise["status"] == "VALID_RECORDED_HUMAN_DECISION"
    assert revise["rubric_frozen"] is False


def test_freeze_is_refused_when_gates_fail(items, blanks) -> None:
    reference = _reference(blanks)
    left = {row: "TRUE" for row in range(2, len(items) + 2)}
    right = {row: "FALSE" for row in range(2, len(items) + 2)}
    report = calibration.agreement_report(
        _accepted(blanks, "REVIEWER_1", left, "ann"),
        _accepted(blanks, "REVIEWER_2", right, "bo"),
        reference,
    )
    rows = [
        {
            "calibration_item_id": item_id,
            "adjudicator_id": "researcher-vk",
            "decided_at_utc": "2026-12-19T12:00:00Z",
            "final_judgment": "TRUE",
            "rationale": "Decided on the text.",
        }
        for item_id in report["disagreements_requiring_adjudication"]
    ]
    adjudication = calibration.validate_calibration_adjudications(rows, report, now=NOW)
    result = calibration.validate_freeze_decision(
        _decision(report, adjudication), report, adjudication, now=NOW
    )
    assert result["status"] == "INVALID"
    assert any("gates are not met" in problem for problem in result["problems"])


def test_valid_freeze_decision_when_gates_are_met(rubric) -> None:
    texts = {
        "m51_banking_card_unauthorized_refund": "Card query number {}",
        "m51_beauty_failure_usability": "Beauty review number {}",
        "m51_sms_prize_urgency_contact": "Message number {} here",
    }
    records = [
        _record(10 * index + offset, workload, template.format(index))
        for offset, (workload, template) in enumerate(texts.items())
        for index in range(1, 5)
    ]
    items = calibration.build_variant_items(records, rubric)
    blanks = {
        slot: calibration.reviewer_workbook(calibration.VARIANT_REVISED, slot, items, rubric)
        for slot in calibration.REVIEWER_SLOTS
    }
    labels = {row: ("TRUE" if row % 2 else "FALSE") for row in range(2, len(items) + 2)}
    by_record: dict[str, list[int]] = {}
    for row, item in enumerate(items, start=2):
        by_record.setdefault(item.predicate_id, []).append(row)
    for rows in by_record.values():
        labels[rows[0]], labels[rows[1]] = "TRUE", "FALSE"
    reference = calibration.read_package_reference(blanks["REVIEWER_1"])
    report = calibration.agreement_report(
        _accepted(blanks, "REVIEWER_1", labels, "ann"),
        _accepted(blanks, "REVIEWER_2", labels, "bo"),
        reference,
    )
    assert report["gates"]["met"], report["gates"]["failures"]
    assert report["rubric_frozen"] is False
    adjudication = calibration.validate_calibration_adjudications([], report, now=NOW)
    assert adjudication["status"] == "VALID"
    decision = calibration.validate_freeze_decision(
        _decision(report, adjudication), report, adjudication, now=NOW
    )
    assert decision == {
        "status": "VALID_RECORDED_HUMAN_DECISION",
        "problems": [],
        "decision": "FREEZE_RUBRIC_V4",
        "rubric_frozen": True,
    }
