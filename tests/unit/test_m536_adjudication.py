from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from semanticflow.optimizer.m534_evaluation import TrustedGoldLabels
from semanticflow.optimizer.m534_review import (
    HumanJudgment,
    QueryTruth,
    derive_conjunctive_truth,
    validate_frozen_gold_ledger,
)
from semanticflow.optimizer.m535_retrospective import ROOT, load_frozen_review_source
from semanticflow.optimizer.m536_adjudication import (
    ADJUDICATION_FILE,
    ADJUDICATION_SHEET,
    ADJUDICATOR_ATTESTATION,
    INTERPRETATION_SENSITIVE_ITEMS,
    PINNED_SOURCE_SHA256,
    REVIEWER_1_FILE,
    REVIEWER_2_FILE,
    SOURCE_PACKAGE,
    AdjudicationValidationError,
    ApprovalEventError,
    ApprovalStatus,
    Decision,
    InteractiveIO,
    InterpretationResolution,
    JudgmentProvenance,
    LabelStatus,
    RationaleProvenance,
    ReviewIntakeError,
    SourcePackageError,
    append_approval_event,
    build_approved_gold_ledger,
    build_attestation_event,
    build_decision_event,
    cohens_kappa,
    combine_labels,
    disagreement_kind,
    event_hash,
    frozen_items,
    load_approval_events,
    missing_provenance_report,
    normalize_judgment,
    read_protocol,
    read_reviewer_2_rows,
    reconcile_adjudication_workbook,
    reviewer_agreement,
    run_intake,
    run_interactive_approval,
    validate_adjudication_records,
    validate_reviewer_1,
    validate_reviewer_2_rows,
    verify_source_package,
)
from semanticflow.optimizer.m536_workbook import (
    Cell,
    WorkbookFormatError,
    read_workbook,
)

PACKAGE = ROOT / SOURCE_PACKAGE
NON_CARD_DISPUTED = "m534review_b74fe48d07a46ba1188cf8de"  # beauty_malfunction, selected FALSE
CARD_DISPUTED = "m534review_aef4e86fa77f6af3ba217800"  # banking_card_related, selected FALSE
AGREEMENT_ITEM = "m534review_8195dde4722a2000c149b3fb"  # unauthorized activity, both TRUE
T0 = datetime(2026, 12, 5, 1, 0, tzinfo=UTC)
NOW = datetime(2026, 12, 5, 6, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def intake():
    return run_intake(approval_log=None)


@pytest.fixture(scope="module")
def frozen():
    return load_frozen_review_source()


@pytest.fixture(scope="module")
def protocol(intake):
    return read_protocol(intake.package)


# ---------------------------------------------------------------------------
# Source package
# ---------------------------------------------------------------------------


@pytest.mark.controlled_evidence("m536_coding_input_package")
def test_source_package_matches_manifest_pins_zip_and_frozen_v3(intake) -> None:
    report = intake.package.report()
    assert report["original_zip"]["status"] == "VERIFIED_BYTE_IDENTICAL_TO_COPIES"
    assert all(entry["matches_independent_pin"] for entry in report["files"].values())
    assert all(report["reference_files_equal_frozen_v3_artifacts"].values())
    assert report["hashes_attest_human_approval"] is False
    # Reviewer 1 is byte-identical to the M5.3.5 input.
    assert intake.reviewer_1.metadata["identical_to_m535_input"] is True


def _copy_package(tmp_path: Path) -> Path:
    target = tmp_path / "package"
    for path in PACKAGE.rglob("*"):
        if path.is_file():
            destination = target / path.relative_to(PACKAGE)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(path.read_bytes())
    return target


def test_modified_source_file_fails_package_verification(tmp_path: Path) -> None:
    package = _copy_package(tmp_path)
    path = package / REVIEWER_1_FILE
    path.write_bytes(path.read_bytes().replace(b"TRUE", b"FALSE", 1))
    with pytest.raises(SourcePackageError, match="manifest"):
        verify_source_package(package, zip_path=None)


def test_incorrect_frozen_hash_pin_is_rejected(tmp_path: Path) -> None:
    package = _copy_package(tmp_path)
    pins = {**PINNED_SOURCE_SHA256, REVIEWER_2_FILE: "0" * 64}
    with pytest.raises(SourcePackageError, match="independent pin"):
        verify_source_package(package, zip_path=None, pinned_hashes=pins)


def test_replaced_manifest_cannot_vouch_for_replaced_inputs(tmp_path: Path) -> None:
    package = _copy_package(tmp_path)
    manifest = json.loads((package / "source_manifest.json").read_text("utf-8"))
    manifest["package_purpose"] = "edited"
    (package / "source_manifest.json").write_text(json.dumps(manifest), "utf-8")
    with pytest.raises(SourcePackageError, match="pinned SHA-256"):
        verify_source_package(package, zip_path=None)


def test_unexpected_file_in_package_is_rejected(tmp_path: Path) -> None:
    package = _copy_package(tmp_path)
    (package / "inputs" / "extra.csv").write_text("x", "utf-8")
    with pytest.raises(SourcePackageError, match="unexpected files"):
        verify_source_package(package, zip_path=None)


# ---------------------------------------------------------------------------
# Workbook reader
# ---------------------------------------------------------------------------


def _synthetic_xlsx(path: Path, sheet_xml: str, *, shared: list[str] | None = None) -> Path:
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
            '<sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{pkg}"><Relationship Id="rId1" '
            'Target="worksheets/sheet1.xml"/></Relationships>',
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml", f'<worksheet xmlns="{main}">{sheet_xml}</worksheet>'
        )
        if shared is not None:
            items = "".join(f"<si><t>{text}</t></si>" for text in shared)
            archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main}">{items}</sst>')
    return path


def test_workbook_reader_keeps_stored_types_and_detects_shared_formulas(tmp_path: Path) -> None:
    sheet = (
        '<sheetData><row r="1">'
        '<c r="A1" t="s"><v>0</v></c><c r="B1" t="b"><v>1</v></c>'
        '<c r="C1" t="inlineStr"><is><t>AMBIGUOUS</t></is></c>'
        '<c r="D1" t="str"><f t="shared" si="0"/><v>DISAGREE</v></c>'
        '<c r="E1" t="s"><v>1</v></c>'
        "</row></sheetData>"
    )
    path = _synthetic_xlsx(tmp_path / "w.xlsx", sheet, shared=["header", "tab_x0009_text"])
    cells = read_workbook(path).sheet("S").row(1)
    assert (cells[0].kind, cells[0].text) == ("s", "header")
    assert (cells[1].kind, cells[1].text) == ("b", "1")
    assert cells[2].text == "AMBIGUOUS"
    assert cells[3].formula == ""  # shared-formula child is still a formula
    assert cells[4].text == "tab\ttext"


def test_workbook_reader_refuses_dtd(tmp_path: Path) -> None:
    path = tmp_path / "dtd.xlsx"
    _synthetic_xlsx(path, "<sheetData/>")
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("xl/sharedStrings.xml", '<!DOCTYPE x [<!ENTITY a "b">]><sst/>')
    with pytest.raises(WorkbookFormatError, match="DTD"):
        read_workbook(path)


# ---------------------------------------------------------------------------
# Judgment normalization and reviewer intake
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "kind", "expected", "normalized"),
    [
        ("TRUE", "text", HumanJudgment.TRUE, False),
        ("True", "text", HumanJudgment.TRUE, True),
        (" false ", "text", HumanJudgment.FALSE, True),
        ("ambiguous", "text", HumanJudgment.AMBIGUOUS, True),
        ("1", "b", HumanJudgment.TRUE, True),
        ("0", "b", HumanJudgment.FALSE, True),
    ],
)
def test_judgment_spelling_is_normalized_for_computation_only(
    raw: str, kind: str, expected: HumanJudgment, normalized: bool
) -> None:
    value = normalize_judgment(raw, kind)
    assert value.judgment == expected
    assert value.raw_value == raw
    assert value.normalized is normalized


@pytest.mark.parametrize(
    ("raw", "kind"),
    [("", "text"), ("MAYBE", "text"), ("YES", "text"), ("1", "n"), ("2", "b"), (None, "text")],
)
def test_invalid_judgments_are_rejected(raw: str | None, kind: str) -> None:
    with pytest.raises(ReviewIntakeError):
        normalize_judgment(raw, kind)


def _reviewer_1_rows() -> tuple[list[str], list[list[str]]]:
    text = (PACKAGE / REVIEWER_1_FILE).read_text("utf-8")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    return rows[0], rows[1:]


def _write_reviewer_1(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_reviewer_1_intake_and_missing_metadata_is_recorded(intake) -> None:
    sheet = intake.reviewer_1
    assert len(sheet.judgments) == 40
    assert sheet.metadata["reviewer_id"] is None
    assert sheet.metadata["reviewer_id_status"] == "MISSING_NOT_SUPPLIED"
    assert sheet.metadata["timestamp_status"] == "MISSING_NOT_SUPPLIED"
    assert sheet.metadata["rationales_missing"] == 40
    assert all(value.rationale is None for value in sheet.judgments)
    assert sheet.checks["m535_strict_validator_agrees"] is True


def test_reviewer_1_byte_change_fails_pinned_hash(tmp_path: Path, frozen, protocol) -> None:
    header, rows = _reviewer_1_rows()
    path = _write_reviewer_1(tmp_path / "r1.csv", header, rows)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ReviewIntakeError, match="pinned SHA-256"):
        validate_reviewer_1(path, frozen, protocol)


def test_reviewer_1_missing_item_is_rejected(tmp_path: Path, frozen, protocol) -> None:
    header, rows = _reviewer_1_rows()
    path = _write_reviewer_1(tmp_path / "r1.csv", header, rows[1:])
    with pytest.raises(ReviewIntakeError, match="missing review items"):
        validate_reviewer_1(path, frozen, protocol, expected_sha256=None)


def test_reviewer_1_duplicate_item_is_rejected(tmp_path: Path, frozen, protocol) -> None:
    header, rows = _reviewer_1_rows()
    path = _write_reviewer_1(tmp_path / "r1.csv", header, [rows[0], *rows[:-1]])
    with pytest.raises(ReviewIntakeError, match="duplicate review item IDs"):
        validate_reviewer_1(path, frozen, protocol, expected_sha256=None)


def test_reviewer_1_modified_content_is_rejected(tmp_path: Path, frozen, protocol) -> None:
    header, rows = _reviewer_1_rows()
    column = header.index("original_content")
    rows[0][column] = rows[0][column] + " (edited)"
    path = _write_reviewer_1(tmp_path / "r1.csv", header, rows)
    with pytest.raises(ReviewIntakeError, match="original_content"):
        validate_reviewer_1(path, frozen, protocol, expected_sha256=None)


def test_reviewer_1_wrong_predicate_identity_is_rejected(tmp_path: Path, frozen, protocol) -> None:
    header, rows = _reviewer_1_rows()
    column = header.index("predicate_id")
    rows[0][column] = (
        "beauty_hard_to_use" if rows[0][column] != "beauty_hard_to_use" else ("beauty_malfunction")
    )
    path = _write_reviewer_1(tmp_path / "r1.csv", header, rows)
    with pytest.raises(ReviewIntakeError, match="predicate_id"):
        validate_reviewer_1(path, frozen, protocol, expected_sha256=None)


def test_reviewer_1_normalizes_spelling_but_rejects_invalid(
    tmp_path: Path, frozen, protocol
) -> None:
    header, rows = _reviewer_1_rows()
    column = header.index("My judgement")
    original = rows[0][column]
    rows[0][column] = original.lower()
    path = _write_reviewer_1(tmp_path / "r1.csv", header, rows)
    sheet = validate_reviewer_1(path, frozen, protocol, expected_sha256=None)
    assert sheet.checks["judgment_spellings_normalized"] == 1
    rows[0][column] = "PROBABLY"
    path = _write_reviewer_1(tmp_path / "r1b.csv", header, rows)
    with pytest.raises(ReviewIntakeError, match="invalid judgment"):
        validate_reviewer_1(path, frozen, protocol, expected_sha256=None)


def test_tampering_frozen_source_and_sheet_together_fails_trusted_text(
    tmp_path: Path, frozen, protocol
) -> None:
    header, rows = _reviewer_1_rows()
    column = header.index("original_content")
    rows[0][column] = rows[0][column] + "!"
    tampered_rows = tuple(
        {**row, "original_content": rows[0][column]} if row["review_item_id"] == rows[0][0] else row
        for row in frozen.rows
    )
    tampered = replace(frozen, rows=tampered_rows)
    path = _write_reviewer_1(tmp_path / "r1.csv", header, rows)
    with pytest.raises(ReviewIntakeError, match="provenance failed"):
        validate_reviewer_1(path, tampered, protocol, expected_sha256=None)


@pytest.fixture(scope="module")
def reviewer_2_records(frozen):
    workbook = read_workbook(PACKAGE / REVIEWER_2_FILE)
    return read_reviewer_2_rows(workbook, frozen)


def _validate_r2(records, frozen, protocol):
    return validate_reviewer_2_rows(
        records, frozen, protocol, sha256="test", size=0, source_file="test"
    )


def test_reviewer_2_intake_preserves_rationales_and_reports_missing_metadata(intake) -> None:
    sheet = intake.reviewer_2
    assert len(sheet.judgments) == 40
    assert sheet.metadata["rationales_supplied"] == 40
    assert sheet.metadata["reviewer_id"] is None
    assert sheet.metadata["submission_state_status"] == "MISSING_IMPORT_TEMPLATE_BLANK"
    assert set(sheet.metadata["import_template_filled_cells"].values()) == {0}
    assert sheet.checks["judgment_storage_types"] == {"excel_boolean": 37, "text": 3}


def test_reviewer_2_is_matched_by_identity_not_row_position(
    reviewer_2_records, frozen, protocol, intake
) -> None:
    shuffled = list(reversed(reviewer_2_records))
    sheet = _validate_r2(shuffled, frozen, protocol)
    assert {v.review_item_id: v.judgment for v in sheet.judgments} == {
        v.review_item_id: v.judgment for v in intake.reviewer_2.judgments
    }


def test_reviewer_2_missing_rationale_is_rejected(reviewer_2_records, frozen, protocol) -> None:
    records = [(n, dict(cells)) for n, cells in reviewer_2_records]
    records[3][1]["rationale"] = None
    with pytest.raises(ReviewIntakeError, match="lacks a rationale"):
        _validate_r2(records, frozen, protocol)


def test_reviewer_2_formula_or_numeric_judgment_is_rejected(
    reviewer_2_records, frozen, protocol
) -> None:
    records = [(n, dict(cells)) for n, cells in reviewer_2_records]
    cell = records[0][1]["judgment"]
    records[0][1]["judgment"] = replace(cell, formula="=H2")
    with pytest.raises(ReviewIntakeError, match="formula"):
        _validate_r2(records, frozen, protocol)
    records[0][1]["judgment"] = replace(cell, kind="n", text="1")
    with pytest.raises(ReviewIntakeError, match="unsupported type"):
        _validate_r2(records, frozen, protocol)


def test_reviewer_2_changed_guidance_is_rejected(reviewer_2_records, frozen, protocol) -> None:
    records = [(n, dict(cells)) for n, cells in reviewer_2_records]
    cell = records[0][1]["interpretation_guidance"]
    records[0][1]["interpretation_guidance"] = replace(cell, text=str(cell.text) + " Be lenient.")
    with pytest.raises(ReviewIntakeError, match="interpretation_guidance"):
        _validate_r2(records, frozen, protocol)


# ---------------------------------------------------------------------------
# Agreement
# ---------------------------------------------------------------------------


def test_cohens_kappa_reference_values() -> None:
    assert cohens_kappa([("A", "A"), ("B", "B")]) == pytest.approx(1.0)
    assert cohens_kappa([("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")]) == pytest.approx(0.0)
    # 20 items: 15 agree; marginals 10/10 vs 9/11 -> po=.75, pe=.5 -> kappa=.5
    pairs = [("A", "A")] * 7 + [("A", "B")] * 3 + [("B", "A")] * 2 + [("B", "B")] * 8
    assert cohens_kappa(pairs) == pytest.approx(0.5)
    assert cohens_kappa([("A", "A")] * 3) is None
    assert cohens_kappa([]) is None


def test_reviewer_agreement_is_recomputed_from_sources(intake) -> None:
    agreement = intake.agreement
    assert agreement["review_items"] == 40
    assert agreement["exact_agreements"] == 26
    assert agreement["disagreements"] == 14
    assert agreement["raw_agreement"] == pytest.approx(0.65)
    assert agreement["cohens_kappa_five_category"] == pytest.approx(0.4093, abs=5e-5)
    assert agreement["direct_true_false_disagreements"] == 7
    assert agreement["disagreements_involving_ambiguous_or_insufficient_evidence"] == 7
    assert sum(v["items"] for v in agreement["by_workload"].values()) == 40
    assert sum(v["agreements"] for v in agreement["by_predicate"].values()) == 26
    assert agreement["query_level"]["different_query_truth"] == 7


def test_agreement_does_not_depend_on_row_order(intake) -> None:
    reordered = replace(intake.reviewer_2, judgments=tuple(reversed(intake.reviewer_2.judgments)))
    assert reviewer_agreement(intake.reviewer_1, reordered)["exact_agreements"] == 26


def test_disagreement_kinds() -> None:
    t_, f_, a_, i_ = (
        HumanJudgment.TRUE,
        HumanJudgment.FALSE,
        HumanJudgment.AMBIGUOUS,
        HumanJudgment.INSUFFICIENT_EVIDENCE,
    )
    assert disagreement_kind(t_, t_) == "AGREE"
    assert disagreement_kind(t_, f_) == "DIRECT_TRUE_FALSE"
    assert disagreement_kind(a_, f_) == "INVOLVES_AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE"
    assert disagreement_kind(a_, i_) == "INVOLVES_AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE"


def test_incorrect_workbook_agreement_metric_is_reported(intake) -> None:
    workbook = read_workbook(PACKAGE / ADJUDICATION_FILE)
    overview = workbook.sheet("Overview")
    cells = dict(overview.cells)
    for key, cell in overview.cells.items():
        if cell.text == "26" and key[1] == 1:
            cells[key] = replace(cell, text="27")
    tampered = replace(
        workbook, sheets={**workbook.sheets, "Overview": replace(overview, cells=cells)}
    )
    result = reconcile_adjudication_workbook(
        tampered, intake.reviewer_1, intake.reviewer_2, intake.agreement
    )
    assert result["status"] == "DISCREPANCIES_FOUND"
    assert any("Overview.Agreements" in item for item in result["discrepancies"])


# ---------------------------------------------------------------------------
# Adjudication workbook
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def adjudication_records():
    return read_workbook(PACKAGE / ADJUDICATION_FILE).sheet(ADJUDICATION_SHEET).records()


def _validate_adjudication(records, intake, frozen, **kwargs):
    return validate_adjudication_records(
        records, intake.reviewer_1, intake.reviewer_2, frozen, sha256="t", size=0, **kwargs
    )


def test_selected_labels_are_preserved_exactly(intake, adjudication_records) -> None:
    raw = {
        cells["Review Item ID"].text: cells["Final Label (blank)"].text
        for _, cells in adjudication_records
    }
    selected = {s.review_item_id: s.selected_judgment.value for s in intake.adjudication.selections}
    assert selected == raw
    assert len(selected) == 14
    disputed = {
        a.review_item_id
        for a, b in zip(intake.reviewer_1.judgments, intake.reviewer_2.judgments, strict=True)
        if a.judgment != b.judgment
    }
    assert set(selected) == disputed


def test_missing_adjudication_decision_is_rejected(intake, frozen, adjudication_records) -> None:
    with pytest.raises(AdjudicationValidationError, match="missing adjudication decisions"):
        _validate_adjudication(adjudication_records[1:], intake, frozen)


def test_blank_final_label_is_a_missing_decision(intake, frozen, adjudication_records) -> None:
    records = [(n, dict(cells)) for n, cells in adjudication_records]
    records[0][1]["Final Label (blank)"] = None
    with pytest.raises(AdjudicationValidationError, match="missing adjudication decision"):
        _validate_adjudication(records, intake, frozen)


def test_extra_adjudication_decision_is_rejected(intake, frozen, adjudication_records) -> None:
    row = next(r for r in frozen.rows if r["review_item_id"] == AGREEMENT_ITEM)
    template = adjudication_records[0][1]

    def text(value: str) -> Cell:
        return Cell("Z1", 99, 0, "s", value)

    extra = dict(template)
    extra.update(
        {
            "Review Item ID": text(AGREEMENT_ITEM),
            "Dataset": text(row["dataset"]),
            "Source Record ID": text(row["source_record_id"]),
            "Predicate": text(row["predicate_id"]),
            "Original Content": text(row["original_content"]),
            "Predicate Instruction": text(row["predicate_instruction"]),
            "Interpretation Guidance": text(row["interpretation_guidance"]),
            "Reviewer 1": text("TRUE"),
            "Reviewer 2": text("TRUE"),
            "Reviewer 2 Rationale": text(intake.reviewer_2.by_item()[AGREEMENT_ITEM].rationale),
            "Final Label (blank)": text("TRUE"),
        }
    )
    with pytest.raises(AdjudicationValidationError, match="reviewers agree on"):
        _validate_adjudication([*adjudication_records, (99, extra)], intake, frozen)


def test_duplicate_adjudication_decision_is_rejected(intake, frozen, adjudication_records) -> None:
    with pytest.raises(AdjudicationValidationError, match="duplicate"):
        _validate_adjudication([*adjudication_records, adjudication_records[0]], intake, frozen)


def test_workbook_reviewer_copy_must_match_original(intake, frozen, adjudication_records) -> None:
    records = [(n, dict(cells)) for n, cells in adjudication_records]
    cell = records[0][1]["Reviewer 1"]
    records[0][1]["Reviewer 1"] = replace(cell, text="INSUFFICIENT_EVIDENCE")
    with pytest.raises(AdjudicationValidationError, match="differs from the original review"):
        _validate_adjudication(records, intake, frozen)


def test_formula_final_label_is_not_a_selection(intake, frozen, adjudication_records) -> None:
    records = [(n, dict(cells)) for n, cells in adjudication_records]
    records[0][1]["Final Label (blank)"] = replace(
        records[0][1]["Final Label (blank)"], formula="I2"
    )
    with pytest.raises(AdjudicationValidationError, match="formula"):
        _validate_adjudication(records, intake, frozen)


def test_interpretation_sensitive_card_items_are_flagged(
    intake, frozen, adjudication_records
) -> None:
    flagged = {
        s.review_item_id for s in intake.adjudication.selections if s.interpretation_sensitive
    }
    assert flagged == INTERPRETATION_SENSITIVE_ITEMS
    for selection in intake.adjudication.selections:
        if selection.review_item_id in flagged:
            assert selection.selected_judgment == HumanJudgment.FALSE  # preserved, not changed
    with pytest.raises(AdjudicationValidationError, match="pinned set"):
        _validate_adjudication(
            adjudication_records, intake, frozen, pinned_sensitive=frozenset({CARD_DISPUTED})
        )
    assert intake.adjudication.interpretation_flags["rubric_modified"] is False


# ---------------------------------------------------------------------------
# Provenance and combined labels
# ---------------------------------------------------------------------------


def test_combined_labels_are_provisional_without_approval_events(intake) -> None:
    labels = intake.labels
    assert len(labels) == 40
    assert not any(label.label_status == LabelStatus.HUMAN_APPROVED for label in labels)
    agreement = [lbl for lbl in labels if lbl.label_status == LabelStatus.REVIEWER_AGREEMENT]
    selected = [
        lbl for lbl in labels if lbl.label_status == LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL
    ]
    assert (len(agreement), len(selected)) == (26, 14)
    for label in selected:
        assert label.judgment_provenance == JudgmentProvenance.USER_SELECTED_PROVISIONAL
        assert label.rationale_provenance == RationaleProvenance.AI_DRAFT_RATIONALE
        assert label.approval_status == ApprovalStatus.NOT_APPROVED
        assert label.approval_event_hash is None
    for label in agreement:
        assert (
            label.selected_final_judgment == label.reviewer_1_judgment == label.reviewer_2_judgment
        )
        assert label.rubric_version == "m5.3.4-semantic-rubric-v3"


def test_ai_draft_rationales_are_never_reported_as_human_authored(intake) -> None:
    report = missing_provenance_report(
        intake.reviewer_1, intake.reviewer_2, intake.adjudication, intake.approvals
    )
    assert report["adjudication"]["rationales_human_authored"] == 0
    assert report["adjudication"]["ai_draft_rationales_present"] == 14
    assert report["adjudication"]["adjudicator_id_present_in_workbook"] == 0
    assert (
        report["adjudication"]["ai_rationale_treated_as_evidence_of_semantic_correctness"] is False
    )
    assert report["reviewer_1"]["reviewer_id"] is None


def test_provisional_labels_cannot_become_trusted_gold(intake, frozen) -> None:
    with pytest.raises(ValueError, match="ledger validation"):
        TrustedGoldLabels(
            labels={"r": {"p": HumanJudgment.TRUE}},
            ledger_fingerprint="x",
            review_items_fingerprint="y",
            rubric_version="z",
        )
    result = build_approved_gold_ledger(
        intake.approvals, intake.reviewer_1, intake.reviewer_2, frozen_items(frozen)
    )
    assert result.ledger is None and result.trusted is None
    assert any("no validated human approval events" in b for b in result.blockers)


@pytest.mark.parametrize(
    ("judgments", "expected"),
    [
        ({"a": "TRUE", "b": "TRUE"}, QueryTruth.TRUE),
        ({"a": "TRUE", "b": "FALSE"}, QueryTruth.FALSE),
        ({"a": "AMBIGUOUS", "b": "FALSE"}, QueryTruth.FALSE),
        ({"a": "AMBIGUOUS", "b": "TRUE"}, QueryTruth.UNRESOLVED),
        ({"a": "INSUFFICIENT_EVIDENCE", "b": "TRUE"}, QueryTruth.UNRESOLVED),
        ({"a": "TRUE"}, QueryTruth.UNRESOLVED),
        ({"a": "FALSE"}, QueryTruth.FALSE),
    ],
)
def test_three_valued_query_truth(judgments, expected) -> None:
    values = {key: HumanJudgment(value) for key, value in judgments.items()}
    assert derive_conjunctive_truth(("a", "b"), values, query_operator="AND") == expected


# ---------------------------------------------------------------------------
# Approval events
# ---------------------------------------------------------------------------


def _decision(state, context, item, *, at=T0, **overrides):
    presentation = context.presentations[item]
    values = {
        "decision": Decision.CONFIRM,
        "final_judgment": HumanJudgment(presentation.presented_judgment),
        "rationale": "I read the review; it describes disappointment, not a failure.",
        "rationale_provenance": RationaleProvenance.ADJUDICATOR_AUTHORED,
        "interpretation_resolution": None,
        "actor_id": "adjudicator-a",
    }
    values.update(overrides)
    return build_decision_event(state, context, review_item_id=item, recorded_at=at, **values)


def _empty(context, path: Path):
    return load_approval_events(path, context, now=NOW)


def test_genuine_approval_event_makes_only_that_item_human_approved(intake, tmp_path) -> None:
    log = tmp_path / "events.jsonl"
    ctx = intake.context
    event = _decision(_empty(ctx, log), ctx, NON_CARD_DISPUTED)
    state = append_approval_event(log, event, ctx, now=NOW)
    labels = combine_labels(intake.reviewer_1, intake.reviewer_2, intake.adjudication, state)
    approved = [lbl for lbl in labels if lbl.label_status == LabelStatus.HUMAN_APPROVED]
    assert [lbl.review_item_id for lbl in approved] == [NON_CARD_DISPUTED]
    assert approved[0].rationale_provenance == RationaleProvenance.ADJUDICATOR_AUTHORED
    assert approved[0].approval_event_hash == event["event_hash"]


def test_adopted_ai_draft_keeps_ai_provenance(intake, tmp_path) -> None:
    log = tmp_path / "events.jsonl"
    ctx = intake.context
    draft = ctx.presentations[NON_CARD_DISPUTED].presented_rationale
    event = _decision(
        _empty(ctx, log),
        ctx,
        NON_CARD_DISPUTED,
        rationale=draft,
        rationale_provenance=RationaleProvenance.AI_DRAFT_ADOPTED_BY_ADJUDICATOR,
    )
    state = append_approval_event(log, event, ctx, now=NOW)
    labels = {
        lbl.review_item_id: lbl
        for lbl in combine_labels(intake.reviewer_1, intake.reviewer_2, intake.adjudication, state)
    }
    assert labels[NON_CARD_DISPUTED].rationale_provenance == (
        RationaleProvenance.AI_DRAFT_ADOPTED_BY_ADJUDICATOR
    )


def test_ai_draft_mistaken_for_human_authored_is_rejected(intake, tmp_path) -> None:
    ctx = intake.context
    draft = ctx.presentations[NON_CARD_DISPUTED].presented_rationale
    event = _decision(_empty(ctx, tmp_path / "e"), ctx, NON_CARD_DISPUTED, rationale=draft)
    with pytest.raises(ApprovalEventError, match="AI-drafted text cannot be recorded"):
        append_approval_event(tmp_path / "e", event, ctx, now=NOW)
    assert not (tmp_path / "e").exists()


def _write_events(path: Path, events) -> Path:
    path.write_text(
        "".join(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n" for e in events),
        "utf-8",
    )
    return path


def _rehash(event):
    event = dict(event)
    event["event_hash"] = event_hash(event)
    return event


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"actor_id": "claude"}, "reserved for automated agents"),
        ({"actor_id": "Claude-Opus"}, "reserved for automated agents"),
        ({"actor_id": ""}, "non-empty identifier"),
        ({"attestation": "I approve."}, "attestation is missing or altered"),
        ({"recorded_at_utc": "2026-01-01T00:00:00Z"}, "backdated"),
        ({"recorded_at_utc": "2027-01-01T00:00:00Z"}, "in the future"),
        ({"recorded_at_utc": "2026-12-05T01:00:00"}, "timezone-aware UTC"),
        ({"entry_method": "batch_script"}, "entered interactively"),
        ({"presented_judgment": "TRUE"}, "actually presented"),
        ({"source_binding": {"adjudication_workbook_sha256": "0" * 64}}, "different source"),
        ({"evidence_reference_sha256": "0" * 64}, "provenance fingerprint"),
        ({"review_item_id": "m534review_unknown"}, "unknown review item"),
        ({"schema_version": "v0"}, "unsupported schema"),
    ],
)
def test_forged_approval_events_are_rejected(intake, tmp_path, change, message) -> None:
    ctx = intake.context
    event = _decision(_empty(ctx, tmp_path / "x"), ctx, NON_CARD_DISPUTED)
    forged = _rehash({**event, **change})
    path = _write_events(tmp_path / "events.jsonl", [forged])
    with pytest.raises(ApprovalEventError, match=message):
        load_approval_events(path, ctx, now=NOW)


def test_event_modified_after_recording_is_rejected(intake, tmp_path) -> None:
    ctx = intake.context
    event = _decision(_empty(ctx, tmp_path / "x"), ctx, NON_CARD_DISPUTED)
    path = _write_events(tmp_path / "events.jsonl", [{**event, "final_judgment": "TRUE"}])
    with pytest.raises(ApprovalEventError, match="hash mismatch"):
        load_approval_events(path, ctx, now=NOW)


def test_removed_or_reordered_events_break_the_chain(intake, tmp_path) -> None:
    ctx = intake.context
    log = tmp_path / "events.jsonl"
    first = _decision(_empty(ctx, log), ctx, NON_CARD_DISPUTED)
    state = append_approval_event(log, first, ctx, now=NOW)
    second = _decision(
        state,
        ctx,
        NON_CARD_DISPUTED,
        at=T0 + timedelta(minutes=5),
        decision=Decision.REVISE,
        final_judgment=HumanJudgment.TRUE,
    )
    state = append_approval_event(log, second, ctx, now=NOW)
    assert state.decisions[NON_CARD_DISPUTED]["final_judgment"] == "TRUE"  # latest wins
    with pytest.raises(ApprovalEventError, match="sequence|hash chain"):
        load_approval_events(_write_events(tmp_path / "drop.jsonl", [second]), ctx, now=NOW)
    with pytest.raises(ApprovalEventError, match="sequence|hash chain"):
        load_approval_events(_write_events(tmp_path / "swap.jsonl", [second, first]), ctx, now=NOW)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"decision": Decision.CONFIRM, "final_judgment": HumanJudgment.TRUE},
            "keep the presented",
        ),
        ({"decision": Decision.REVISE, "final_judgment": HumanJudgment.FALSE}, "must change"),
        (
            {"decision": Decision.MARK_UNRESOLVED, "final_judgment": HumanJudgment.FALSE},
            "must not carry",
        ),
        ({"rationale": "   "}, "needs a rationale"),
        (
            {"rationale_provenance": RationaleProvenance.REVIEWER_RATIONALE_ADOPTED_BY_ADJUDICATOR},
            "must match the original",
        ),
        (
            {"interpretation_resolution": InterpretationResolution.RUBRIC_AMBIGUITY_REPORTED},
            "contradictory",
        ),
    ],
)
def test_inconsistent_decisions_are_rejected(intake, tmp_path, overrides, message) -> None:
    ctx = intake.context
    event = _decision(_empty(ctx, tmp_path / "x"), ctx, NON_CARD_DISPUTED, **overrides)
    with pytest.raises(ApprovalEventError, match=message):
        append_approval_event(tmp_path / "events.jsonl", event, ctx, now=NOW)


def test_card_decision_requires_explicit_interpretation(intake, tmp_path) -> None:
    ctx = intake.context
    log = tmp_path / "events.jsonl"
    event = _decision(_empty(ctx, log), ctx, CARD_DISPUTED)
    with pytest.raises(ApprovalEventError, match="explicit interpretation resolution"):
        append_approval_event(log, event, ctx, now=NOW)
    wrong = _decision(
        _empty(ctx, log),
        ctx,
        CARD_DISPUTED,
        interpretation_resolution=InterpretationResolution.FROZEN_WORDING_SUPPORTS_TRUE,
    )
    with pytest.raises(ApprovalEventError, match="FROZEN_WORDING_SUPPORTS_FALSE"):
        append_approval_event(log, wrong, ctx, now=NOW)
    deferred = _decision(
        _empty(ctx, log),
        ctx,
        CARD_DISPUTED,
        decision=Decision.DEFER_RUBRIC_AMBIGUITY,
        final_judgment=None,
        rationale="The frozen 'including' list supports both readings.",
        interpretation_resolution=InterpretationResolution.RUBRIC_AMBIGUITY_REPORTED,
    )
    state = append_approval_event(log, deferred, ctx, now=NOW)
    label = {
        lbl.review_item_id: lbl
        for lbl in combine_labels(intake.reviewer_1, intake.reviewer_2, intake.adjudication, state)
    }[CARD_DISPUTED]
    assert label.label_status == LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL
    assert label.approval_status == ApprovalStatus.DEFERRED_RUBRIC_AMBIGUITY
    assert label.rubric_ambiguity_reported is True
    assert label.selected_final_judgment == HumanJudgment.FALSE
    confirmed = _decision(
        state,
        ctx,
        CARD_DISPUTED,
        at=T0 + timedelta(minutes=1),
        interpretation_resolution=InterpretationResolution.FROZEN_WORDING_SUPPORTS_FALSE,
    )
    state = append_approval_event(log, confirmed, ctx, now=NOW)
    assert CARD_DISPUTED in state.approved_items


def test_marking_unresolved_removes_the_final_label(intake, tmp_path) -> None:
    ctx = intake.context
    log = tmp_path / "events.jsonl"
    event = _decision(
        _empty(ctx, log),
        ctx,
        NON_CARD_DISPUTED,
        decision=Decision.MARK_UNRESOLVED,
        final_judgment=None,
    )
    state = append_approval_event(log, event, ctx, now=NOW)
    label = {
        lbl.review_item_id: lbl
        for lbl in combine_labels(intake.reviewer_1, intake.reviewer_2, intake.adjudication, state)
    }[NON_CARD_DISPUTED]
    assert label.label_status == LabelStatus.UNRESOLVED
    assert label.selected_final_judgment is None
    assert NON_CARD_DISPUTED not in state.approved_items


def test_interactive_workflow_records_only_on_explicit_approve(intake, tmp_path) -> None:
    ctx = intake.context
    from semanticflow.optimizer.m536_adjudication import item_texts

    texts = item_texts(intake)
    log = tmp_path / "events.jsonl"

    def scripted(answers):
        queue = list(answers)
        return InteractiveIO(ask=lambda _: queue.pop(0), show=lambda _: None, clock=lambda: T0)

    discard = scripted(["adjudicator-a", "I ATTEST", "c", "w", "My reasons.", "no"])
    run_interactive_approval(log, ctx, texts, discard, item_ids=[NON_CARD_DISPUTED])
    assert not log.exists()
    no_attest = scripted(["adjudicator-a", "maybe"])
    run_interactive_approval(log, ctx, texts, no_attest, item_ids=[NON_CARD_DISPUTED])
    assert not log.exists()
    with pytest.raises(ApprovalEventError, match="reserved"):
        run_interactive_approval(
            log, ctx, texts, scripted(["automation", "I ATTEST"]), item_ids=[NON_CARD_DISPUTED]
        )
    approve = scripted(["adjudicator-a", "I ATTEST", "c", "w", "My own reasons.", "APPROVE"])
    state = run_interactive_approval(log, ctx, texts, approve, item_ids=[NON_CARD_DISPUTED])
    assert list(state.approved_items) == [NON_CARD_DISPUTED]
    event = state.events[0]
    assert event["actor_id"] == "adjudicator-a"
    assert event["recorded_at_utc"] == "2026-12-05T01:00:00Z"
    assert event["attestation"] == ADJUDICATOR_ATTESTATION


def test_approved_ledger_uses_unchanged_m534_contract(intake, frozen, tmp_path) -> None:
    ctx = intake.context
    log = tmp_path / "events.jsonl"
    state = _empty(ctx, log)
    attestation = build_attestation_event(
        state, ctx, reviewer_slot="reviewer_2", actor_id="reviewer-two", recorded_at=T0
    )
    state = append_approval_event(log, attestation, ctx, now=NOW)
    state = append_approval_event(
        log, _decision(state, ctx, NON_CARD_DISPUTED, at=T0 + timedelta(minutes=2)), ctx, now=NOW
    )
    items = frozen_items(frozen)
    result = build_approved_gold_ledger(state, intake.reviewer_1, intake.reviewer_2, items)
    assert result.ledger is not None and result.ledger["status"] == "FROZEN"
    assert result.ledger["approved_item_count"] == 1
    assert isinstance(result.trusted, TrustedGoldLabels)
    assert result.trusted.labels == {
        "amazon_all_beauty:c5077e3e056f112e0758ef94": {"beauty_malfunction": HumanJudgment.FALSE}
    }
    assert any("reviewer_1" in blocker for blocker in result.blockers)
    validate_frozen_gold_ledger(result.ledger, items)
    tampered = json.loads(json.dumps(result.ledger))
    tampered["labels"][0]["final_judgment"] = "TRUE"
    with pytest.raises(ValueError):
        validate_frozen_gold_ledger(tampered, items)


def test_approval_without_attested_submission_cannot_enter_ledger(intake, frozen, tmp_path) -> None:
    ctx = intake.context
    log = tmp_path / "events.jsonl"
    state = append_approval_event(
        log, _decision(_empty(ctx, log), ctx, NON_CARD_DISPUTED), ctx, now=NOW
    )
    result = build_approved_gold_ledger(
        state, intake.reviewer_1, intake.reviewer_2, frozen_items(frozen)
    )
    assert result.ledger is None and result.trusted is None
    assert any("no attested reviewer submission" in blocker for blocker in result.blockers)


def test_runner_refuses_non_interactive_approval(monkeypatch) -> None:
    import sys

    from experiments.milestone_5_3_6 import run_adjudication

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit, match="interactive terminal"):
        run_adjudication.main(["approve"])
