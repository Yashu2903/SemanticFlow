"""M5.4.2 blinded reviewer calibration: workbooks, revised candidate, intake, and agreement.

Everything here is offline and deterministic. Nothing calls a provider, nothing records a
human judgment or approval, and nothing freezes the v4 rubric.

* **Workbooks.** Reviewer workbooks are written with the standard library (Office Open XML
  is a ZIP of XML parts; the project has no spreadsheet dependency). Fixed ZIP timestamps
  and deterministic XML make regeneration byte-identical. Both reviewers receive identical
  item content; only the reviewer slot and submission identity differ. Workbooks contain
  calibration records only, plus the frozen v4 draft wording. No model output, policy
  result, provisional label, or other reviewer's judgment appears in them.
* **Revised calibration candidate.** The M5.4.1 template-overlap finding (calibration
  records sharing a 12-word opening with evaluated records) can be removed by replacing the
  overlapping calibration records with the next eligible records of the same selection rule.
  The candidate is a new, separately versioned draft; the v1 calibration set and the holdout
  snapshot are never modified.
* **Intake.** A returned workbook (or CSV import template) is checked against the published
  blank workbook of the same reviewer slot: package and item identity, every locked cell,
  content hashes, rubric version, judgment values, rationales, the reviewer's own identifier,
  a UTC submission time inside the calibration window, and the independence attestation. The
  existing ``m54_rubric.validate_calibration_submission`` then re-validates the result.
* **Agreement.** The frozen M5.4 gates are evaluated with ``m54_rubric.calibration_agreement``
  and extended with workload, predicate, unresolved-judgment, conflict, and interpretation
  breakdowns. Meeting the gates never freezes the rubric: that needs a recorded human
  decision, validated by ``validate_freeze_decision``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import math
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
from xml.sax.saxutils import escape, quoteattr

from semanticflow.dataset.generalization import normalize_text
from semanticflow.optimizer.m54_independence import assess_record
from semanticflow.optimizer.m54_rubric import (
    CALIBRATION_GATES,
    FOCUS_PREDICATES,
    CalibrationItem,
    CalibrationJudgment,
    CalibrationSubmissionError,
    build_calibration_items,
    calibration_agreement,
    validate_calibration_submission,
)
from semanticflow.optimizer.m54_sampling import (
    COHORT_CALIBRATION,
    COHORT_PILOT,
    COHORT_REPRESENTATIVE,
    COHORT_STRESS,
    WORKLOAD_SOURCES,
    HoldoutRecord,
    exact_text_sha256,
    sample_workload,
)
from semanticflow.optimizer.m531_protocol import canonical_hash
from semanticflow.optimizer.m534_review import HumanJudgment
from semanticflow.optimizer.m536_adjudication import (
    ApprovalEventError,
    ReviewIntakeError,
    _cell_judgment,
    _validate_actor,
    cohens_kappa,
    disagreement_kind,
    normalize_judgment,
)
from semanticflow.optimizer.m536_workbook import (
    Cell,
    Sheet,
    WorkbookFormatError,
    cell_text,
    read_workbook,
)
from semanticflow.optimizer.m541_protocol import _opening_window, opening_window_overlaps
from semanticflow.optimizer.m541_statistics import clopper_pearson_lower, clopper_pearson_upper

SCHEMA_VERSION = "m5.4.2-reviewer-calibration-v1"
PACKAGE_CREATED = datetime(2026, 12, 5, tzinfo=UTC)
ZIP_TIMESTAMP = (2026, 12, 5, 0, 0, 0)
EXCEL_CELL_LIMIT = 32_767
REVIEWER_SLOTS = ("REVIEWER_1", "REVIEWER_2")
ALLOWED_JUDGMENTS = tuple(judgment.value for judgment in HumanJudgment)
ATTESTATION_RESPONSE = "I CONFIRM"
INDEPENDENCE_STATEMENT = (
    "I made every judgment in this workbook myself, working alone. I did not see or discuss "
    "the other reviewer's judgments, any model or policy output, or any earlier labels, and I "
    "did not use an AI assistant to decide or write any judgment or rationale."
)
FREEZE_ATTESTATION = (
    "I reviewed the calibration agreement report and every adjudicated disagreement myself. "
    "This rubric decision is my own human decision; no AI system made it."
)
VARIANT_CURRENT = "A_current_calibration_set"
VARIANT_REVISED = "B_revised_calibration_candidate"
VARIANT_LETTERS = {VARIANT_CURRENT: "A", VARIANT_REVISED: "B"}
SHEET_README = "README"
SHEET_SUBMISSION = "Submission"
SHEET_ITEMS = "Items"
SHEET_LABELS = "Labels"
SHEET_RUBRIC = "Rubric_v4"
ITEM_COLUMNS = (
    "review_order",
    "calibration_item_id",
    "workload_id",
    "predicate_id",
    "predicate_instruction",
    "case_rules",
    "original_content",
    "judgment",
    "rationale",
    "interpretation_guidance",
    "query_predicate_ids",
    "query_semantics",
    "dataset",
    "evaluation_id",
    "content_sha256",
    "item_fingerprint",
    "rubric_version",
)
EDITABLE_ITEM_COLUMNS = ("judgment", "rationale")
LOCKED_ITEM_COLUMNS = tuple(c for c in ITEM_COLUMNS if c not in EDITABLE_ITEM_COLUMNS)
SUBMISSION_HEADER = ("field", "value", "instructions")
LOCKED_SUBMISSION_FIELDS = (
    "package_id",
    "variant",
    "reviewer_slot",
    "submission_identity",
    "rubric_version",
    "rubric_fingerprint",
    "item_set_fingerprint",
    "items",
)
EDITABLE_SUBMISSION_FIELDS = ("reviewer_id", "submitted_at_utc", "independence_attestation")
CSV_TEMPLATE_COLUMNS = (
    "calibration_item_id",
    "item_fingerprint",
    "content_sha256",
    "package_id",
    "reviewer_slot",
    "submission_identity",
    "reviewer_id",
    "submitted_at_utc",
    "independence_attestation",
    "judgment",
    "rationale",
    "state",
)
FORBIDDEN_WORKBOOK_TERMS = (
    "jev",
    "always_separate",
    "always_batch",
    "cost_risk_aware",
    "stability_aware",
    "fixed_margin",
    "provisional",
    "predicted",
    "model_output",
    "policy_result",
    "m536",
)
# The extended sampling quotas reproduce the frozen eligible prefix and expose the whole
# 2,000-record ranking window (stress picks are recovered from the frozen snapshot).
EXTENDED_WINDOW_QUOTAS = {
    "representative": 150,
    "calibration_random": 10,
    "pilot": 20,
    "window": 2_000,
    "calibration_boundary": 2_000,
    "stress": 0,
}
RULE_RANDOM = "seeded_sha256_rank_uniform"
RULE_BOUNDARY = "frozen_boundary_lexicon_in_rank_window"
REPLACEMENT_RULE_PREFIX = "m5.4.2_replacement_for_template_overlap:"


class CalibrationPackageError(ValueError):
    """A calibration package or candidate cannot be built with its integrity guarantees."""


# ---------------------------------------------------------------------------
# Deterministic XLSX writer (standard library only)
# ---------------------------------------------------------------------------

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_ESCAPE_LIKE = re.compile(r"_(?=x[0-9A-Fa-f]{4}_)")
_NEEDS_ESCAPE = re.compile("[\x00-\x08\x0b\x0c\x0d\x0e-\x1f￾￿]")
STYLE_DEFAULT, STYLE_HEADER, STYLE_LOCKED, STYLE_EDITABLE = 0, 1, 2, 3


@dataclass(frozen=True)
class SheetSpec:
    name: str
    rows: Sequence[Sequence[str]]
    widths: Sequence[float]
    editable: frozenset[tuple[int, int]] = frozenset()
    list_validations: tuple[tuple[str, tuple[str, ...]], ...] = ()
    protect: bool = True
    freeze_header: bool = True


def ooxml_text(value: str) -> str:
    """Encode text for a ``<t>`` element so the M5.3.6 reader returns it unchanged.

    Existing ``_xHHHH_``-like sequences are protected with ``_x005F_``; carriage returns and
    other characters XML 1.0 cannot carry become ``_xHHHH_`` escapes.
    """

    protected = _ESCAPE_LIKE.sub("_x005F_", value)
    encoded = _NEEDS_ESCAPE.sub(lambda match: f"_x{ord(match.group(0)):04X}_", protected)
    return escape(encoded)


def column_letter(index: int) -> str:
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def _row_height(values: Sequence[str], widths: Sequence[float]) -> float:
    lines = 1
    for value, width in zip(values, widths, strict=False):
        if not value:
            continue
        per_line = max(1, int(width * 1.1))
        lines = max(
            lines, sum(max(1, math.ceil(len(part) / per_line)) for part in value.split("\n"))
        )
    return float(min(409, max(15, 15 * lines)))


def _sheet_xml(spec: SheetSpec) -> bytes:
    rows = [list(row) for row in spec.rows]
    columns = max((len(row) for row in rows), default=1)
    last = f"{column_letter(columns - 1)}{max(1, len(rows))}"
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n',
        f'<worksheet xmlns="{MAIN_NS}" xmlns:r="{REL_NS}">',
        f'<dimension ref="A1:{last}"/>',
        '<sheetViews><sheetView workbookViewId="0">',
    ]
    if spec.freeze_header and len(rows) > 1:
        parts.append('<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>')
    parts.append('</sheetView></sheetViews><sheetFormatPr defaultRowHeight="15"/><cols>')
    for index, width in enumerate(spec.widths):
        parts.append(f'<col min="{index + 1}" max="{index + 1}" width="{width}" customWidth="1"/>')
    parts.append("</cols><sheetData>")
    for row_index, row in enumerate(rows):
        height = _row_height(row, spec.widths)
        parts.append(f'<row r="{row_index + 1}" ht="{height:.0f}" customHeight="1">')
        for column_index in range(columns):
            value = row[column_index] if column_index < len(row) else ""
            if len(value) > EXCEL_CELL_LIMIT:
                raise CalibrationPackageError("cell text exceeds the Excel cell limit")
            reference = f"{column_letter(column_index)}{row_index + 1}"
            if (row_index, column_index) in spec.editable:
                style = STYLE_EDITABLE
            elif row_index == 0:
                style = STYLE_HEADER
            else:
                style = STYLE_LOCKED
            if value == "":
                parts.append(f'<c r="{reference}" s="{style}"/>')
            else:
                parts.append(
                    f'<c r="{reference}" s="{style}" t="inlineStr"><is>'
                    f'<t xml:space="preserve">{ooxml_text(value)}</t></is></c>'
                )
        parts.append("</row>")
    parts.append("</sheetData>")
    if spec.protect:
        parts.append(
            '<sheetProtection sheet="1" objects="1" scenarios="1" formatColumns="0" '
            'formatRows="0"/>'
        )
    if spec.list_validations:
        parts.append(f'<dataValidations count="{len(spec.list_validations)}">')
        for reference, values in spec.list_validations:
            joined = ",".join(values)
            parts.append(
                '<dataValidation type="list" allowBlank="1" showInputMessage="1" '
                'showErrorMessage="1" errorTitle="Invalid judgment" '
                f'error={quoteattr("Choose one of: " + joined)} sqref="{reference}">'
                f"<formula1>{escape(quoteattr(joined))}</formula1></dataValidation>"
            )
        parts.append("</dataValidations>")
    parts.append(
        '<pageMargins left="0.5" right="0.5" top="0.5" bottom="0.5" header="0.3" footer="0.3"/>'
    )
    parts.append("</worksheet>")
    return "".join(parts).encode("utf-8")


_STYLES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    f'<styleSheet xmlns="{MAIN_NS}">'
    '<fonts count="2"><font><sz val="11"/><name val="Calibri"/><family val="2"/></font>'
    '<font><b/><sz val="11"/><name val="Calibri"/><family val="2"/></font></fonts>'
    '<fills count="4"><fill><patternFill patternType="none"/></fill>'
    '<fill><patternFill patternType="gray125"/></fill>'
    '<fill><patternFill patternType="solid"><fgColor rgb="FFFFF2CC"/><bgColor indexed="64"/>'
    "</patternFill></fill>"
    '<fill><patternFill patternType="solid"><fgColor rgb="FFD9E1F2"/><bgColor indexed="64"/>'
    "</patternFill></fill></fills>"
    '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
    '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>'
    "</cellStyleXfs>"
    '<cellXfs count="4"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
    '<xf numFmtId="49" fontId="1" fillId="3" borderId="0" xfId="0" applyNumberFormat="1" '
    'applyFont="1" applyFill="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>'
    '<xf numFmtId="49" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1" '
    'applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>'
    '<xf numFmtId="49" fontId="0" fillId="2" borderId="0" xfId="0" applyNumberFormat="1" '
    'applyFill="1" applyAlignment="1" applyProtection="1"><alignment vertical="top" '
    'wrapText="1"/><protection locked="0"/></xf></cellXfs>'
    '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
    "</styleSheet>"
)


def xlsx_bytes(sheets: Sequence[SheetSpec], *, title: str) -> bytes:
    """Write a workbook deterministically (fixed timestamps, fixed part order)."""

    names = [sheet.name for sheet in sheets]
    if len(set(names)) != len(names):
        raise CalibrationPackageError("duplicate sheet names")
    created = PACKAGE_CREATED.strftime("%Y-%m-%dT%H:%M:%SZ")
    overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{index}.xml" ContentType="application/'
        'vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for index in range(1, len(sheets) + 1)
    )
    parts: list[tuple[str, str | bytes]] = [
        (
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/'
            'vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/'
            'vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            f"{overrides}"
            '<Override PartName="/xl/styles.xml" ContentType="application/'
            'vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
            '<Override PartName="/docProps/core.xml" ContentType="application/'
            'vnd.openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" ContentType="application/'
            'vnd.openxmlformats-officedocument.extended-properties+xml"/>'
            "</Types>",
        ),
        (
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            f'<Relationships xmlns="{PKG_REL_NS}">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/'
            '2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/'
            'relationships/metadata/core-properties" Target="docProps/core.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/'
            '2006/relationships/extended-properties" Target="docProps/app.xml"/>'
            "</Relationships>",
        ),
        (
            "docProps/core.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/'
            'metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f"<dc:title>{escape(title)}</dc:title>"
            "<dc:creator>SemanticFlow M5.4.2 package generator</dc:creator>"
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{created}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{created}</dcterms:modified>'
            "</cp:coreProperties>",
        ),
        (
            "docProps/app.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/'
            'extended-properties"><Application>SemanticFlow</Application></Properties>',
        ),
        (
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            f'<workbook xmlns="{MAIN_NS}" xmlns:r="{REL_NS}"><bookViews>'
            '<workbookView activeTab="0"/></bookViews><sheets>'
            + "".join(
                f'<sheet name={quoteattr(name)} sheetId="{index}" r:id="rId{index}"/>'
                for index, name in enumerate(names, start=1)
            )
            + "</sheets></workbook>",
        ),
        (
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            f'<Relationships xmlns="{PKG_REL_NS}">'
            + "".join(
                f'<Relationship Id="rId{index}" Type="{REL_NS}/worksheet" '
                f'Target="worksheets/sheet{index}.xml"/>'
                for index in range(1, len(sheets) + 1)
            )
            + f'<Relationship Id="rId{len(sheets) + 1}" Type="{REL_NS}/styles" '
            'Target="styles.xml"/></Relationships>',
        ),
        ("xl/styles.xml", _STYLES),
        *(
            (f"xl/worksheets/sheet{index}.xml", _sheet_xml(sheet))
            for index, sheet in enumerate(sheets, start=1)
        ),
    ]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in parts:
            info = zipfile.ZipInfo(name, date_time=ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            payload = data.encode("utf-8") if isinstance(data, str) else data
            archive.writestr(info, payload, compresslevel=9)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Calibration packages
# ---------------------------------------------------------------------------


def item_set_fingerprint(items: Sequence[CalibrationItem]) -> str:
    return canonical_hash(
        sorted((item.calibration_item_id, item.item_fingerprint) for item in items)
    )


def package_id(variant: str, items: Sequence[CalibrationItem]) -> str:
    return f"m542cal_{VARIANT_LETTERS[variant]}_{item_set_fingerprint(items)[:16]}"


def submission_identity(package: str, slot: str) -> str:
    if slot not in REVIEWER_SLOTS:
        raise CalibrationPackageError(f"unknown reviewer slot {slot!r}")
    return "m542sub_" + canonical_hash({"package_id": package, "reviewer_slot": slot})[:24]


def item_row_values(item: CalibrationItem, order: int) -> dict[str, str]:
    return {
        "review_order": str(order),
        "calibration_item_id": item.calibration_item_id,
        "workload_id": item.workload_id,
        "predicate_id": item.predicate_id,
        "predicate_instruction": item.predicate_instruction,
        "case_rules": item.case_rules,
        "original_content": item.original_content,
        "judgment": "",
        "rationale": "",
        "interpretation_guidance": item.interpretation_guidance,
        "query_predicate_ids": item.query_predicate_ids,
        "query_semantics": item.query_semantics,
        "dataset": item.dataset,
        "evaluation_id": item.evaluation_id,
        "content_sha256": item.content_sha256,
        "item_fingerprint": item.item_fingerprint,
        "rubric_version": item.rubric_version,
    }


def _readme_rows(variant: str, slot: str, package: str, items: int) -> list[list[str]]:
    lines = [
        "SemanticFlow M5.4.2 reviewer calibration (rubric v4 draft)",
        f"Your reviewer slot: {slot}. Package: {package}. Variant: {variant}. Items: {items}.",
        "",
        "PURPOSE",
        "You are helping test whether the draft rubric is clear enough for two people to "
        "apply it the same way. Each item is one message, review, or banking query paired "
        "with one yes/no question (a predicate). There are no right answers on this sheet "
        "and nothing here was produced by a model.",
        "",
        "HOW TO LABEL",
        "1. Open the Items sheet. Read original_content and the predicate_instruction.",
        "2. Read case_rules (when present) and the interpretation_guidance. The Rubric_v4 and "
        "Labels sheets give the full wording.",
        "3. In the yellow judgment cell choose exactly one of: TRUE, FALSE, AMBIGUOUS, "
        "INSUFFICIENT_EVIDENCE, INVALID_ITEM.",
        "4. In the yellow rationale cell write a short reason in your own words (one or two "
        "sentences). A rationale is required for every item.",
        "5. Judge each predicate on its own. A query combines its predicates with AND, but "
        "you never judge the query.",
        "",
        "INDEPENDENCE RULES",
        "- Work alone. Do not discuss items, judgments, or the rubric with the other reviewer "
        "until both submissions are recorded.",
        "- Do not look for model predictions, policy results, or earlier labels, and do not "
        "use an AI assistant to make or word any judgment or rationale.",
        "- Do not search the internet for the texts. Judge only what the text says.",
        "- If an item is unclear, choose the label that fits (often AMBIGUOUS or "
        "INSUFFICIENT_EVIDENCE) and explain why in the rationale. Do not ask the other "
        "reviewer.",
        "",
        "SUBMITTING",
        "1. Fill every judgment and rationale cell.",
        "2. On the Submission sheet enter your own reviewer_id (your name or initials, the "
        "same identifier you will use for all later reviews).",
        "3. Enter submitted_at_utc: the actual UTC time when you finish, for example "
        "2026-12-10T14:05:00Z. Do not back-date or estimate a different time.",
        "4. Type I CONFIRM in independence_attestation to confirm the statement shown there.",
        "5. Save the workbook as .xlsx (keep all sheets) and return it to the researcher.",
        "",
        "Only the yellow cells are editable. All other cells carry frozen wording, "
        "identifiers, and hashes that the intake checks; a submission with a changed locked "
        "cell is rejected. Items are matched by calibration_item_id.",
    ]
    return [["Instructions"], *([line] for line in lines)]


def _submission_rows(
    variant: str,
    slot: str,
    package: str,
    rubric: Mapping[str, Any],
    items: Sequence[CalibrationItem],
) -> list[list[str]]:
    locked = {
        "package_id": package,
        "variant": variant,
        "reviewer_slot": slot,
        "submission_identity": submission_identity(package, slot),
        "rubric_version": str(rubric["schema_version"]),
        "rubric_fingerprint": str(rubric["rubric_fingerprint"]),
        "item_set_fingerprint": item_set_fingerprint(items),
        "items": str(len(items)),
    }
    notes = {
        "reviewer_id": "Your own identifier (name or initials). Not a role name and not an AI.",
        "submitted_at_utc": "Actual UTC time when you finish, e.g. 2026-12-10T14:05:00Z.",
        "independence_attestation": (
            f"Type {ATTESTATION_RESPONSE} to confirm: {INDEPENDENCE_STATEMENT}"
        ),
    }
    rows = [list(SUBMISSION_HEADER)]
    rows += [[name, value, "frozen; do not edit"] for name, value in locked.items()]
    rows += [[name, "", notes[name]] for name in EDITABLE_SUBMISSION_FIELDS]
    return rows


def _label_rows(rubric: Mapping[str, Any]) -> list[list[str]]:
    usage = {
        "TRUE": "Use when the text states the predicate or clearly entails it.",
        "FALSE": "Use when the text contradicts the predicate or does not entail it. Absence of "
        "support is FALSE, not AMBIGUOUS.",
        "AMBIGUOUS": "Use only when the text itself supports two reasonable readings that lead "
        "to different judgments. Say which two readings in the rationale.",
        "INSUFFICIENT_EVIDENCE": "Use when deciding needs context that is not in the text "
        "(for example, an attachment or earlier message).",
        "INVALID_ITEM": "Use when the text is unreadable, empty, or outside the dataset's scope.",
    }
    rows = [["judgment", "rubric_definition", "how_to_use"]]
    rows += [[name, str(rubric["judgment_use"][name]), usage[name]] for name in ALLOWED_JUDGMENTS]
    semantics = rubric.get("query_semantics", {})
    rows.append(["", "", ""])
    rows.append(
        [
            "Query semantics",
            str(semantics.get("operator", "AND")),
            "Each item asks about one predicate. Queries combine predicates with AND; that is "
            "computed later and is not your task.",
        ]
    )
    return rows


def _rubric_rows(rubric: Mapping[str, Any]) -> list[list[str]]:
    header = [
        "dataset",
        "predicate_id",
        "instruction",
        "positive",
        "negative",
        "ambiguous",
        "insufficient_evidence",
        "negation",
        "v4_case_rules",
        "synthetic_boundary_examples",
        "dataset_guidance",
    ]
    rows = [header]
    for dataset, values in sorted(rubric["datasets"].items()):
        for predicate, spec in sorted(values["predicates"].items()):
            rules = "\n".join(
                f"- {rule['case']} -> {rule['judgment']} ({rule['rule']})"
                for rule in spec.get("v4_clarifications", [])
            )
            examples = "\n".join(
                f'- "{example["text"]}" -> {example["judgment"]}'
                for example in spec.get("boundary_examples", [])
                if example.get("source") == "synthetic_v4"
            )
            rows.append(
                [
                    dataset,
                    predicate,
                    str(spec["instruction"]),
                    str(spec.get("positive", "")),
                    str(spec.get("negative", "")),
                    str(spec.get("ambiguous", "")),
                    str(spec.get("insufficient_evidence", "")),
                    str(spec.get("negation", "")),
                    rules,
                    examples,
                    str(values["guidance"]),
                ]
            )
    return rows


def reviewer_workbook(
    variant: str,
    slot: str,
    items: Sequence[CalibrationItem],
    rubric: Mapping[str, Any],
) -> bytes:
    """One blank reviewer workbook. Item content is identical for both slots."""

    package = package_id(variant, items)
    rows = [list(ITEM_COLUMNS)]
    for order, item in enumerate(items, start=1):
        values = item_row_values(item, order)
        rows.append([values[column] for column in ITEM_COLUMNS])
    editable_columns = [ITEM_COLUMNS.index(name) for name in EDITABLE_ITEM_COLUMNS]
    judgment_letter = column_letter(ITEM_COLUMNS.index("judgment"))
    item_widths = {
        "predicate_instruction": 45,
        "case_rules": 45,
        "original_content": 70,
        "judgment": 24,
        "rationale": 45,
        "interpretation_guidance": 45,
    }
    submission = _submission_rows(variant, slot, package, rubric, items)
    submission_editable = frozenset(
        (row, 1)
        for row, values in enumerate(submission)
        if row > 0 and values[0] in EDITABLE_SUBMISSION_FIELDS
    )
    sheets = [
        SheetSpec(
            SHEET_README,
            _readme_rows(variant, slot, package, len(items)),
            [120],
            freeze_header=False,
        ),
        SheetSpec(SHEET_SUBMISSION, submission, [26, 50, 90], editable=submission_editable),
        SheetSpec(
            SHEET_ITEMS,
            rows,
            [item_widths.get(name, 18) for name in ITEM_COLUMNS],
            editable=frozenset(
                (row, column) for row in range(1, len(rows)) for column in editable_columns
            ),
            list_validations=(
                (f"{judgment_letter}2:{judgment_letter}{len(rows)}", ALLOWED_JUDGMENTS),
            ),
        ),
        SheetSpec(SHEET_LABELS, _label_rows(rubric), [24, 60, 90]),
        SheetSpec(SHEET_RUBRIC, _rubric_rows(rubric), [20, 26, 50, 30, 30, 30, 30, 22, 70, 60, 60]),
    ]
    return xlsx_bytes(sheets, title=f"SemanticFlow M5.4.2 calibration {slot}")


def import_template_rows(
    variant: str, slot: str, items: Sequence[CalibrationItem]
) -> list[dict[str, str]]:
    package = package_id(variant, items)
    identity = submission_identity(package, slot)
    return [
        {
            "calibration_item_id": item.calibration_item_id,
            "item_fingerprint": item.item_fingerprint,
            "content_sha256": item.content_sha256,
            "package_id": package,
            "reviewer_slot": slot,
            "submission_identity": identity,
            "reviewer_id": "",
            "submitted_at_utc": "",
            "independence_attestation": "",
            "judgment": "",
            "rationale": "",
            "state": "DRAFT",
        }
        for item in items
    ]


def workbook_text_corpus(data: bytes) -> str:
    """All cell text of a workbook (for blinding and disclosure checks)."""

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        texts = []
        for name in sorted(archive.namelist()):
            if name.startswith("xl/worksheets/") or name == "docProps/core.xml":
                root = ElementTree.fromstring(archive.read(name))
                texts.extend(element.text or "" for element in root.iter() if element.text)
    return "\n".join(texts)


def blinding_check(data: bytes, items: Sequence[CalibrationItem]) -> dict[str, Any]:
    """Confirm a reviewer workbook carries no model, policy, or prior-label content."""

    workbook = read_workbook(io.BytesIO(data))
    header = workbook.sheet(SHEET_ITEMS).header()
    corpus = workbook_text_corpus(data).casefold()
    item_text = "\n".join(
        " ".join((item.original_content, item.predicate_instruction, item.case_rules))
        for item in items
    ).casefold()
    hits = sorted(
        term for term in FORBIDDEN_WORKBOOK_TERMS if term in corpus and term not in item_text
    )
    judgments = [cell_text(row["judgment"]) for _, row in workbook.sheet(SHEET_ITEMS).records()]
    rationales = [cell_text(row["rationale"]) for _, row in workbook.sheet(SHEET_ITEMS).records()]
    result = {
        "item_columns": list(header),
        "item_columns_expected": header == ITEM_COLUMNS,
        "forbidden_terms_found": hits,
        "prefilled_judgments": sum(bool(value) for value in judgments),
        "prefilled_rationales": sum(bool(value) for value in rationales),
        "sheets": list(workbook.sheet_names),
    }
    result["passed"] = (
        result["item_columns_expected"]
        and not hits
        and result["prefilled_judgments"] == 0
        and result["prefilled_rationales"] == 0
    )
    return result


# ---------------------------------------------------------------------------
# Revised calibration candidate (option 2 of the template-overlap decision)
# ---------------------------------------------------------------------------


def _template_overlap(text: str, others: Sequence[HoldoutRecord]) -> list[str]:
    window = _opening_window(text)
    corpus = " " + normalize_text(text) + " "
    hits = []
    for other in others:
        other_window = _opening_window(other.text)
        other_corpus = " " + normalize_text(other.text) + " "
        if (window is not None and window in other_corpus) or (
            other_window is not None and other_window in corpus
        ):
            hits.append(other.evaluation_id)
    return hits


def cross_cohort_calibration_overlaps(records: Sequence[HoldoutRecord]) -> list[dict[str, Any]]:
    """Opening-window overlaps between calibration and non-calibration records."""

    return [
        row
        for row in opening_window_overlaps(records)
        if (row["quoted_cohort"] == COHORT_CALIBRATION)
        != (row["containing_cohort"] == COHORT_CALIBRATION)
    ]


def revised_calibration_candidate(
    holdout: Sequence[HoldoutRecord], snapshots: Any, registry: Any
) -> tuple[list[HoldoutRecord], dict[str, Any]]:
    """Replace calibration records that share a template opening with evaluated records.

    Replacements come from the same workload's frozen ranking window (the eligible records
    the M5.4 sampler already screened for exposure, prior-snapshot overlap, and both
    near-duplicate rules against the whole holdout), in the order of the replaced record's
    own selection rule: seeded rank for uniform calibration records, boundary-lexicon order
    for boundary records. A candidate is skipped if it belongs to the holdout, shares a
    12-word opening with any holdout record or chosen replacement, or is not qualified by the
    exposure registry. The holdout snapshot is not modified.
    """

    by_id = {record.evaluation_id: record for record in holdout}
    overlaps = cross_cohort_calibration_overlaps(holdout)
    removed_ids = sorted(
        {
            row["quoted_evaluation_id"]
            if row["quoted_cohort"] == COHORT_CALIBRATION
            else row["containing_evaluation_id"]
            for row in overlaps
        }
    )
    evaluated_ids = sorted(
        {
            row["quoted_evaluation_id"]
            if row["quoted_cohort"] != COHORT_CALIBRATION
            else row["containing_evaluation_id"]
            for row in overlaps
        }
    )
    removed = [by_id[value] for value in removed_ids]
    referenced = set(registry.references)
    replacements: list[HoldoutRecord] = []
    workload_reports = {}
    for workload in sorted({record.workload_id for record in removed}):
        source = next(s for s in WORKLOAD_SOURCES if s.workload_id == workload)
        sample = sample_workload(
            source,
            snapshots,
            referenced,
            quoted=registry.quoted,
            quotas=EXTENDED_WINDOW_QUOTAS,
        )
        frozen = [r for r in holdout if r.workload_id == workload]
        frozen_sources = {r.source_record_id for r in frozen}
        prefix = {
            cohort: sorted(
                r.source_record_id
                for r in sample.records
                if r.cohort == cohort and r.selection_rule == RULE_RANDOM
            )
            for cohort in (COHORT_REPRESENTATIVE, COHORT_CALIBRATION, COHORT_PILOT)
        }
        expected_prefix = {
            cohort: sorted(
                r.source_record_id
                for r in frozen
                if r.cohort == cohort and r.selection_rule == RULE_RANDOM
            )
            for cohort in prefix
        }
        window = [r for r in sample.records if r.selection_rule == RULE_BOUNDARY]
        boundary_order = sorted(window, key=lambda r: (-r.selection_score, r.rank_position))
        rank_order = sorted(window, key=lambda r: r.rank_position)
        frozen_boundary = sorted(
            r.source_record_id
            for r in frozen
            if r.cohort == COHORT_CALIBRATION and r.selection_rule == RULE_BOUNDARY
        )
        frozen_stress = {r.source_record_id for r in frozen if r.cohort == COHORT_STRESS}
        window_sources = {r.source_record_id for r in window}
        checks = {
            "eligible_prefix_reproduces_frozen_holdout": prefix == expected_prefix,
            "boundary_picks_reproduce_frozen_calibration": sorted(
                r.source_record_id for r in boundary_order[: len(frozen_boundary)]
            )
            == frozen_boundary,
            "frozen_stress_records_inside_window": frozen_stress <= window_sources,
            "window_size": len(window) == EXTENDED_WINDOW_QUOTAS["window"],
        }
        if not all(checks.values()):
            raise CalibrationPackageError(
                f"{workload}: the frozen sampler does not reproduce the holdout: {checks}"
            )
        skipped: Counter[str] = Counter()
        chosen_rows = []
        comparison = list(frozen)
        for old in sorted(
            (r for r in removed if r.workload_id == workload), key=lambda r: r.rank_position
        ):
            order = rank_order if old.selection_rule == RULE_RANDOM else boundary_order
            replacement = None
            for candidate in order:
                if candidate.source_record_id in frozen_sources:
                    skipped["holdout_member"] += 1
                    continue
                if any(candidate.source_record_id == r.source_record_id for r in replacements):
                    skipped["already_chosen"] += 1
                    continue
                if _template_overlap(candidate.text, comparison):
                    skipped["shares_12_word_opening_with_holdout_or_replacement"] += 1
                    continue
                assessment = assess_record(
                    candidate.record_id, candidate.text, registry, provenance_valid=True
                )
                if assessment.qualification != "QUALIFIED_FOR_INDEPENDENT_EVALUATION":
                    skipped["not_qualified_by_exposure_registry"] += 1
                    continue
                replacement = dataclasses.replace(
                    candidate,
                    cohort=COHORT_CALIBRATION,
                    selection_rule=REPLACEMENT_RULE_PREFIX + old.selection_rule,
                    selection_score=(
                        candidate.selection_score if old.selection_rule == RULE_BOUNDARY else 0.0
                    ),
                )
                break
            if replacement is None:
                raise CalibrationPackageError(f"{workload}: no eligible replacement remains")
            replacements.append(replacement)
            comparison.append(replacement)
            chosen_rows.append(
                {
                    "replaced_evaluation_id": old.evaluation_id,
                    "replaced_selection_rule": old.selection_rule,
                    "replaced_rank_position": old.rank_position,
                    "replacement_evaluation_id": replacement.evaluation_id,
                    "replacement_record_id": replacement.record_id,
                    "replacement_source_record_id": replacement.source_record_id,
                    "replacement_rank_position": replacement.rank_position,
                    "replacement_selection_rule": replacement.selection_rule,
                    "replacement_selection_score": replacement.selection_score,
                    "replacement_content_sha256": replacement.exact_text_sha256,
                    "replacement_exposure_qualification": "QUALIFIED_FOR_INDEPENDENT_EVALUATION",
                }
            )
        workload_reports[workload] = {
            "sampler_reproduction_checks": checks,
            "window_records_available": len(window),
            "replacements": chosen_rows,
            "candidates_skipped": dict(sorted(skipped.items())),
        }
    retained = [
        r for r in holdout if r.cohort == COHORT_CALIBRATION and r.evaluation_id not in removed_ids
    ]
    candidate = sorted([*retained, *replacements], key=lambda r: r.evaluation_id)
    evaluated = [r for r in holdout if r.cohort != COHORT_CALIBRATION]
    remaining = cross_cohort_calibration_overlaps([*evaluated, *candidate])
    within = [
        row
        for row in opening_window_overlaps(candidate)
        if row["quoted_cohort"] == row["containing_cohort"] == COHORT_CALIBRATION
    ]
    if remaining:
        raise CalibrationPackageError("revised candidate still overlaps evaluated records")
    report = {
        "rule": (
            "replace each calibration record sharing a 12-word normalized opening with a "
            "non-calibration holdout record (the M5.4.1 diagnostic rule) by the next eligible "
            "record of the same workload under the replaced record's own selection rule"
        ),
        "overlap_pairs_in_v1": len(overlaps),
        "calibration_records_replaced": removed_ids,
        "evaluated_records_involved": evaluated_ids,
        "evaluated_records_involved_by_cohort": dict(
            sorted(Counter(by_id[value].cohort for value in evaluated_ids).items())
        ),
        "per_workload": workload_reports,
        "records": len(candidate),
        "records_by_workload": dict(sorted(Counter(r.workload_id for r in candidate).items())),
        "remaining_cross_cohort_overlap_pairs": len(remaining),
        "within_calibration_opening_overlap_pairs": len(within),
        "holdout_snapshot_modified": False,
        "representative_membership_changed": False,
    }
    return candidate, report


# ---------------------------------------------------------------------------
# Reviewer intake
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackageReference:
    """Locked values of a published blank workbook (the intake reference)."""

    fields: Mapping[str, str]
    items: Mapping[str, Mapping[str, str]]
    order: tuple[str, ...]

    @property
    def slot(self) -> str:
        return self.fields["reviewer_slot"]

    def calibration_items(self) -> list[CalibrationItem]:
        return [
            CalibrationItem(
                calibration_item_id=item_id,
                item_fingerprint=values["item_fingerprint"],
                rubric_version=values["rubric_version"],
                dataset=values["dataset"],
                workload_id=values["workload_id"],
                evaluation_id=values["evaluation_id"],
                content_sha256=values["content_sha256"],
                predicate_id=values["predicate_id"],
                predicate_instruction=values["predicate_instruction"],
                interpretation_guidance=values["interpretation_guidance"],
                case_rules=values["case_rules"],
                original_content=values["original_content"],
                query_predicate_ids=values["query_predicate_ids"],
                query_semantics=values["query_semantics"],
            )
            for item_id in self.order
            for values in (self.items[item_id],)
        ]


def _submission_cells(sheet: Sheet) -> dict[str, Cell | None]:
    if sheet.header() != SUBMISSION_HEADER:
        raise WorkbookFormatError("Submission sheet header differs from the package")
    output: dict[str, Cell | None] = {}
    for _, row in sheet.records():
        name = cell_text(row["field"])
        if name in output:
            raise WorkbookFormatError(f"Submission field {name!r} repeated")
        output[name] = row["value"]
    return output


def read_package_reference(source: Path | str | bytes) -> PackageReference:
    workbook = read_workbook(io.BytesIO(source) if isinstance(source, bytes) else source)
    cells = _submission_cells(workbook.sheet(SHEET_SUBMISSION))
    fields = {name: cell_text(cells.get(name)) for name in LOCKED_SUBMISSION_FIELDS}
    sheet = workbook.sheet(SHEET_ITEMS)
    if sheet.header() != ITEM_COLUMNS:
        raise WorkbookFormatError("reference Items header differs from the package layout")
    items: dict[str, dict[str, str]] = {}
    order = []
    for _, row in sheet.records():
        values = {name: cell_text(row[name]) for name in LOCKED_ITEM_COLUMNS}
        items[values["calibration_item_id"]] = values
        order.append(values["calibration_item_id"])
    return PackageReference(fields=fields, items=items, order=tuple(order))


@dataclass(frozen=True)
class IntakeResult:
    status: str
    errors: tuple[str, ...]
    reviewer_slot: str
    package_id: str
    reviewer_id: str | None
    submitted_at_utc: str | None
    judgments: tuple[CalibrationJudgment, ...]
    excel_boolean_judgments: int
    source_sha256: str
    source_format: str
    workbook_modified_utc: str | None = None

    @property
    def accepted(self) -> bool:
        return self.status == "ACCEPTED"

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "errors": list(self.errors[:50]),
            "error_count": len(self.errors),
            "reviewer_slot": self.reviewer_slot,
            "package_id": self.package_id,
            "reviewer_id": self.reviewer_id,
            "submitted_at_utc": self.submitted_at_utc,
            "items_accepted": len(self.judgments),
            "judgment_counts": dict(
                sorted(Counter(j.judgment.value for j in self.judgments).items())
            ),
            "excel_boolean_judgments_normalized": self.excel_boolean_judgments,
            "source_sha256": self.source_sha256,
            "source_format": self.source_format,
            "workbook_last_saved_utc_informational": self.workbook_modified_utc,
        }


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("timestamp must carry an explicit UTC offset (Z or +00:00)")
    return parsed


def _check_submission_meta(
    reviewer_id: str,
    submitted: str,
    attestation: str,
    errors: list[str],
    now: datetime,
) -> None:
    try:
        _validate_actor(reviewer_id, "reviewer_id")
    except ApprovalEventError as error:
        errors.append(str(error))
    if reviewer_id.strip().upper() in REVIEWER_SLOTS:
        errors.append("reviewer_id must be the reviewer's own identifier, not the slot name")
    try:
        moment = _parse_utc(submitted)
        if moment < PACKAGE_CREATED:
            errors.append("submitted_at_utc precedes the calibration package")
        elif moment > now + timedelta(minutes=5):
            errors.append("submitted_at_utc lies in the future")
    except ValueError as error:
        errors.append(f"submitted_at_utc invalid ({error}); use e.g. 2026-12-10T14:05:00Z")
    if attestation.strip().upper() != ATTESTATION_RESPONSE:
        errors.append(f"independence_attestation must read {ATTESTATION_RESPONSE}")


def _finish(
    *,
    reference: PackageReference,
    entries: Mapping[str, tuple[HumanJudgment, str]],
    reviewer_id: str,
    submitted: str,
    errors: list[str],
    boolean_count: int,
    sha: str,
    source_format: str,
    now: datetime,
    modified: str | None = None,
) -> IntakeResult:
    judgments: tuple[CalibrationJudgment, ...] = ()
    if not errors:
        rows = [
            {
                "calibration_item_id": item_id,
                "item_fingerprint": reference.items[item_id]["item_fingerprint"],
                "reviewer_id": reviewer_id,
                "submitted_at_utc": submitted,
                "judgment": entries[item_id][0].value,
                "rationale": entries[item_id][1],
                "state": "SUBMITTED",
            }
            for item_id in reference.order
        ]
        try:
            judgments = tuple(
                validate_calibration_submission(rows, reference.calibration_items(), now=now)
            )
        except CalibrationSubmissionError as error:
            errors.append(f"m54_rubric validation: {error}")
    return IntakeResult(
        status="ACCEPTED" if not errors else "REJECTED",
        errors=tuple(errors),
        reviewer_slot=reference.slot,
        package_id=reference.fields["package_id"],
        reviewer_id=reviewer_id or None,
        submitted_at_utc=submitted or None,
        judgments=judgments if not errors else (),
        excel_boolean_judgments=boolean_count,
        source_sha256=sha,
        source_format=source_format,
        workbook_modified_utc=modified,
    )


def _coverage_errors(seen: Counter[str], reference: PackageReference) -> list[str]:
    errors = []
    duplicates = sorted(item for item, count in seen.items() if count > 1)
    unknown = sorted(set(seen) - set(reference.items))
    missing = sorted(set(reference.items) - set(seen))
    if duplicates:
        errors.append(f"duplicate items: {duplicates[:5]} ({len(duplicates)} total)")
    if unknown:
        errors.append(f"unknown items: {unknown[:5]} ({len(unknown)} total)")
    if missing:
        errors.append(f"missing items: {missing[:5]} ({len(missing)} total)")
    return errors


def _core_modified(data: bytes) -> str | None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if "docProps/core.xml" not in archive.namelist():
                return None
            raw = archive.read("docProps/core.xml")
        if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
            return None
        root = ElementTree.fromstring(raw)
    except (zipfile.BadZipFile, ElementTree.ParseError, KeyError):
        return None
    for element in root.iter():
        if element.tag.endswith("}modified"):
            return element.text
    return None


def validate_workbook_submission(
    source: Path | str | bytes, reference: PackageReference, *, now: datetime | None = None
) -> IntakeResult:
    """Validate a returned reviewer workbook against the published blank of its slot."""

    current = now or datetime.now(UTC)
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    errors: list[str] = []
    try:
        if not zipfile.is_zipfile(io.BytesIO(data)):
            raise WorkbookFormatError("the submission is not an XLSX (ZIP) workbook")
        workbook = read_workbook(io.BytesIO(data))
        cells = _submission_cells(workbook.sheet(SHEET_SUBMISSION))
        sheet = workbook.sheet(SHEET_ITEMS)
        if sheet.header() != ITEM_COLUMNS:
            raise WorkbookFormatError("Items sheet header differs from the package layout")
        records = sheet.records()
    except WorkbookFormatError as error:
        return _finish(
            reference=reference,
            entries={},
            reviewer_id="",
            submitted="",
            errors=[f"unreadable workbook: {error}"],
            boolean_count=0,
            sha=sha,
            source_format="xlsx",
            now=current,
        )
    for name in LOCKED_SUBMISSION_FIELDS:
        try:
            value = cell_text(cells.get(name))
        except WorkbookFormatError:
            value = None
        if value != reference.fields[name]:
            errors.append(f"Submission field {name} differs from the package")
    meta = {}
    for name in EDITABLE_SUBMISSION_FIELDS:
        cell = cells.get(name)
        if cell is not None and cell.formula is not None:
            errors.append(f"Submission field {name} is a formula")
        try:
            meta[name] = cell_text(cell).strip()
        except WorkbookFormatError:
            errors.append(f"Submission field {name} must be text")
            meta[name] = ""
    _check_submission_meta(
        meta["reviewer_id"],
        meta["submitted_at_utc"],
        meta["independence_attestation"],
        errors,
        current,
    )
    seen: Counter[str] = Counter()
    entries: dict[str, tuple[HumanJudgment, str]] = {}
    booleans = 0
    for number, row in records:
        try:
            item_id = cell_text(row["calibration_item_id"])
        except WorkbookFormatError:
            errors.append(f"row {number}: calibration_item_id is not text")
            continue
        seen[item_id] += 1
        expected = reference.items.get(item_id)
        if expected is None:
            continue
        for column in LOCKED_ITEM_COLUMNS:
            try:
                value = cell_text(row[column])
            except WorkbookFormatError:
                value = None
            if value != expected[column]:
                errors.append(f"{item_id}: locked column {column} was changed")
        if exact_text_sha256(expected["original_content"]) != expected["content_sha256"]:
            errors.append(f"{item_id}: reference content hash mismatch")
        try:
            normalized = _cell_judgment(row["judgment"])
        except ReviewIntakeError as error:
            errors.append(f"{item_id}: {error}")
            continue
        booleans += normalized.raw_type == "excel_boolean"
        rationale_cell = row["rationale"]
        if rationale_cell is not None and rationale_cell.formula is not None:
            errors.append(f"{item_id}: rationale is a formula")
            continue
        try:
            rationale = cell_text(rationale_cell).strip()
        except WorkbookFormatError:
            errors.append(f"{item_id}: rationale must be text")
            continue
        if not rationale:
            errors.append(f"{item_id}: rationale missing")
            continue
        entries[item_id] = (normalized.judgment, rationale)
    errors.extend(_coverage_errors(seen, reference))
    return _finish(
        reference=reference,
        entries=entries,
        reviewer_id=meta["reviewer_id"],
        submitted=meta["submitted_at_utc"],
        errors=errors,
        boolean_count=booleans,
        sha=sha,
        source_format="xlsx",
        now=current,
        modified=_core_modified(data),
    )


def validate_csv_submission(
    rows: Sequence[Mapping[str, str]],
    reference: PackageReference,
    *,
    source_sha256: str,
    now: datetime | None = None,
) -> IntakeResult:
    """Validate a filled CSV import template against the published blank of its slot."""

    current = now or datetime.now(UTC)
    errors: list[str] = []
    if rows and tuple(rows[0]) != CSV_TEMPLATE_COLUMNS:
        errors.append("CSV columns differ from the import template")
    constant = {}
    for name in ("reviewer_id", "submitted_at_utc", "independence_attestation"):
        values = {str(row.get(name, "")).strip() for row in rows}
        if len(values) != 1:
            errors.append(f"{name} must be identical on every row")
        constant[name] = sorted(values)[0] if values else ""
    _check_submission_meta(
        constant["reviewer_id"],
        constant["submitted_at_utc"],
        constant["independence_attestation"],
        errors,
        current,
    )
    seen: Counter[str] = Counter()
    entries: dict[str, tuple[HumanJudgment, str]] = {}
    for row in rows:
        item_id = str(row.get("calibration_item_id", ""))
        seen[item_id] += 1
        expected = reference.items.get(item_id)
        if expected is None:
            continue
        for column in ("item_fingerprint", "content_sha256"):
            if row.get(column) != expected[column]:
                errors.append(f"{item_id}: {column} differs from the package")
        for column, value in (
            ("package_id", reference.fields["package_id"]),
            ("reviewer_slot", reference.fields["reviewer_slot"]),
            ("submission_identity", reference.fields["submission_identity"]),
        ):
            if row.get(column) != value:
                errors.append(f"{item_id}: {column} differs from the package")
        if row.get("state") != "SUBMITTED":
            errors.append(f"{item_id}: state must be SUBMITTED")
        try:
            judgment = normalize_judgment(row.get("judgment"), "text").judgment
        except ReviewIntakeError as error:
            errors.append(f"{item_id}: {error}")
            continue
        rationale = str(row.get("rationale", "")).strip()
        if not rationale:
            errors.append(f"{item_id}: rationale missing")
            continue
        entries[item_id] = (judgment, rationale)
    errors.extend(_coverage_errors(seen, reference))
    return _finish(
        reference=reference,
        entries=entries,
        reviewer_id=constant["reviewer_id"],
        submitted=constant["submitted_at_utc"],
        errors=errors,
        boolean_count=0,
        sha=source_sha256,
        source_format="csv",
        now=current,
    )


def validate_submission_pair(first: IntakeResult, second: IntakeResult) -> dict[str, Any]:
    """Two accepted, distinct, independently attributed submissions of one package."""

    problems = []
    if not (first.accepted and second.accepted):
        problems.append("both submissions must be ACCEPTED")
    if {first.reviewer_slot, second.reviewer_slot} != set(REVIEWER_SLOTS):
        problems.append("submissions must come from REVIEWER_1 and REVIEWER_2")
    if first.package_id != second.package_id:
        problems.append("submissions belong to different packages")
    if (first.reviewer_id or "").casefold() == (second.reviewer_id or "").casefold():
        problems.append("the two submissions name the same reviewer")
    if first.source_sha256 == second.source_sha256:
        problems.append("the two submissions are the same file")
    left = {j.calibration_item_id: j for j in first.judgments}
    right = {j.calibration_item_id: j for j in second.judgments}
    identical_rationales = sorted(
        item
        for item in set(left) & set(right)
        if len(left[item].rationale) >= 20
        and left[item].rationale.casefold() == right[item].rationale.casefold()
    )
    return {
        "status": "VALID_PAIR" if not problems else "INVALID_PAIR",
        "problems": problems,
        "independence_flags": {
            "identical_rationales_of_20_or_more_characters": len(identical_rationales),
            "items": identical_rationales[:20],
            "note": (
                "Identical free-text rationales are flagged for the researcher's attention; "
                "they are not treated as proof of collusion and do not change any judgment."
            ),
        },
    }


# ---------------------------------------------------------------------------
# Agreement and rubric readiness
# ---------------------------------------------------------------------------

UNRESOLVED_JUDGMENTS = (
    HumanJudgment.AMBIGUOUS,
    HumanJudgment.INSUFFICIENT_EVIDENCE,
    HumanJudgment.INVALID_ITEM,
)


def _agreement_block(pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    agreements = sum(a == b for a, b in pairs)
    total = len(pairs)
    return {
        "items": total,
        "agreements": agreements,
        "raw_agreement": agreements / total if total else None,
        "raw_agreement_exact_95_interval": (
            [
                clopper_pearson_lower(agreements, total, 0.975),
                clopper_pearson_upper(agreements, total, 0.975),
            ]
            if total
            else None
        ),
        "cohens_kappa": cohens_kappa(list(pairs)),
    }


def agreement_report(
    first: IntakeResult, second: IntakeResult, reference: PackageReference
) -> dict[str, Any]:
    """Deterministic two-reviewer agreement; gates from ``m54_rubric`` (never a freeze)."""

    pair = validate_submission_pair(first, second)
    if pair["status"] != "VALID_PAIR":
        raise CalibrationSubmissionError(f"invalid submission pair: {pair['problems']}")
    ordered = sorted((first, second), key=lambda r: r.reviewer_slot)
    gates = calibration_agreement(ordered[0].judgments, ordered[1].judgments)
    left = {j.calibration_item_id: j for j in ordered[0].judgments}
    right = {j.calibration_item_id: j for j in ordered[1].judgments}
    items = reference.items
    rows = []
    for item_id in reference.order:
        a, b = left[item_id], right[item_id]
        rows.append(
            {
                "calibration_item_id": item_id,
                "workload_id": items[item_id]["workload_id"],
                "predicate_id": items[item_id]["predicate_id"],
                "reviewer_1": a.judgment.value,
                "reviewer_2": b.judgment.value,
                "kind": disagreement_kind(a.judgment, b.judgment),
                "case_rules_present": bool(items[item_id]["case_rules"]),
                "rationale_reviewer_1": a.rationale,
                "rationale_reviewer_2": b.rationale,
            }
        )
    by_workload: dict[str, list[tuple[str, str]]] = defaultdict(list)
    by_predicate: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for row in rows:
        by_workload[row["workload_id"]].append((row["reviewer_1"], row["reviewer_2"]))
        by_predicate[row["predicate_id"]].append((row["reviewer_1"], row["reviewer_2"]))
    unresolved = {
        slot: {
            "overall": sum(j.judgment in UNRESOLVED_JUDGMENTS for j in result.judgments)
            / len(result.judgments),
            "by_judgment": {
                value.value: sum(j.judgment == value for j in result.judgments)
                for value in UNRESOLVED_JUDGMENTS
            },
            "by_predicate": {
                predicate: sum(
                    j.judgment in UNRESOLVED_JUDGMENTS
                    for j in result.judgments
                    if j.predicate_id == predicate
                )
                / sum(j.predicate_id == predicate for j in result.judgments)
                for predicate in sorted(by_predicate)
            },
        }
        for slot, result in zip(REVIEWER_SLOTS, ordered, strict=True)
    }
    disagreements = [row for row in rows if row["kind"] != "AGREE"]
    interpretation = [
        row
        for row in disagreements
        if row["case_rules_present"] or row["predicate_id"] in FOCUS_PREDICATES
    ]
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    for row in disagreements:
        grouped[row["predicate_id"]][row["kind"]] += 1
    report = {
        "schema_version": SCHEMA_VERSION + "-agreement",
        "package_id": reference.fields["package_id"],
        "rubric_version": reference.fields["rubric_version"],
        "rubric_fingerprint": reference.fields["rubric_fingerprint"],
        "reviewers": {slot: r.reviewer_id for slot, r in zip(REVIEWER_SLOTS, ordered, strict=True)},
        "submitted_at_utc": {
            slot: r.submitted_at_utc for slot, r in zip(REVIEWER_SLOTS, ordered, strict=True)
        },
        "submission_sha256": {
            slot: r.source_sha256 for slot, r in zip(REVIEWER_SLOTS, ordered, strict=True)
        },
        "pair_validation": pair,
        "overall": _agreement_block([(r["reviewer_1"], r["reviewer_2"]) for r in rows]),
        "by_workload": {k: _agreement_block(v) for k, v in sorted(by_workload.items())},
        "by_predicate": {k: _agreement_block(v) for k, v in sorted(by_predicate.items())},
        "unresolved_judgment_rates": unresolved,
        "disagreement_kinds": dict(sorted(Counter(row["kind"] for row in disagreements).items())),
        "direct_true_false_conflicts": [
            row["calibration_item_id"]
            for row in disagreements
            if row["kind"] == "DIRECT_TRUE_FALSE"
        ],
        "rubric_interpretation_disagreements": interpretation,
        "disagreements_by_predicate_and_kind": {
            predicate: dict(sorted(kinds.items())) for predicate, kinds in sorted(grouped.items())
        },
        "gates": {
            "thresholds": dict(CALIBRATION_GATES),
            "focus_predicates": list(FOCUS_PREDICATES),
            "failures": gates["gate_failures"],
            "met": not gates["gate_failures"],
            "evaluation": "m54_rubric.calibration_agreement (reused unchanged)",
        },
        "disagreements_requiring_adjudication": [
            row["calibration_item_id"] for row in disagreements
        ],
        "status": gates["status"],
        "rubric_frozen": False,
        "freeze_requires_recorded_human_decision": True,
    }
    if gates["gate_failures"]:
        report["rubric_calibration_report"] = {
            "purpose": (
                "Identify interpretation disputes to inform a new rubric draft. No confirmatory "
                "data are touched; any revised wording needs fresh calibration records."
            ),
            "failed_gates": gates["gate_failures"],
            "disputes_by_predicate": {
                predicate: {
                    "kinds": dict(sorted(kinds.items())),
                    "items": [
                        row["calibration_item_id"]
                        for row in disagreements
                        if row["predicate_id"] == predicate
                    ],
                }
                for predicate, kinds in sorted(grouped.items())
            },
        }
    report["report_fingerprint"] = canonical_hash(
        {key: value for key, value in report.items() if key != "report_fingerprint"}
    )
    return report


def validate_calibration_adjudications(
    rows: Sequence[Mapping[str, str]], report: Mapping[str, Any], *, now: datetime | None = None
) -> dict[str, Any]:
    """Human adjudication of every calibration disagreement (never automatic)."""

    current = now or datetime.now(UTC)
    required = set(report["disagreements_requiring_adjudication"])
    seen = Counter(str(row.get("calibration_item_id", "")) for row in rows)
    problems = []
    if any(count > 1 for count in seen.values()):
        problems.append("an item is adjudicated more than once")
    if set(seen) != required:
        problems.append(
            f"adjudications must cover exactly the {len(required)} disagreements "
            f"(missing {len(required - set(seen))}, unexpected {len(set(seen) - required)})"
        )
    latest = max(_parse_utc(value) for value in report["submitted_at_utc"].values())
    normalized = []
    for row in rows:
        item = str(row.get("calibration_item_id", ""))
        try:
            actor = _validate_actor(str(row.get("adjudicator_id", "")), "adjudicator_id")
        except ApprovalEventError as error:
            problems.append(f"{item}: {error}")
            continue
        try:
            moment = _parse_utc(str(row.get("decided_at_utc", "")))
            if moment < latest or moment > current + timedelta(minutes=5):
                problems.append(f"{item}: decided_at_utc outside the adjudication window")
        except ValueError:
            problems.append(f"{item}: decided_at_utc invalid")
            continue
        try:
            final = normalize_judgment(row.get("final_judgment"), "text").judgment
        except ReviewIntakeError as error:
            problems.append(f"{item}: {error}")
            continue
        rationale = str(row.get("rationale", "")).strip()
        if not rationale:
            problems.append(f"{item}: adjudication rationale missing")
            continue
        normalized.append(
            {
                "calibration_item_id": item,
                "adjudicator_id": actor,
                "decided_at_utc": str(row["decided_at_utc"]),
                "final_judgment": final.value,
                "rationale": rationale,
                "interpretation_note": str(row.get("interpretation_note", "")).strip(),
            }
        )
    return {
        "status": "VALID" if not problems else "INVALID",
        "problems": problems,
        "adjudications": sorted(normalized, key=lambda r: r["calibration_item_id"]),
        "adjudication_fingerprint": canonical_hash(
            sorted(normalized, key=lambda r: r["calibration_item_id"])
        ),
    }


FREEZE_DECISIONS = ("FREEZE_RUBRIC_V4", "REVISE_RUBRIC_AND_RECALIBRATE")


def validate_freeze_decision(
    decision: Mapping[str, Any],
    report: Mapping[str, Any],
    adjudication: Mapping[str, Any],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Validate a recorded human rubric decision. Nothing here makes the decision."""

    current = now or datetime.now(UTC)
    problems = []
    kind = decision.get("decision")
    if kind not in FREEZE_DECISIONS:
        problems.append(f"decision must be one of {FREEZE_DECISIONS}")
    try:
        _validate_actor(decision.get("actor_id"), "actor_id")
    except ApprovalEventError as error:
        problems.append(str(error))
    try:
        moment = _parse_utc(str(decision.get("decided_at_utc", "")))
        if moment > current + timedelta(minutes=5):
            problems.append("decided_at_utc lies in the future")
    except ValueError:
        problems.append("decided_at_utc invalid")
    if decision.get("attestation") != FREEZE_ATTESTATION:
        problems.append("attestation must equal the frozen freeze attestation text")
    if decision.get("rubric_fingerprint") != report.get("rubric_fingerprint"):
        problems.append("rubric_fingerprint does not match the calibrated rubric")
    if decision.get("agreement_report_fingerprint") != report.get("report_fingerprint"):
        problems.append("agreement_report_fingerprint does not match the agreement report")
    if decision.get("adjudication_fingerprint") != adjudication.get("adjudication_fingerprint"):
        problems.append("adjudication_fingerprint does not match the adjudication record")
    if kind == "FREEZE_RUBRIC_V4":
        if not report.get("gates", {}).get("met"):
            problems.append("the calibration gates are not met; the rubric cannot be frozen")
        if adjudication.get("status") != "VALID":
            problems.append("every calibration disagreement must be validly adjudicated first")
    return {
        "status": "VALID_RECORDED_HUMAN_DECISION" if not problems else "INVALID",
        "problems": problems,
        "decision": kind,
        "rubric_frozen": not problems and kind == "FREEZE_RUBRIC_V4",
    }


def build_variant_items(
    records: Sequence[HoldoutRecord], rubric: Mapping[str, Any]
) -> list[CalibrationItem]:
    return build_calibration_items([r for r in records if r.cohort == COHORT_CALIBRATION], rubric)


__all__ = [
    "ALLOWED_JUDGMENTS",
    "ATTESTATION_RESPONSE",
    "CalibrationPackageError",
    "IntakeResult",
    "PackageReference",
    "REVIEWER_SLOTS",
    "VARIANT_CURRENT",
    "VARIANT_REVISED",
    "agreement_report",
    "blinding_check",
    "build_variant_items",
    "import_template_rows",
    "ooxml_text",
    "package_id",
    "read_package_reference",
    "revised_calibration_candidate",
    "reviewer_workbook",
    "submission_identity",
    "validate_calibration_adjudications",
    "validate_csv_submission",
    "validate_freeze_decision",
    "validate_submission_pair",
    "validate_workbook_submission",
    "xlsx_bytes",
]
