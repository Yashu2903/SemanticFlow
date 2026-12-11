"""M5.3.6 two-reviewer intake, adjudication provenance, and human approval workflow.

Inputs are the unchanged files of the M5.3.6 coding input package:

* Reviewer 1: the original 40-item sheet (byte-identical to the M5.3.5 input).
* Reviewer 2: an independent 40-item workbook with rationales.
* An adjudication workbook with 14 final labels selected by the researcher for the
  reviewer disagreements, accompanied by AI-drafted explanations.

Nothing here approves anything. Selected labels are ``USER_SELECTED_PROVISIONAL``;
explanations are ``AI_DRAFT_RATIONALE``. A label becomes ``HUMAN_APPROVED`` only through
an event in the hash-chained approval log, recorded by an interactive human decision,
and only approved labels can be frozen into the existing M5.3.4 gold-ledger contract
(``freeze_gold_ledger`` / ``validate_frozen_gold_ledger`` / ``trusted_gold_from_ledger``).
Missing reviewer and adjudicator metadata is reported, never inferred or backfilled.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

from semanticflow.optimizer.m531_protocol import canonical_hash, file_hash
from semanticflow.optimizer.m534_evaluation import TrustedGoldLabels, trusted_gold_from_ledger
from semanticflow.optimizer.m534_review import (
    DATASET_GUIDANCE,
    RUBRIC_VERSION,
    ApprovalDecision,
    BlindedReviewItem,
    HumanJudgment,
    QueryTruth,
    ReviewState,
    ReviewSubmission,
    derive_conjunctive_truth,
    freeze_gold_ledger,
    review_items_fingerprint,
    submission_fingerprint,
    validate_frozen_gold_ledger,
)
from semanticflow.optimizer.m535_retrospective import (
    JUDGMENT_COLUMN,
    QUERY_OPERATOR,
    V3_OUTPUT,
    FrozenReviewSource,
    HumanReviewLabel,
    HumanReviewValidationError,
    ValidatedHumanReview,
    _read_csv_text,
    _review_item_from_row,
    display_path,
    load_frozen_review_source,
    resolve_repo_path,
    validate_human_review,
)
from semanticflow.optimizer.m536_workbook import (
    Cell,
    Workbook,
    WorkbookFormatError,
    cell_text,
    read_workbook,
)

EXPERIMENT_ID = "semanticflow-m5.3.6-two-reviewer-adjudication-diagnostic-v1"
APPROVAL_EVENT_SCHEMA = "m5.3.6-human-approval-event-v1"
EXPECTED_ITEM_COUNT = 40

SOURCE_PACKAGE = Path("experiments/milestone_5_3_6/source_package")
SOURCE_ZIP = Path(
    "experiments/milestone_5_3_6/evidence/SemanticFlow_M5.3.6_Coding_Input_Package.zip"
)
APPROVAL_LOG = Path("experiments/milestone_5_3_6/approvals/approval_events.jsonl")
REVIEWER_1_FILE = "inputs/reviewer_1_original.csv"
REVIEWER_2_FILE = "inputs/reviewer_2_original.xlsx"
ADJUDICATION_FILE = "inputs/adjudication_selections_ai_draft_reasons.xlsx"
REFERENCE_SHEET = "reference/blinded_review_sheet_v3.csv"
REFERENCE_PROTOCOL = "reference/review_protocol_v3.json"
REFERENCE_TEMPLATE = "reference/reviewer_import_template_v3.csv"

# Pinned independently of the package manifest, so a replaced manifest cannot vouch
# for replaced inputs.
SOURCE_ZIP_SHA256 = "eb63706b6160498db74000a2062b1caad6961ce2ae2faf7d201efeee160577f5"
SOURCE_MANIFEST_SHA256 = "6ffa72f714e0119baa66f201d6c2e9775b2bb0a594b4aba32fcb06145f2f279a"
PINNED_SOURCE_SHA256 = {
    ADJUDICATION_FILE: "32779f66d9215e312421d593203ca1eb0cff8343f861dfe1075f7a0cfa3bd13a",
    REVIEWER_1_FILE: "e0deb14d7b22589c84e3426c372db277f77f34190e3bdc1c8ad48c3b91a19876",
    REVIEWER_2_FILE: "01cf8a18dd9bdc1df422e22a856dd1060af9a9f3bcad163c737d7c11616a0eb1",
    REFERENCE_SHEET: "de9d9c56e5294062cb7526e1db2909d02ca7c410d6df562cc6f2d71f1069e88a",
    REFERENCE_PROTOCOL: "e79cf871d96174cc7c180e58afd8e97bbd724ada986c733845c098590338cd1a",
    REFERENCE_TEMPLATE: "e8627e76d21b48b351d16f14495ceab5d1acadbcfd8d8e5576c6573b0f538170",
}
PACKAGE_DOCUMENTS = ("README.md", "source_manifest.json")
# The frozen v3 artifacts that the package's reference files must equal byte-for-byte.
V3_REFERENCE_EQUIVALENTS = {
    REFERENCE_SHEET: (
        "historical_human_review/reviewer_distribution_package/blinded_human_review_sheet.csv"
    ),
    REFERENCE_PROTOCOL: (
        "historical_human_review/reviewer_distribution_package/review_protocol.json"
    ),
    REFERENCE_TEMPLATE: (
        "historical_human_review/reviewer_distribution_package/reviewer_import_template.csv"
    ),
}

REVIEWER_2_SHEET = "Blinded Review"
REVIEWER_2_TEMPLATE_SHEET = "Import Template"
REVIEWER_2_EXTRA_COLUMNS = frozenset({"Item"})
REVIEWER_2_JUDGMENT = "judgment"
REVIEWER_2_RATIONALE = "rationale"
ADJUDICATION_SHEET = "Disagreements"
ADJUDICATION_HEADER = (
    "#",
    "Dataset",
    "Source Record ID",
    "Predicate",
    "Original Content",
    "Predicate Instruction",
    "Interpretation Guidance",
    "Reviewer 1",
    "Reviewer 2",
    "Reviewer 2 Rationale",
    "Final Label (blank)",
    "Adjudication Rationale (AI draft — verify)",
    "Reviewer/Adjudicator ID (blank)",
    "Timestamp UTC (blank)",
    "Review Item ID",
)
ADJUDICATION_FROZEN_COLUMNS = {
    "Dataset": "dataset",
    "Source Record ID": "source_record_id",
    "Predicate": "predicate_id",
    "Original Content": "original_content",
    "Predicate Instruction": "predicate_instruction",
    "Interpretation Guidance": "interpretation_guidance",
}

# The three disputed banking-card items whose selected FALSE label conflicts with the
# broad frozen wording ("specifically about a ... payment card, including ..."). The
# set is pinned and must also equal the rule-based detection below.
CARD_PREDICATE = "banking_card_related"
INTERPRETATION_SENSITIVE_ITEMS = frozenset(
    {
        "m534review_aef4e86fa77f6af3ba217800",
        "m534review_4680db1376f00e3719a99fef",
        "m534review_12f2859a28864e84e041e5d2",
    }
)
INTERPRETATION_NOTE = (
    "Selected FALSE on banking_card_related although the frozen wording ('specifically about "
    "a physical or virtual payment card, including delivery, activation, PIN, contactless "
    "use, card payment, loss, or theft') can be read broadly enough to support TRUE. The "
    "narrow reading used by the draft rationale is not part of the frozen v3 rubric. "
    "Requires explicit human confirmation; the rubric is not changed retrospectively."
)

# Approval events cannot predate the adjudication package they approve.
EARLIEST_APPROVAL_EVENT_UTC = datetime(2026, 12, 5, tzinfo=UTC)
FUTURE_EVENT_TOLERANCE = timedelta(minutes=5)
GENESIS_EVENT_HASH = "0" * 64
RESERVED_ACTOR_IDS = frozenset(
    {
        "",
        "ai",
        "assistant",
        "auto",
        "automatic",
        "automation",
        "bot",
        "claude",
        "codex",
        "gpt",
        "llm",
        "model",
        "n/a",
        "na",
        "none",
        "null",
        "semanticflow",
        "system",
        "test",
        "unknown",
    }
)
RESERVED_ACTOR_FRAGMENTS = ("claude", "gpt", "openai", "anthropic", "llm", "chatbot")
ADJUDICATOR_ATTESTATION = (
    "I personally reviewed the source text, the frozen v3 predicate wording and guidance, and "
    "both reviewer judgments for this item, without viewing model outputs. This decision is "
    "my own human judgment. Any AI-drafted text I adopt is recorded as AI-drafted."
)
REVIEWER_ATTESTATION = (
    "I am the reviewer who produced the judgments preserved in this file, and I made them "
    "independently without viewing model outputs. This attestation is recorded now and does "
    "not backdate the original review."
)


class SourcePackageError(ValueError):
    """A source package file is missing, replaced, or inconsistent with its manifest."""


class ReviewIntakeError(HumanReviewValidationError):
    """A reviewer submission does not match the frozen v3 review items."""


class AdjudicationValidationError(ValueError):
    """The adjudication workbook does not correspond exactly to the reviewer disagreements."""


class ApprovalEventError(ValueError):
    """An approval event is malformed, forged, tampered with, or inconsistent."""


class LabelStatus(StrEnum):
    REVIEWER_AGREEMENT = "REVIEWER_AGREEMENT"
    ADJUDICATION_SELECTED_PROVISIONAL = "ADJUDICATION_SELECTED_PROVISIONAL"
    HUMAN_APPROVED = "HUMAN_APPROVED"
    UNRESOLVED = "UNRESOLVED"


class JudgmentProvenance(StrEnum):
    INDEPENDENT_REVIEWER_AGREEMENT = "INDEPENDENT_REVIEWER_AGREEMENT"
    USER_SELECTED_PROVISIONAL = "USER_SELECTED_PROVISIONAL"
    HUMAN_ADJUDICATOR_APPROVED = "HUMAN_ADJUDICATOR_APPROVED"
    NO_FINAL_JUDGMENT = "NO_FINAL_JUDGMENT"


class RationaleProvenance(StrEnum):
    AI_DRAFT_RATIONALE = "AI_DRAFT_RATIONALE"
    REVIEWER_2_RATIONALE_ONLY = "REVIEWER_2_RATIONALE_ONLY"
    ADJUDICATOR_AUTHORED = "ADJUDICATOR_AUTHORED"
    AI_DRAFT_ADOPTED_BY_ADJUDICATOR = "AI_DRAFT_ADOPTED_BY_ADJUDICATOR"
    REVIEWER_RATIONALE_ADOPTED_BY_ADJUDICATOR = "REVIEWER_RATIONALE_ADOPTED_BY_ADJUDICATOR"
    NONE_SUPPLIED = "NONE_SUPPLIED"


class ApprovalStatus(StrEnum):
    NOT_APPROVED = "NOT_APPROVED"
    HUMAN_APPROVED = "HUMAN_APPROVED"
    MARKED_UNRESOLVED_BY_ADJUDICATOR = "MARKED_UNRESOLVED_BY_ADJUDICATOR"
    DEFERRED_RUBRIC_AMBIGUITY = "DEFERRED_RUBRIC_AMBIGUITY"


class AdjudicationStatus(StrEnum):
    NOT_REQUIRED_REVIEWERS_AGREE = "NOT_REQUIRED_REVIEWERS_AGREE"
    SELECTED_AWAITING_HUMAN_APPROVAL = "SELECTED_AWAITING_HUMAN_APPROVAL"
    SELECTED_AWAITING_INTERPRETATION_CONFIRMATION = "SELECTED_AWAITING_INTERPRETATION_CONFIRMATION"
    NO_SELECTION_UNRESOLVED = "NO_SELECTION_UNRESOLVED"
    HUMAN_ADJUDICATED = "HUMAN_ADJUDICATED"
    ADJUDICATOR_MARKED_UNRESOLVED = "ADJUDICATOR_MARKED_UNRESOLVED"
    RUBRIC_AMBIGUITY_REPORTED_PROVISIONAL = "RUBRIC_AMBIGUITY_REPORTED_PROVISIONAL"


class Decision(StrEnum):
    CONFIRM = "CONFIRM"
    REVISE = "REVISE"
    MARK_UNRESOLVED = "MARK_UNRESOLVED"
    DEFER_RUBRIC_AMBIGUITY = "DEFER_RUBRIC_AMBIGUITY"


class InterpretationResolution(StrEnum):
    FROZEN_WORDING_SUPPORTS_FALSE = "FROZEN_WORDING_SUPPORTS_FALSE"
    FROZEN_WORDING_SUPPORTS_TRUE = "FROZEN_WORDING_SUPPORTS_TRUE"
    RUBRIC_AMBIGUITY_REPORTED = "RUBRIC_AMBIGUITY_REPORTED"


BINARY = frozenset({HumanJudgment.TRUE, HumanJudgment.FALSE})


# ---------------------------------------------------------------------------
# Source package
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedSourcePackage:
    root: Path
    file_sha256: Mapping[str, str]
    file_bytes: Mapping[str, int]
    manifest_sha256: str
    zip_status: str
    zip_sha256: str | None
    v3_reference_equivalence: Mapping[str, bool]

    def path(self, relative: str) -> Path:
        return self.root / relative

    def report(self) -> dict[str, Any]:
        return {
            "package_root": _display(self.root),
            "source_manifest_sha256": self.manifest_sha256,
            "source_manifest_pinned_sha256": SOURCE_MANIFEST_SHA256,
            "files": {
                name: {
                    "sha256": self.file_sha256[name],
                    "bytes": self.file_bytes[name],
                    "matches_package_manifest": True,
                    "matches_independent_pin": PINNED_SOURCE_SHA256.get(name)
                    == self.file_sha256[name],
                }
                for name in sorted(self.file_sha256)
            },
            "original_zip": {
                "status": self.zip_status,
                "path": _display(resolve_repo_path(SOURCE_ZIP)),
                "sha256": self.zip_sha256,
                "pinned_sha256": SOURCE_ZIP_SHA256,
            },
            "reference_files_equal_frozen_v3_artifacts": dict(self.v3_reference_equivalence),
            "hashes_attest_human_approval": False,
        }


def _display(path: Path) -> str:
    return display_path(path)


def verify_source_package(
    root: Path | str = SOURCE_PACKAGE,
    *,
    zip_path: Path | str | None = SOURCE_ZIP,
    v3_output: Path | str = V3_OUTPUT,
    expected_manifest_sha256: str | None = SOURCE_MANIFEST_SHA256,
    expected_zip_sha256: str | None = SOURCE_ZIP_SHA256,
    pinned_hashes: Mapping[str, str] | None = None,
) -> VerifiedSourcePackage:
    """Verify every copied input against the package manifest, pins, and original ZIP."""

    pinned = dict(PINNED_SOURCE_SHA256 if pinned_hashes is None else pinned_hashes)
    package = resolve_repo_path(root)
    manifest_path = package / "source_manifest.json"
    if not manifest_path.is_file():
        raise SourcePackageError(f"source manifest is missing: {_display(manifest_path)}")
    manifest_sha = file_hash(manifest_path)
    if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
        raise SourcePackageError("source manifest differs from its pinned SHA-256")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    listed = manifest.get("source_files")
    if not isinstance(listed, Mapping) or not listed:
        raise SourcePackageError("source manifest lists no source files")
    if set(listed) != set(pinned):
        raise SourcePackageError(
            f"source manifest files differ from the pinned set: {sorted(set(listed) ^ set(pinned))}"
        )
    hashes: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for name, entry in sorted(listed.items()):
        path = package / name
        if not path.is_file():
            raise SourcePackageError(f"source file is missing: {name}")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry.get("sha256") or len(data) != entry.get("bytes"):
            raise SourcePackageError(f"source file differs from the package manifest: {name}")
        if digest != pinned[name]:
            raise SourcePackageError(f"source file differs from its independent pin: {name}")
        hashes[name] = digest
        sizes[name] = len(data)
    expected_files = set(listed) | set(PACKAGE_DOCUMENTS)
    present = {
        path.relative_to(package).as_posix() for path in package.rglob("*") if path.is_file()
    }
    unexpected = sorted(present - expected_files)
    if unexpected:
        raise SourcePackageError(f"source package contains unexpected files: {unexpected}")

    zip_status = "NOT_REQUESTED"
    zip_digest: str | None = None
    if zip_path is not None:
        archive_path = resolve_repo_path(zip_path)
        if not archive_path.is_file():
            zip_status = "ORIGINAL_ZIP_NOT_PRESENT"
        else:
            zip_digest = file_hash(archive_path)
            if expected_zip_sha256 is not None and zip_digest != expected_zip_sha256:
                raise SourcePackageError("original package ZIP differs from its pinned SHA-256")
            with zipfile.ZipFile(archive_path) as archive:
                members = {name for name in archive.namelist() if not name.endswith("/")}
                if members != expected_files:
                    raise SourcePackageError(
                        "ZIP members differ from the copied package: "
                        f"{sorted(members ^ expected_files)}"
                    )
                for name in sorted(members):
                    if archive.read(name) != (package / name).read_bytes():
                        raise SourcePackageError(f"copied file differs from the ZIP member: {name}")
            zip_status = "VERIFIED_BYTE_IDENTICAL_TO_COPIES"

    v3_root = resolve_repo_path(v3_output)
    equivalence = {
        name: (v3_root / frozen).is_file() and file_hash(v3_root / frozen) == hashes[name]
        for name, frozen in V3_REFERENCE_EQUIVALENTS.items()
    }
    if not all(equivalence.values()):
        raise SourcePackageError(
            "package reference files differ from the frozen M5.3.4 v3 artifacts: "
            f"{sorted(name for name, same in equivalence.items() if not same)}"
        )
    return VerifiedSourcePackage(
        root=package,
        file_sha256=hashes,
        file_bytes=sizes,
        manifest_sha256=manifest_sha,
        zip_status=zip_status,
        zip_sha256=zip_digest,
        v3_reference_equivalence=equivalence,
    )


# ---------------------------------------------------------------------------
# Judgment normalization (for computation only; source values are preserved)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizedJudgment:
    judgment: HumanJudgment
    raw_value: str
    raw_type: str
    normalized: bool


def normalize_judgment(raw: str | None, raw_type: str = "text") -> NormalizedJudgment:
    """Map a stored judgment to the frozen enumeration without changing its meaning.

    Accepted: the five frozen values in any letter case with surrounding whitespace, and
    spreadsheet booleans (``1``/``0`` stored as boolean cells). Numbers, blanks, and any
    other spelling are rejected rather than guessed.
    """

    if raw_type == "b":
        if raw == "1":
            return NormalizedJudgment(HumanJudgment.TRUE, "1", "excel_boolean", True)
        if raw == "0":
            return NormalizedJudgment(HumanJudgment.FALSE, "0", "excel_boolean", True)
        raise ReviewIntakeError(f"invalid boolean judgment cell value {raw!r}")
    if raw_type not in {"text", "s", "inlineStr", "str"}:
        raise ReviewIntakeError(f"judgment stored as unsupported type {raw_type!r}: {raw!r}")
    if raw is None or raw.strip() == "":
        raise ReviewIntakeError("blank judgment")
    candidate = raw.strip().upper()
    try:
        judgment = HumanJudgment(candidate)
    except ValueError as error:
        raise ReviewIntakeError(
            f"invalid judgment {raw!r}; allowed values are {[j.value for j in HumanJudgment]}"
        ) from error
    return NormalizedJudgment(judgment, raw, "text", candidate != raw)


def _cell_judgment(cell: Cell | None) -> NormalizedJudgment:
    if cell is None or cell.text is None:
        raise ReviewIntakeError("blank judgment")
    if cell.formula is not None:
        raise ReviewIntakeError(f"judgment cell {cell.reference} is a formula, not an entry")
    return normalize_judgment(cell.text, cell.kind)


# ---------------------------------------------------------------------------
# Reviewer intake
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReviewerJudgment:
    review_item_id: str
    evidence_reference_sha256: str
    record_id: str
    dataset: str
    workload_id: str
    predicate_id: str
    query_predicate_ids: tuple[str, ...]
    judgment: HumanJudgment
    raw_value: str
    raw_type: str
    normalized: bool
    rationale: str | None
    source_row: int


@dataclass(frozen=True)
class ValidatedReviewerSheet:
    reviewer_slot: str
    source_file: str
    sha256: str
    bytes: int
    judgments: tuple[ReviewerJudgment, ...]
    items_fingerprint: str
    metadata: Mapping[str, Any]
    checks: Mapping[str, Any]

    def by_item(self) -> dict[str, ReviewerJudgment]:
        return {value.review_item_id: value for value in self.judgments}

    def as_review(self, label_status: str) -> ValidatedHumanReview:
        return labels_to_review(
            {value.review_item_id: value.judgment for value in self.judgments},
            self.judgments,
            label_status=label_status,
            sha256=self.sha256,
            size=self.bytes,
            items_fingerprint=self.items_fingerprint,
        )


def labels_to_review(
    judgments: Mapping[str, HumanJudgment],
    items: Sequence[ReviewerJudgment],
    *,
    label_status: str,
    sha256: str,
    size: int,
    items_fingerprint: str,
) -> ValidatedHumanReview:
    """Adapt a label set to the M5.3.5 evaluator's review object.

    Items without a judgment are left out; the evaluator then treats their predicates as
    missing, which makes the query UNRESOLVED unless another predicate is FALSE.
    """

    index = {value.review_item_id: value for value in items}
    unknown = sorted(set(judgments) - set(index))
    if unknown:
        raise ReviewIntakeError(f"labels reference unknown review items: {unknown}")
    labels = tuple(
        HumanReviewLabel(
            review_item_id=item_id,
            record_id=index[item_id].record_id,
            dataset=index[item_id].dataset,
            workload_id=index[item_id].workload_id,
            predicate_id=index[item_id].predicate_id,
            query_predicate_ids=index[item_id].query_predicate_ids,
            judgment=HumanJudgment(judgment),
            label_status=label_status,
        )
        for item_id, judgment in judgments.items()
    )
    return ValidatedHumanReview(
        labels=tuple(sorted(labels, key=lambda label: (label.record_id, label.predicate_id))),
        sha256=sha256,
        bytes=size,
        items_fingerprint=items_fingerprint,
        label_status=label_status,
    )


def _validate_frozen_rows(
    rows: Sequence[tuple[int, Mapping[str, str]]],
    frozen: FrozenReviewSource,
    *,
    slot: str,
) -> tuple[list[BlindedReviewItem], str]:
    """Check identity, content, predicate, and guidance of submitted rows by item ID."""

    frozen_by_id = {row["review_item_id"]: row for row in frozen.rows}
    identities = Counter(values["review_item_id"] for _, values in rows)
    duplicates = sorted(item for item, count in identities.items() if count > 1)
    if duplicates:
        raise ReviewIntakeError(f"{slot}: duplicate review item IDs: {duplicates}")
    unknown = sorted(set(identities) - set(frozen_by_id))
    if unknown:
        raise ReviewIntakeError(f"{slot}: unknown review item IDs: {unknown}")
    missing = sorted(set(frozen_by_id) - set(identities))
    if missing:
        raise ReviewIntakeError(f"{slot}: missing review items: {missing}")
    if len(rows) != EXPECTED_ITEM_COUNT or len(frozen_by_id) != EXPECTED_ITEM_COUNT:
        raise ReviewIntakeError(
            f"{slot}: expected exactly {EXPECTED_ITEM_COUNT} review items, found {len(rows)}"
        )
    for row_number, values in rows:
        expected = frozen_by_id[values["review_item_id"]]
        changed = sorted(key for key in frozen.header if values[key] != expected[key])
        if changed:
            raise ReviewIntakeError(
                f"{slot}: row {row_number} ({values['review_item_id']}) differs from the "
                f"frozen v3 item in {changed}"
            )
        if values["interpretation_guidance"] != DATASET_GUIDANCE.get(values["dataset"]):
            raise ReviewIntakeError(
                f"{slot}: {values['review_item_id']} interpretation guidance is not frozen"
            )
    items = [_review_item_from_row(values) for _, values in rows]
    try:
        fingerprint = review_items_fingerprint(items)
    except ValueError as error:
        raise ReviewIntakeError(f"{slot}: review item provenance failed: {error}") from error
    if fingerprint != frozen.items_fingerprint:
        raise ReviewIntakeError(f"{slot}: review item fingerprint differs from frozen v3")
    return items, fingerprint


def _check_protocol_guidance(
    protocol: Mapping[str, Any], items: Sequence[BlindedReviewItem]
) -> int:
    """Cross-check each item's instruction and guidance against the frozen rubric JSON."""

    if protocol.get("schema_version") != RUBRIC_VERSION:
        raise ReviewIntakeError("frozen review protocol has an unexpected rubric version")
    checked = 0
    for item in items:
        dataset = protocol["datasets"].get(item.dataset, {})
        predicate = dataset.get("predicates", {}).get(item.predicate_id)
        if predicate is None or predicate.get("instruction") != item.predicate_instruction:
            raise ReviewIntakeError(
                f"{item.review_item_id}: predicate wording differs from the frozen rubric"
            )
        if dataset.get("guidance") != item.interpretation_guidance:
            raise ReviewIntakeError(
                f"{item.review_item_id}: interpretation guidance differs from the frozen rubric"
            )
        checked += 1
    return checked


def _reviewer_judgments(
    items: Sequence[BlindedReviewItem],
    rows: Sequence[tuple[int, Mapping[str, str]]],
    normalized: Sequence[NormalizedJudgment],
    rationales: Sequence[str | None],
) -> tuple[ReviewerJudgment, ...]:
    output = [
        ReviewerJudgment(
            review_item_id=item.review_item_id,
            evidence_reference_sha256=item.evidence_reference_sha256,
            record_id=item.source_record_id,
            dataset=item.dataset,
            workload_id=item.workload_id,
            predicate_id=item.predicate_id,
            query_predicate_ids=item.query_predicate_ids,
            judgment=value.judgment,
            raw_value=value.raw_value,
            raw_type=value.raw_type,
            normalized=value.normalized,
            rationale=rationale,
            source_row=row_number,
        )
        for item, (row_number, _), value, rationale in zip(
            items, rows, normalized, rationales, strict=True
        )
    ]
    return tuple(sorted(output, key=lambda value: value.review_item_id))


def validate_reviewer_1(
    path: Path | str,
    frozen: FrozenReviewSource,
    protocol: Mapping[str, Any],
    *,
    expected_sha256: str | None = PINNED_SOURCE_SHA256[REVIEWER_1_FILE],
) -> ValidatedReviewerSheet:
    """Validate Reviewer 1's original CSV (frozen header plus one judgment column)."""

    data = resolve_repo_path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ReviewIntakeError(f"reviewer_1: file differs from its pinned SHA-256 ({digest})")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ReviewIntakeError("reviewer_1: file is not valid UTF-8") from error
    header, raw_rows = _read_csv_text(text)
    if header != [*frozen.header, JUDGMENT_COLUMN]:
        raise ReviewIntakeError(
            f"reviewer_1: header must be the frozen v3 header plus {JUDGMENT_COLUMN!r}"
        )
    rows = [(index + 2, row) for index, row in enumerate(raw_rows)]
    items, fingerprint = _validate_frozen_rows(rows, frozen, slot="reviewer_1")
    protocol_checks = _check_protocol_guidance(protocol, items)
    normalized: list[NormalizedJudgment] = []
    for row_number, row in rows:
        try:
            normalized.append(normalize_judgment(row[JUDGMENT_COLUMN]))
        except ReviewIntakeError as error:
            raise ReviewIntakeError(
                f"reviewer_1: row {row_number} ({row['review_item_id']}): {error}"
            ) from error
    judgments = _reviewer_judgments(items, rows, normalized, [None] * len(rows))
    # The same bytes were validated by the frozen M5.3.5 validator; confirm agreement.
    m535_agrees: bool | str
    try:
        strict = validate_human_review(path, frozen, expected_sha256=None)
        m535_agrees = {label.review_item_id: label.judgment for label in strict.labels} == {
            value.review_item_id: value.judgment for value in judgments
        }
    except HumanReviewValidationError as error:
        m535_agrees = f"M5.3.5 strict validator rejected the file: {error}"
    return ValidatedReviewerSheet(
        reviewer_slot="reviewer_1",
        source_file=_display(resolve_repo_path(path)),
        sha256=digest,
        bytes=len(data),
        judgments=judgments,
        items_fingerprint=fingerprint,
        metadata={
            "reviewer_id": None,
            "reviewer_id_status": "MISSING_NOT_SUPPLIED",
            "judgment_timestamps_utc": None,
            "timestamp_status": "MISSING_NOT_SUPPLIED",
            "submission_state": None,
            "submission_state_status": "MISSING_NOT_RECORDED",
            "rationales_supplied": 0,
            "rationales_missing": len(judgments),
            "rationale_status": "MISSING_NOT_SUPPLIED",
            "identical_to_m535_input": digest == PINNED_SOURCE_SHA256[REVIEWER_1_FILE],
            "file_level_metadata_used_as_identity_or_time": False,
        },
        checks={
            "item_count": len(judgments),
            "unique_item_ids": True,
            "identities_match_frozen_v3": True,
            "reviewer_visible_fields_match_frozen_v3": True,
            "content_validated_against_trusted_source_text": True,
            "predicate_and_guidance_match_frozen_rubric": protocol_checks,
            "judgment_spellings_normalized": sum(value.normalized for value in judgments),
            "m535_strict_validator_agrees": m535_agrees,
        },
    )


def read_reviewer_2_rows(
    workbook: Workbook, frozen: FrozenReviewSource
) -> list[tuple[int, dict[str, Cell | None]]]:
    sheet = workbook.sheet(REVIEWER_2_SHEET)
    header = sheet.header()
    required = {*frozen.header, REVIEWER_2_JUDGMENT, REVIEWER_2_RATIONALE}
    missing = sorted(required - set(header))
    extra = sorted(set(header) - required - REVIEWER_2_EXTRA_COLUMNS)
    if missing or extra or len(set(header)) != len(header):
        raise ReviewIntakeError(
            f"reviewer_2: unexpected sheet columns (missing {missing}, extra {extra})"
        )
    return sheet.records()


def validate_reviewer_2_rows(
    records: Sequence[tuple[int, Mapping[str, Cell | None]]],
    frozen: FrozenReviewSource,
    protocol: Mapping[str, Any],
    *,
    sha256: str,
    size: int,
    source_file: str,
    template_rows: Sequence[Mapping[str, Cell | None]] = (),
    require_rationales: bool = True,
) -> ValidatedReviewerSheet:
    """Validate Reviewer 2's parsed rows; separated from file reading for testability."""

    rows: list[tuple[int, dict[str, str]]] = []
    for row_number, cells in records:
        try:
            rows.append((row_number, {key: cell_text(cells.get(key)) for key in frozen.header}))
        except WorkbookFormatError as error:
            raise ReviewIntakeError(f"reviewer_2: row {row_number}: {error}") from error
    items, fingerprint = _validate_frozen_rows(rows, frozen, slot="reviewer_2")
    protocol_checks = _check_protocol_guidance(protocol, items)
    normalized: list[NormalizedJudgment] = []
    rationales: list[str | None] = []
    for row_number, cells in records:
        item_id = cell_text(cells.get("review_item_id"))
        try:
            normalized.append(_cell_judgment(cells.get(REVIEWER_2_JUDGMENT)))
        except ReviewIntakeError as error:
            raise ReviewIntakeError(f"reviewer_2: row {row_number} ({item_id}): {error}") from error
        rationale = cell_text(cells.get(REVIEWER_2_RATIONALE)).strip()
        if not rationale and require_rationales:
            raise ReviewIntakeError(f"reviewer_2: row {row_number} ({item_id}) lacks a rationale")
        rationales.append(cell_text(cells.get(REVIEWER_2_RATIONALE)) or None)
    judgments = _reviewer_judgments(items, rows, normalized, rationales)
    template_fields = ("reviewer_id", "timestamp_utc", "judgment", "rationale")
    template_filled = {
        name: sum(
            1 for row in template_rows if row.get(name) is not None and not row[name].is_blank
        )
        for name in template_fields
    }
    return ValidatedReviewerSheet(
        reviewer_slot="reviewer_2",
        source_file=source_file,
        sha256=sha256,
        bytes=size,
        judgments=judgments,
        items_fingerprint=fingerprint,
        metadata={
            "reviewer_id": None,
            "reviewer_id_status": "MISSING_NOT_SUPPLIED",
            "judgment_timestamps_utc": None,
            "timestamp_status": "MISSING_NOT_SUPPLIED",
            "submission_state": None,
            "submission_state_status": "MISSING_IMPORT_TEMPLATE_BLANK",
            "rationales_supplied": sum(1 for value in judgments if value.rationale),
            "rationales_missing": sum(1 for value in judgments if not value.rationale),
            "rationale_status": "SUPPLIED_BY_REVIEWER",
            "import_template_rows": len(template_rows),
            "import_template_filled_cells": template_filled,
            "file_level_metadata_used_as_identity_or_time": False,
        },
        checks={
            "item_count": len(judgments),
            "unique_item_ids": True,
            "identities_match_frozen_v3": True,
            "reviewer_visible_fields_match_frozen_v3": True,
            "content_validated_against_trusted_source_text": True,
            "predicate_and_guidance_match_frozen_rubric": protocol_checks,
            "judgment_spellings_normalized": sum(value.normalized for value in judgments),
            "judgment_storage_types": dict(sorted(Counter(v.raw_type for v in judgments).items())),
        },
    )


def validate_reviewer_2(
    path: Path | str,
    frozen: FrozenReviewSource,
    protocol: Mapping[str, Any],
    *,
    expected_sha256: str | None = PINNED_SOURCE_SHA256[REVIEWER_2_FILE],
) -> ValidatedReviewerSheet:
    """Validate Reviewer 2's original workbook (``Blinded Review`` sheet)."""

    resolved = resolve_repo_path(path)
    data = resolved.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ReviewIntakeError(f"reviewer_2: file differs from its pinned SHA-256 ({digest})")
    try:
        workbook = read_workbook(resolved)
        records = read_reviewer_2_rows(workbook, frozen)
        template = (
            [cells for _, cells in workbook.sheet(REVIEWER_2_TEMPLATE_SHEET).records()]
            if REVIEWER_2_TEMPLATE_SHEET in workbook.sheets
            else []
        )
    except WorkbookFormatError as error:
        raise ReviewIntakeError(f"reviewer_2: {error}") from error
    return validate_reviewer_2_rows(
        records,
        frozen,
        protocol,
        sha256=digest,
        size=len(data),
        source_file=_display(resolved),
        template_rows=template,
    )


# ---------------------------------------------------------------------------
# Reviewer agreement
# ---------------------------------------------------------------------------


def cohens_kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Unweighted Cohen's kappa over the categories that occur; ``None`` if undefined."""

    if not pairs:
        return None
    total = len(pairs)
    observed = sum(left == right for left, right in pairs) / total
    left_counts = Counter(left for left, _ in pairs)
    right_counts = Counter(right for _, right in pairs)
    expected = sum(
        (left_counts[category] / total) * (right_counts[category] / total)
        for category in sorted(set(left_counts) | set(right_counts))
    )
    if expected >= 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def _paired_reviews(
    first: ValidatedReviewerSheet, second: ValidatedReviewerSheet
) -> list[tuple[ReviewerJudgment, ReviewerJudgment]]:
    left, right = first.by_item(), second.by_item()
    if set(left) != set(right):
        raise ReviewIntakeError(f"reviews cover different items: {sorted(set(left) ^ set(right))}")
    pairs = []
    for item_id in sorted(left):
        a, b = left[item_id], right[item_id]
        if (a.record_id, a.predicate_id, a.evidence_reference_sha256) != (
            b.record_id,
            b.predicate_id,
            b.evidence_reference_sha256,
        ):
            raise ReviewIntakeError(f"reviews disagree on the identity of {item_id}")
        pairs.append((a, b))
    return pairs


def disagreement_kind(left: HumanJudgment, right: HumanJudgment) -> str:
    if left == right:
        return "AGREE"
    if {left, right} == set(BINARY):
        return "DIRECT_TRUE_FALSE"
    if HumanJudgment.INVALID_ITEM in {left, right}:
        return "INVOLVES_INVALID_ITEM"
    return "INVOLVES_AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE"


def _group_agreement(
    pairs: Sequence[tuple[ReviewerJudgment, ReviewerJudgment]], key: Callable[[Any], str]
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[tuple[ReviewerJudgment, ReviewerJudgment]]] = defaultdict(list)
    for pair in pairs:
        groups[key(pair[0])].append(pair)
    output: dict[str, dict[str, Any]] = {}
    for name, values in sorted(groups.items()):
        agree = sum(a.judgment == b.judgment for a, b in values)
        output[name] = {
            "items": len(values),
            "records": len({a.record_id for a, _ in values}),
            "agreements": agree,
            "disagreements": len(values) - agree,
            "raw_agreement": agree / len(values),
            "cohens_kappa": cohens_kappa([(a.judgment.value, b.judgment.value) for a, b in values]),
        }
    return output


def _query_truths(
    sheet: ValidatedReviewerSheet,
) -> dict[str, QueryTruth]:
    by_record: dict[str, dict[str, HumanJudgment]] = defaultdict(dict)
    groups: dict[str, tuple[str, ...]] = {}
    for value in sheet.judgments:
        by_record[value.record_id][value.predicate_id] = value.judgment
        groups[value.record_id] = value.query_predicate_ids
    return {
        record: derive_conjunctive_truth(groups[record], judgments, query_operator=QUERY_OPERATOR)
        for record, judgments in sorted(by_record.items())
    }


def reviewer_agreement(
    first: ValidatedReviewerSheet,
    second: ValidatedReviewerSheet,
    *,
    bootstrap_seed: int = 53611,
    bootstrap_iterations: int = 2000,
) -> dict[str, Any]:
    """Recompute two-reviewer agreement from the source files, matched by item identity."""

    pairs = _paired_reviews(first, second)
    labels = [(a.judgment.value, b.judgment.value) for a, b in pairs]
    agreements = sum(left == right for left, right in labels)
    kinds = Counter(disagreement_kind(a.judgment, b.judgment) for a, b in pairs)
    categories = [judgment.value for judgment in HumanJudgment]
    confusion = {
        left: {right: sum(1 for x, y in labels if x == left and y == right) for right in categories}
        for left in categories
    }
    by_record: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for a, b in pairs:
        by_record[a.record_id].append((a.judgment.value, b.judgment.value))
    records = sorted(by_record)
    rng = random.Random(bootstrap_seed)
    raw_draws: list[float] = []
    kappa_draws: list[float] = []
    for _ in range(bootstrap_iterations):
        sample = [pair for _ in records for pair in by_record[rng.choice(records)]]
        raw_draws.append(sum(x == y for x, y in sample) / len(sample))
        kappa = cohens_kappa(sample)
        if kappa is not None:
            kappa_draws.append(kappa)
    first_truth, second_truth = _query_truths(first), _query_truths(second)
    query_pairs = [(first_truth[r].value, second_truth[r].value) for r in sorted(first_truth)]
    binary_pairs = [
        (a.judgment.value, b.judgment.value)
        for a, b in pairs
        if a.judgment in BINARY and b.judgment in BINARY
    ]
    return {
        "unit_of_matching": "review_item_id (never spreadsheet row position)",
        "review_items": len(pairs),
        "records": len(records),
        "exact_agreements": agreements,
        "disagreements": len(pairs) - agreements,
        "raw_agreement": agreements / len(pairs),
        "cohens_kappa_five_category": cohens_kappa(labels),
        "binary_items_both_reviewers": len(binary_pairs),
        "cohens_kappa_items_both_binary": cohens_kappa(binary_pairs),
        "disagreement_kinds": dict(sorted(kinds.items())),
        "direct_true_false_disagreements": kinds.get("DIRECT_TRUE_FALSE", 0),
        "disagreements_involving_ambiguous_or_insufficient_evidence": kinds.get(
            "INVOLVES_AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE", 0
        ),
        "judgment_counts": {
            first.reviewer_slot: dict(sorted(Counter(x for x, _ in labels).items())),
            second.reviewer_slot: dict(sorted(Counter(y for _, y in labels).items())),
        },
        "confusion_matrix_rows_reviewer_1_columns_reviewer_2": confusion,
        "by_dataset": _group_agreement(pairs, lambda value: value.dataset),
        "by_workload": _group_agreement(pairs, lambda value: value.workload_id),
        "by_predicate": _group_agreement(pairs, lambda value: value.predicate_id),
        "query_level": {
            "records": len(query_pairs),
            "same_query_truth": sum(x == y for x, y in query_pairs),
            "different_query_truth": sum(x != y for x, y in query_pairs),
            "reviewer_1_query_truth_counts": dict(
                sorted(Counter(x for x, _ in query_pairs).items())
            ),
            "reviewer_2_query_truth_counts": dict(
                sorted(Counter(y for _, y in query_pairs).items())
            ),
        },
        "record_cluster_bootstrap": {
            "resampling_unit": "source record (items within a record are dependent)",
            "iterations": bootstrap_iterations,
            "seed": bootstrap_seed,
            "raw_agreement_95pct_interval": _percentile_interval(raw_draws),
            "cohens_kappa_95pct_interval": _percentile_interval(kappa_draws),
            "interpretation": (
                "Describes resampling variability over these 16 diagnostically selected "
                "records only; it is not a population estimate."
            ),
        },
        "sample_caveat": (
            "40 predicate items are clustered in 16 records chosen for disagreement, "
            "instability, and a few controls. They are not 40 independent random queries."
        ),
    }


def _percentile_interval(draws: Sequence[float]) -> list[float] | None:
    if not draws:
        return None
    ordered = sorted(draws)
    return [ordered[int(0.025 * (len(ordered) - 1))], ordered[int(0.975 * (len(ordered) - 1))]]


def disagreement_rows(
    first: ValidatedReviewerSheet, second: ValidatedReviewerSheet
) -> list[dict[str, Any]]:
    return [
        {
            "review_item_id": a.review_item_id,
            "dataset": a.dataset,
            "workload_id": a.workload_id,
            "record_id": a.record_id,
            "predicate_id": a.predicate_id,
            "reviewer_1_judgment": a.judgment.value,
            "reviewer_2_judgment": b.judgment.value,
            "disagreement_kind": disagreement_kind(a.judgment, b.judgment),
            "reviewer_1_rationale": a.rationale or "",
            "reviewer_1_rationale_status": "MISSING_NOT_SUPPLIED" if not a.rationale else "",
            "reviewer_2_rationale": b.rationale or "",
        }
        for a, b in _paired_reviews(first, second)
        if a.judgment != b.judgment
    ]


# ---------------------------------------------------------------------------
# Adjudication workbook
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdjudicationSelection:
    review_item_id: str
    evidence_reference_sha256: str
    dataset: str
    workload_id: str
    record_id: str
    predicate_id: str
    workbook_row: int
    all_labels_index: int | None
    reviewer_1_judgment: HumanJudgment
    reviewer_2_judgment: HumanJudgment
    selected_judgment: HumanJudgment
    selected_raw_value: str
    selected_matches: str
    draft_rationale: str | None
    workbook_adjudicator_id: str | None
    workbook_timestamp_utc: str | None
    interpretation_sensitive: bool
    judgment_provenance: str = JudgmentProvenance.USER_SELECTED_PROVISIONAL.value
    rationale_provenance: str = RationaleProvenance.AI_DRAFT_RATIONALE.value

    @property
    def draft_rationale_sha256(self) -> str | None:
        if self.draft_rationale is None:
            return None
        return hashlib.sha256(self.draft_rationale.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ValidatedAdjudication:
    sha256: str
    bytes: int
    selections: tuple[AdjudicationSelection, ...]
    workbook_reconciliation: Mapping[str, Any]
    interpretation_flags: Mapping[str, Any]

    def by_item(self) -> dict[str, AdjudicationSelection]:
        return {value.review_item_id: value for value in self.selections}


def is_interpretation_sensitive(
    predicate_id: str,
    selected: HumanJudgment,
    first: HumanJudgment,
    second: HumanJudgment,
) -> bool:
    """Rule: a card-related disagreement where a reviewer said TRUE but FALSE was selected."""

    return (
        predicate_id == CARD_PREDICATE
        and selected == HumanJudgment.FALSE
        and HumanJudgment.TRUE in {first, second}
    )


def _optional_text(cell: Cell | None) -> str | None:
    if cell is None or cell.is_blank:
        return None
    return cell.text


def validate_adjudication_records(
    records: Sequence[tuple[int, Mapping[str, Cell | None]]],
    first: ValidatedReviewerSheet,
    second: ValidatedReviewerSheet,
    frozen: FrozenReviewSource,
    *,
    sha256: str,
    size: int,
    reconciliation: Mapping[str, Any] | None = None,
    pinned_sensitive: frozenset[str] = INTERPRETATION_SENSITIVE_ITEMS,
) -> ValidatedAdjudication:
    """Bind each selected label to exactly one reviewer disagreement."""

    frozen_by_id = {row["review_item_id"]: row for row in frozen.rows}
    left, right = first.by_item(), second.by_item()
    disagreements = {
        item_id for item_id in left if left[item_id].judgment != right[item_id].judgment
    }
    selections: list[AdjudicationSelection] = []
    whitespace_copy_differences: list[str] = []
    seen: Counter[str] = Counter()
    for row_number, cells in records:
        try:
            item_id = cell_text(cells.get("Review Item ID")).strip()
        except WorkbookFormatError as error:
            raise AdjudicationValidationError(f"row {row_number}: {error}") from error
        seen[item_id] += 1
        if item_id not in frozen_by_id:
            raise AdjudicationValidationError(f"row {row_number}: unknown review item {item_id!r}")
        frozen_row = frozen_by_id[item_id]
        for column, frozen_key in ADJUDICATION_FROZEN_COLUMNS.items():
            if cell_text(cells.get(column)) != frozen_row[frozen_key]:
                raise AdjudicationValidationError(
                    f"row {row_number} ({item_id}): {column!r} differs from the frozen v3 item"
                )
        reviewer_values = {}
        for column, sheet in (("Reviewer 1", left), ("Reviewer 2", right)):
            try:
                value = _cell_judgment(cells.get(column)).judgment
            except ReviewIntakeError as error:
                raise AdjudicationValidationError(
                    f"row {row_number} ({item_id}): {column}: {error}"
                ) from error
            if value != sheet[item_id].judgment:
                raise AdjudicationValidationError(
                    f"row {row_number} ({item_id}): workbook {column} judgment {value.value} "
                    f"differs from the original review ({sheet[item_id].judgment.value})"
                )
            reviewer_values[column] = value
        copied_rationale = cell_text(cells.get("Reviewer 2 Rationale"))
        original_rationale = right[item_id].rationale or ""
        if copied_rationale != original_rationale:
            if copied_rationale.strip() != original_rationale.strip():
                raise AdjudicationValidationError(
                    f"row {row_number} ({item_id}): Reviewer 2 rationale differs from the original"
                )
            # The workbook copy is derived; the original stays authoritative and unchanged.
            whitespace_copy_differences.append(
                f"{ADJUDICATION_SHEET} row {row_number} ({item_id}): Reviewer 2 rationale copy "
                "differs from the original only in leading/trailing whitespace"
            )
        final_cell = cells.get("Final Label (blank)")
        if final_cell is None or final_cell.is_blank:
            raise AdjudicationValidationError(
                f"row {row_number} ({item_id}): missing adjudication decision"
            )
        try:
            selected = _cell_judgment(final_cell)
        except ReviewIntakeError as error:
            raise AdjudicationValidationError(
                f"row {row_number} ({item_id}): final label: {error}"
            ) from error
        index_cell = cells.get("#")
        index = (
            int(float(index_cell.text))
            if index_cell is not None and index_cell.kind == "n" and index_cell.text
            else None
        )
        first_value, second_value = left[item_id].judgment, right[item_id].judgment
        matches = (
            "BOTH"
            if selected.judgment == first_value == second_value
            else "REVIEWER_1"
            if selected.judgment == first_value
            else "REVIEWER_2"
            if selected.judgment == second_value
            else "NEITHER_REVIEWER"
        )
        selections.append(
            AdjudicationSelection(
                review_item_id=item_id,
                evidence_reference_sha256=frozen_row["evidence_reference_sha256"],
                dataset=frozen_row["dataset"],
                workload_id=frozen_row["workload_id"],
                record_id=frozen_row["source_record_id"],
                predicate_id=frozen_row["predicate_id"],
                workbook_row=row_number,
                all_labels_index=index,
                reviewer_1_judgment=first_value,
                reviewer_2_judgment=second_value,
                selected_judgment=selected.judgment,
                selected_raw_value=selected.raw_value,
                selected_matches=matches,
                draft_rationale=_optional_text(
                    cells.get("Adjudication Rationale (AI draft — verify)")
                ),
                workbook_adjudicator_id=_optional_text(
                    cells.get("Reviewer/Adjudicator ID (blank)")
                ),
                workbook_timestamp_utc=_optional_text(cells.get("Timestamp UTC (blank)")),
                interpretation_sensitive=is_interpretation_sensitive(
                    frozen_row["predicate_id"], selected.judgment, first_value, second_value
                ),
            )
        )
    duplicates = sorted(item for item, count in seen.items() if count > 1)
    if duplicates:
        raise AdjudicationValidationError(f"duplicate adjudication decisions: {duplicates}")
    missing = sorted(disagreements - set(seen))
    if missing:
        raise AdjudicationValidationError(
            f"missing adjudication decisions for reviewer disagreements: {missing}"
        )
    extra = sorted(set(seen) - disagreements)
    if extra:
        raise AdjudicationValidationError(
            f"adjudication decisions for items the reviewers agree on: {extra}"
        )
    detected = frozenset(
        value.review_item_id for value in selections if value.interpretation_sensitive
    )
    if detected != pinned_sensitive:
        raise AdjudicationValidationError(
            "interpretation-sensitive card decisions differ from the pinned set: "
            f"{sorted(detected ^ pinned_sensitive)}"
        )
    flags = {
        "rule": (f"predicate == {CARD_PREDICATE} and selected == FALSE and a reviewer judged TRUE"),
        "pinned_items": sorted(pinned_sensitive),
        "detected_items": sorted(detected),
        "note": INTERPRETATION_NOTE,
        "status": "REQUIRES_EXPLICIT_HUMAN_CONFIRMATION",
        "rubric_modified": False,
    }
    return ValidatedAdjudication(
        sha256=sha256,
        bytes=size,
        selections=tuple(sorted(selections, key=lambda value: value.review_item_id)),
        workbook_reconciliation={
            **dict(reconciliation or {}),
            "reviewer_2_rationale_copy_whitespace_differences": whitespace_copy_differences,
        },
        interpretation_flags=flags,
    )


def validate_adjudication_workbook(
    path: Path | str,
    first: ValidatedReviewerSheet,
    second: ValidatedReviewerSheet,
    frozen: FrozenReviewSource,
    agreement: Mapping[str, Any],
    *,
    expected_sha256: str | None = PINNED_SOURCE_SHA256[ADJUDICATION_FILE],
) -> ValidatedAdjudication:
    resolved = resolve_repo_path(path)
    data = resolved.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise AdjudicationValidationError(f"adjudication workbook differs from its pin ({digest})")
    try:
        workbook = read_workbook(resolved)
        sheet = workbook.sheet(ADJUDICATION_SHEET)
        if sheet.header() != ADJUDICATION_HEADER:
            raise AdjudicationValidationError(
                f"{ADJUDICATION_SHEET} header differs from the expected layout: {sheet.header()}"
            )
        records = sheet.records()
        reconciliation = reconcile_adjudication_workbook(workbook, first, second, agreement)
    except WorkbookFormatError as error:
        raise AdjudicationValidationError(str(error)) from error
    return validate_adjudication_records(
        records, first, second, frozen, sha256=digest, size=len(data), reconciliation=reconciliation
    )


def reconcile_adjudication_workbook(
    workbook: Workbook,
    first: ValidatedReviewerSheet,
    second: ValidatedReviewerSheet,
    agreement: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare the workbook's own summary tabs with values recomputed from the sources.

    The tabs are derived convenience copies; they are reported, never used as inputs.
    """

    discrepancies: list[str] = []
    whitespace_only: list[str] = []
    checks = 0
    left, right = first.by_item(), second.by_item()

    def compare(label: str, workbook_value: Any, recomputed: Any) -> None:
        nonlocal checks
        checks += 1
        if workbook_value != recomputed:
            discrepancies.append(f"{label}: workbook={workbook_value!r} recomputed={recomputed!r}")

    if "Overview" in workbook.sheets:
        overview = workbook.sheet("Overview")
        metrics = {}
        for number in overview.row_numbers:
            row = overview.row(number)
            label, value = row.get(0), row.get(1)
            if label is not None and label.text and value is not None and value.text is not None:
                metrics[label.text] = value.text
        first_truth, second_truth = _query_truths(first), _query_truths(second)
        expected = {
            "Items reviewed": str(agreement["review_items"]),
            "Agreements": str(agreement["exact_agreements"]),
            "Disagreements": str(agreement["disagreements"]),
            "Raw agreement": f"{agreement['raw_agreement']:.2f}",
            "Cohen's kappa (five labels)": f"{agreement['cohens_kappa_five_category']:.4f}",
            "TRUE/FALSE conflicts": str(agreement["direct_true_false_disagreements"]),
            "Other conflicts": str(
                agreement["disagreements"] - agreement["direct_true_false_disagreements"]
            ),
            "Queries with changed AND outcome": str(
                sum(first_truth[r] != second_truth[r] for r in first_truth)
            ),
            "Approved gold labels": "0",
        }
        for label, value in expected.items():
            stored = metrics.get(label)
            if label == "Raw agreement" and stored is not None:
                stored = f"{float(stored):.2f}"
            if label == "Cohen's kappa (five labels)" and stored is not None:
                stored = f"{float(stored):.4f}"
            compare(f"Overview.{label}", stored, value)
    if "All Labels" in workbook.sheets:
        rows = workbook.sheet("All Labels").records()
        compare("All Labels.rows", len(rows), len(left))
        for row_number, cells in rows:
            item_id = cell_text(cells.get("Review Item ID"))
            if item_id not in left:
                discrepancies.append(f"All Labels row {row_number}: unknown item {item_id!r}")
                continue
            for column, sheet in (("Reviewer 1", left), ("Reviewer 2", right)):
                try:
                    value = _cell_judgment(cells.get(column)).judgment.value
                except ReviewIntakeError as error:
                    value = f"invalid: {error}"
                compare(f"All Labels.{item_id}.{column}", value, sheet[item_id].judgment.value)
            copied = cell_text(cells.get("Reviewer 2 Rationale"))
            original = right[item_id].rationale or ""
            if copied != original:
                if copied.strip() == original.strip():
                    whitespace_only.append(f"All Labels row {row_number} ({item_id})")
                else:
                    discrepancies.append(f"All Labels.{item_id}: Reviewer 2 rationale text differs")
    if "Query Impact" in workbook.sheets:
        first_truth, second_truth = _query_truths(first), _query_truths(second)
        for _, cells in workbook.sheet("Query Impact").records():
            record = cell_text(cells.get("Source Record ID"))
            compare(
                f"Query Impact.{record}.Reviewer 1 AND",
                cell_text(cells.get("Reviewer 1 AND")),
                first_truth.get(record, QueryTruth.UNRESOLVED).value,
            )
            compare(
                f"Query Impact.{record}.Reviewer 2 AND",
                cell_text(cells.get("Reviewer 2 AND")),
                second_truth.get(record, QueryTruth.UNRESOLVED).value,
            )
    return {
        "role": "derived workbook tabs compared with source-recomputed values; not used as input",
        "comparisons": checks,
        "discrepancies": discrepancies,
        "all_labels_rationale_copy_whitespace_differences": whitespace_only,
        "status": "CONSISTENT" if not discrepancies else "DISCREPANCIES_FOUND",
    }


# ---------------------------------------------------------------------------
# Approval events (append-only, hash-chained, human-recorded)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ItemPresentation:
    """What a human adjudicator is shown for one item; approvals bind to it."""

    review_item_id: str
    evidence_reference_sha256: str
    presented_label_status: str
    presented_judgment: str
    presented_rationale: str | None
    presented_rationale_provenance: str
    reviewer_2_rationale: str | None
    interpretation_sensitive: bool
    reviewer_1_judgment: str = ""
    reviewer_2_judgment: str = ""

    @property
    def presented_rationale_sha256(self) -> str | None:
        if self.presented_rationale is None:
            return None
        return hashlib.sha256(self.presented_rationale.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ApprovalContext:
    source_binding: Mapping[str, str]
    presentations: Mapping[str, ItemPresentation]


def approval_context(
    package: VerifiedSourcePackage,
    first: ValidatedReviewerSheet,
    second: ValidatedReviewerSheet,
    adjudication: ValidatedAdjudication,
) -> ApprovalContext:
    selections = adjudication.by_item()
    presentations: dict[str, ItemPresentation] = {}
    for a, b in _paired_reviews(first, second):
        selection = selections.get(a.review_item_id)
        if selection is None:
            presentations[a.review_item_id] = ItemPresentation(
                review_item_id=a.review_item_id,
                evidence_reference_sha256=a.evidence_reference_sha256,
                presented_label_status=LabelStatus.REVIEWER_AGREEMENT.value,
                presented_judgment=a.judgment.value,
                presented_rationale=b.rationale,
                presented_rationale_provenance=RationaleProvenance.REVIEWER_2_RATIONALE_ONLY.value,
                reviewer_2_rationale=b.rationale,
                interpretation_sensitive=False,
                reviewer_1_judgment=a.judgment.value,
                reviewer_2_judgment=b.judgment.value,
            )
        else:
            presentations[a.review_item_id] = ItemPresentation(
                review_item_id=a.review_item_id,
                evidence_reference_sha256=a.evidence_reference_sha256,
                presented_label_status=LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL.value,
                presented_judgment=selection.selected_judgment.value,
                presented_rationale=selection.draft_rationale,
                presented_rationale_provenance=RationaleProvenance.AI_DRAFT_RATIONALE.value,
                reviewer_2_rationale=b.rationale,
                interpretation_sensitive=selection.interpretation_sensitive,
                reviewer_1_judgment=a.judgment.value,
                reviewer_2_judgment=b.judgment.value,
            )
    return ApprovalContext(
        source_binding={
            "adjudication_workbook_sha256": package.file_sha256[ADJUDICATION_FILE],
            "reviewer_1_sha256": package.file_sha256[REVIEWER_1_FILE],
            "reviewer_2_sha256": package.file_sha256[REVIEWER_2_FILE],
            "review_items_fingerprint": first.items_fingerprint,
            "rubric_version": RUBRIC_VERSION,
        },
        presentations=presentations,
    )


@dataclass(frozen=True)
class ApprovalState:
    log_path: str | None
    log_sha256: str | None
    events: tuple[Mapping[str, Any], ...]
    decisions: Mapping[str, Mapping[str, Any]]
    reviewer_attestations: Mapping[str, Mapping[str, Any]]

    @property
    def approved_items(self) -> dict[str, Mapping[str, Any]]:
        return {
            item: event
            for item, event in self.decisions.items()
            if event["decision"] in {Decision.CONFIRM.value, Decision.REVISE.value}
        }


EMPTY_APPROVAL_STATE = ApprovalState(None, None, (), {}, {})


def event_hash(event: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in event.items() if key != "event_hash"}
    return canonical_hash(payload)


def _parse_time(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ApprovalEventError(f"{label} must be an ISO-8601 UTC string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ApprovalEventError(f"{label} is not a valid ISO-8601 time") from error
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ApprovalEventError(f"{label} must be timezone-aware UTC")
    return parsed


def _validate_actor(actor: Any, label: str) -> str:
    if not isinstance(actor, str) or actor != actor.strip() or not actor:
        raise ApprovalEventError(f"{label} must be a non-empty identifier without padding")
    lowered = actor.casefold()
    if lowered in RESERVED_ACTOR_IDS or any(part in lowered for part in RESERVED_ACTOR_FRAGMENTS):
        raise ApprovalEventError(f"{label} {actor!r} is reserved for automated agents")
    return actor


_COMMON_FIELDS = {
    "schema_version",
    "event_type",
    "sequence",
    "previous_event_hash",
    "recorded_at_utc",
    "actor_id",
    "attestation",
    "source_binding",
    "entry_method",
    "event_hash",
}
_DECISION_FIELDS = _COMMON_FIELDS | {
    "review_item_id",
    "evidence_reference_sha256",
    "presented_label_status",
    "presented_judgment",
    "presented_rationale_sha256",
    "decision",
    "final_judgment",
    "rationale",
    "rationale_provenance",
    "interpretation_resolution",
}
_ATTESTATION_FIELDS = _COMMON_FIELDS | {"reviewer_slot", "reviewer_source_sha256"}
_ITEM_DECISION_FIELDS = _DECISION_FIELDS - _COMMON_FIELDS
_BULK_FIELDS = _COMMON_FIELDS | {
    "items",
    "item_count",
    "item_set_fingerprint",
    "reviewed_summary_fingerprint",
    "items_left_pending",
}
SINGLE_ENTRY_METHOD = "interactive_terminal"
BULK_ENTRY_METHOD = "interactive_terminal_bulk_review"
ENTRY_METHODS = frozenset({SINGLE_ENTRY_METHOD, BULK_ENTRY_METHOD})
BULK_ADJUDICATOR_ATTESTATION = (
    "I personally reviewed the consolidated summary of every item in this event, including the "
    "source text, the frozen v3 predicate wording, and both reviewer judgments for each disputed "
    "and interpretation-sensitive item, without viewing model outputs. Each listed decision is my "
    "own human judgment. AI-drafted and reviewer-written explanations I adopt remain recorded "
    "with their true provenance."
)


def validate_decision_event(event: Mapping[str, Any], context: ApprovalContext) -> None:
    if set(event) != _DECISION_FIELDS:
        raise ApprovalEventError(
            f"decision event fields differ from the schema: {sorted(set(event) ^ _DECISION_FIELDS)}"
        )
    validate_item_decision(event, context)


def validate_item_decision(event: Mapping[str, Any], context: ApprovalContext) -> None:
    """Validate one item decision (shared by single and set-level approval events)."""

    item_id = event["review_item_id"]
    presentation = context.presentations.get(item_id)
    if presentation is None:
        raise ApprovalEventError(f"approval references unknown review item {item_id!r}")
    if event["evidence_reference_sha256"] != presentation.evidence_reference_sha256:
        raise ApprovalEventError(f"{item_id}: approval provenance fingerprint mismatch")
    if (
        event["presented_label_status"] != presentation.presented_label_status
        or event["presented_judgment"] != presentation.presented_judgment
        or event["presented_rationale_sha256"] != presentation.presented_rationale_sha256
    ):
        raise ApprovalEventError(
            f"{item_id}: approval does not bind to the label and rationale actually presented"
        )
    try:
        decision = Decision(event["decision"])
    except ValueError as error:
        raise ApprovalEventError(f"{item_id}: unknown decision {event['decision']!r}") from error
    final = event["final_judgment"]
    if decision == Decision.CONFIRM and final != presentation.presented_judgment:
        raise ApprovalEventError(f"{item_id}: CONFIRM must keep the presented judgment")
    if decision == Decision.REVISE:
        try:
            HumanJudgment(final)
        except ValueError as error:
            raise ApprovalEventError(f"{item_id}: REVISE needs a valid final judgment") from error
        if final == presentation.presented_judgment:
            raise ApprovalEventError(f"{item_id}: REVISE must change the presented judgment")
    if (
        decision in {Decision.MARK_UNRESOLVED, Decision.DEFER_RUBRIC_AMBIGUITY}
        and final is not None
    ):
        raise ApprovalEventError(f"{item_id}: {decision.value} must not carry a final judgment")
    rationale = event["rationale"]
    if not isinstance(rationale, str) or not rationale.strip():
        raise ApprovalEventError(f"{item_id}: every decision needs a rationale")
    try:
        provenance = RationaleProvenance(event["rationale_provenance"])
    except ValueError as error:
        raise ApprovalEventError(f"{item_id}: unknown rationale provenance") from error
    ai_draft = (
        presentation.presented_rationale
        if presentation.presented_rationale_provenance == RationaleProvenance.AI_DRAFT_RATIONALE
        else None
    )
    if provenance == RationaleProvenance.AI_DRAFT_ADOPTED_BY_ADJUDICATOR:
        if ai_draft is None or rationale != ai_draft:
            raise ApprovalEventError(f"{item_id}: adopted AI draft text must match the draft")
    elif provenance == RationaleProvenance.REVIEWER_RATIONALE_ADOPTED_BY_ADJUDICATOR:
        if not presentation.reviewer_2_rationale or rationale != presentation.reviewer_2_rationale:
            raise ApprovalEventError(f"{item_id}: adopted reviewer text must match the original")
    elif provenance == RationaleProvenance.ADJUDICATOR_AUTHORED:
        if ai_draft is not None and rationale.strip() == ai_draft.strip():
            raise ApprovalEventError(
                f"{item_id}: AI-drafted text cannot be recorded as adjudicator-authored"
            )
        if presentation.reviewer_2_rationale and (
            rationale.strip() == presentation.reviewer_2_rationale.strip()
        ):
            raise ApprovalEventError(
                f"{item_id}: reviewer text cannot be recorded as adjudicator-authored"
            )
    else:
        raise ApprovalEventError(f"{item_id}: rationale provenance {provenance.value} not allowed")
    resolution = event["interpretation_resolution"]
    if resolution is not None:
        try:
            resolution = InterpretationResolution(resolution)
        except ValueError as error:
            raise ApprovalEventError(f"{item_id}: unknown interpretation resolution") from error
    if presentation.interpretation_sensitive:
        if resolution is None:
            raise ApprovalEventError(
                f"{item_id}: interpretation-sensitive card decision requires an explicit "
                "interpretation resolution"
            )
        if decision == Decision.CONFIRM and resolution != (
            InterpretationResolution.FROZEN_WORDING_SUPPORTS_FALSE
        ):
            raise ApprovalEventError(
                f"{item_id}: confirming FALSE requires FROZEN_WORDING_SUPPORTS_FALSE"
            )
        if (
            decision == Decision.REVISE
            and final == HumanJudgment.TRUE.value
            and resolution != InterpretationResolution.FROZEN_WORDING_SUPPORTS_TRUE
        ):
            raise ApprovalEventError(
                f"{item_id}: revising to TRUE requires FROZEN_WORDING_SUPPORTS_TRUE"
            )
        if decision == Decision.DEFER_RUBRIC_AMBIGUITY and resolution != (
            InterpretationResolution.RUBRIC_AMBIGUITY_REPORTED
        ):
            raise ApprovalEventError(f"{item_id}: deferral must report the rubric ambiguity")
    elif resolution not in {None, InterpretationResolution.RUBRIC_AMBIGUITY_REPORTED}:
        raise ApprovalEventError(f"{item_id}: interpretation resolution applies to card items only")
    elif decision == Decision.CONFIRM and resolution is not None:
        raise ApprovalEventError(
            f"{item_id}: confirming a label while reporting rubric ambiguity is contradictory; "
            "use DEFER_RUBRIC_AMBIGUITY"
        )
    if decision == Decision.DEFER_RUBRIC_AMBIGUITY and resolution is None:
        raise ApprovalEventError(f"{item_id}: deferral must report the rubric ambiguity")


def validate_attestation_event(event: Mapping[str, Any], context: ApprovalContext) -> None:
    if set(event) != _ATTESTATION_FIELDS:
        raise ApprovalEventError(
            f"attestation fields differ from the schema: {sorted(set(event) ^ _ATTESTATION_FIELDS)}"
        )
    slot = event["reviewer_slot"]
    if slot not in {"reviewer_1", "reviewer_2"}:
        raise ApprovalEventError(f"unknown reviewer slot {slot!r}")
    if event["reviewer_source_sha256"] != context.source_binding[f"{slot}_sha256"]:
        raise ApprovalEventError(f"{slot}: attestation is bound to a different review file")


def consolidated_summary_rows(context: ApprovalContext) -> list[dict[str, Any]]:
    """The exact per-item facts shown in the consolidated review; bulk events bind to them."""

    return [
        {
            "review_item_id": item_id,
            "evidence_reference_sha256": presentation.evidence_reference_sha256,
            "reviewer_1_judgment": presentation.reviewer_1_judgment,
            "reviewer_2_judgment": presentation.reviewer_2_judgment,
            "presented_judgment": presentation.presented_judgment,
            "presented_label_status": presentation.presented_label_status,
            "presented_rationale_provenance": presentation.presented_rationale_provenance,
            "presented_rationale_sha256": presentation.presented_rationale_sha256,
            "interpretation_sensitive": presentation.interpretation_sensitive,
        }
        for item_id, presentation in sorted(context.presentations.items())
    ]


def consolidated_summary_fingerprint(context: ApprovalContext) -> str:
    return canonical_hash(consolidated_summary_rows(context))


def validate_bulk_event(
    event: Mapping[str, Any],
    context: ApprovalContext,
    already_decided: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Validate a set-level approval and expand it into per-item decisions."""

    if set(event) != _BULK_FIELDS:
        raise ApprovalEventError(
            f"bulk event fields differ from the schema: {sorted(set(event) ^ _BULK_FIELDS)}"
        )
    items = event["items"]
    if not isinstance(items, list) or not items:
        raise ApprovalEventError("a set-level approval must list at least one item")
    if event["item_count"] != len(items):
        raise ApprovalEventError("bulk item count differs from the listed items")
    if event["item_set_fingerprint"] != canonical_hash(items):
        raise ApprovalEventError("bulk item list differs from its fingerprint")
    if event["reviewed_summary_fingerprint"] != consolidated_summary_fingerprint(context):
        raise ApprovalEventError("bulk approval is not bound to the consolidated summary shown")
    identities = [item.get("review_item_id") if isinstance(item, dict) else None for item in items]
    if len(set(identities)) != len(identities):
        raise ApprovalEventError("bulk approval lists an item more than once")
    repeated = sorted(str(item) for item in identities if item in already_decided)
    if repeated:
        raise ApprovalEventError(
            f"bulk approval repeats items that already have recorded decisions: {repeated}"
        )
    pending = event["items_left_pending"]
    if not isinstance(pending, list) or set(pending) & set(identities):
        raise ApprovalEventError("items left pending overlap the decided items")
    if set(pending) - set(context.presentations):
        raise ApprovalEventError("items left pending include unknown review items")
    expanded: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict) or set(item) != _ITEM_DECISION_FIELDS:
            raise ApprovalEventError("bulk item fields differ from the item decision schema")
        validate_item_decision(item, context)
        expanded.append(
            {
                **item,
                "event_type": event["event_type"],
                "event_hash": event["event_hash"],
                "decision_id": canonical_hash(
                    {"event_hash": event["event_hash"], "review_item_id": item["review_item_id"]}
                ),
                "actor_id": event["actor_id"],
                "recorded_at_utc": event["recorded_at_utc"],
            }
        )
    return expanded


def load_approval_events(
    path: Path | str | None,
    context: ApprovalContext,
    *,
    now: datetime | None = None,
) -> ApprovalState:
    """Validate the whole approval log; any invalid event invalidates the log (fail closed)."""

    if path is None:
        return EMPTY_APPROVAL_STATE
    resolved = resolve_repo_path(path)
    if not resolved.exists():
        return EMPTY_APPROVAL_STATE
    return validate_approval_log_bytes(
        resolved.read_bytes(), context, now=now, log_path=_display(resolved)
    )


def validate_approval_log_bytes(
    data: bytes,
    context: ApprovalContext,
    *,
    now: datetime | None = None,
    log_path: str | None = None,
) -> ApprovalState:
    current = now or datetime.now(UTC)
    events: list[dict[str, Any]] = []
    previous_hash = GENESIS_EVENT_HASH
    previous_time = EARLIEST_APPROVAL_EVENT_UTC
    decisions: dict[str, Mapping[str, Any]] = {}
    attestations: dict[str, Mapping[str, Any]] = {}
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            raise ApprovalEventError(f"line {line_number}: blank lines are not allowed")
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise ApprovalEventError(f"line {line_number}: not valid JSON") from error
        if not isinstance(event, dict):
            raise ApprovalEventError(f"line {line_number}: event must be an object")
        label = f"event {line_number}"
        if event.get("schema_version") != APPROVAL_EVENT_SCHEMA:
            raise ApprovalEventError(f"{label}: unsupported schema")
        if event.get("sequence") != line_number:
            raise ApprovalEventError(f"{label}: sequence is not contiguous")
        if event.get("previous_event_hash") != previous_hash:
            raise ApprovalEventError(f"{label}: hash chain is broken (inserted or removed event)")
        if event.get("event_hash") != event_hash(event):
            raise ApprovalEventError(f"{label}: event hash mismatch (modified after recording)")
        recorded = _parse_time(event.get("recorded_at_utc"), f"{label} recorded_at_utc")
        if recorded < EARLIEST_APPROVAL_EVENT_UTC:
            raise ApprovalEventError(f"{label}: predates the adjudication package (backdated)")
        if recorded < previous_time:
            raise ApprovalEventError(f"{label}: recorded earlier than the previous event")
        if recorded > current + FUTURE_EVENT_TOLERANCE:
            raise ApprovalEventError(f"{label}: recorded in the future")
        _validate_actor(event.get("actor_id"), f"{label} actor_id")
        if event.get("entry_method") not in ENTRY_METHODS:
            raise ApprovalEventError(f"{label}: approvals must be entered interactively")
        if dict(event.get("source_binding") or {}) != dict(context.source_binding):
            raise ApprovalEventError(f"{label}: bound to different source files or rubric")
        event_type = event.get("event_type")
        expected_method = (
            BULK_ENTRY_METHOD if event_type == "BULK_ADJUDICATION_DECISION" else SINGLE_ENTRY_METHOD
        )
        if event.get("entry_method") != expected_method:
            raise ApprovalEventError(f"{label}: entry method does not match the event type")
        if event_type == "ADJUDICATION_DECISION":
            if event.get("attestation") != ADJUDICATOR_ATTESTATION:
                raise ApprovalEventError(f"{label}: adjudicator attestation is missing or altered")
            try:
                validate_decision_event(event, context)
            except ApprovalEventError as error:
                raise ApprovalEventError(f"{label}: {error}") from error
            decisions[event["review_item_id"]] = event
        elif event_type == "BULK_ADJUDICATION_DECISION":
            if event.get("attestation") != BULK_ADJUDICATOR_ATTESTATION:
                raise ApprovalEventError(f"{label}: adjudicator attestation is missing or altered")
            try:
                expanded = validate_bulk_event(event, context, decisions)
            except ApprovalEventError as error:
                raise ApprovalEventError(f"{label}: {error}") from error
            for item in expanded:
                decisions[item["review_item_id"]] = item
        elif event_type == "REVIEWER_ATTESTATION":
            if event.get("attestation") != REVIEWER_ATTESTATION:
                raise ApprovalEventError(f"{label}: reviewer attestation is missing or altered")
            try:
                validate_attestation_event(event, context)
            except ApprovalEventError as error:
                raise ApprovalEventError(f"{label}: {error}") from error
            attestations[event["reviewer_slot"]] = event
        else:
            raise ApprovalEventError(f"{label}: unknown event type {event_type!r}")
        events.append(event)
        previous_hash = event["event_hash"]
        previous_time = recorded
    return ApprovalState(
        log_path=log_path,
        log_sha256=hashlib.sha256(data).hexdigest(),
        events=tuple(events),
        decisions=decisions,
        reviewer_attestations=attestations,
    )


def _next_event_base(
    state: ApprovalState, context: ApprovalContext, *, actor_id: str, recorded_at: datetime
) -> dict[str, Any]:
    return {
        "schema_version": APPROVAL_EVENT_SCHEMA,
        "sequence": len(state.events) + 1,
        "previous_event_hash": state.events[-1]["event_hash"]
        if state.events
        else GENESIS_EVENT_HASH,
        "recorded_at_utc": recorded_at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
        "actor_id": actor_id,
        "source_binding": dict(context.source_binding),
        "entry_method": "interactive_terminal",
    }


def build_decision_event(
    state: ApprovalState,
    context: ApprovalContext,
    *,
    review_item_id: str,
    actor_id: str,
    recorded_at: datetime,
    decision: Decision,
    final_judgment: HumanJudgment | None,
    rationale: str,
    rationale_provenance: RationaleProvenance,
    interpretation_resolution: InterpretationResolution | None,
) -> dict[str, Any]:
    presentation = context.presentations[review_item_id]
    event = {
        **_next_event_base(state, context, actor_id=actor_id, recorded_at=recorded_at),
        "event_type": "ADJUDICATION_DECISION",
        "attestation": ADJUDICATOR_ATTESTATION,
        "review_item_id": review_item_id,
        "evidence_reference_sha256": presentation.evidence_reference_sha256,
        "presented_label_status": presentation.presented_label_status,
        "presented_judgment": presentation.presented_judgment,
        "presented_rationale_sha256": presentation.presented_rationale_sha256,
        "decision": decision.value,
        "final_judgment": final_judgment.value if final_judgment is not None else None,
        "rationale": rationale,
        "rationale_provenance": rationale_provenance.value,
        "interpretation_resolution": (
            interpretation_resolution.value if interpretation_resolution is not None else None
        ),
    }
    event["event_hash"] = event_hash(event)
    return event


def build_attestation_event(
    state: ApprovalState,
    context: ApprovalContext,
    *,
    reviewer_slot: str,
    actor_id: str,
    recorded_at: datetime,
) -> dict[str, Any]:
    event = {
        **_next_event_base(state, context, actor_id=actor_id, recorded_at=recorded_at),
        "event_type": "REVIEWER_ATTESTATION",
        "attestation": REVIEWER_ATTESTATION,
        "reviewer_slot": reviewer_slot,
        "reviewer_source_sha256": context.source_binding[f"{reviewer_slot}_sha256"],
    }
    event["event_hash"] = event_hash(event)
    return event


def append_approval_event(
    path: Path | str,
    event: Mapping[str, Any],
    context: ApprovalContext,
    *,
    now: datetime | None = None,
) -> ApprovalState:
    """Append one event after validating the existing log and the new event together."""

    resolved = resolve_repo_path(path)
    state = load_approval_events(resolved, context, now=now)
    if event.get("sequence") != len(state.events) + 1:
        raise ApprovalEventError("event sequence does not follow the current log")
    line = json.dumps(dict(event), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    existing = resolved.read_bytes() if resolved.exists() else b""
    # Validate the would-be log in memory before touching the file.
    validate_approval_log_bytes(existing + line.encode("utf-8") + b"\n", context, now=now)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("ab") as handle:
        handle.write(line.encode("utf-8") + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    return load_approval_events(resolved, context, now=now)


# ---------------------------------------------------------------------------
# Interactive approval workflow (requires a human at a terminal)
# ---------------------------------------------------------------------------


@dataclass
class InteractiveIO:
    ask: Callable[[str], str]
    show: Callable[[str], None]
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))


def _choose(io: InteractiveIO, prompt: str, options: Mapping[str, str]) -> str:
    menu = " / ".join(f"[{key}] {label}" for key, label in options.items())
    while True:
        answer = io.ask(f"{prompt} {menu}: ").strip().lower()
        if answer in options:
            return answer
        io.show(f"Please answer one of: {', '.join(options)}")


def run_interactive_approval(
    log_path: Path | str,
    context: ApprovalContext,
    item_texts: Mapping[str, Mapping[str, str]],
    io: InteractiveIO,
    *,
    item_ids: Sequence[str],
) -> ApprovalState:
    """Walk a human through each item; record an event only on an explicit APPROVE entry."""

    state = load_approval_events(log_path, context, now=io.clock())
    io.show(
        "M5.3.6 adjudication approval. Nothing is recorded unless you type APPROVE for an item. "
        "Do not consult model outputs while adjudicating."
    )
    actor = io.ask("Your adjudicator identifier (as it should appear in the ledger): ").strip()
    _validate_actor(actor, "adjudicator identifier")
    io.show("Attestation recorded with each decision:\n  " + ADJUDICATOR_ATTESTATION)
    if io.ask("Type I ATTEST to continue: ").strip() != "I ATTEST":
        io.show("Attestation not given; nothing recorded.")
        return state
    for item_id in item_ids:
        presentation = context.presentations[item_id]
        text = item_texts[item_id]
        io.show("\n" + "=" * 78)
        io.show(f"Item {item_id}  ({text['dataset']} / {text['predicate_id']})")
        io.show(f"Record {text['record_id']}\n\nSOURCE TEXT:\n{text['original_content']}\n")
        io.show(f"PREDICATE (frozen v3): {text['predicate_instruction']}")
        io.show(f"GUIDANCE: {text['interpretation_guidance']}\n")
        io.show(f"Reviewer 1: {text['reviewer_1']}  (no rationale supplied)")
        io.show(f"Reviewer 2: {text['reviewer_2']}  rationale: {text['reviewer_2_rationale']}")
        io.show(
            f"\nPRESENTED LABEL: {presentation.presented_judgment} "
            f"[{presentation.presented_label_status}]"
        )
        if presentation.presented_rationale_provenance == RationaleProvenance.AI_DRAFT_RATIONALE:
            io.show(
                f"AI-DRAFTED RATIONALE (not human-authored):\n  {presentation.presented_rationale}"
            )
        if presentation.interpretation_sensitive:
            io.show("\n!! INTERPRETATION-SENSITIVE: " + INTERPRETATION_NOTE)
        current = state.decisions.get(item_id)
        if current is not None:
            io.show(
                f"Existing recorded decision: {current['decision']} -> {current['final_judgment']}"
            )
        choice = _choose(
            io,
            "Decision?",
            {
                "c": "confirm",
                "r": "revise label",
                "u": "mark unresolved",
                "d": "defer: rubric ambiguity",
                "s": "skip",
                "q": "quit",
            },
        )
        if choice == "q":
            break
        if choice == "s":
            continue
        decision = {
            "c": Decision.CONFIRM,
            "r": Decision.REVISE,
            "u": Decision.MARK_UNRESOLVED,
            "d": Decision.DEFER_RUBRIC_AMBIGUITY,
        }[choice]
        final: HumanJudgment | None = None
        if decision == Decision.CONFIRM:
            final = HumanJudgment(presentation.presented_judgment)
        elif decision == Decision.REVISE:
            while final is None:
                answer = io.ask(f"New label {[j.value for j in HumanJudgment]}: ").strip().upper()
                if answer in {j.value for j in HumanJudgment} and answer != (
                    presentation.presented_judgment
                ):
                    final = HumanJudgment(answer)
                else:
                    io.show("Enter a valid label that differs from the presented one.")
        resolution: InterpretationResolution | None = None
        if presentation.interpretation_sensitive or decision == Decision.DEFER_RUBRIC_AMBIGUITY:
            options = {
                "f": InterpretationResolution.FROZEN_WORDING_SUPPORTS_FALSE.value,
                "t": InterpretationResolution.FROZEN_WORDING_SUPPORTS_TRUE.value,
                "a": InterpretationResolution.RUBRIC_AMBIGUITY_REPORTED.value,
            }
            if not presentation.interpretation_sensitive:
                options = {"a": InterpretationResolution.RUBRIC_AMBIGUITY_REPORTED.value}
            resolution = InterpretationResolution(
                options[_choose(io, "How does the frozen wording apply?", options)]
            )
        rationale_options = {"w": "write my own"}
        if presentation.presented_rationale_provenance == RationaleProvenance.AI_DRAFT_RATIONALE:
            rationale_options["a"] = "adopt the AI draft (recorded as AI-drafted)"
        if presentation.reviewer_2_rationale:
            rationale_options["v"] = "adopt Reviewer 2's rationale (recorded as such)"
        how = _choose(io, "Rationale?", rationale_options)
        if how == "a":
            rationale = str(presentation.presented_rationale)
            provenance = RationaleProvenance.AI_DRAFT_ADOPTED_BY_ADJUDICATOR
        elif how == "v":
            rationale = str(presentation.reviewer_2_rationale)
            provenance = RationaleProvenance.REVIEWER_RATIONALE_ADOPTED_BY_ADJUDICATOR
        else:
            rationale = io.ask("Your rationale: ").strip()
            provenance = RationaleProvenance.ADJUDICATOR_AUTHORED
        io.show(
            f"\nAbout to record: {decision.value} -> {final.value if final else 'no final label'}; "
            f"rationale provenance {provenance.value}; interpretation "
            f"{resolution.value if resolution else 'n/a'}"
        )
        if io.ask("Type APPROVE to record this decision (anything else discards it): ").strip() != (
            "APPROVE"
        ):
            io.show("Discarded; nothing recorded for this item.")
            continue
        event_time = io.clock()
        event = build_decision_event(
            state,
            context,
            review_item_id=item_id,
            actor_id=actor,
            recorded_at=event_time,
            decision=decision,
            final_judgment=final,
            rationale=rationale,
            rationale_provenance=provenance,
            interpretation_resolution=resolution,
        )
        try:
            state = append_approval_event(log_path, event, context, now=event_time)
        except ApprovalEventError as error:
            io.show(f"Not recorded: {error}")
            continue
        io.show(f"Recorded event {event['sequence']} ({event['event_hash'][:12]}).")
    return state


def run_interactive_attestation(
    log_path: Path | str, context: ApprovalContext, io: InteractiveIO, *, reviewer_slot: str
) -> ApprovalState:
    state = load_approval_events(log_path, context, now=io.clock())
    io.show(f"Reviewer attestation for {reviewer_slot}. This must be entered by that reviewer.")
    io.show("Statement:\n  " + REVIEWER_ATTESTATION)
    actor = io.ask("Reviewer identifier: ").strip()
    _validate_actor(actor, "reviewer identifier")
    if io.ask("Type I ATTEST to record this attestation: ").strip() != "I ATTEST":
        io.show("Not recorded.")
        return state
    event_time = io.clock()
    event = build_attestation_event(
        state, context, reviewer_slot=reviewer_slot, actor_id=actor, recorded_at=event_time
    )
    return append_approval_event(log_path, event, context, now=event_time)


# ---------------------------------------------------------------------------
# Set-level approval: one consolidated review, corrections, one explicit confirmation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlannedDecision:
    review_item_id: str
    decision: Decision
    final_judgment: HumanJudgment | None
    rationale: str
    rationale_provenance: RationaleProvenance
    interpretation_resolution: InterpretationResolution | None


def planned_item(context: ApprovalContext, plan: PlannedDecision) -> dict[str, Any]:
    presentation = context.presentations[plan.review_item_id]
    return {
        "review_item_id": plan.review_item_id,
        "evidence_reference_sha256": presentation.evidence_reference_sha256,
        "presented_label_status": presentation.presented_label_status,
        "presented_judgment": presentation.presented_judgment,
        "presented_rationale_sha256": presentation.presented_rationale_sha256,
        "decision": plan.decision.value,
        "final_judgment": plan.final_judgment.value if plan.final_judgment else None,
        "rationale": plan.rationale,
        "rationale_provenance": plan.rationale_provenance.value,
        "interpretation_resolution": (
            plan.interpretation_resolution.value if plan.interpretation_resolution else None
        ),
    }


def build_bulk_event(
    state: ApprovalState,
    context: ApprovalContext,
    *,
    actor_id: str,
    recorded_at: datetime,
    decisions: Sequence[PlannedDecision],
    left_pending: Sequence[str],
) -> dict[str, Any]:
    items = [
        planned_item(context, plan)
        for plan in sorted(decisions, key=lambda value: value.review_item_id)
    ]
    event = {
        **_next_event_base(state, context, actor_id=actor_id, recorded_at=recorded_at),
        "entry_method": BULK_ENTRY_METHOD,
        "event_type": "BULK_ADJUDICATION_DECISION",
        "attestation": BULK_ADJUDICATOR_ATTESTATION,
        "items": items,
        "item_count": len(items),
        "item_set_fingerprint": canonical_hash(items),
        "reviewed_summary_fingerprint": consolidated_summary_fingerprint(context),
        "items_left_pending": sorted(left_pending),
    }
    event["event_hash"] = event_hash(event)
    return event


def pending_item_ids(context: ApprovalContext, state: ApprovalState) -> list[str]:
    """Items with no recorded decision, disputed and card items first."""

    return sorted(
        (item for item in context.presentations if item not in state.decisions),
        key=lambda item: (
            context.presentations[item].presented_label_status
            != LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL.value,
            not context.presentations[item].interpretation_sensitive,
            item,
        ),
    )


def default_plan(
    context: ApprovalContext, item_id: str, *, adopt_ai_drafts: bool
) -> PlannedDecision | None:
    """Proposed decision shown for review; ``None`` means the adjudicator must decide."""

    presentation = context.presentations[item_id]
    judgment = HumanJudgment(presentation.presented_judgment)
    if presentation.interpretation_sensitive:
        return None
    if presentation.presented_label_status == LabelStatus.REVIEWER_AGREEMENT.value:
        if not presentation.reviewer_2_rationale:
            return None
        return PlannedDecision(
            item_id,
            Decision.CONFIRM,
            judgment,
            presentation.reviewer_2_rationale,
            RationaleProvenance.REVIEWER_RATIONALE_ADOPTED_BY_ADJUDICATOR,
            None,
        )
    if adopt_ai_drafts and presentation.presented_rationale:
        return PlannedDecision(
            item_id,
            Decision.CONFIRM,
            judgment,
            presentation.presented_rationale,
            RationaleProvenance.AI_DRAFT_ADOPTED_BY_ADJUDICATOR,
            None,
        )
    return None


def _card_plan(
    context: ApprovalContext, item_id: str, choice: str, *, adopt_ai_drafts: bool, note: str
) -> PlannedDecision:
    presentation = context.presentations[item_id]
    if choice == "f":
        draft = presentation.presented_rationale
        if adopt_ai_drafts and draft:
            return PlannedDecision(
                item_id,
                Decision.CONFIRM,
                HumanJudgment.FALSE,
                draft,
                RationaleProvenance.AI_DRAFT_ADOPTED_BY_ADJUDICATOR,
                InterpretationResolution.FROZEN_WORDING_SUPPORTS_FALSE,
            )
        return PlannedDecision(
            item_id,
            Decision.CONFIRM,
            HumanJudgment.FALSE,
            note,
            RationaleProvenance.ADJUDICATOR_AUTHORED,
            InterpretationResolution.FROZEN_WORDING_SUPPORTS_FALSE,
        )
    if choice == "t":
        if presentation.reviewer_2_judgment == HumanJudgment.TRUE.value and (
            presentation.reviewer_2_rationale
        ):
            return PlannedDecision(
                item_id,
                Decision.REVISE,
                HumanJudgment.TRUE,
                presentation.reviewer_2_rationale,
                RationaleProvenance.REVIEWER_RATIONALE_ADOPTED_BY_ADJUDICATOR,
                InterpretationResolution.FROZEN_WORDING_SUPPORTS_TRUE,
            )
        return PlannedDecision(
            item_id,
            Decision.REVISE,
            HumanJudgment.TRUE,
            note,
            RationaleProvenance.ADJUDICATOR_AUTHORED,
            InterpretationResolution.FROZEN_WORDING_SUPPORTS_TRUE,
        )
    return PlannedDecision(
        item_id,
        Decision.DEFER_RUBRIC_AMBIGUITY,
        None,
        note,
        RationaleProvenance.ADJUDICATOR_AUTHORED,
        InterpretationResolution.RUBRIC_AMBIGUITY_REPORTED,
    )


def format_consolidated_summary(
    context: ApprovalContext,
    texts: Mapping[str, Mapping[str, str]],
    state: ApprovalState,
    plan: Mapping[str, PlannedDecision | None] | None = None,
) -> list[str]:
    """Human-readable consolidated summary of all items (no model outputs)."""

    lines = [
        "Legend: D = originally disputed, C = interpretation-sensitive card item,",
        "        AI = explanation drafted by AI (not human-authored), R2 = Reviewer 2's rationale.",
        "",
        f"{'#':>3} {'item':<10} {'predicate':<30} {'R1':<10} {'R2':<10} {'label':<10} "
        f"{'flags':<6} {'why':<3} {'status / planned decision'}",
    ]
    order = sorted(
        context.presentations,
        key=lambda item: (
            context.presentations[item].presented_label_status
            != LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL.value,
            not context.presentations[item].interpretation_sensitive,
            item,
        ),
    )
    for index, item_id in enumerate(order, start=1):
        presentation = context.presentations[item_id]
        flags = ("D" if presentation.presented_label_status != "REVIEWER_AGREEMENT" else "") + (
            "C" if presentation.interpretation_sensitive else ""
        )
        why = "AI" if presentation.presented_rationale_provenance == "AI_DRAFT_RATIONALE" else "R2"
        if item_id in state.decisions:
            recorded = state.decisions[item_id]
            status = f"RECORDED {recorded['decision']} -> {recorded['final_judgment']}"
        elif plan is not None and item_id in plan:
            proposal = plan[item_id]
            status = (
                "NEEDS YOUR DECISION"
                if proposal is None
                else f"plan {proposal.decision.value} -> "
                f"{proposal.final_judgment.value if proposal.final_judgment else '-'} "
                f"[{proposal.rationale_provenance.value}]"
            )
        else:
            status = "pending"
        lines.append(
            f"{index:>3} {item_id[-10:]:<10} {texts[item_id]['predicate_id'][:30]:<30} "
            f"{presentation.reviewer_1_judgment[:10]:<10} "
            f"{presentation.reviewer_2_judgment[:10]:<10} "
            f"{presentation.presented_judgment[:10]:<10} {flags:<6} {why:<3} {status}"
        )
        lines.append(f"      {texts[item_id]['original_content'][:110]!r}")
    return lines


def run_interactive_bulk_approval(
    log_path: Path | str,
    context: ApprovalContext,
    texts: Mapping[str, Mapping[str, str]],
    io: InteractiveIO,
) -> ApprovalState:
    """One consolidated review with corrections; records one event only on explicit approval.

    Items with valid recorded decisions are shown but never re-decided or duplicated.
    """

    state = load_approval_events(log_path, context, now=io.clock())
    pending = pending_item_ids(context, state)
    io.show(
        "M5.3.6 set-level approval. Nothing is recorded unless you attest and type the exact "
        "final confirmation. Do not consult model outputs."
    )
    io.show(
        f"Existing approval events: {len(state.events)}; items already decided: "
        f"{len(state.decisions)}; items without a decision: {len(pending)}."
    )
    for item_id, recorded in sorted(state.decisions.items()):
        io.show(
            f"  recorded: {item_id} {recorded['decision']} -> {recorded['final_judgment']} "
            f"by {recorded['actor_id']} at {recorded['recorded_at_utc']}"
        )
    if not pending:
        io.show("Every item already has a recorded decision; nothing to approve.")
        return state
    actor = io.ask("Your adjudicator identifier (as it should appear in the ledger): ").strip()
    _validate_actor(actor, "adjudicator identifier")
    adopt = (
        _choose(
            io,
            "Explanations for the disputed items:",
            {
                "a": "adopt the AI drafts as written (recorded as AI-drafted)",
                "w": "write my own for each disputed item",
            },
        )
        == "a"
    )
    plan: dict[str, PlannedDecision | None] = {
        item: default_plan(context, item, adopt_ai_drafts=adopt) for item in pending
    }
    cards = [item for item in pending if context.presentations[item].interpretation_sensitive]
    if cards:
        io.show(
            f"\n{len(cards)} interpretation-sensitive card items: {', '.join(cards)}\n"
            + INTERPRETATION_NOTE
        )
        choice = _choose(
            io,
            "How does the frozen card wording apply to them?",
            {
                "f": "it supports FALSE: confirm all as FALSE",
                "t": "it supports TRUE: revise all to TRUE (adopting Reviewer 2's rationale)",
                "a": "it is ambiguous: defer all (they stay provisional)",
                "i": "decide each individually",
                "s": "skip them for now (they stay pending)",
            },
        )
        for item in cards:
            item_choice = choice
            if choice == "i":
                io.show(f"\n{item}: {texts[item]['original_content']}")
                item_choice = _choose(
                    io, "Frozen wording supports:", {"f": "FALSE", "t": "TRUE", "a": "ambiguous"}
                )
            if item_choice == "s":
                plan.pop(item)
                continue
            needs_note = item_choice == "a" or (item_choice == "f" and not adopt)
            note = io.ask(f"Your rationale for {item}: ").strip() if needs_note else ""
            plan[item] = _card_plan(context, item, item_choice, adopt_ai_drafts=adopt, note=note)
    for item in [item for item, proposal in plan.items() if proposal is None]:
        io.show(f"\n{item}: {texts[item]['original_content']}")
        written = io.ask("Your rationale for confirming the presented label: ").strip()
        presentation = context.presentations[item]
        plan[item] = PlannedDecision(
            item,
            Decision.CONFIRM,
            HumanJudgment(presentation.presented_judgment),
            written,
            RationaleProvenance.ADJUDICATOR_AUTHORED,
            None,
        )
    order = [line for line in format_consolidated_summary(context, texts, state, plan)]
    io.show("\n".join(order))
    numbered = sorted(
        context.presentations,
        key=lambda item: (
            context.presentations[item].presented_label_status
            != LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL.value,
            not context.presentations[item].interpretation_sensitive,
            item,
        ),
    )
    while True:
        command = (
            io.ask(
                "\nItem number to view or correct, 'list' to reprint, 'done' to continue, "
                "'quit' to leave everything provisional: "
            )
            .strip()
            .lower()
        )
        if command == "quit":
            io.show("Nothing recorded; labels remain provisional.")
            return state
        if command == "done":
            break
        if command == "list":
            io.show("\n".join(format_consolidated_summary(context, texts, state, plan)))
            continue
        if not command.isdigit() or not 1 <= int(command) <= len(numbered):
            io.show("Enter a listed item number, 'list', 'done', or 'quit'.")
            continue
        item = numbered[int(command) - 1]
        if item in state.decisions:
            io.show("This item already has a recorded decision; it is not re-decided here.")
            continue
        _correct_item(io, context, texts, plan, item)
    decided = [proposal for proposal in plan.values() if proposal is not None]
    left_pending = sorted(set(pending) - {proposal.review_item_id for proposal in decided})
    if not decided:
        io.show("No decisions planned; nothing recorded.")
        return state
    counts = Counter(proposal.decision.value for proposal in decided)
    io.show(
        f"\nAbout to record ONE event covering {len(decided)} items: "
        f"{dict(sorted(counts.items()))}; "
        f"left pending: {len(left_pending)}."
    )
    io.show("Attestation:\n  " + BULK_ADJUDICATOR_ATTESTATION)
    if io.ask("Type I ATTEST only if this statement is true for you: ").strip() != "I ATTEST":
        io.show("Attestation not given; nothing recorded. Labels remain provisional.")
        return state
    phrase = f"APPROVE {len(decided)} ITEMS"
    if io.ask(f"Type {phrase} to record this decision: ").strip() != phrase:
        io.show("Final confirmation not given; nothing recorded. Labels remain provisional.")
        return state
    event_time = io.clock()
    event = build_bulk_event(
        state,
        context,
        actor_id=actor,
        recorded_at=event_time,
        decisions=decided,
        left_pending=left_pending,
    )
    state = append_approval_event(log_path, event, context, now=event_time)
    io.show(f"Recorded event {event['sequence']} ({event['event_hash'][:12]}).")
    return state


def _correct_item(
    io: InteractiveIO,
    context: ApprovalContext,
    texts: Mapping[str, Mapping[str, str]],
    plan: dict[str, PlannedDecision | None],
    item: str,
) -> None:
    presentation = context.presentations[item]
    text = texts[item]
    io.show(f"\n{item} ({text['dataset']} / {text['predicate_id']})\n{text['original_content']}")
    io.show(
        f"PREDICATE: {text['predicate_instruction']}\nGUIDANCE: {text['interpretation_guidance']}"
    )
    io.show(
        f"R1 {presentation.reviewer_1_judgment} (no rationale) | R2 "
        f"{presentation.reviewer_2_judgment}: {presentation.reviewer_2_rationale}"
    )
    if presentation.presented_rationale_provenance == RationaleProvenance.AI_DRAFT_RATIONALE:
        io.show(f"AI-DRAFTED (not human-authored): {presentation.presented_rationale}")
    current = plan.get(item)
    io.show(
        "Current plan: "
        + (
            "none (stays pending)"
            if current is None
            else f"{current.decision.value} -> {current.final_judgment} "
            f"[{current.rationale_provenance.value}]"
        )
    )
    action = _choose(
        io,
        "Change:",
        {
            "k": "keep",
            "c": "confirm presented label",
            "r": "revise label",
            "u": "mark unresolved",
            "d": "defer for rubric ambiguity",
            "x": "exclude (stays pending)",
        },
    )
    if action == "k":
        return
    if action == "x":
        plan.pop(item, None)
        return
    decision = {
        "c": Decision.CONFIRM,
        "r": Decision.REVISE,
        "u": Decision.MARK_UNRESOLVED,
        "d": Decision.DEFER_RUBRIC_AMBIGUITY,
    }[action]
    final: HumanJudgment | None = None
    if decision == Decision.CONFIRM:
        final = HumanJudgment(presentation.presented_judgment)
    elif decision == Decision.REVISE:
        answer = io.ask(f"New label {[j.value for j in HumanJudgment]}: ").strip().upper()
        if answer not in {j.value for j in HumanJudgment}:
            io.show("Invalid label; unchanged.")
            return
        final = HumanJudgment(answer)
    resolution: InterpretationResolution | None = None
    if decision == Decision.DEFER_RUBRIC_AMBIGUITY or (presentation.interpretation_sensitive):
        options = {"a": InterpretationResolution.RUBRIC_AMBIGUITY_REPORTED.value}
        if presentation.interpretation_sensitive:
            options.update(
                {
                    "f": InterpretationResolution.FROZEN_WORDING_SUPPORTS_FALSE.value,
                    "t": InterpretationResolution.FROZEN_WORDING_SUPPORTS_TRUE.value,
                }
            )
        resolution = InterpretationResolution(
            options[_choose(io, "How does the frozen wording apply?", options)]
        )
    rationale_options = {"w": "write my own"}
    if presentation.presented_rationale_provenance == RationaleProvenance.AI_DRAFT_RATIONALE:
        rationale_options["a"] = "adopt the AI draft (recorded as AI-drafted)"
    if presentation.reviewer_2_rationale:
        rationale_options["v"] = "adopt Reviewer 2's rationale (recorded as such)"
    how = _choose(io, "Rationale?", rationale_options)
    if how == "a":
        rationale, provenance = (
            str(presentation.presented_rationale),
            RationaleProvenance.AI_DRAFT_ADOPTED_BY_ADJUDICATOR,
        )
    elif how == "v":
        rationale, provenance = (
            str(presentation.reviewer_2_rationale),
            RationaleProvenance.REVIEWER_RATIONALE_ADOPTED_BY_ADJUDICATOR,
        )
    else:
        rationale = io.ask("Your rationale: ").strip()
        provenance = RationaleProvenance.ADJUDICATOR_AUTHORED
    proposal = PlannedDecision(item, decision, final, rationale, provenance, resolution)
    try:
        validate_item_decision(planned_item(context, proposal), context)
    except ApprovalEventError as error:
        io.show(f"Not accepted: {error}. Plan unchanged.")
        return
    plan[item] = proposal


# ---------------------------------------------------------------------------
# Combined labels
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CombinedLabel:
    review_item_id: str
    evidence_reference_sha256: str
    dataset: str
    workload_id: str
    record_id: str
    predicate_id: str
    query_predicate_ids: tuple[str, ...]
    reviewer_1_judgment: HumanJudgment
    reviewer_2_judgment: HumanJudgment
    selected_final_judgment: HumanJudgment | None
    label_status: LabelStatus
    judgment_provenance: JudgmentProvenance
    rationale_provenance: RationaleProvenance
    approval_status: ApprovalStatus
    adjudication_status: AdjudicationStatus
    interpretation_sensitive: bool
    rubric_ambiguity_reported: bool
    approval_event_hash: str | None
    rubric_version: str = RUBRIC_VERSION

    def row(self) -> dict[str, Any]:
        return {
            "review_item_id": self.review_item_id,
            "dataset": self.dataset,
            "workload_id": self.workload_id,
            "record_id": self.record_id,
            "predicate_id": self.predicate_id,
            "reviewer_1_judgment": self.reviewer_1_judgment.value,
            "reviewer_2_judgment": self.reviewer_2_judgment.value,
            "selected_final_judgment": (
                self.selected_final_judgment.value if self.selected_final_judgment else ""
            ),
            "label_status": self.label_status.value,
            "judgment_provenance": self.judgment_provenance.value,
            "rationale_provenance": self.rationale_provenance.value,
            "approval_status": self.approval_status.value,
            "adjudication_status": self.adjudication_status.value,
            "interpretation_sensitive": self.interpretation_sensitive,
            "rubric_ambiguity_reported": self.rubric_ambiguity_reported,
            "approval_event_hash": self.approval_event_hash or "",
            "frozen_rubric_version": self.rubric_version,
            "evidence_reference_sha256": self.evidence_reference_sha256,
        }


def combine_labels(
    first: ValidatedReviewerSheet,
    second: ValidatedReviewerSheet,
    adjudication: ValidatedAdjudication,
    approvals: ApprovalState = EMPTY_APPROVAL_STATE,
) -> tuple[CombinedLabel, ...]:
    """Combine agreements, selected adjudications, and genuine approval events.

    Without a validated approval event a label is never ``HUMAN_APPROVED``.
    """

    selections = adjudication.by_item()
    output: list[CombinedLabel] = []
    for a, b in _paired_reviews(first, second):
        item_id = a.review_item_id
        selection = selections.get(item_id)
        agreed = a.judgment == b.judgment
        if agreed and selection is not None:
            raise AdjudicationValidationError(f"{item_id}: agreement item has an adjudication")
        if agreed:
            final: HumanJudgment | None = a.judgment
            status = LabelStatus.REVIEWER_AGREEMENT
            judgment_provenance = JudgmentProvenance.INDEPENDENT_REVIEWER_AGREEMENT
            rationale_provenance = RationaleProvenance.REVIEWER_2_RATIONALE_ONLY
            adjudication_status = AdjudicationStatus.NOT_REQUIRED_REVIEWERS_AGREE
            sensitive = False
        elif selection is not None:
            final = selection.selected_judgment
            status = LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL
            judgment_provenance = JudgmentProvenance.USER_SELECTED_PROVISIONAL
            rationale_provenance = (
                RationaleProvenance.AI_DRAFT_RATIONALE
                if selection.draft_rationale
                else RationaleProvenance.NONE_SUPPLIED
            )
            sensitive = selection.interpretation_sensitive
            adjudication_status = (
                AdjudicationStatus.SELECTED_AWAITING_INTERPRETATION_CONFIRMATION
                if sensitive
                else AdjudicationStatus.SELECTED_AWAITING_HUMAN_APPROVAL
            )
        else:
            final = None
            status = LabelStatus.UNRESOLVED
            judgment_provenance = JudgmentProvenance.NO_FINAL_JUDGMENT
            rationale_provenance = RationaleProvenance.NONE_SUPPLIED
            adjudication_status = AdjudicationStatus.NO_SELECTION_UNRESOLVED
            sensitive = False
        approval_status = ApprovalStatus.NOT_APPROVED
        ambiguity = False
        event_digest: str | None = None
        event = approvals.decisions.get(item_id)
        if event is not None:
            event_digest = str(event["event_hash"])
            ambiguity = event.get("interpretation_resolution") == (
                InterpretationResolution.RUBRIC_AMBIGUITY_REPORTED.value
            )
            decision = Decision(event["decision"])
            if item_id in approvals.approved_items:
                final = HumanJudgment(event["final_judgment"])
                status = LabelStatus.HUMAN_APPROVED
                judgment_provenance = JudgmentProvenance.HUMAN_ADJUDICATOR_APPROVED
                rationale_provenance = RationaleProvenance(event["rationale_provenance"])
                approval_status = ApprovalStatus.HUMAN_APPROVED
                adjudication_status = AdjudicationStatus.HUMAN_ADJUDICATED
            elif decision == Decision.MARK_UNRESOLVED:
                final = None
                status = LabelStatus.UNRESOLVED
                judgment_provenance = JudgmentProvenance.NO_FINAL_JUDGMENT
                approval_status = ApprovalStatus.MARKED_UNRESOLVED_BY_ADJUDICATOR
                adjudication_status = AdjudicationStatus.ADJUDICATOR_MARKED_UNRESOLVED
            else:
                # Rubric ambiguity reported: the outcome stays provisional, not approved.
                approval_status = ApprovalStatus.DEFERRED_RUBRIC_AMBIGUITY
                adjudication_status = AdjudicationStatus.RUBRIC_AMBIGUITY_REPORTED_PROVISIONAL
        output.append(
            CombinedLabel(
                review_item_id=item_id,
                evidence_reference_sha256=a.evidence_reference_sha256,
                dataset=a.dataset,
                workload_id=a.workload_id,
                record_id=a.record_id,
                predicate_id=a.predicate_id,
                query_predicate_ids=a.query_predicate_ids,
                reviewer_1_judgment=a.judgment,
                reviewer_2_judgment=b.judgment,
                selected_final_judgment=final,
                label_status=status,
                judgment_provenance=judgment_provenance,
                rationale_provenance=rationale_provenance,
                approval_status=approval_status,
                adjudication_status=adjudication_status,
                interpretation_sensitive=sensitive,
                rubric_ambiguity_reported=ambiguity,
                approval_event_hash=event_digest,
            )
        )
    approved = {
        label.review_item_id for label in output if label.label_status == LabelStatus.HUMAN_APPROVED
    }
    if approved != set(approvals.approved_items):
        raise ApprovalEventError("approved labels do not match validated approval events")
    return tuple(output)


def query_truth_table(
    labels: Sequence[CombinedLabel],
) -> list[dict[str, Any]]:
    by_record: dict[str, list[CombinedLabel]] = defaultdict(list)
    for label in labels:
        by_record[label.record_id].append(label)
    rows = []
    for record, values in sorted(by_record.items()):
        group = values[0].query_predicate_ids
        judgments = {
            value.predicate_id: value.selected_final_judgment
            for value in values
            if value.selected_final_judgment is not None
        }
        truth = derive_conjunctive_truth(group, judgments, query_operator=QUERY_OPERATOR)
        rows.append({"record_id": record, "truth": truth, "labels": values})
    return rows


# ---------------------------------------------------------------------------
# Approved gold ledger (existing M5.3.4 contract)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApprovedLedgerResult:
    ledger: Mapping[str, Any] | None
    trusted: TrustedGoldLabels | None
    blockers: tuple[str, ...]


def build_approved_gold_ledger(
    approvals: ApprovalState,
    first: ValidatedReviewerSheet,
    second: ValidatedReviewerSheet,
    items: Sequence[BlindedReviewItem],
) -> ApprovedLedgerResult:
    """Freeze only genuinely approved labels through the unchanged M5.3.4 contract."""

    blockers: list[str] = []
    pairs = _paired_reviews(first, second)
    if not approvals.approved_items:
        blockers.append("no validated human approval events exist")
    submissions: list[ReviewSubmission] = []
    by_item: dict[str, list[str]] = defaultdict(list)
    for sheet in (first, second):
        attestation = approvals.reviewer_attestations.get(sheet.reviewer_slot)
        if attestation is None:
            blockers.append(
                f"{sheet.reviewer_slot}: no reviewer attestation (reviewer identity missing); "
                "its judgments cannot be cited as validated submissions"
            )
            continue
        if any(not value.rationale for value in sheet.judgments):
            blockers.append(
                f"{sheet.reviewer_slot}: rationales are missing, and the ledger contract requires "
                "one per submission; rationales are never invented"
            )
            continue
        disputed = {a.review_item_id for a, b in pairs if a.judgment != b.judgment}
        for value in sheet.judgments:
            submission = ReviewSubmission(
                review_item_id=value.review_item_id,
                evidence_reference_sha256=value.evidence_reference_sha256,
                reviewer_id=str(attestation["actor_id"]),
                timestamp_utc=_parse_time(attestation["recorded_at_utc"], "attestation time"),
                protocol_version=RUBRIC_VERSION,
                judgment=value.judgment,
                rationale=str(value.rationale),
                evidence_reference=value.review_item_id,
                state=(
                    ReviewState.DISPUTED
                    if value.review_item_id in disputed
                    else ReviewState.SUBMITTED
                ),
            )
            submissions.append(submission)
            by_item[value.review_item_id].append(submission_fingerprint(submission))
    decisions: list[ApprovalDecision] = []
    for item_id, event in sorted(approvals.approved_items.items()):
        supporting = tuple(sorted(by_item.get(item_id, ())))
        if not supporting:
            blockers.append(f"{item_id}: approved, but no attested reviewer submission to cite")
            continue
        decisions.append(
            ApprovalDecision(
                adjudication_id=(
                    f"m536adj_{str(event.get('decision_id', event['event_hash']))[:24]}"
                ),
                review_item_id=item_id,
                adjudicator_id=str(event["actor_id"]),
                timestamp_utc=_parse_time(event["recorded_at_utc"], "approval time"),
                final_judgment=HumanJudgment(event["final_judgment"]),
                rationale=str(event["rationale"]),
                supporting_submission_ids=supporting,
                state=ReviewState.APPROVED,
            )
        )
    if not decisions:
        return ApprovedLedgerResult(None, None, tuple(blockers))
    frozen_at = max(
        _parse_time(event["recorded_at_utc"], "event time") for event in approvals.events
    )
    ledger = freeze_gold_ledger(submissions, decisions, items=items, frozen_at_utc=frozen_at)
    validate_frozen_gold_ledger(ledger, items)
    trusted = trusted_gold_from_ledger(ledger, items)
    return ApprovedLedgerResult(ledger, trusted, tuple(blockers))


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def missing_provenance_report(
    first: ValidatedReviewerSheet,
    second: ValidatedReviewerSheet,
    adjudication: ValidatedAdjudication,
    approvals: ApprovalState,
) -> dict[str, Any]:
    selections = adjudication.selections
    return {
        "policy": (
            "Missing metadata is reported as missing. Nothing is inferred from file names, "
            "file-system times, or workbook document properties."
        ),
        "reviewer_1": dict(first.metadata),
        "reviewer_2": dict(second.metadata),
        "adjudication": {
            "selected_labels": len(selections),
            "selected_label_provenance": JudgmentProvenance.USER_SELECTED_PROVISIONAL.value,
            "rationale_provenance": RationaleProvenance.AI_DRAFT_RATIONALE.value,
            "rationales_human_authored": 0,
            "ai_draft_rationales_present": sum(1 for s in selections if s.draft_rationale),
            "adjudicator_id_present_in_workbook": sum(
                1 for s in selections if s.workbook_adjudicator_id
            ),
            "adjudication_timestamps_present_in_workbook": sum(
                1 for s in selections if s.workbook_timestamp_utc
            ),
            "workbook_identity_or_time_treated_as_approval": False,
            "ai_rationale_treated_as_evidence_of_semantic_correctness": False,
        },
        "approval_events": {
            "log_path": approvals.log_path,
            "log_sha256": approvals.log_sha256,
            "events": len(approvals.events),
            "decision_events_effective": len(approvals.decisions),
            "approved_items": len(approvals.approved_items),
            "reviewer_attestations": sorted(approvals.reviewer_attestations),
        },
    }


def approval_readiness_report(
    labels: Sequence[CombinedLabel],
    approvals: ApprovalState,
    ledger: ApprovedLedgerResult,
) -> dict[str, Any]:
    counts = Counter(label.label_status.value for label in labels)
    pending = [
        label
        for label in labels
        if label.label_status
        in {LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL, LabelStatus.REVIEWER_AGREEMENT}
    ]
    return {
        "status": (
            "NO_HUMAN_APPROVALS_RECORDED"
            if not approvals.approved_items
            else "PARTIALLY_APPROVED"
            if pending
            else "ALL_ITEMS_HUMAN_DECIDED"
        ),
        "label_status_counts": {
            status.value: counts.get(status.value, 0) for status in LabelStatus
        },
        "items_requiring_human_approval": len(pending),
        "disputed_items_awaiting_approval": sum(
            1
            for label in pending
            if label.label_status == LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL
        ),
        "agreement_items_awaiting_confirmation": sum(
            1 for label in pending if label.label_status == LabelStatus.REVIEWER_AGREEMENT
        ),
        "interpretation_sensitive_items_awaiting_confirmation": sorted(
            label.review_item_id
            for label in labels
            if label.interpretation_sensitive and label.label_status != LabelStatus.HUMAN_APPROVED
        ),
        "rubric_ambiguities_reported": sorted(
            label.review_item_id for label in labels if label.rubric_ambiguity_reported
        ),
        "approved_gold_ledger_built": ledger.ledger is not None,
        "approved_gold_ledger_fingerprint": (
            ledger.ledger["ledger_fingerprint"] if ledger.ledger is not None else None
        ),
        "trusted_gold_labels_constructed": ledger.trusted is not None,
        "ledger_blockers": list(ledger.blockers),
        "how_to_approve": (
            "python experiments/milestone_5_3_6/run_adjudication.py approve  (interactive "
            "terminal only; records hash-chained events in "
            f"{APPROVAL_LOG.as_posix()})"
        ),
        "requirements": [
            "A human adjudicator reviews each item and explicitly confirms, revises, marks "
            "unresolved, or defers it for rubric ambiguity.",
            "Each decision records a real adjudicator identifier and the actual time of entry.",
            "AI-drafted text may be adopted only explicitly, and is then recorded as "
            "AI_DRAFT_ADOPTED_BY_ADJUDICATOR, never as human-authored.",
            "The three interpretation-sensitive card items need an explicit statement of how the "
            "frozen wording applies; ambiguity keeps them provisional.",
            "Each reviewer records an attestation with a real identifier before their judgments "
            "can be cited as ledger submissions; Reviewer 1 also lacks rationales, which the "
            "ledger contract requires and which are not invented.",
        ],
    }


def read_protocol(package: VerifiedSourcePackage) -> dict[str, Any]:
    return json.loads(package.path(REFERENCE_PROTOCOL).read_text("utf-8"))


def frozen_items(frozen: FrozenReviewSource) -> list[BlindedReviewItem]:
    return [_review_item_from_row(row) for row in frozen.rows]


@dataclass(frozen=True)
class IntakeResult:
    package: VerifiedSourcePackage
    frozen: FrozenReviewSource
    protocol: Mapping[str, Any]
    reviewer_1: ValidatedReviewerSheet
    reviewer_2: ValidatedReviewerSheet
    agreement: Mapping[str, Any]
    adjudication: ValidatedAdjudication
    context: ApprovalContext
    approvals: ApprovalState
    labels: tuple[CombinedLabel, ...]
    ledger: ApprovedLedgerResult


def run_intake(
    *,
    package_root: Path | str = SOURCE_PACKAGE,
    zip_path: Path | str | None = SOURCE_ZIP,
    v3_output: Path | str = V3_OUTPUT,
    approval_log: Path | str | None = APPROVAL_LOG,
    now: datetime | None = None,
) -> IntakeResult:
    """Parts A-D: verify sources, validate both reviews, bind adjudication, combine labels."""

    package = verify_source_package(package_root, zip_path=zip_path, v3_output=v3_output)
    frozen = load_frozen_review_source(v3_output)
    if frozen.pending_ledger_status != "PENDING_HUMAN_ADJUDICATION" or (
        frozen.pending_ledger_approved_items != 0
    ):
        raise SourcePackageError("frozen v3 ledger is no longer pending; refuse to proceed")
    protocol = read_protocol(package)
    first = validate_reviewer_1(package.path(REVIEWER_1_FILE), frozen, protocol)
    second = validate_reviewer_2(package.path(REVIEWER_2_FILE), frozen, protocol)
    agreement = reviewer_agreement(first, second)
    adjudication = validate_adjudication_workbook(
        package.path(ADJUDICATION_FILE), first, second, frozen, agreement
    )
    context = approval_context(package, first, second, adjudication)
    approvals = load_approval_events(approval_log, context, now=now)
    labels = combine_labels(first, second, adjudication, approvals)
    ledger = build_approved_gold_ledger(approvals, first, second, frozen_items(frozen))
    return IntakeResult(
        package=package,
        frozen=frozen,
        protocol=protocol,
        reviewer_1=first,
        reviewer_2=second,
        agreement=agreement,
        adjudication=adjudication,
        context=context,
        approvals=approvals,
        labels=labels,
        ledger=ledger,
    )


def item_texts(intake: IntakeResult) -> dict[str, dict[str, str]]:
    first, second = intake.reviewer_1.by_item(), intake.reviewer_2.by_item()
    return {
        row["review_item_id"]: {
            "dataset": row["dataset"],
            "record_id": row["source_record_id"],
            "predicate_id": row["predicate_id"],
            "original_content": row["original_content"],
            "predicate_instruction": row["predicate_instruction"],
            "interpretation_guidance": row["interpretation_guidance"],
            "reviewer_1": first[row["review_item_id"]].judgment.value,
            "reviewer_2": second[row["review_item_id"]].judgment.value,
            "reviewer_2_rationale": second[row["review_item_id"]].rationale or "",
        }
        for row in intake.frozen.rows
    }


def summarize_intake(intake: IntakeResult) -> dict[str, Any]:
    agreement = intake.agreement
    return {
        "experiment_id": EXPERIMENT_ID,
        "source_package": intake.package.report(),
        "reviewer_1_items": len(intake.reviewer_1.judgments),
        "reviewer_2_items": len(intake.reviewer_2.judgments),
        "exact_agreements": agreement["exact_agreements"],
        "disagreements": agreement["disagreements"],
        "raw_agreement": agreement["raw_agreement"],
        "cohens_kappa_five_category": agreement["cohens_kappa_five_category"],
        "adjudication_selections": len(intake.adjudication.selections),
        "workbook_reconciliation": intake.adjudication.workbook_reconciliation.get("status"),
        "label_status_counts": dict(Counter(label.label_status.value for label in intake.labels)),
        "approved_items": len(intake.approvals.approved_items),
        "interpretation_sensitive_items": sorted(
            label.review_item_id for label in intake.labels if label.interpretation_sensitive
        ),
    }
