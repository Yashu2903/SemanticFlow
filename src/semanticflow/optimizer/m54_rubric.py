"""M5.4 prospective rubric v4 draft and reviewer calibration.

The frozen M5.3.4 v3 rubric is read, hash-checked, and never modified; historical labels
keep v3. The v4 draft applies to M5.4 prospective items only. It keeps every predicate
instruction (and therefore every model prompt identity) unchanged and adds explicit case
rules where the two-reviewer study disagreed most (``banking_card_related``,
``beauty_hard_to_use``) and for the neighbouring ``beauty_malfunction`` boundary.

The case rules follow from the instruction wording and the v3 positive/negative definitions
(an ``including`` list is illustrative; FALSE means the text does not entail the predicate;
AMBIGUOUS needs two reasonable readings). They were written without consulting model
outputs or historical model scores. Boundary examples are synthetic.

The draft becomes frozen only after a two-reviewer calibration on a dedicated calibration
cohort that is disjoint from the evaluation holdout, adjudication of calibration
disagreements, and a recorded human decision. Nothing here freezes it automatically.
"""

from __future__ import annotations

import copy
import csv
import io
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from semanticflow.optimizer.m54_sampling import COHORT_CALIBRATION, HoldoutRecord
from semanticflow.optimizer.m531_protocol import (
    _predicate_instructions,
    _workloads,
    canonical_hash,
    file_hash,
)
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m534_review import RUBRIC_VERSION as V3_RUBRIC_VERSION
from semanticflow.optimizer.m534_review import HumanJudgment
from semanticflow.optimizer.m536_adjudication import (
    ApprovalEventError,
    _validate_actor,
    cohens_kappa,
)

V4_RUBRIC_VERSION = "m5.4-semantic-rubric-v4-draft"
V3_RUBRIC_PATH = Path(
    "results/milestone_5_3_4/offline_preparation_v3/historical_human_review/"
    "reviewer_distribution_package/review_protocol.json"
)
V3_RUBRIC_SHA256 = "e79cf871d96174cc7c180e58afd8e97bbd724ada986c733845c098590338cd1a"
CALIBRATION_SCHEMA = "m5.4-reviewer-calibration-v1"
CALIBRATION_PACKAGE_CREATED = datetime(2026, 12, 5, tzinfo=UTC)
FOCUS_PREDICATES = ("banking_card_related", "beauty_hard_to_use", "beauty_malfunction")
CALIBRATION_GATES = {
    "minimum_kappa_per_focus_predicate": 0.60,
    "minimum_raw_agreement_per_focus_predicate": 0.80,
    "minimum_overall_kappa": 0.60,
    "distinct_reviewers_required": 2,
}
MOTIVATING_DISAGREEMENTS = {
    "banking_card_related": [
        "m534review_aef4e86fa77f6af3ba217800",
        "m534review_4680db1376f00e3719a99fef",
        "m534review_12f2859a28864e84e041e5d2",
        "m534review_a416c4db948e25b887993b1a",
    ],
    "beauty_hard_to_use": [
        "m534review_06674f3bb72e60e0e4719f6e",
        "m534review_5f7abfe4abf4af5553c960fe",
        "m534review_7905d6ed8d05520a5053a006",
        "m534review_37234666a4cba7b56525bfa4",
    ],
    "beauty_malfunction": [
        "m534review_b74fe48d07a46ba1188cf8de",
        "m534review_421e021edf5776b2cb05f24a",
    ],
}

GUIDANCE_ADDITIONS = {
    "banking77_queries": (
        " v4: An 'including' list in a predicate is illustrative, not exhaustive. A predicate "
        "is FALSE when the text does not state or clearly entail it; use AMBIGUOUS only when the "
        "text itself supports two reasonable readings with different judgments. Judge each "
        "predicate independently of the others."
    ),
    "amazon_all_beauty": (
        " v4: A defect or breakage is a malfunction, not a usability difficulty, unless the "
        "reviewer also describes difficulty operating or applying the product. Dissatisfaction "
        "with appearance, fit, scent, or results is neither. Expected or hypothetical problems "
        "are not reported experiences."
    ),
}

CLARIFICATIONS: dict[str, list[dict[str, str]]] = {
    "banking_card_related": [
        {
            "case": "Obtaining, adding, ordering, replacing, delivering, or activating a card, "
            "including fees for doing so",
            "judgment": "TRUE",
            "rule": "the payment card is the subject of the issue; the 'including' list is "
            "illustrative",
        },
        {
            "case": "Fees or charges for using a card: card payments, top-ups made with a card, "
            "topping up a card, card delivery or replacement",
            "judgment": "TRUE",
            "rule": "the fee attaches to a card or a card transaction",
        },
        {
            "case": "Card payments that are pending, declined, duplicated, or for a wrong amount",
            "judgment": "TRUE",
            "rule": "card payment is a listed example",
        },
        {
            "case": "Unauthorized or unrecognized activity that the text attributes to a card",
            "judgment": "TRUE",
            "rule": "card use is the subject; judge banking_unauthorized_activity separately",
        },
        {
            "case": "Unrecognized payment or transaction whose method the text does not state or "
            "imply",
            "judgment": "FALSE",
            "rule": "card involvement is not entailed; do not infer a card from 'payment' alone",
        },
        {
            "case": "Account, transfer, exchange-rate, or subscription fees not tied to a card "
            "or a card transaction",
            "judgment": "FALSE",
            "rule": "the card is not the subject",
        },
        {
            "case": "Cash withdrawals and ATM events",
            "judgment": "FALSE unless the card itself is the problem",
            "rule": "v3 guidance separates card events from cash withdrawals; a retained, "
            "blocked, or non-working card at an ATM is TRUE",
        },
        {
            "case": "Transfers and general account access",
            "judgment": "FALSE unless the card is the subject",
            "rule": "v3 guidance separates card events from transfers and account access",
        },
    ],
    "beauty_hard_to_use": [
        {
            "case": "The product breaks, leaks, or stops working during normal use",
            "judgment": "FALSE",
            "rule": "this is a malfunction (judge beauty_malfunction), not a usability "
            "difficulty, unless difficulty operating it is also described",
        },
        {
            "case": "Defective on arrival (non-sticky adhesive, damaged, empty, missing parts)",
            "judgment": "FALSE",
            "rule": "a defect, not difficulty using a working product",
        },
        {
            "case": "Stated difficulty applying, operating, assembling, or understanding the "
            "product that materially impedes use (repeated attempts, cannot apply evenly, cannot "
            "figure out, hard to correct mistakes)",
            "judgment": "TRUE",
            "rule": "substantial difficulty is reported",
        },
        {
            "case": "Minor effort, preference, or comfort comments",
            "judgment": "FALSE",
            "rule": "the instruction excludes minor preference",
        },
        {
            "case": "Size, fit, scent, colour, look, or result dissatisfaction",
            "judgment": "FALSE",
            "rule": "not a difficulty of use",
        },
        {
            "case": "The reviewer speculates they may have used it wrong but reports no actual "
            "difficulty",
            "judgment": "FALSE; AMBIGUOUS only if the text equally supports a reported struggle",
            "rule": "speculation is not a reported difficulty",
        },
        {
            "case": "Expected or hypothetical difficulty ('would be hard', 'probably tricky')",
            "judgment": "FALSE",
            "rule": "respect hypotheticals",
        },
    ],
    "beauty_malfunction": [
        {
            "case": "Breaks, leaks, stops working, or fails to perform its function, as observed",
            "judgment": "TRUE",
            "rule": "listed failure modes",
        },
        {
            "case": "Lasts or holds far less than the product's intended function, as observed "
            "(for example wears off within a day)",
            "judgment": "TRUE",
            "rule": "did not perform its intended function",
        },
        {
            "case": "Defective on arrival",
            "judgment": "TRUE",
            "rule": "fails to perform as delivered",
        },
        {
            "case": "Works as intended but the reviewer dislikes the result or appearance",
            "judgment": "FALSE",
            "rule": "dislike is not failure",
        },
        {
            "case": "Expected or hypothetical failure",
            "judgment": "FALSE",
            "rule": "respect hypotheticals",
        },
    ],
}

SYNTHETIC_EXAMPLES = {
    "banking_card_related": [
        ("Is there a fee for ordering a second card?", "TRUE"),
        ("Why was I charged for topping up with my debit card?", "TRUE"),
        ("The ATM kept my card.", "TRUE"),
        ("What is the monthly fee for my account?", "FALSE"),
        ("There is a payment I don't recognise on my statement.", "FALSE"),
        ("The ATM gave me less cash than I asked for.", "FALSE"),
    ],
    "beauty_hard_to_use": [
        ("It takes me twenty minutes to get these lashes on straight.", "TRUE"),
        ("The clasp snapped the first time I wore it.", "FALSE"),
        ("Maybe I applied it wrong; the colour looks patchy.", "FALSE"),
        ("I wish it came in a darker shade.", "FALSE"),
    ],
    "beauty_malfunction": [
        ("The polish chipped off within a day.", "TRUE"),
        ("The clasp snapped the first time I wore it.", "TRUE"),
        ("The colour is uglier than in the picture.", "FALSE"),
        ("I expect the strap will break soon.", "FALSE"),
    ],
}


class RubricIntegrityError(ValueError):
    """The frozen v3 rubric differs from its pin."""


class CalibrationSubmissionError(ValueError):
    """A calibration submission is incomplete, malformed, or not genuinely attributable."""


def load_v3_rubric(path: Path | str = V3_RUBRIC_PATH) -> dict[str, Any]:
    resolved = ROOT / path
    if file_hash(resolved) != V3_RUBRIC_SHA256:
        raise RubricIntegrityError("frozen v3 rubric differs from its pinned SHA-256")
    rubric = json.loads(resolved.read_text("utf-8"))
    if rubric.get("schema_version") != V3_RUBRIC_VERSION:
        raise RubricIntegrityError("frozen v3 rubric has an unexpected version")
    return rubric


def build_v4_draft(v3: Mapping[str, Any]) -> dict[str, Any]:
    """Derive the v4 draft without changing any v3 instruction."""

    draft = copy.deepcopy(dict(v3))
    draft["schema_version"] = V4_RUBRIC_VERSION
    draft["status"] = "DRAFT_PENDING_CALIBRATION"
    draft["applies_to"] = (
        "M5.4 prospective review items only. Historical M5.3.4-M5.3.6 labels keep the frozen "
        "v3 rubric."
    )
    draft["purpose"] = (
        "intended human semantics; written from the instruction wording without consulting "
        "model outputs or historical model scores"
    )
    draft["base_rubric"] = {
        "version": V3_RUBRIC_VERSION,
        "path": V3_RUBRIC_PATH.as_posix(),
        "sha256": V3_RUBRIC_SHA256,
        "modified": False,
    }
    draft["judgment_use"] = {
        "TRUE": "the text states or clearly entails the predicate",
        "FALSE": "the text contradicts or does not entail the predicate",
        "AMBIGUOUS": "the text itself supports two reasonable readings with different judgments",
        "INSUFFICIENT_EVIDENCE": "required context is absent from the text",
        "INVALID_ITEM": "the record is unreadable or outside the dataset's scope",
    }
    for dataset, values in draft["datasets"].items():
        values["guidance"] = values["guidance"] + GUIDANCE_ADDITIONS.get(dataset, "")
        for predicate, spec in values["predicates"].items():
            if predicate in CLARIFICATIONS:
                spec["v4_clarifications"] = CLARIFICATIONS[predicate]
                spec["boundary_examples"] = [
                    {"text": text, "judgment": judgment, "source": "synthetic_v4"}
                    for text, judgment in SYNTHETIC_EXAMPLES[predicate]
                ]
    draft["motivating_v3_disagreements"] = MOTIVATING_DISAGREEMENTS
    draft["historical_labels_changed"] = False
    draft["freeze_requirements"] = [
        "two genuine, blinded reviewer submissions on the calibration cohort",
        "calibration gates met (see calibration protocol)",
        "every calibration disagreement adjudicated by a human with recorded provenance",
        "any further wording change produces a new draft version and fresh calibration records",
        "a recorded human decision freezes the rubric before any prospective label or model "
        "result is collected",
    ]
    draft["rubric_fingerprint"] = canonical_hash(
        {key: value for key, value in draft.items() if key != "rubric_fingerprint"}
    )
    return draft


def rubric_changes(v3: Mapping[str, Any], v4: Mapping[str, Any]) -> dict[str, Any]:
    instruction_changes = []
    guidance_changes = []
    clarified = []
    for dataset, values in v4["datasets"].items():
        old = v3["datasets"][dataset]
        if values["guidance"] != old["guidance"]:
            guidance_changes.append(dataset)
        for predicate, spec in values["predicates"].items():
            if spec["instruction"] != old["predicates"][predicate]["instruction"]:
                instruction_changes.append(predicate)
            if "v4_clarifications" in spec:
                clarified.append(predicate)
    return {
        "from": V3_RUBRIC_VERSION,
        "to": V4_RUBRIC_VERSION,
        "predicate_instruction_changes": instruction_changes,
        "model_prompt_identity_changed": bool(instruction_changes),
        "dataset_guidance_extended": guidance_changes,
        "predicates_with_case_rules": clarified,
        "unchanged_predicates": sorted(
            predicate
            for values in v4["datasets"].values()
            for predicate in values["predicates"]
            if predicate not in clarified
        ),
        "query_semantics_changed": v3["query_semantics"] != v4["query_semantics"],
        "v3_rubric_file_unchanged": file_hash(ROOT / V3_RUBRIC_PATH) == V3_RUBRIC_SHA256,
        "notable_semantic_decisions": [
            "Card fees, extra cards, and card or card-funded top-ups count as card-related "
            "(TRUE): the 'including' list is illustrative. This matches Reviewer 2's reading of "
            "the three disputed v3 card items, but the historical labels are not changed.",
            "An unrecognized payment with no stated method is FALSE for card_related: card "
            "involvement is not entailed.",
            "Breakage during use is a malfunction, not a usability difficulty.",
            "Observed short wear is a malfunction; disliked appearance is not.",
        ],
    }


# ---------------------------------------------------------------------------
# Calibration package
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationItem:
    calibration_item_id: str
    item_fingerprint: str
    rubric_version: str
    dataset: str
    workload_id: str
    evaluation_id: str
    content_sha256: str
    predicate_id: str
    predicate_instruction: str
    interpretation_guidance: str
    case_rules: str
    original_content: str
    query_predicate_ids: str
    query_semantics: str = "AND over all listed predicates"


def build_calibration_items(
    records: Iterable[HoldoutRecord], rubric: Mapping[str, Any]
) -> list[CalibrationItem]:
    workloads = {str(row["id"]): row for row in _workloads()}
    instructions = _predicate_instructions()
    items: list[CalibrationItem] = []
    for record in sorted(records, key=lambda value: value.evaluation_id):
        if record.cohort != COHORT_CALIBRATION:
            raise ValueError("calibration items may only use the calibration cohort")
        predicates = tuple(map(str, workloads[record.workload_id]["predicate_ids"]))
        dataset_rubric = rubric["datasets"][record.dataset]
        for predicate in predicates:
            spec = dataset_rubric["predicates"][predicate]
            if spec["instruction"] != instructions[record.dataset][predicate]:
                raise ValueError("rubric instruction differs from the frozen predicate")
            case_rules = "; ".join(
                f"{rule['case']} -> {rule['judgment']}"
                for rule in spec.get("v4_clarifications", [])
            )
            payload = {
                "schema": CALIBRATION_SCHEMA,
                "rubric_version": rubric["schema_version"],
                "rubric_fingerprint": rubric["rubric_fingerprint"],
                "evaluation_id": record.evaluation_id,
                "content_sha256": record.exact_text_sha256,
                "predicate_id": predicate,
                "query_predicate_ids": list(predicates),
            }
            fingerprint = canonical_hash(payload)
            items.append(
                CalibrationItem(
                    calibration_item_id=f"m54cal_{fingerprint[:24]}",
                    item_fingerprint=fingerprint,
                    rubric_version=rubric["schema_version"],
                    dataset=record.dataset,
                    workload_id=record.workload_id,
                    evaluation_id=record.evaluation_id,
                    content_sha256=record.exact_text_sha256,
                    predicate_id=predicate,
                    predicate_instruction=spec["instruction"],
                    interpretation_guidance=dataset_rubric["guidance"],
                    case_rules=case_rules,
                    original_content=record.text,
                    query_predicate_ids="|".join(predicates),
                )
            )
    return sorted(
        items,
        key=lambda item: canonical_hash({"blind_order": item.calibration_item_id}),
    )


def calibration_template(items: Sequence[CalibrationItem]) -> list[dict[str, str]]:
    return [
        {
            "calibration_item_id": item.calibration_item_id,
            "item_fingerprint": item.item_fingerprint,
            "reviewer_id": "",
            "submitted_at_utc": "",
            "judgment": "",
            "rationale": "",
            "state": "DRAFT",
        }
        for item in items
    ]


@dataclass(frozen=True)
class CalibrationJudgment:
    calibration_item_id: str
    predicate_id: str
    reviewer_id: str
    submitted_at_utc: str
    judgment: HumanJudgment
    rationale: str


def validate_calibration_submission(
    rows: Sequence[Mapping[str, str]],
    items: Sequence[CalibrationItem],
    *,
    now: datetime | None = None,
) -> list[CalibrationJudgment]:
    """Accept only a complete, attributable, timestamped, rationale-bearing submission."""

    index = {item.calibration_item_id: item for item in items}
    seen = Counter(str(row.get("calibration_item_id", "")) for row in rows)
    duplicates = sorted(item for item, count in seen.items() if count > 1)
    unknown = sorted(set(seen) - set(index))
    missing = sorted(set(index) - set(seen))
    if duplicates or unknown or missing:
        raise CalibrationSubmissionError(
            f"coverage error (duplicates {duplicates[:3]}, unknown {unknown[:3]}, "
            f"missing {len(missing)})"
        )
    reviewers = {str(row.get("reviewer_id", "")).strip() for row in rows}
    if len(reviewers) != 1:
        raise CalibrationSubmissionError("a submission must come from exactly one reviewer")
    reviewer = next(iter(reviewers))
    try:
        _validate_actor(reviewer, "reviewer_id")
    except ApprovalEventError as error:
        raise CalibrationSubmissionError(str(error)) from error
    current = now or datetime.now(UTC)
    output = []
    for row in rows:
        item = index[str(row["calibration_item_id"])]
        if row.get("item_fingerprint") != item.item_fingerprint:
            raise CalibrationSubmissionError(f"{item.calibration_item_id}: fingerprint mismatch")
        if row.get("state") != "SUBMITTED":
            raise CalibrationSubmissionError(f"{item.calibration_item_id}: state must be SUBMITTED")
        try:
            submitted = datetime.fromisoformat(str(row["submitted_at_utc"]).replace("Z", "+00:00"))
        except ValueError as error:
            raise CalibrationSubmissionError(
                f"{item.calibration_item_id}: invalid submission timestamp"
            ) from error
        if submitted.tzinfo is None or submitted.utcoffset() != timedelta(0):
            raise CalibrationSubmissionError("submission timestamps must be UTC")
        if submitted < CALIBRATION_PACKAGE_CREATED or submitted > current + timedelta(minutes=5):
            raise CalibrationSubmissionError(
                f"{item.calibration_item_id}: timestamp outside the calibration window"
            )
        value = str(row.get("judgment", "")).strip().upper()
        try:
            judgment = HumanJudgment(value)
        except ValueError as error:
            raise CalibrationSubmissionError(
                f"{item.calibration_item_id}: invalid judgment {row.get('judgment')!r}"
            ) from error
        rationale = str(row.get("rationale", "")).strip()
        if not rationale:
            raise CalibrationSubmissionError(f"{item.calibration_item_id}: rationale missing")
        output.append(
            CalibrationJudgment(
                item.calibration_item_id,
                item.predicate_id,
                reviewer,
                str(row["submitted_at_utc"]),
                judgment,
                rationale,
            )
        )
    return output


def calibration_agreement(
    first: Sequence[CalibrationJudgment], second: Sequence[CalibrationJudgment]
) -> dict[str, Any]:
    reviewers = {value.reviewer_id for value in first} | {value.reviewer_id for value in second}
    if len(reviewers) < CALIBRATION_GATES["distinct_reviewers_required"]:
        raise CalibrationSubmissionError("calibration requires two distinct reviewers")
    left = {value.calibration_item_id: value for value in first}
    right = {value.calibration_item_id: value for value in second}
    if set(left) != set(right):
        raise CalibrationSubmissionError("calibration submissions cover different items")
    by_predicate: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for item_id in sorted(left):
        by_predicate[left[item_id].predicate_id].append(
            (left[item_id].judgment.value, right[item_id].judgment.value)
        )
    pairs = [pair for values in by_predicate.values() for pair in values]
    per_predicate = {
        predicate: {
            "items": len(values),
            "raw_agreement": sum(a == b for a, b in values) / len(values),
            "cohens_kappa": cohens_kappa(values),
        }
        for predicate, values in sorted(by_predicate.items())
    }
    failures = []
    for predicate in FOCUS_PREDICATES:
        stats = per_predicate.get(predicate)
        if stats is None:
            failures.append(f"{predicate}: no calibration items")
            continue
        kappa = stats["cohens_kappa"]
        if kappa is None or kappa < CALIBRATION_GATES["minimum_kappa_per_focus_predicate"]:
            failures.append(f"{predicate}: kappa {kappa}")
        if stats["raw_agreement"] < CALIBRATION_GATES["minimum_raw_agreement_per_focus_predicate"]:
            failures.append(f"{predicate}: raw agreement {stats['raw_agreement']:.2f}")
    overall = cohens_kappa(pairs)
    if overall is None or overall < CALIBRATION_GATES["minimum_overall_kappa"]:
        failures.append(f"overall kappa {overall}")
    return {
        "items": len(pairs),
        "reviewers": sorted(reviewers),
        "raw_agreement": sum(a == b for a, b in pairs) / len(pairs),
        "cohens_kappa": overall,
        "per_predicate": per_predicate,
        "disagreements": sorted(
            item_id for item_id in left if left[item_id].judgment != right[item_id].judgment
        ),
        "gate_failures": failures,
        "status": (
            "GATES_MET_ADJUDICATE_DISAGREEMENTS_THEN_HUMAN_FREEZE_DECISION"
            if not failures
            else "REVISE_RUBRIC_AND_RECALIBRATE_ON_FRESH_RECORDS"
        ),
        "rubric_frozen": False,
    }


def calibration_protocol(items: Sequence[CalibrationItem]) -> dict[str, Any]:
    return {
        "schema_version": CALIBRATION_SCHEMA,
        "rubric_version": V4_RUBRIC_VERSION,
        "items": len(items),
        "records": len({item.evaluation_id for item in items}),
        "items_by_predicate": dict(sorted(Counter(item.predicate_id for item in items).items())),
        "blinding": {
            "model_outputs_shown": False,
            "policy_outputs_shown": False,
            "other_reviewer_judgments_shown": False,
        },
        "required_fields": ["reviewer_id", "submitted_at_utc", "judgment", "rationale"],
        "allowed_judgments": [judgment.value for judgment in HumanJudgment],
        "gates": CALIBRATION_GATES,
        "focus_predicates": list(FOCUS_PREDICATES),
        "procedure": [
            "Two reviewers label every calibration item independently from the blinded sheet, "
            "giving their own identifier, the actual submission time, and a rationale.",
            "Submissions are validated; incomplete or unattributable files are rejected.",
            "Agreement is computed per predicate; gates are checked.",
            "Every disagreement is adjudicated by a human with recorded provenance.",
            "If a gate fails or adjudication shows a wording problem, the rubric is revised as a "
            "new draft version and calibrated again on fresh calibration records.",
            "A recorded human decision freezes the rubric before prospective labeling.",
        ],
        "limitation": (
            "20 records per workload give wide agreement intervals; gates screen for gross "
            "misunderstanding, and disagreement review is the main purpose."
        ),
        "calibration_records_reused_in_evaluation": False,
    }


def write_csv_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buffer.getvalue(), "utf-8")
