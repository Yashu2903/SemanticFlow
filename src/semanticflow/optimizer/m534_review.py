from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from semanticflow.optimizer.m531_protocol import (
    _predicate_instructions,
    _workloads,
    canonical_hash,
)
from semanticflow.optimizer.m532_protocol import _load_text, reconstruct_disagreements
from semanticflow.optimizer.m533_stability import ReplayTrial, load_replay_trials

RUBRIC_VERSION = "m5.3.4-semantic-rubric-v3"
REVIEW_SCHEMA_VERSION = "m5.3.4-blinded-review-v3"
GOLD_LEDGER_SCHEMA_VERSION = "m5.3.4-human-gold-ledger-v3"
CONTENT_EXTRACTION_CONTRACT = "exact-source-review-text-utf8-v1"


class HumanJudgment(StrEnum):
    TRUE = "TRUE"
    FALSE = "FALSE"
    AMBIGUOUS = "AMBIGUOUS"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    INVALID_ITEM = "INVALID_ITEM"


class QueryTruth(StrEnum):
    TRUE = "TRUE"
    FALSE = "FALSE"
    UNRESOLVED = "UNRESOLVED"


class ReviewState(StrEnum):
    DRAFT = "DRAFT"
    SUBMITTED = "SUBMITTED"
    APPROVED = "APPROVED"
    DISPUTED = "DISPUTED"


@dataclass(frozen=True)
class BlindedReviewItem:
    review_item_id: str
    rubric_version: str
    dataset: str
    workload_id: str
    source_record_id: str
    content_sha256: str
    predicate_id: str
    predicate_instruction: str
    original_content: str
    query_predicate_ids: tuple[str, ...]
    query_semantics: str
    interpretation_guidance: str
    evidence_reference_sha256: str
    review_scope: str


class ReviewSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_item_id: str
    evidence_reference_sha256: str
    reviewer_id: str = Field(min_length=1)
    timestamp_utc: datetime
    protocol_version: str
    judgment: HumanJudgment
    rationale: str = Field(min_length=1)
    evidence_reference: str = Field(min_length=1)
    state: ReviewState = ReviewState.SUBMITTED
    adjudication_status: str = "PENDING"

    @model_validator(mode="after")
    def _submitted_only(self) -> ReviewSubmission:
        if self.state not in {ReviewState.SUBMITTED, ReviewState.DISPUTED}:
            raise ValueError("manual imports must be SUBMITTED or DISPUTED")
        if self.protocol_version != RUBRIC_VERSION:
            raise ValueError("review protocol version does not match the frozen rubric")
        return self


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adjudication_id: str = Field(min_length=1)
    review_item_id: str
    adjudicator_id: str = Field(min_length=1)
    timestamp_utc: datetime
    final_judgment: HumanJudgment
    rationale: str = Field(min_length=1)
    supporting_submission_ids: tuple[str, ...]
    state: ReviewState = ReviewState.APPROVED

    @model_validator(mode="after")
    def _approved_only(self) -> ApprovalDecision:
        if self.state != ReviewState.APPROVED:
            raise ValueError("gold decisions require explicit APPROVED state")
        if not self.supporting_submission_ids:
            raise ValueError("an approval must cite at least one validated submission")
        if len(set(self.supporting_submission_ids)) != len(self.supporting_submission_ids):
            raise ValueError("an approval cannot cite duplicate submissions")
        return self


DATASET_GUIDANCE = {
    "banking77_queries": (
        "Classify only the stated customer issue. Implicit meaning is allowed when the text "
        "clearly entails the predicate; do not infer an unstated event. Respect negation and "
        "distinguish a card event from transfers, cash withdrawals, or general account access."
    ),
    "amazon_all_beauty": (
        "Classify only experiences attributed to the reviewed product. Distinguish functional "
        "failure from dislike, and substantial usability difficulty from minor preference. "
        "Respect negation, hypotheticals, and missing causal context."
    ),
    "sms_spam": (
        "Classify the message's literal and clearly implied solicitation. A prize must be claimed "
        "or offered, urgency must pressure prompt action, and contact action must identify an "
        "instruction to call, text, click, visit, or contact a destination. Respect negation."
    ),
}


def semantic_rubric() -> dict[str, Any]:
    instructions = _predicate_instructions()
    return {
        "schema_version": RUBRIC_VERSION,
        "purpose": "intended human semantics; not fitted to Jev behavior",
        "query_semantics": {
            "operator": "AND",
            "resolved_true": "all required predicate judgments are TRUE",
            "resolved_false": (
                "at least one required predicate judgment is FALSE; FALSE dominates missing or "
                "unresolved co-predicates for conjunction membership"
            ),
            "unresolved": (
                "when no approved FALSE exists and at least one required judgment is AMBIGUOUS, "
                "INSUFFICIENT_EVIDENCE, INVALID_ITEM, or missing; unresolved is never "
                "silently FALSE"
            ),
            "version_change": (
                "v3 preserves the three-valued rule and binds exact reviewer-visible UTF-8 "
                "content, source identity, rubric, and predicate identity to each review item"
            ),
        },
        "datasets": {
            dataset: {
                "guidance": DATASET_GUIDANCE[dataset],
                "predicates": {
                    predicate: {
                        "instruction": instruction,
                        "positive": (
                            "the record explicitly or clearly implicitly satisfies the instruction"
                        ),
                        "negative": "the record contradicts or does not entail the instruction",
                        "ambiguous": "two reasonable readings lead to different judgments",
                        "insufficient_evidence": "required context is absent",
                        "negation": "apply negation before deciding",
                        "boundary_examples": _synthetic_examples(predicate),
                    }
                    for predicate, instruction in predicates.items()
                    if predicate in _active_predicates()
                },
            }
            for dataset, predicates in instructions.items()
            if dataset in DATASET_GUIDANCE
        },
    }


def _synthetic_examples(predicate: str) -> list[dict[str, str]]:
    examples = {
        "banking_card_related": [
            ("My physical card never arrived.", "TRUE"),
            ("A bank transfer is late.", "FALSE"),
        ],
        "banking_unauthorized_activity": [
            ("I do not recognize this payment.", "TRUE"),
            ("I made the payment but want a refund.", "FALSE"),
        ],
        "banking_refund_or_reversal": [
            ("The reversed card payment has not returned.", "TRUE"),
            ("My card was stolen.", "FALSE"),
        ],
        "beauty_malfunction": [
            ("The pump stopped working.", "TRUE"),
            ("I dislike the scent.", "FALSE"),
        ],
        "beauty_hard_to_use": [
            ("The applicator is so difficult that I cannot use it.", "TRUE"),
            ("I prefer a different color.", "FALSE"),
        ],
        "sms_prize_or_reward": [
            ("You have won a voucher.", "TRUE"),
            ("Our sale starts today.", "FALSE"),
        ],
        "sms_urgency_pressure": [
            ("Claim by midnight or lose it.", "TRUE"),
            ("Visit whenever convenient.", "FALSE"),
        ],
        "sms_contact_action": [
            ("Call 0800 now.", "TRUE"),
            ("Congratulations on your reward.", "FALSE"),
        ],
    }
    return [{"text": text, "judgment": judgment} for text, judgment in examples[predicate]]


def _active_predicates() -> set[str]:
    return {str(predicate) for workload in _workloads() for predicate in workload["predicate_ids"]}


def _workload_index() -> dict[str, dict[str, Any]]:
    return {str(workload["id"]): workload for workload in _workloads()}


def _review_item_payload(item: BlindedReviewItem) -> dict[str, Any]:
    return {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "content_extraction_contract": CONTENT_EXTRACTION_CONTRACT,
        "rubric_version": item.rubric_version,
        "review_scope": item.review_scope,
        "dataset": item.dataset,
        "workload_id": item.workload_id,
        "source_record_id": item.source_record_id,
        "content_sha256": item.content_sha256,
        "original_content_utf8_sha256": hashlib.sha256(
            item.original_content.encode("utf-8")
        ).hexdigest(),
        "original_content": item.original_content,
        "predicate_id": item.predicate_id,
        "predicate_instruction": item.predicate_instruction,
        "query_predicate_ids": list(item.query_predicate_ids),
        "query_semantics": item.query_semantics,
        "interpretation_guidance": item.interpretation_guidance,
    }


def review_item_fingerprint(item: BlindedReviewItem) -> str:
    return canonical_hash(_review_item_payload(item))


def validate_review_item(item: BlindedReviewItem) -> None:
    computed_content_hash = hashlib.sha256(item.original_content.encode("utf-8")).hexdigest()
    if computed_content_hash != item.content_sha256:
        raise ValueError(
            "reviewer-visible content differs from its declared exact UTF-8 content hash"
        )
    workloads = _workload_index()
    workload = workloads.get(item.workload_id)
    if workload is None:
        raise ValueError("review item references an unknown source workload")
    if str(workload["dataset"]) != item.dataset:
        raise ValueError("review item dataset differs from trusted workload metadata")
    record_dataset, separator, _ = item.source_record_id.partition(":")
    if not separator or record_dataset != item.dataset:
        raise ValueError("review item source record does not belong to its declared dataset")
    try:
        trusted_content = _load_text(item.source_record_id)
    except (KeyError, ValueError, FileNotFoundError) as error:
        raise ValueError(
            "review item source record is absent from trusted dataset metadata"
        ) from error
    if trusted_content != item.original_content:
        raise ValueError("reviewer-visible content differs from exact trusted source extraction")
    trusted_hash = hashlib.sha256(trusted_content.encode("utf-8")).hexdigest()
    if trusted_hash != item.content_sha256:
        raise ValueError("review item content hash differs from trusted source content")
    expected_predicates = tuple(map(str, workload["predicate_ids"]))
    if item.query_predicate_ids != expected_predicates:
        raise ValueError("review item predicate group differs from trusted workload metadata")
    instructions = _predicate_instructions()
    try:
        trusted_instruction = str(instructions[item.dataset][item.predicate_id])
    except KeyError as error:
        raise ValueError(
            "review item predicate is absent from trusted predicate metadata"
        ) from error
    if trusted_instruction != item.predicate_instruction:
        raise ValueError("review item predicate instruction differs from trusted metadata")
    expected_fingerprint = review_item_fingerprint(item)
    if item.evidence_reference_sha256 != expected_fingerprint:
        raise ValueError("review item provenance fingerprint mismatch")
    if item.review_item_id != f"m534review_{expected_fingerprint[:24]}":
        raise ValueError("review item identity differs from its frozen provenance")
    if item.rubric_version != RUBRIC_VERSION:
        raise ValueError("review item uses an incompatible rubric version")
    if len(item.content_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in item.content_sha256
    ):
        raise ValueError("review item content hash is not lowercase SHA-256")
    if not item.query_predicate_ids or len(set(item.query_predicate_ids)) != len(
        item.query_predicate_ids
    ):
        raise ValueError("review item has an invalid query predicate group")
    if item.predicate_id not in item.query_predicate_ids:
        raise ValueError("reviewed predicate is outside the query predicate group")


def review_items_fingerprint(items: Sequence[BlindedReviewItem]) -> str:
    for item in items:
        validate_review_item(item)
    return canonical_hash(
        [
            {"review_item_id": item.review_item_id, "fingerprint": review_item_fingerprint(item)}
            for item in sorted(items, key=lambda value: value.review_item_id)
        ]
    )


def _make_review_item(
    *,
    review_scope: str,
    dataset: str,
    workload_id: str,
    record_id: str,
    content_sha256: str,
    predicate_id: str,
    predicate_instruction: str,
    original_content: str,
    query_predicate_ids: tuple[str, ...],
) -> BlindedReviewItem:
    provisional = BlindedReviewItem(
        review_item_id="pending",
        rubric_version=RUBRIC_VERSION,
        dataset=dataset,
        workload_id=workload_id,
        source_record_id=record_id,
        content_sha256=content_sha256,
        predicate_id=predicate_id,
        predicate_instruction=predicate_instruction,
        original_content=original_content,
        query_predicate_ids=query_predicate_ids,
        query_semantics="AND over all listed predicates",
        interpretation_guidance=DATASET_GUIDANCE[dataset],
        evidence_reference_sha256="pending",
        review_scope=review_scope,
    )
    fingerprint = review_item_fingerprint(provisional)
    return BlindedReviewItem(
        **{
            **asdict(provisional),
            "review_item_id": f"m534review_{fingerprint[:24]}",
            "evidence_reference_sha256": fingerprint,
        }
    )


def _candidate_reasons(trials: Sequence[ReplayTrial]) -> dict[str, set[str]]:
    by_record: dict[str, list[ReplayTrial]] = defaultdict(list)
    for trial in trials:
        by_record[trial.record_id].append(trial)
    reasons: dict[str, set[str]] = defaultdict(set)
    for record_id, record_trials in by_record.items():
        if any(
            trial.batch.decisions[predicate] != trial.separate[predicate].decisions[predicate]
            for trial in record_trials
            for predicate in trial.predicate_ids
        ):
            reasons[record_id].add("m5.3.2_predicate_disagreement")
        if any(trial.batch_query != trial.separate_query for trial in record_trials):
            reasons[record_id].add("m5.3.2_query_disagreement")
        for predicate in record_trials[0].predicate_ids:
            for operator in ("batch", "separate"):
                decisions = {
                    (
                        trial.batch.decisions[predicate]
                        if operator == "batch"
                        else trial.separate[predicate].decisions[predicate]
                    )
                    for trial in record_trials
                }
                if len(decisions) > 1:
                    reasons[record_id].add("m5.3.2_within_operator_instability")
        group = record_trials[0].group
        if group in {
            "near_threshold_agreement",
            "high_confidence_agreement",
            "complete_query_positive",
        }:
            reasons[record_id].add(f"control:{group}")
    return reasons


def build_historical_review_items(
    trials: Sequence[ReplayTrial] | None = None,
) -> tuple[list[BlindedReviewItem], list[dict[str, Any]]]:
    trials = list(trials) if trials is not None else list(load_replay_trials()[0])
    workloads = _workload_index()
    instructions = _predicate_instructions()
    reasons = _candidate_reasons(trials)
    m531 = reconstruct_disagreements()
    m531_records = {str(row["record_id"]): row for row in m531}
    for record_id in m531_records:
        reasons[record_id].add("m5.3.1_original_disagreement")

    # Include every dispute/instability record and a deterministic control sample.
    required = {
        record_id
        for record_id, values in reasons.items()
        if any(not value.startswith("control:") for value in values)
    }
    for group in (
        "near_threshold_agreement",
        "high_confidence_agreement",
        "complete_query_positive",
    ):
        controls = sorted(
            record_id for record_id, values in reasons.items() if f"control:{group}" in values
        )
        required.update(controls[:2])
    required.update(m531_records)

    trial_index = {trial.record_id: trial for trial in trials}
    items: list[BlindedReviewItem] = []
    provenance: list[dict[str, Any]] = []
    for record_id in sorted(required):
        if record_id in m531_records:
            source = m531_records[record_id]
            workload_id = str(source["workload_id"])
            dataset = str(source["dataset"])
            content = _load_text(record_id)
            content_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        else:
            trial = trial_index[record_id]
            workload_id = trial.workload_id
            dataset = str(workloads[workload_id]["dataset"])
            content = _load_text(record_id)
            content_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        predicates = tuple(map(str, workloads[workload_id]["predicate_ids"]))
        for predicate in predicates:
            item = _make_review_item(
                review_scope="historical_diagnostic",
                dataset=dataset,
                workload_id=workload_id,
                record_id=record_id,
                content_sha256=content_sha,
                predicate_id=predicate,
                predicate_instruction=instructions[dataset][predicate],
                original_content=content,
                query_predicate_ids=predicates,
            )
            items.append(item)
            review_id = item.review_item_id
            action_ids: list[str] = []
            if record_id in trial_index:
                for trial in [value for value in trials if value.record_id == record_id]:
                    action_ids.append(trial.batch.action_id)
                    action_ids.extend(value.action_id for value in trial.separate.values())
            if record_id in m531_records:
                action_ids.extend(row["action_id"] for row in m531_records[record_id]["requests"])
            provenance.append(
                {
                    "review_item_id": review_id,
                    "source_record_id": record_id,
                    "predicate_id": predicate,
                    "selection_reasons": sorted(reasons[record_id]),
                    "historical_action_ids": sorted(set(action_ids)),
                    "contains_model_outputs": False,
                    "restricted_from_blinded_reviewer": True,
                }
            )
    if len({item.review_item_id for item in items}) != len(items):
        raise ValueError("review item identity collision")
    return items, provenance


def build_review_template(items: Sequence[BlindedReviewItem]) -> list[dict[str, Any]]:
    return [
        {
            "review_item_id": item.review_item_id,
            "evidence_reference_sha256": item.evidence_reference_sha256,
            "reviewer_id": "",
            "timestamp_utc": "",
            "protocol_version": RUBRIC_VERSION,
            "judgment": "",
            "rationale": "",
            "evidence_reference": item.review_item_id,
            "state": ReviewState.DRAFT,
            "adjudication_status": "PENDING",
        }
        for item in items
    ]


def build_prospective_review_items(
    selected: Sequence[Mapping[str, Any]],
) -> list[BlindedReviewItem]:
    workloads = _workload_index()
    instructions = _predicate_instructions()
    items: list[BlindedReviewItem] = []
    for row in sorted(selected, key=lambda value: str(value["record_id"])):
        workload_id = str(row["workload_id"])
        dataset = str(row["dataset"])
        record_id = str(row["record_id"])
        content = _load_text(record_id)
        exact_content_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        predicates = tuple(map(str, workloads[workload_id]["predicate_ids"]))
        for predicate in predicates:
            items.append(
                _make_review_item(
                    review_scope="prospective_gold_labeling",
                    dataset=dataset,
                    workload_id=workload_id,
                    record_id=record_id,
                    content_sha256=exact_content_sha,
                    predicate_id=predicate,
                    predicate_instruction=instructions[dataset][predicate],
                    original_content=content,
                    query_predicate_ids=predicates,
                )
            )
    if len({item.review_item_id for item in items}) != len(items):
        raise ValueError("prospective review item identity collision")
    return items


def validate_submissions(
    rows: Iterable[Mapping[str, Any]], items: Sequence[BlindedReviewItem]
) -> tuple[list[ReviewSubmission], dict[str, list[str]]]:
    index = {item.review_item_id: item for item in items}
    if len(index) != len(items):
        raise ValueError("review manifest contains duplicate item identities")
    for item in items:
        validate_review_item(item)
    submissions: list[ReviewSubmission] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        submission = ReviewSubmission.model_validate(row)
        item = index.get(submission.review_item_id)
        if item is None:
            raise ValueError(f"unknown review item: {submission.review_item_id}")
        if submission.evidence_reference_sha256 != item.evidence_reference_sha256:
            raise ValueError("review provenance fingerprint mismatch")
        key = (submission.review_item_id, submission.reviewer_id)
        if key in seen:
            raise ValueError(f"duplicate reviewer submission: {key}")
        seen.add(key)
        submissions.append(submission)
    by_item: dict[str, list[ReviewSubmission]] = defaultdict(list)
    for submission in submissions:
        by_item[submission.review_item_id].append(submission)
    conflicts = {
        item_id: sorted({row.judgment.value for row in values})
        for item_id, values in by_item.items()
        if len({row.judgment for row in values}) > 1
    }
    return submissions, conflicts


def submission_fingerprint(submission: ReviewSubmission) -> str:
    return canonical_hash(submission.model_dump(mode="json"))


def adjudication_fingerprint(approval: ApprovalDecision) -> str:
    return canonical_hash(approval.model_dump(mode="json"))


def freeze_gold_ledger(
    submissions: Sequence[ReviewSubmission],
    approvals: Sequence[ApprovalDecision],
    *,
    items: Sequence[BlindedReviewItem],
    frozen_at_utc: datetime | None = None,
) -> dict[str, Any]:
    item_index = {item.review_item_id: item for item in items}
    if len(item_index) != len(items):
        raise ValueError("cannot freeze a ledger with duplicate review items")
    for item in items:
        validate_review_item(item)
    submission_index: dict[str, ReviewSubmission] = {}
    reviewer_item_pairs: set[tuple[str, str]] = set()
    stored_submissions: list[dict[str, Any]] = []
    for submission in submissions:
        item = item_index.get(submission.review_item_id)
        if item is None:
            raise ValueError("submission references an unknown review item")
        if submission.evidence_reference_sha256 != item.evidence_reference_sha256:
            raise ValueError("submission provenance differs from its review item")
        pair = (submission.review_item_id, submission.reviewer_id)
        if pair in reviewer_item_pairs:
            raise ValueError("duplicate reviewer submission for a review item")
        reviewer_item_pairs.add(pair)
        fingerprint = submission_fingerprint(submission)
        if fingerprint in submission_index:
            raise ValueError("duplicate immutable submission fingerprint")
        submission_index[fingerprint] = submission
        stored_submissions.append(
            {**submission.model_dump(mode="json"), "submission_fingerprint": fingerprint}
        )

    adjudications: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    seen_items: set[str] = set()
    seen_adjudications: set[str] = set()
    for approval in approvals:
        if approval.review_item_id in seen_items:
            raise ValueError("duplicate final adjudication")
        if approval.adjudication_id in seen_adjudications:
            raise ValueError("duplicate adjudication identity")
        item = item_index.get(approval.review_item_id)
        if item is None:
            raise ValueError("adjudication references an unknown review item")
        supporting = []
        for submission_id in approval.supporting_submission_ids:
            submission = submission_index.get(submission_id)
            if submission is None:
                raise ValueError("approval references a nonexistent validated submission")
            if submission.review_item_id != approval.review_item_id:
                raise ValueError("approval references a submission for another review item")
            supporting.append(submission)
        fingerprint = adjudication_fingerprint(approval)
        adjudications.append(
            {**approval.model_dump(mode="json"), "adjudication_fingerprint": fingerprint}
        )
        labels.append(
            {
                "review_item_id": approval.review_item_id,
                "evidence_reference_sha256": item.evidence_reference_sha256,
                "final_judgment": approval.final_judgment.value,
                "adjudication_id": approval.adjudication_id,
                "adjudication_fingerprint": fingerprint,
            }
        )
        seen_items.add(approval.review_item_id)
        seen_adjudications.add(approval.adjudication_id)

    payload: dict[str, Any] = {
        "schema_version": GOLD_LEDGER_SCHEMA_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "status": "FROZEN" if labels else "PENDING_HUMAN_ADJUDICATION",
        "frozen_at_utc": ((frozen_at_utc or datetime.now(UTC)).isoformat() if labels else None),
        "review_items_fingerprint": review_items_fingerprint(items),
        "approved_item_count": len(labels),
        "independent_reviewer_count_by_item": {
            item_id: len(
                {
                    submission.reviewer_id
                    for submission in submissions
                    if submission.review_item_id == item_id
                }
            )
            for item_id in sorted({submission.review_item_id for submission in submissions})
        },
        "absence_of_two_reviewers_reported": any(
            len({submission.reviewer_id for submission in supporting}) < 2
            for approval in approvals
            for supporting in [
                [submission_index[value] for value in approval.supporting_submission_ids]
            ]
        ),
        "validated_submissions": sorted(
            stored_submissions, key=lambda row: str(row["submission_fingerprint"])
        ),
        "adjudications": sorted(adjudications, key=lambda row: str(row["adjudication_id"])),
        "labels": sorted(labels, key=lambda row: str(row["review_item_id"])),
    }
    payload["ledger_fingerprint"] = canonical_hash(payload)
    return payload


def pending_gold_ledger(items: Sequence[BlindedReviewItem]) -> dict[str, Any]:
    return freeze_gold_ledger([], [], items=items)


def validate_frozen_gold_ledger(
    ledger: Mapping[str, Any], items: Sequence[BlindedReviewItem]
) -> tuple[list[ReviewSubmission], list[ApprovalDecision]]:
    required_keys = {
        "schema_version",
        "rubric_version",
        "status",
        "frozen_at_utc",
        "review_items_fingerprint",
        "approved_item_count",
        "validated_submissions",
        "adjudications",
        "labels",
        "ledger_fingerprint",
    }
    missing = sorted(required_keys - set(ledger))
    if missing:
        raise ValueError(f"gold ledger is missing required fields: {missing}")
    if ledger["schema_version"] != GOLD_LEDGER_SCHEMA_VERSION:
        raise ValueError("gold ledger schema version is not supported")
    if ledger["status"] != "FROZEN":
        raise ValueError("gold ledger is not frozen")
    if ledger["rubric_version"] != RUBRIC_VERSION:
        raise ValueError("gold ledger rubric version is incompatible")
    if not ledger["frozen_at_utc"]:
        raise ValueError("frozen gold ledger lacks a freeze timestamp")
    try:
        datetime.fromisoformat(str(ledger["frozen_at_utc"]).replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("gold ledger freeze timestamp is invalid") from error
    if ledger["review_items_fingerprint"] != review_items_fingerprint(items):
        raise ValueError("gold ledger review-item manifest differs from the supplied items")
    fingerprint_payload = dict(ledger)
    provided_fingerprint = str(fingerprint_payload.pop("ledger_fingerprint"))
    if canonical_hash(fingerprint_payload) != provided_fingerprint:
        raise ValueError("gold ledger fingerprint mismatch or post-freeze modification")

    item_index = {item.review_item_id: item for item in items}
    submissions: list[ReviewSubmission] = []
    submission_index: dict[str, ReviewSubmission] = {}
    reviewer_pairs: set[tuple[str, str]] = set()
    for stored in ledger["validated_submissions"]:
        row = dict(stored)
        provided = str(row.pop("submission_fingerprint", ""))
        submission = ReviewSubmission.model_validate(row)
        item = item_index.get(submission.review_item_id)
        if item is None:
            raise ValueError("gold ledger contains an orphan submission")
        if submission.evidence_reference_sha256 != item.evidence_reference_sha256:
            raise ValueError("gold ledger submission provenance mismatch")
        if submission_fingerprint(submission) != provided:
            raise ValueError("gold ledger submission fingerprint mismatch")
        pair = (submission.review_item_id, submission.reviewer_id)
        if pair in reviewer_pairs or provided in submission_index:
            raise ValueError("gold ledger contains a duplicate submission")
        reviewer_pairs.add(pair)
        submission_index[provided] = submission
        submissions.append(submission)

    approvals: list[ApprovalDecision] = []
    approval_index: dict[str, tuple[ApprovalDecision, str]] = {}
    approved_items: set[str] = set()
    for stored in ledger["adjudications"]:
        row = dict(stored)
        provided = str(row.pop("adjudication_fingerprint", ""))
        approval = ApprovalDecision.model_validate(row)
        if approval.review_item_id not in item_index:
            raise ValueError("gold ledger contains an orphan adjudication")
        if approval.review_item_id in approved_items or approval.adjudication_id in approval_index:
            raise ValueError("gold ledger contains duplicate or conflicting adjudications")
        for submission_id in approval.supporting_submission_ids:
            submission = submission_index.get(submission_id)
            if submission is None:
                raise ValueError("adjudication references a nonexistent submission")
            if submission.review_item_id != approval.review_item_id:
                raise ValueError("adjudication references a submission for another item")
        if adjudication_fingerprint(approval) != provided:
            raise ValueError("gold ledger adjudication fingerprint mismatch")
        approvals.append(approval)
        approval_index[approval.adjudication_id] = (approval, provided)
        approved_items.add(approval.review_item_id)

    label_items: set[str] = set()
    for label in ledger["labels"]:
        item_id = str(label.get("review_item_id", ""))
        item = item_index.get(item_id)
        if item is None:
            raise ValueError("gold ledger label references an unknown review item")
        if item_id in label_items:
            raise ValueError("gold ledger contains duplicate final labels")
        approval_entry = approval_index.get(str(label.get("adjudication_id", "")))
        if approval_entry is None:
            raise ValueError("gold label lacks a recorded adjudication")
        approval, approval_hash = approval_entry
        if approval.review_item_id != item_id:
            raise ValueError("gold label adjudication belongs to another review item")
        if str(label.get("adjudication_fingerprint", "")) != approval_hash:
            raise ValueError("gold label adjudication provenance mismatch")
        if str(label.get("evidence_reference_sha256", "")) != item.evidence_reference_sha256:
            raise ValueError("gold label review-item provenance mismatch")
        if HumanJudgment(label.get("final_judgment")) != approval.final_judgment:
            raise ValueError("gold label conflicts with its adjudication")
        label_items.add(item_id)
    if label_items != approved_items or int(ledger["approved_item_count"]) != len(label_items):
        raise ValueError("gold ledger label/adjudication counts are inconsistent")
    return submissions, approvals


def derive_conjunctive_truth(
    required_predicate_ids: Sequence[str],
    judgments: Mapping[str, HumanJudgment],
    *,
    query_operator: str,
) -> QueryTruth:
    required = tuple(required_predicate_ids)
    if query_operator != "AND":
        raise ValueError("query composition schema must specify AND")
    if not required or len(required) != len(set(required)):
        raise ValueError("complete required predicate identities must be unique and nonempty")
    unexpected = sorted(set(judgments) - set(required))
    if unexpected:
        raise ValueError(f"judgments contain unexpected predicate identities: {unexpected}")
    normalized: dict[str, HumanJudgment] = {}
    for predicate, judgment in judgments.items():
        try:
            normalized[predicate] = HumanJudgment(judgment)
        except ValueError as error:
            raise ValueError(f"invalid human judgment for {predicate}") from error
    if any(value == HumanJudgment.FALSE for value in normalized.values()):
        return QueryTruth.FALSE
    if all(normalized.get(predicate) == HumanJudgment.TRUE for predicate in required):
        return QueryTruth.TRUE
    return QueryTruth.UNRESOLVED


def write_blinded_review_artifacts(
    output: Path,
    items: Sequence[BlindedReviewItem],
    provenance: Sequence[Mapping[str, Any]],
    *,
    rubric: Mapping[str, Any],
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    for item in items:
        validate_review_item(item)
    public = output / "reviewer_distribution_package"
    restricted = output / "restricted_research_audit_package"
    public.mkdir()
    restricted.mkdir()
    # Hash-derived ordering avoids exposing dispute/control selection through row order.
    ordered_items = sorted(
        items,
        key=lambda item: canonical_hash(
            {"blind_order": item.review_item_id, "rubric_version": RUBRIC_VERSION}
        ),
    )
    item_rows = [asdict(item) for item in ordered_items]
    for row in item_rows:
        row["query_predicate_ids"] = "|".join(row["query_predicate_ids"])
    _write_csv(public / "blinded_human_review_sheet.csv", item_rows)
    _write_csv(public / "reviewer_import_template.csv", build_review_template(ordered_items))
    (public / "review_protocol.json").write_text(
        json.dumps(dict(rubric), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (restricted / "review_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": REVIEW_SCHEMA_VERSION,
                "rubric_version": RUBRIC_VERSION,
                "item_count": len(items),
                "record_count": len({item.source_record_id for item in items}),
                "blinding": {
                    "model_decisions_hidden": True,
                    "model_scores_hidden": True,
                    "policy_outputs_hidden": True,
                    "ai_judgments_hidden": True,
                },
                "items_fingerprint": review_items_fingerprint(items),
                "public_distribution_files": [
                    "blinded_human_review_sheet.csv",
                    "review_protocol.json",
                    "reviewer_import_template.csv",
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (restricted / "review_provenance_manifest_restricted.json").write_text(
        json.dumps(list(provenance), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    pending = pending_gold_ledger(items)
    (restricted / "pending_adjudication_ledger.json").write_text(
        json.dumps(pending, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "review_items": len(items),
        "review_records": len({item.source_record_id for item in items}),
        "human_approved_labels": 0,
        "status": "PENDING_HUMAN_ADJUDICATION",
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty review artifact")
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
