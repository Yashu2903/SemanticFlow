from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from semanticflow.optimizer.m534_evaluation import TrustedGoldLabels
from semanticflow.optimizer.m534_review import HumanJudgment, validate_frozen_gold_ledger
from semanticflow.optimizer.m535_retrospective import load_frozen_review_source
from semanticflow.optimizer.m536_adjudication import (
    INTERPRETATION_SENSITIVE_ITEMS,
    ApprovalEventError,
    Decision,
    InteractiveIO,
    LabelStatus,
    PlannedDecision,
    RationaleProvenance,
    append_approval_event,
    build_approved_gold_ledger,
    build_attestation_event,
    build_bulk_event,
    build_decision_event,
    combine_labels,
    consolidated_summary_rows,
    event_hash,
    frozen_items,
    item_texts,
    load_approval_events,
    pending_item_ids,
    run_intake,
    run_interactive_bulk_approval,
)

T0 = datetime(2026, 12, 5, 1, 0, tzinfo=UTC)
NOW = datetime(2026, 12, 5, 6, 0, tzinfo=UTC)
HEADBAND = "m534review_06674f3bb72e60e0e4719f6e"  # summary #4, disputed, non-card


@pytest.fixture(scope="module")
def intake():
    return run_intake(approval_log=None)


@pytest.fixture(scope="module")
def texts(intake):
    return item_texts(intake)


def _io(answers):
    queue = list(answers)

    def ask(_: str) -> str:
        if not queue:
            raise AssertionError("workflow asked more questions than scripted")
        return queue.pop(0)

    return InteractiveIO(ask=ask, show=lambda _: None, clock=lambda: T0)


def _labels(intake, state):
    return {
        label.review_item_id: label
        for label in combine_labels(
            intake.reviewer_1, intake.reviewer_2, intake.adjudication, state
        )
    }


def test_single_set_level_confirmation_records_one_event(intake, texts, tmp_path) -> None:
    log = tmp_path / "events.jsonl"
    answers = ["adjudicator-a", "a", "f", "done", "I ATTEST", "APPROVE 40 ITEMS"]
    state = run_interactive_bulk_approval(log, intake.context, texts, _io(answers))
    assert len(state.events) == 1
    event = state.events[0]
    assert event["event_type"] == "BULK_ADJUDICATION_DECISION"
    assert event["item_count"] == 40 and event["items_left_pending"] == []
    assert event["actor_id"] == "adjudicator-a"
    assert event["recorded_at_utc"] == "2026-12-05T01:00:00Z"
    assert {item["evidence_reference_sha256"] for item in event["items"]} == {
        p.evidence_reference_sha256 for p in intake.context.presentations.values()
    }
    labels = _labels(intake, state)
    assert all(label.label_status == LabelStatus.HUMAN_APPROVED for label in labels.values())
    disputed = [
        lbl for lbl in labels.values() if lbl.reviewer_1_judgment != lbl.reviewer_2_judgment
    ]
    assert {lbl.rationale_provenance for lbl in disputed} == {
        RationaleProvenance.AI_DRAFT_ADOPTED_BY_ADJUDICATOR
    }
    agreed = [lbl for lbl in labels.values() if lbl.reviewer_1_judgment == lbl.reviewer_2_judgment]
    assert {lbl.rationale_provenance for lbl in agreed} == {
        RationaleProvenance.REVIEWER_RATIONALE_ADOPTED_BY_ADJUDICATOR
    }
    for item in INTERPRETATION_SENSITIVE_ITEMS:
        assert state.decisions[item]["interpretation_resolution"] == (
            "FROZEN_WORDING_SUPPORTS_FALSE"
        )


@pytest.mark.parametrize(
    "answers",
    [
        ["adjudicator-a", "a", "f", "done", "I attest", "APPROVE 40 ITEMS"],
        ["adjudicator-a", "a", "f", "done", "I ATTEST", "APPROVE ALL"],
        ["adjudicator-a", "a", "f", "done", "I ATTEST", "APPROVE 39 ITEMS"],
        ["adjudicator-a", "a", "f", "quit"],
    ],
)
def test_nothing_is_recorded_without_exact_attestation_and_confirmation(
    intake, texts, tmp_path, answers
) -> None:
    log = tmp_path / "events.jsonl"
    state = run_interactive_bulk_approval(log, intake.context, texts, _io(answers))
    assert not log.exists()
    assert state.events == ()


def test_reserved_identity_cannot_approve(intake, texts, tmp_path) -> None:
    with pytest.raises(ApprovalEventError, match="reserved"):
        run_interactive_bulk_approval(
            tmp_path / "e.jsonl", intake.context, texts, _io(["claude-code"])
        )


def test_corrections_without_restarting(intake, texts, tmp_path) -> None:
    log = tmp_path / "events.jsonl"
    answers = [
        "adjudicator-a",
        "a",
        "t",  # card items: frozen wording supports TRUE
        "4",  # headband item: revise to TRUE with own rationale
        "r",
        "TRUE",
        "w",
        "The reviewer could not put it on without it breaking.",
        "5",  # exclude the SMS contact item; it stays pending
        "x",
        "done",
        "I ATTEST",
        "APPROVE 39 ITEMS",
    ]
    state = run_interactive_bulk_approval(log, intake.context, texts, _io(answers))
    event = state.events[0]
    pending = pending_item_ids(intake.context, state)
    assert event["item_count"] == 39 and len(pending) == 1
    assert event["items_left_pending"] == pending
    labels = _labels(intake, state)
    assert labels[HEADBAND].selected_final_judgment == HumanJudgment.TRUE
    assert labels[HEADBAND].rationale_provenance == RationaleProvenance.ADJUDICATOR_AUTHORED
    for item in INTERPRETATION_SENSITIVE_ITEMS:
        assert labels[item].selected_final_judgment == HumanJudgment.TRUE
        assert labels[item].rationale_provenance == (
            RationaleProvenance.REVIEWER_RATIONALE_ADOPTED_BY_ADJUDICATOR
        )
    assert labels[pending[0]].label_status == LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL


def test_deferred_card_items_stay_provisional(intake, texts, tmp_path) -> None:
    log = tmp_path / "events.jsonl"
    answers = [
        "adjudicator-a",
        "a",
        "a",
        "The including-list supports two readings for fee questions.",
        "The including-list supports two readings for fee questions.",
        "The including-list supports two readings for fee questions.",
        "done",
        "I ATTEST",
        "APPROVE 40 ITEMS",
    ]
    state = run_interactive_bulk_approval(log, intake.context, texts, _io(answers))
    labels = _labels(intake, state)
    assert len(state.approved_items) == 37
    for item in INTERPRETATION_SENSITIVE_ITEMS:
        assert labels[item].label_status == LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL
        assert labels[item].rubric_ambiguity_reported is True


def test_resume_is_idempotent_and_preserves_existing_decisions(intake, texts, tmp_path) -> None:
    log = tmp_path / "events.jsonl"
    ctx = intake.context
    state = load_approval_events(log, ctx, now=NOW)
    presentation = ctx.presentations[HEADBAND]
    prior = build_decision_event(
        state,
        ctx,
        review_item_id=HEADBAND,
        actor_id="adjudicator-a",
        recorded_at=T0 - timedelta(minutes=30),
        decision=Decision.CONFIRM,
        final_judgment=HumanJudgment(presentation.presented_judgment),
        rationale="Breakage, not difficulty of use.",
        rationale_provenance=RationaleProvenance.ADJUDICATOR_AUTHORED,
        interpretation_resolution=None,
    )
    state = append_approval_event(log, prior, ctx, now=NOW)
    answers = ["adjudicator-a", "a", "f", "done", "I ATTEST", "APPROVE 39 ITEMS"]
    state = run_interactive_bulk_approval(log, ctx, texts, _io(answers))
    assert len(state.events) == 2
    assert HEADBAND not in {item["review_item_id"] for item in state.events[1]["items"]}
    assert state.decisions[HEADBAND]["event_hash"] == prior["event_hash"]
    assert len(state.approved_items) == 40
    again = run_interactive_bulk_approval(log, ctx, texts, _io([]))
    assert len(again.events) == 2  # nothing left; no duplicate event


def _bulk(intake, state, item_ids, **overrides):
    ctx = intake.context
    decisions = [
        PlannedDecision(
            item,
            Decision.CONFIRM,
            HumanJudgment(ctx.presentations[item].presented_judgment),
            ctx.presentations[item].reviewer_2_rationale,
            RationaleProvenance.REVIEWER_RATIONALE_ADOPTED_BY_ADJUDICATOR,
            None,
        )
        for item in item_ids
    ]
    event = build_bulk_event(
        state, ctx, actor_id="adjudicator-a", recorded_at=T0, decisions=decisions, left_pending=[]
    )
    event.update(overrides)
    event["event_hash"] = event_hash(event)
    return event


def _agreement_items(intake, count):
    return sorted(
        item
        for item, p in intake.context.presentations.items()
        if p.presented_label_status == "REVIEWER_AGREEMENT"
    )[:count]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"item_count": 3}, "item count"),
        ({"item_set_fingerprint": "0" * 64}, "fingerprint"),
        ({"reviewed_summary_fingerprint": "0" * 64}, "consolidated summary"),
        ({"entry_method": "interactive_terminal"}, "entry method"),
        ({"attestation": "I approve."}, "attestation"),
        ({"items": []}, "at least one item"),
    ],
)
def test_forged_bulk_events_are_rejected(intake, tmp_path, change, message) -> None:
    state = load_approval_events(None, intake.context)
    event = _bulk(intake, state, _agreement_items(intake, 2), **change)
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps(event, sort_keys=True) + "\n", "utf-8")
    with pytest.raises(ApprovalEventError, match=message):
        load_approval_events(path, intake.context, now=NOW)


def test_bulk_event_cannot_silently_replace_recorded_decisions(intake, tmp_path) -> None:
    log = tmp_path / "events.jsonl"
    items = _agreement_items(intake, 2)
    state = append_approval_event(
        log,
        _bulk(intake, load_approval_events(log, intake.context), items),
        intake.context,
        now=NOW,
    )
    with pytest.raises(ApprovalEventError, match="already have recorded decisions"):
        append_approval_event(log, _bulk(intake, state, items[:1]), intake.context, now=NOW)


def test_bulk_item_with_misattributed_ai_text_is_rejected(intake, tmp_path) -> None:
    ctx = intake.context
    disputed = HEADBAND
    plan = PlannedDecision(
        disputed,
        Decision.CONFIRM,
        HumanJudgment(ctx.presentations[disputed].presented_judgment),
        ctx.presentations[disputed].presented_rationale,
        RationaleProvenance.ADJUDICATOR_AUTHORED,
        None,
    )
    event = build_bulk_event(
        load_approval_events(None, ctx),
        ctx,
        actor_id="adjudicator-a",
        recorded_at=T0,
        decisions=[plan],
        left_pending=[],
    )
    with pytest.raises(ApprovalEventError, match="AI-drafted text"):
        append_approval_event(tmp_path / "e.jsonl", event, ctx, now=NOW)


def test_summary_binds_to_every_item_without_model_outputs(intake) -> None:
    rows = consolidated_summary_rows(intake.context)
    assert len(rows) == 40
    assert sum(row["interpretation_sensitive"] for row in rows) == 3
    assert sum(row["presented_label_status"] != "REVIEWER_AGREEMENT" for row in rows) == 14
    assert not any("model" in key or "probability" in key for row in rows for key in row)


def test_set_level_approval_feeds_unchanged_ledger_contract(intake, texts, tmp_path) -> None:
    log = tmp_path / "events.jsonl"
    ctx = intake.context
    state = append_approval_event(
        log,
        build_attestation_event(
            load_approval_events(log, ctx, now=NOW),
            ctx,
            reviewer_slot="reviewer_2",
            actor_id="reviewer-two",
            recorded_at=T0 - timedelta(minutes=5),
        ),
        ctx,
        now=NOW,
    )
    answers = ["adjudicator-a", "a", "f", "done", "I ATTEST", "APPROVE 40 ITEMS"]
    state = run_interactive_bulk_approval(log, ctx, texts, _io(answers))
    frozen = load_frozen_review_source()
    items = frozen_items(frozen)
    result = build_approved_gold_ledger(state, intake.reviewer_1, intake.reviewer_2, items)
    assert result.ledger is not None and result.ledger["approved_item_count"] == 40
    assert len({row["adjudication_id"] for row in result.ledger["adjudications"]}) == 40
    assert isinstance(result.trusted, TrustedGoldLabels)
    assert result.ledger["absence_of_two_reviewers_reported"] is True
    assert any("reviewer_1" in blocker for blocker in result.blockers)
    validate_frozen_gold_ledger(result.ledger, items)


def test_runner_refuses_non_interactive_set_approval(monkeypatch) -> None:
    import sys

    from experiments.milestone_5_3_6 import run_adjudication

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit, match="interactive terminal"):
        run_adjudication.main(["approve-set"])


def test_read_only_summary_records_nothing(tmp_path: Path) -> None:
    from experiments.milestone_5_3_6 import run_adjudication

    log = tmp_path / "events.jsonl"
    assert run_adjudication.main(["approval-summary", "--approval-log", str(log)]) == 0
    assert not log.exists()
