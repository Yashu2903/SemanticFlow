"""M5.3.6 runner: two-reviewer intake, provisional adjudication diagnostic, human approval.

Commands (all offline; no provider requests):

  analyze (default)    regenerate results/milestone_5_3_6/provisional_adjudication_v1
  --verify-only        verify an existing output against its integrity manifest
  --validate-sources-only
                       validate the package, both reviews, and the adjudication workbook
                       without loading historical execution evidence
  approval-summary     print the consolidated 40-item summary and recorded events (read-only)
  approve-set          one consolidated review with corrections and a single explicit
                       set-level confirmation (recommended; interactive terminal only)
  approve              interactive item-by-item approval (for individual revisions)
  attest-reviewer      interactive reviewer identity attestation
  analyze-approved     approved-label analysis (refuses unless real approvals validate)

Approvals can only be entered at an interactive terminal by a person. The runner never
creates approvals, identities, or timestamps on anyone's behalf.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from semanticflow.optimizer.m535_retrospective import (
    DEFAULT_OUTPUT as M535_OUTPUT,
)
from semanticflow.optimizer.m535_retrospective import (
    M532_SESSION,
    M533_V2_OUTPUT,
    V3_OUTPUT,
)
from semanticflow.optimizer.m536_adjudication import (
    APPROVAL_LOG,
    SOURCE_PACKAGE,
    SOURCE_ZIP,
    ApprovalEventError,
    InteractiveIO,
    LabelStatus,
    format_consolidated_summary,
    item_texts,
    pending_item_ids,
    run_intake,
    run_interactive_approval,
    run_interactive_attestation,
    run_interactive_bulk_approval,
)
from semanticflow.optimizer.m536_evaluation import (
    APPROVED_OUTPUT,
    DEFAULT_OUTPUT,
    AdjudicationInputs,
    MissingHistoricalSourceError,
    NoApprovedLabelsError,
    generate,
    generate_approved,
    validate_sources_only,
    verify_artifacts,
)

COMMANDS = (
    "analyze",
    "approval-summary",
    "approve-set",
    "approve",
    "attest-reviewer",
    "analyze-approved",
)


def _require_human_terminal() -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit(
            "Approvals and attestations must be entered by a person at an interactive "
            "terminal; refusing to read them from a pipe, file, or automated session."
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", nargs="?", default="analyze", choices=COMMANDS)
    parser.add_argument(
        "reviewer_slot",
        nargs="?",
        choices=("reviewer_1", "reviewer_2"),
        help="for attest-reviewer: which review file the attestation covers",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--validate-sources-only", action="store_true")
    parser.add_argument("--package-root", type=Path, default=SOURCE_PACKAGE)
    parser.add_argument("--source-zip", type=Path, default=SOURCE_ZIP)
    parser.add_argument("--no-source-zip", action="store_true")
    parser.add_argument("--approval-log", type=Path, default=APPROVAL_LOG)
    parser.add_argument("--v3-output", type=Path, default=V3_OUTPUT)
    parser.add_argument("--m532-session", type=Path, default=M532_SESSION)
    parser.add_argument("--m533-output", type=Path, default=M533_V2_OUTPUT)
    parser.add_argument("--m535-output", type=Path, default=M535_OUTPUT)
    parser.add_argument(
        "--include-agreements",
        action="store_true",
        help="approve: also walk the 26 reviewer-agreement items (needed for a full ledger)",
    )
    parser.add_argument("--items", nargs="*", default=None, help="approve: restrict to these IDs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    inputs = AdjudicationInputs(
        package_root=args.package_root,
        source_zip=None if args.no_source_zip else args.source_zip,
        approval_log=args.approval_log,
        v3_output=args.v3_output,
        m532_session=args.m532_session,
        m533_output=args.m533_output,
        m535_output=args.m535_output,
    )
    try:
        if args.verify_only:
            result = verify_artifacts(args.output or DEFAULT_OUTPUT)
        elif args.validate_sources_only:
            result = validate_sources_only(inputs)
        elif args.command == "analyze":
            result = generate(args.output or DEFAULT_OUTPUT, inputs)
        elif args.command == "analyze-approved":
            result = generate_approved(args.output or APPROVED_OUTPUT, inputs)
        elif args.command == "approval-summary":
            intake = run_intake(
                package_root=inputs.package_root,
                zip_path=inputs.source_zip,
                v3_output=inputs.v3_output,
                approval_log=inputs.approval_log,
            )
            print(
                "\n".join(
                    format_consolidated_summary(
                        intake.context, item_texts(intake), intake.approvals
                    )
                )
            )
            result = {
                "status": "COMPLETE",
                "recorded_events": len(intake.approvals.events),
                "items_with_recorded_decisions": len(intake.approvals.decisions),
                "items_without_decision": len(pending_item_ids(intake.context, intake.approvals)),
                "approved_items": len(intake.approvals.approved_items),
                "note": "read-only; nothing was recorded",
            }
        elif args.command in {"approve", "approve-set", "attest-reviewer"}:
            _require_human_terminal()
            intake = run_intake(
                package_root=inputs.package_root,
                zip_path=inputs.source_zip,
                v3_output=inputs.v3_output,
                approval_log=inputs.approval_log,
            )
            io = InteractiveIO(ask=input, show=print)
            if args.command == "approve-set":
                state = run_interactive_bulk_approval(
                    args.approval_log, intake.context, item_texts(intake), io
                )
            elif args.command == "attest-reviewer":
                if args.reviewer_slot is None:
                    raise SystemExit("attest-reviewer needs reviewer_1 or reviewer_2")
                state = run_interactive_attestation(
                    args.approval_log, intake.context, io, reviewer_slot=args.reviewer_slot
                )
            else:
                ordered = sorted(
                    intake.labels,
                    key=lambda label: (
                        label.label_status != LabelStatus.ADJUDICATION_SELECTED_PROVISIONAL,
                        not label.interpretation_sensitive,
                        label.review_item_id,
                    ),
                )
                ids = [
                    label.review_item_id
                    for label in ordered
                    if args.include_agreements
                    or label.label_status != LabelStatus.REVIEWER_AGREEMENT
                ]
                if args.items:
                    unknown = sorted(set(args.items) - set(ids))
                    if unknown:
                        raise SystemExit(f"unknown or excluded item IDs: {unknown}")
                    ids = [item for item in ids if item in set(args.items)]
                state = run_interactive_approval(
                    args.approval_log, intake.context, item_texts(intake), io, item_ids=ids
                )
            result = {
                "status": "COMPLETE",
                "events_in_log": len(state.events),
                "approved_items": len(state.approved_items),
                "reviewer_attestations": sorted(state.reviewer_attestations),
            }
        else:  # pragma: no cover - argparse restricts choices
            raise SystemExit(f"unknown command {args.command}")
    except MissingHistoricalSourceError as error:
        print(json.dumps({"status": "MISSING_HISTORICAL_SOURCES", "detail": str(error)}, indent=2))
        return 2
    except NoApprovedLabelsError as error:
        print(json.dumps({"status": "NO_APPROVED_LABELS", "detail": str(error)}, indent=2))
        return 2
    except ApprovalEventError as error:
        print(json.dumps({"status": "APPROVAL_LOG_INVALID", "detail": str(error)}, indent=2))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get("status") in {"PASS", "COMPLETE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
