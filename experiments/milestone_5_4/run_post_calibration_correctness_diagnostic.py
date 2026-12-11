"""Prepare, execute, materialize, and score the M5.4 calibration diagnostic.

Preparation, materialization, and scoring are provider-free.  The provider is imported only for
an explicitly authorized ``execute`` command with all three hard caps supplied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semanticflow.optimizer.m54_correctness_diagnostic import (
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    materialize_predictions,
    prepare,
    run_execute,
    score,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M5.4 calibration correctness diagnostic")
    subparsers = parser.add_subparsers(dest="command", required=True)

    preparation = subparsers.add_parser("prepare", help="offline validation and preparation")
    preparation.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    preparation.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    execution = subparsers.add_parser("execute", help="explicitly authorized paid execution")
    execution.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    execution.add_argument("--authorize-paid", action="store_true")
    execution.add_argument("--hard-request-limit", type=int, required=True)
    execution.add_argument("--hard-attempt-limit", type=int, required=True)
    execution.add_argument("--hard-dollar-limit", type=float, required=True)

    predictions = subparsers.add_parser(
        "materialize", help="write predictions without opening human labels"
    )
    predictions.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    scoring = subparsers.add_parser("score", help="join persisted predictions to human labels")
    scoring.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    scoring.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.input, args.output)
    elif args.command == "execute":
        if not args.authorize_paid:
            raise PermissionError("execute requires --authorize-paid")
        # Delayed import: offline commands cannot initialize the provider or read credentials.
        from semanticflow.optimizer.m522_jev_adapter import PilotAJevProvider

        def provider_factory() -> PilotAJevProvider:
            return PilotAJevProvider.from_env(model="jev-1.14.0", max_retries=2)

        result = run_execute(
            output=args.output,
            authorize_paid=True,
            provider_factory=provider_factory,
            hard_request_limit=args.hard_request_limit,
            hard_attempt_limit=args.hard_attempt_limit,
            hard_cost_usd=args.hard_dollar_limit,
        )
    elif args.command == "materialize":
        result = materialize_predictions(args.output)
    else:
        result = score(args.input, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
