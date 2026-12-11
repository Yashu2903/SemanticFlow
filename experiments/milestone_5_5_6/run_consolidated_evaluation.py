"""M5.5-M5.6 consolidated offline evaluation (no provider requests, no new observations).

python experiments/milestone_5_5_6/run_consolidated_evaluation.py               # generate
python experiments/milestone_5_5_6/run_consolidated_evaluation.py --verify-only # verify
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semanticflow.optimizer.m541_publication import GenerationFailure
from semanticflow.optimizer.m556_report import DEFAULT_OUTPUT, generate, verify


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M5.5-M5.6 consolidated evaluation")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = verify(args.output) if args.verify_only else generate(args.output)
    except GenerationFailure as error:
        print(
            json.dumps(
                {
                    "status": "FAILED",
                    "stage": error.stage,
                    "detail": f"{type(error.cause).__name__}: {error.cause}",
                    "published_artifacts_modified": False,
                },
                indent=2,
            )
        )
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get("status") in {"PASS", "COMPLETE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
