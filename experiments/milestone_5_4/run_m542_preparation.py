"""M5.4.2 calibration and research-readiness preparation (offline; no provider requests).

python experiments/milestone_5_4/run_m542_preparation.py               # generate
python experiments/milestone_5_4/run_m542_preparation.py --verify-only # verify
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semanticflow.optimizer.m54_readiness import DEFAULT_OUTPUT, generate, verify
from semanticflow.optimizer.m541_publication import GenerationFailure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M5.4.2 calibration preparation")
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
