"""M5.4.1 statistical validation and holdout hardening (offline; no provider requests).

python experiments/milestone_5_4/run_m541_validation.py               # generate v2
python experiments/milestone_5_4/run_m541_validation.py --verify-only # verify v2 (and v1)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semanticflow.optimizer.m541_protocol import DEFAULT_OUTPUT, generate_v2, verify_v2
from semanticflow.optimizer.m541_publication import GenerationFailure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M5.4.1 statistical validation")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = verify_v2(args.output) if args.verify_only else generate_v2(args.output)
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
