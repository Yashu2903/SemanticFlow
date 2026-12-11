from __future__ import annotations

import argparse
import json
from pathlib import Path

from semanticflow.optimizer.m534_analysis import DEFAULT_OUTPUT, generate, verify_artifacts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate the offline M5.3.4 review and prospective dry-run artifacts"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify an existing versioned output without regenerating it",
    )
    args = parser.parse_args()
    result = verify_artifacts(args.output) if args.verify_only else generate(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("status") != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
