"""M5.4 offline preparation runner (no provider requests; live execution disabled).

python experiments/milestone_5_4/run_offline_preparation.py              # regenerate
python experiments/milestone_5_4/run_offline_preparation.py --verify-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semanticflow.optimizer.m54_protocol import DEFAULT_OUTPUT, generate, verify_artifacts
from semanticflow.optimizer.m54_sampling import HoldoutShortfallError, RawSourceError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M5.4 offline preparation")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = verify_artifacts(args.output) if args.verify_only else generate(args.output)
    except (RawSourceError, HoldoutShortfallError) as error:
        print(json.dumps({"status": "BLOCKED", "detail": str(error)}, indent=2))
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get("status") in {"PASS", "COMPLETE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
