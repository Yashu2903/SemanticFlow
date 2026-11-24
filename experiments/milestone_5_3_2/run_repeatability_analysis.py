from __future__ import annotations

import argparse
import json
from pathlib import Path

from semanticflow.optimizer.m532_protocol import analyze_repeatability_session


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze complete M5.3.2 repeatability evidence")
    parser.add_argument(
        "--session",
        type=Path,
        default=Path("results/milestone_5_3_2/repeatability_session_01"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/milestone_5_3_2/repeatability_session_01/analysis.json"),
    )
    args = parser.parse_args()
    result = analyze_repeatability_session(args.session)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
