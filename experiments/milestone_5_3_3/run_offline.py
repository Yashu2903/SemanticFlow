from __future__ import annotations

import argparse
import json
from pathlib import Path

from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m533_analysis import generate


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the offline M5.3.3 replay experiment")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "milestone_5_3_3" / "offline_analysis_v2",
    )
    parser.add_argument(
        "--docs",
        type=Path,
        default=ROOT / "docs" / "milestone_5_3_3",
    )
    args = parser.parse_args()
    print(json.dumps(generate(args.output, args.docs), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
