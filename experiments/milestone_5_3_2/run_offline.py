from __future__ import annotations

import argparse
import json
from pathlib import Path

from semanticflow.optimizer.m532_analysis import generate


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate M5.3.2 offline research artifacts")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/milestone_5_3_2/offline_analysis"),
    )
    args = parser.parse_args()
    print(json.dumps(generate(args.output), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
