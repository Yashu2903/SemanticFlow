"""M5.4.2 reviewer calibration intake and agreement (offline; records no decision).

Validates two returned reviewer submissions against the published blank workbooks of the
selected variant, then computes agreement and the frozen calibration gates. Meeting the gates
never freezes rubric v4; that needs a recorded human decision.

python experiments/milestone_5_4/run_m542_calibration_intake.py --variant B \
    --reviewer-1 path/to/REVIEWER_1.xlsx --reviewer-2 path/to/REVIEWER_2.xlsx \
    [--report path/to/new_agreement_report.json]

A submission may also be a filled CSV import template (``.csv``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from semanticflow.optimizer import m54_calibration as calibration
from semanticflow.optimizer.m54_readiness import DEFAULT_OUTPUT, VARIANT_DIRECTORIES, verify
from semanticflow.optimizer.m532_protocol import ROOT

VARIANTS = {"A": calibration.VARIANT_CURRENT, "B": calibration.VARIANT_REVISED}


def _intake(path: Path, reference: calibration.PackageReference) -> calibration.IntakeResult:
    data = path.read_bytes()
    if path.suffix.lower() == ".csv":
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        return calibration.validate_csv_submission(
            rows, reference, source_sha256=hashlib.sha256(data).hexdigest()
        )
    return calibration.validate_workbook_submission(data, reference)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M5.4.2 calibration intake")
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--reviewer-1", type=Path, required=True)
    parser.add_argument("--reviewer-2", type=Path, required=True)
    parser.add_argument("--package", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    package = args.package if args.package.is_absolute() else ROOT / args.package
    verification = verify(package)
    if verification["status"] != "PASS":
        print(json.dumps({"status": "PACKAGE_VERIFICATION_FAILED", **verification}, indent=2))
        return 2
    variant = VARIANTS[args.variant]
    results = {}
    references = {}
    for slot, path in zip(
        calibration.REVIEWER_SLOTS, (args.reviewer_1, args.reviewer_2), strict=True
    ):
        blank = (
            package
            / VARIANT_DIRECTORIES[variant]
            / f"reviewer_{slot[-1]}"
            / f"M5.4.2_calibration_workbook_{slot}.xlsx"
        )
        references[slot] = calibration.read_package_reference(blank)
        results[slot] = _intake(path, references[slot])
    output = {
        "variant": variant,
        "intake": {slot: result.summary() for slot, result in results.items()},
        "pair": calibration.validate_submission_pair(*results.values()),
    }
    if output["pair"]["status"] == "VALID_PAIR":
        output["agreement"] = calibration.agreement_report(
            results["REVIEWER_1"], results["REVIEWER_2"], references["REVIEWER_1"]
        )
    text = json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.report is not None:
        if args.report.exists():
            print(json.dumps({"status": "REFUSED", "reason": "report file already exists"}))
            return 2
        args.report.write_bytes(text.encode("utf-8"))
    print(text)
    return 0 if "agreement" in output else 1


if __name__ == "__main__":
    raise SystemExit(main())
