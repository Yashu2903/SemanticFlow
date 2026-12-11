from __future__ import annotations

import argparse
import json
from pathlib import Path

from semanticflow.optimizer.m535_retrospective import (
    DEFAULT_OUTPUT,
    HUMAN_REVIEW_CSV,
    HUMAN_REVIEW_CSV_SHA256,
    M532_SESSION,
    M533_V2_OUTPUT,
    REFERENCE_ZIP,
    REFERENCE_ZIP_SHA256,
    V3_OUTPUT,
    RetrospectiveInputs,
    generate,
    verify_artifacts,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate the offline M5.3.5 retrospective diagnostic that overlays "
            "HUMAN_REVIEWED_UNADJUDICATED labels on frozen M5.3.2/M5.3.3 evidence. "
            "All paths are repository-relative; no provider requests are made."
        )
    )
    parser.add_argument("--human-review", type=Path, default=HUMAN_REVIEW_CSV)
    parser.add_argument(
        "--human-review-sha256",
        default=HUMAN_REVIEW_CSV_SHA256,
        help="required SHA-256 of the submitted review sheet",
    )
    parser.add_argument("--v3-output", type=Path, default=V3_OUTPUT)
    parser.add_argument("--m532-session", type=Path, default=M532_SESSION)
    parser.add_argument("--m533-output", type=Path, default=M533_V2_OUTPUT)
    parser.add_argument("--reference-zip", type=Path, default=REFERENCE_ZIP)
    parser.add_argument("--reference-zip-sha256", default=REFERENCE_ZIP_SHA256)
    parser.add_argument(
        "--no-reference",
        action="store_true",
        help="skip reconciliation against the external reference package",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify an existing output against its integrity manifest without regenerating",
    )
    args = parser.parse_args()
    if args.verify_only:
        result = verify_artifacts(args.output)
    else:
        result = generate(
            args.output,
            RetrospectiveInputs(
                human_review=args.human_review,
                human_review_sha256=args.human_review_sha256,
                v3_output=args.v3_output,
                m532_session=args.m532_session,
                m533_output=args.m533_output,
                reference_zip=None if args.no_reference else args.reference_zip,
                reference_zip_sha256=args.reference_zip_sha256,
            ),
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("status") in {"PASS", "COMPLETE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
