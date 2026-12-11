"""Deterministic test fixtures read from committed, hash-pinned frozen artifacts.

Some implementation tests need one realistic planned action, review item, or headline shape. They
previously rebuilt it from historical sessions that are not part of the public repository. These
helpers read the identical objects from the committed M5.3.4 v3 and M5.3.6 outputs instead, after
verifying the files through the same pinned manifest chain the production loaders use. They are
fixtures for implementation tests only and never substitute for the controlled evidence that
substantiates research results (see docs/REPRODUCIBILITY.md).
"""

from __future__ import annotations

import ast
import csv
import json
from functools import cache
from pathlib import Path
from typing import Any

from semanticflow.optimizer.m531_protocol import file_hash
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m534_review import BlindedReviewItem, review_items_fingerprint
from semanticflow.optimizer.m535_retrospective import (
    V3_ARTIFACT_MANIFEST_SHA256,
    V3_OUTPUT,
    load_frozen_review_source,
)

M536_RESULTS_SUMMARY = (
    ROOT / "results/milestone_5_3_6/provisional_adjudication_v1/results_summary.json"
)
M536_MANIFEST = (
    ROOT / "results/milestone_5_3_6/provisional_adjudication_v1/artifact_integrity_manifest.json"
)

_PLAN_INTEGER_FIELDS = ("predicted_input_tokens", "predicted_output_tokens", "maximum_attempts")
_PLAN_FLOAT_FIELDS = ("predicted_cost_usd", "maximum_reserved_cost_usd", "threshold")


def _verified_v3_file(relative: str) -> Path:
    root = ROOT / V3_OUTPUT
    manifest_path = root / "artifact_integrity_manifest.json"
    if file_hash(manifest_path) != V3_ARTIFACT_MANIFEST_SHA256:
        raise AssertionError("committed M5.3.4 v3 manifest differs from its pinned SHA-256")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    expected = manifest["generated_artifact_sha256"][relative]
    path = root / relative
    if file_hash(path) != expected:
        raise AssertionError(f"committed M5.3.4 v3 artifact differs from its manifest: {relative}")
    return path


@cache
def _frozen_v3_draft() -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    config = json.loads(_verified_v3_file("frozen_draft_experiment_config.json").read_text("utf-8"))
    with _verified_v3_file("dry_run_request_plan.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    plan = []
    for row in rows:
        parsed: dict[str, Any] = dict(row)
        for name in _PLAN_INTEGER_FIELDS:
            parsed[name] = int(row[name])
        for name in _PLAN_FLOAT_FIELDS:
            parsed[name] = float(row[name])
        parsed["predicate_ids"] = list(ast.literal_eval(row["predicate_ids"]))
        plan.append(parsed)
    if len(plan) != int(config["request_count"]):
        raise AssertionError("committed M5.3.4 v3 plan row count differs from its configuration")
    return config, tuple(plan)


def frozen_v3_draft_plan() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the committed M5.3.4 v3 frozen draft configuration and its request plan."""

    config, plan = _frozen_v3_draft()
    return json.loads(json.dumps(config)), [dict(row) for row in plan]


@cache
def frozen_v3_historical_review_items() -> tuple[BlindedReviewItem, ...]:
    """Return the committed M5.3.4 v3 historical review items in builder order.

    The items are the exact rows of the pinned blinded review sheet. Their aggregate fingerprint is
    checked against the frozen review manifest, which also re-validates every item against the
    committed dataset text, workload configuration, and predicate instructions.
    """

    frozen = load_frozen_review_source()
    items = []
    for row in frozen.rows:
        values = {
            name: tuple(row[name].split("|")) if name == "query_predicate_ids" else row[name]
            for name in BlindedReviewItem.__dataclass_fields__
        }
        items.append(BlindedReviewItem(**values))
    if review_items_fingerprint(items) != frozen.items_fingerprint:
        raise AssertionError("committed M5.3.4 v3 review items differ from their frozen manifest")
    # build_historical_review_items orders records by ID, then predicates in workload order.
    return tuple(
        sorted(
            items,
            key=lambda item: (
                item.source_record_id,
                item.query_predicate_ids.index(item.predicate_id),
            ),
        )
    )


def committed_m536_headline(scenario: str) -> dict[str, Any]:
    """Return a committed M5.3.6 scenario headline without its derived conclusion fields."""

    manifest = json.loads(M536_MANIFEST.read_text("utf-8"))
    expected = manifest["generated_artifact_sha256"]["results_summary.json"]
    if file_hash(M536_RESULTS_SUMMARY) != expected:
        raise AssertionError("committed M5.3.6 results summary differs from its manifest")
    summary = json.loads(M536_RESULTS_SUMMARY.read_text("utf-8"))
    for headline in summary["scenario_headlines"]:
        if headline["scenario"] == scenario:
            return {
                key: value
                for key, value in headline.items()
                if key not in {"kind", "label_status", "scenario"}
                and not key.startswith("conclusion_")
            }
    raise KeyError(scenario)
