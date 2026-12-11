"""M5.4.2 research-readiness preparation (offline; no execution, no decisions).

Builds ``results/milestone_5_4/calibration_preparation_v1/``:

* blinded reviewer calibration workbooks and import templates for two calibration-set
  variants (the current v1 set, and a revised candidate without the SMS template overlap);
* the review protocol, provenance, and source-integrity records for those packages;
* decision memos for the sample size and the template overlap, the A1-A6 amendment
  register, and the M5.5 readiness checklist.

Statistics reuse the validated M5.4.1 exact Tango power functions; the 450-record values are
cross-checked against the published v2 analysis. The historical decision-disagreement rate is
used only as an upper bound on correctness discordance, never as correctness evidence.

Nothing here selects an option, approves an amendment, freezes the rubric, the holdout, or
the protocol, or authorizes execution. Recommendations are labelled as AI-drafted.
Publication uses the staged, verified, immutable protocol from ``m541_publication``.
"""

from __future__ import annotations

import io
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from semanticflow.optimizer import m54_calibration as calibration
from semanticflow.optimizer.m54_independence import build_exposure_registry, registry_summary
from semanticflow.optimizer.m54_rubric import CALIBRATION_GATES, FOCUS_PREDICATES
from semanticflow.optimizer.m54_sampling import (
    COHORT_CALIBRATION,
    WORKLOAD_SOURCES,
    HoldoutRecord,
    load_snapshot_index,
    snapshot_rows,
    validate_holdout,
)
from semanticflow.optimizer.m531_protocol import canonical_hash, file_hash
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m534_protocol import live_execution_disabled
from semanticflow.optimizer.m541_protocol import (
    EXPECTED_COHORT_COUNTS,
    V1_HOLDOUT_FINGERPRINT,
    V1_MANIFEST_SHA256,
    V1_OUTPUT,
    V1_SNAPSHOT,
    V1_SNAPSHOT_MANIFEST,
    load_v1_holdout,
    source_identity_verification,
    verify_v1,
    verify_v2,
)
from semanticflow.optimizer.m541_publication import (
    GenerationFailure,
    PreparedOutput,
    checkpoint,
    csv_bytes,
    json_bytes,
    staged_generate,
    verify_published,
)
from semanticflow.optimizer.m541_statistics import (
    ADVERSE_SHARE,
    NEUTRAL_SHARE,
    NON_INFERIORITY_MARGIN,
    TARGET_POWER,
    PairedScenario,
    PowerFunction,
    maximum_supported_discordance,
)

EXPERIMENT_ID = "semanticflow-m5.4.2-calibration-and-design-preparation-v1"
SCHEMA_VERSION = "m5.4.2-artifact-integrity-v1"
DEFAULT_OUTPUT = Path("results/milestone_5_4/calibration_preparation_v1")
V2_OUTPUT = Path("results/milestone_5_4/offline_preparation_v2")
V2_MANIFEST_FINGERPRINT = "8cb936c83945e9ebcc194c8f3ad9d9bfa633514d1a4d516e5b678c56c2d34657"
V2_MANIFEST_SHA256 = "d45b42eea7bb6d6c7af30118c092231c4d74bfb170f24695d5c9af798ca69fcd"
RUBRIC_PATH = V1_OUTPUT / "rubric/rubric_v4_draft.json"
RUBRIC_FINGERPRINT = "47b314484a9e3631cafd492e30aa299c46e95b2942b290e06a532dd14c9205df"
V1_PACKAGE = V1_OUTPUT / "reviewer_calibration_package"
V1_CALIBRATION_SHEET = V1_PACKAGE / "reviewer_distribution/blinded_calibration_sheet.csv"
V1_CALIBRATION_PROTOCOL = V1_PACKAGE / "calibration_protocol.json"
V1_BUDGET = V1_OUTPUT / "budget_forecast.json"
V1_SAMPLING = V1_OUTPUT / "sampling_provenance.json"
PLANNING_UNRESOLVED_RATE = 0.10
SENSITIVITY_UNRESOLVED_RATE = 0.20
REPRESENTATIVE_PER_WORKLOAD = 150
PILOT_PER_WORKLOAD_OPTION_C = 120
ASSUMED_MINUTES_PER_JUDGMENT = (0.5, 1.0)
IMPLEMENTATION_PATHS = (
    Path("src/semanticflow/optimizer/m54_readiness.py"),
    Path("src/semanticflow/optimizer/m54_calibration.py"),
    Path("src/semanticflow/optimizer/m54_rubric.py"),
    Path("src/semanticflow/optimizer/m54_sampling.py"),
    Path("src/semanticflow/optimizer/m54_independence.py"),
    Path("src/semanticflow/optimizer/m541_protocol.py"),
    Path("src/semanticflow/optimizer/m541_statistics.py"),
    Path("src/semanticflow/optimizer/m541_publication.py"),
    Path("src/semanticflow/optimizer/m536_adjudication.py"),
    Path("src/semanticflow/optimizer/m536_workbook.py"),
    Path("experiments/milestone_5_4/run_m542_preparation.py"),
)
VARIANT_DIRECTORIES = {
    calibration.VARIANT_CURRENT: "reviewer_packages/variant_A_current_calibration_set",
    calibration.VARIANT_REVISED: "reviewer_packages/variant_B_revised_calibration_candidate",
}
REVISED_CANDIDATE_PARQUET = "revised_calibration_candidate/revised_calibration_candidate_v2.parquet"
AI_DRAFTED = (
    "AI-drafted recommendation by the coding assistant for the researcher's consideration; "
    "it is not a decision and records no approval."
)


class M542IntegrityError(RuntimeError):
    """A pinned input does not match, or a reproduced value disagrees with its source."""


def live_execution_is_disabled() -> bool:
    """The M5.3.4 guard refuses every live call; confirm it still does."""

    try:
        live_execution_disabled()
    except PermissionError:
        return True
    return False


def implementation_hashes() -> dict[str, str]:
    return {path.as_posix(): file_hash(ROOT / path) for path in IMPLEMENTATION_PATHS}


def watched_paths() -> list[Path]:
    return [
        ROOT / V1_OUTPUT,
        ROOT / V2_OUTPUT,
        ROOT / V1_SNAPSHOT,
        ROOT / V1_SNAPSHOT_MANIFEST,
        *(ROOT / source.raw_path for source in WORKLOAD_SOURCES),
    ]


def source_hashes() -> dict[str, str]:
    output: dict[str, str] = {}
    for root in watched_paths():
        if root.is_file():
            output[root.relative_to(ROOT).as_posix()] = file_hash(root)
        elif root.is_dir():
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    output[path.relative_to(ROOT).as_posix()] = file_hash(path)
    return output


def _json(path: Path) -> Any:
    return json.loads((ROOT / path).read_text("utf-8"))


def _v2(name: str) -> Any:
    return _json(V2_OUTPUT / name)


# ---------------------------------------------------------------------------
# Verification of closed milestones
# ---------------------------------------------------------------------------


def verify_closed_outputs() -> dict[str, Any]:
    """M5.4.1 v2, M5.4 v1, and historical M5.3.2-M5.3.6 evidence, read-only."""

    from semanticflow.optimizer import m534_analysis, m535_retrospective, m536_evaluation

    v2 = verify_v2(V2_OUTPUT)
    manifest = _json(V2_OUTPUT / "artifact_integrity_manifest.json")
    v2_checks = {
        "status_pass": v2["status"] == "PASS",
        "manifest_fingerprint_matches_pin": manifest["manifest_fingerprint"]
        == V2_MANIFEST_FINGERPRINT,
        "manifest_sha256_matches_pin": file_hash(
            ROOT / V2_OUTPUT / "artifact_integrity_manifest.json"
        )
        == V2_MANIFEST_SHA256,
        "no_orphaned_staging": not v2.get("orphaned_staging"),
        "holdout_reused_by_pin": manifest["external_reused_artifact_sha256"].get(
            V1_SNAPSHOT.as_posix()
        )
        == file_hash(ROOT / V1_SNAPSHOT),
        "no_external_holdout_replacement": manifest["external_generated_artifact_sha256"] == {},
        "provider_requests_made": manifest["provider_requests_made"] == 0,
    }
    if not all(v2_checks.values()):
        raise M542IntegrityError(f"M5.4.1 v2 verification failed: {v2_checks}")
    v1 = verify_v1()
    historical = {}
    for label, function in (
        (
            "results/milestone_5_3_4/offline_preparation_v3",
            lambda: m534_analysis.verify_artifacts(
                ROOT / "results/milestone_5_3_4/offline_preparation_v3"
            ),
        ),
        (
            "results/milestone_5_3_5/retrospective_diagnostic_v1",
            m535_retrospective.verify_artifacts,
        ),
        ("results/milestone_5_3_6/provisional_adjudication_v1", m536_evaluation.verify_artifacts),
    ):
        result = function()
        historical[label] = {
            key: result[key]
            for key in (
                "status",
                "historical_sources_match",
                "m534_v1_matches",
                "m534_v2_matches",
                "generated_artifact_mismatches",
                "source_artifact_mismatches",
                "manifest_fingerprint",
            )
            if key in result
        }
    m536_manifest = _json(
        Path("results/milestone_5_3_6/provisional_adjudication_v1/artifact_integrity_manifest.json")
    )
    drift = sorted(
        path
        for path, digest in m536_manifest["implementation_sha256"].items()
        if file_hash(ROOT / path) != digest
    )
    historical["results/milestone_5_3_6/provisional_adjudication_v1"][
        "implementation_files_changed_after_generation"
    ] = drift
    for label in (
        "results/milestone_5_3_2/offline_analysis",
        "results/milestone_5_3_3/offline_analysis_v1",
        "results/milestone_5_3_3/offline_analysis_v2",
    ):
        recorded = _json(Path(label) / "artifact_integrity_manifest.json")
        mismatches = sorted(
            relative
            for key in ("generated_artifact_hashes", "source_artifact_hashes")
            for relative, digest in recorded.get(key, {}).items()
            if file_hash(
                (ROOT / label / relative) if key.startswith("generated") else (ROOT / relative)
            )
            != digest
        )
        historical[label] = {
            "status": "PASS" if not mismatches else "FAIL",
            "mismatches": mismatches,
        }
    if any(entry["status"] != "PASS" for entry in historical.values()):
        raise M542IntegrityError(f"historical evidence changed: {historical}")
    staging = sorted(
        path.relative_to(ROOT).as_posix()
        for base in ("results/milestone_5_4", "data/prospective_m5_4")
        for path in (ROOT / base).glob(".staging/*")
    )
    return {
        "m541_v2": {
            "output": V2_OUTPUT.as_posix(),
            "manifest_fingerprint": manifest["manifest_fingerprint"],
            "manifest_sha256": V2_MANIFEST_SHA256,
            "verification": v2,
            "checks": v2_checks,
            "artifacts": len(manifest["generated_artifact_sha256"]) + 1,
        },
        "m54_v1": {
            "output": V1_OUTPUT.as_posix(),
            "manifest_sha256": V1_MANIFEST_SHA256,
            "status": v1["verification"]["status"],
        },
        "historical_m532_to_m536": historical,
        "historical_note": (
            "Generated and source artifacts of every historical output verify. The M5.3.6 "
            "provisional output records implementation hashes for code that changed after it "
            "was generated (the later M5.3.6 approval-workflow simplification); its evidence "
            "files are unchanged and its own verifier passes."
        ),
        "incomplete_staging_directories": staging,
    }


# ---------------------------------------------------------------------------
# Calibration packages
# ---------------------------------------------------------------------------


def load_rubric() -> dict[str, Any]:
    v1_manifest = _json(V1_OUTPUT / "artifact_integrity_manifest.json")
    pinned = v1_manifest["generated_artifact_sha256"]["rubric/rubric_v4_draft.json"]
    if file_hash(ROOT / RUBRIC_PATH) != pinned:
        raise M542IntegrityError("rubric v4 draft differs from its v1 manifest pin")
    rubric = _json(RUBRIC_PATH)
    if rubric["rubric_fingerprint"] != RUBRIC_FINGERPRINT:
        raise M542IntegrityError("rubric v4 draft fingerprint differs from its pin")
    if rubric["status"] != "DRAFT_PENDING_CALIBRATION":
        raise M542IntegrityError("rubric v4 is no longer a calibration draft")
    return rubric


def verified_gates() -> dict[str, Any]:
    frozen = _json(V1_CALIBRATION_PROTOCOL)
    checks = {
        "gates_equal_frozen_draft_protocol": frozen["gates"] == CALIBRATION_GATES,
        "focus_predicates_equal": frozen["focus_predicates"] == list(FOCUS_PREDICATES),
        "allowed_judgments_equal": frozen["allowed_judgments"]
        == list(calibration.ALLOWED_JUDGMENTS),
        "items": frozen["items"] == 160,
    }
    if not all(checks.values()):
        raise M542IntegrityError(f"calibration gates differ from the v1 draft protocol: {checks}")
    return {"source": V1_CALIBRATION_PROTOCOL.as_posix(), "gates": frozen["gates"], **checks}


def v1_item_reproduction(items: Sequence[Any]) -> dict[str, Any]:
    import csv

    rows = list(csv.DictReader(io.StringIO((ROOT / V1_CALIBRATION_SHEET).read_text("utf-8"))))
    published = {
        row["calibration_item_id"]: (row["item_fingerprint"], row["content_sha256"]) for row in rows
    }
    rebuilt = {
        item.calibration_item_id: (item.item_fingerprint, item.content_sha256) for item in items
    }
    order_equal = [row["calibration_item_id"] for row in rows] == [
        item.calibration_item_id for item in items
    ]
    if published != rebuilt or not order_equal:
        raise M542IntegrityError("variant A items do not reproduce the v1 calibration sheet")
    return {
        "v1_sheet": V1_CALIBRATION_SHEET.as_posix(),
        "items": len(rows),
        "item_ids_fingerprints_and_content_hashes_identical": True,
        "blind_order_identical": True,
    }


def _package_files(
    variant: str, items: Sequence[Any], rubric: Mapping[str, Any]
) -> tuple[dict[str, bytes], dict[str, Any]]:
    directory = VARIANT_DIRECTORIES[variant]
    files: dict[str, bytes] = {}
    slots = {}
    item_sheets = []
    for slot in calibration.REVIEWER_SLOTS:
        number = slot[-1]
        workbook = calibration.reviewer_workbook(variant, slot, items, rubric)
        reference = calibration.read_package_reference(workbook)
        if [r.calibration_item_id for r in reference.calibration_items()] != [
            item.calibration_item_id for item in items
        ] or any(
            reference.items[item.calibration_item_id]["original_content"] != item.original_content
            for item in items
        ):
            raise M542IntegrityError(f"{variant} {slot}: workbook does not round-trip")
        blinding = calibration.blinding_check(workbook, items)
        if not blinding["passed"]:
            raise M542IntegrityError(f"{variant} {slot}: blinding check failed: {blinding}")
        item_sheets.append(reference.items)
        workbook_path = f"{directory}/reviewer_{number}/M5.4.2_calibration_workbook_{slot}.xlsx"
        template_path = f"{directory}/reviewer_{number}/M5.4.2_import_template_{slot}.csv"
        files[workbook_path] = workbook
        files[template_path] = csv_bytes(calibration.import_template_rows(variant, slot, items))
        slots[slot] = {
            "workbook": workbook_path,
            "import_template": template_path,
            "submission_identity": reference.fields["submission_identity"],
            "blinding_check": blinding,
        }
    if item_sheets[0] != item_sheets[1]:
        raise M542IntegrityError(f"{variant}: reviewer workbooks differ in item content")
    package = calibration.package_id(variant, items)
    summary = {
        "variant": variant,
        "directory": directory,
        "package_id": package,
        "item_set_fingerprint": calibration.item_set_fingerprint(items),
        "items": len(items),
        "records": len({item.evaluation_id for item in items}),
        "items_by_predicate": dict(sorted(Counter(i.predicate_id for i in items).items())),
        "items_by_workload": dict(sorted(Counter(i.workload_id for i in items).items())),
        "reviewer_slots": slots,
        "item_content_identical_across_slots": True,
        "workbook_byte_differences_between_slots": "reviewer_slot and submission_identity only",
    }
    return files, summary


def _provenance_rows(records: Sequence[HoldoutRecord], items: Sequence[Any]) -> list[dict]:
    by_record: dict[str, list[str]] = {}
    for item in items:
        by_record.setdefault(item.evaluation_id, []).append(item.calibration_item_id)
    return [
        {
            "evaluation_id": record.evaluation_id,
            "record_id": record.record_id,
            "dataset": record.dataset,
            "workload_id": record.workload_id,
            "source_record_id": record.source_record_id,
            "source_path": record.source_path,
            "source_sha256": record.source_sha256,
            "exact_text_sha256": record.exact_text_sha256,
            "rank_position": record.rank_position,
            "selection_rule": record.selection_rule,
            "selection_score": record.selection_score,
            "calibration_item_ids": sorted(by_record.get(record.evaluation_id, [])),
        }
        for record in sorted(records, key=lambda r: r.evaluation_id)
    ]


def _parquet_bytes(records: Sequence[HoldoutRecord]) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(snapshot_rows(records)), buffer, compression="zstd")
    data = buffer.getvalue()
    if pq.read_table(io.BytesIO(data)).to_pylist() != snapshot_rows(records):
        raise M542IntegrityError("revised calibration candidate does not read back exactly")
    return data


# ---------------------------------------------------------------------------
# Decision materials
# ---------------------------------------------------------------------------


def amendment_register() -> dict[str, Any]:
    protocol = _v2("revised_prospective_protocol_draft.json")
    amendments = {entry["id"]: entry for entry in protocol["amendments"]}
    if sorted(amendments) != ["A1", "A2", "A3", "A4", "A5", "A6"]:
        raise M542IntegrityError("the v2 protocol draft no longer lists amendments A1-A6")
    details = {
        "A1": {
            "motivation": (
                "The v1 draft named the Tango score interval but did not state the decision rule "
                "or a validated implementation. M5.4.1 implemented and validated it (7/7 checks; "
                "exact type-I error at the margin at most 0.0228 against a nominal 0.025)."
            ),
            "scientific_consequence": (
                "The primary non-inferiority decision becomes a fixed, reproducible computation. "
                "The test is slightly conservative at the margin."
            ),
            "alternatives": [
                "an exact unconditional paired test (more conservative; needs a new "
                "implementation and validation)",
                "Newcombe's hybrid score interval for paired proportions",
                "record bootstrap as the primary interval (kept only as a sensitivity analysis)",
            ],
            "recommended_choice": "approve A1",
        },
        "A2": {
            "motivation": (
                "Audit finding 1: v1 sized the study from batch-versus-separate disagreement "
                "with a normal approximation. Exact power at the v1 assumption (2% discordance, "
                "no difference, 450 recruited, 10% unresolved) is 0.676, not 0.80."
            ),
            "scientific_consequence": (
                "No confirmatory-power claim is made until the sample-size decision is recorded. "
                "450 remains provisional."
            ),
            "alternatives": [
                "keep the normal approximation (overstates power; not recommended)",
                "adopt a fixed larger confirmatory size now (Option B of the sample-size memo)",
            ],
            "recommended_choice": "approve A2; it records the status and does not choose a size",
        },
        "A3": {
            "motivation": (
                "Audit finding 2: the v1 pilot rule used a point estimate and would allow the "
                "450 design with probability 0.662 when the true discordance is 2%. Sixty pilot "
                "records cannot bound discordance below what 450 supports."
            ),
            "scientific_consequence": (
                "With 60 records the gate can never return PROCEED_TO_DESIGN_REVIEW, so the "
                "study needs a larger separately sampled pilot, a conservative confirmatory "
                "size, or an exploratory designation (sample-size memo Options B-D)."
            ),
            "alternatives": [
                "keep the point-estimate rule (not recommended)",
                "a Bayesian or decision-theoretic gate (not prepared or validated)",
                "no pilot; size conservatively (Option B)",
            ],
            "recommended_choice": "approve A3 together with the sample-size decision",
        },
        "A4": {
            "motivation": (
                "Sizing from confirmatory representative labels, or pooling pilot records into "
                "the confirmatory analysis, would bias the primary test."
            ),
            "scientific_consequence": (
                "Pilot evidence informs only the design; the pilot decision is recorded before "
                "any confirmatory outcome is analysed; pilot records never enter the primary "
                "analysis."
            ),
            "alternatives": [
                "an internal pilot or blinded sample-size re-estimation (needs an alpha-control "
                "derivation that has not been prepared)",
            ],
            "recommended_choice": "approve A4",
        },
        "A5": {
            "motivation": (
                "Audit finding 3: the within-holdout near-duplicate check lacked the trigram "
                "Jaccard rule. It is now enforced at sampling and validation."
            ),
            "scientific_consequence": (
                "No data change: holdout membership is identical (fingerprint "
                f"{V1_HOLDOUT_FINGERPRINT[:8]}...). Sampling and validation now apply the same "
                "rule."
            ),
            "alternatives": ["revert to simhash-only within the holdout (not recommended)"],
            "recommended_choice": "ratify A5 when the protocol is frozen",
        },
        "A6": {
            "motivation": (
                "In the Stage D replay one stability-aware outcome needed a verification whose "
                "cost exceeded its frozen M5.3.2 reservation. It was reported unavailable, not "
                "imputed. The rule makes this explicit for the prospective study."
            ),
            "scientific_consequence": (
                "Policy outcomes that would exceed their reservation are reported as "
                "unavailable and counted as missing for that policy, never imputed. This can "
                "reduce the records available for a policy comparison."
            ),
            "alternatives": [
                "impute the unavailable outcome from observed costs (breaks the budget semantics)",
                "enlarge reservations (changes the budget and action plan)",
            ],
            "recommended_choice": "approve A6",
        },
    }
    rows = []
    for identifier in sorted(amendments):
        entry = amendments[identifier]
        status = entry["status"]
        rows.append(
            {
                "amendment_id": identifier,
                "exact_proposed_change": entry["change"],
                "status_in_protocol_draft": status,
                **details[identifier],
                "recommendation_provenance": AI_DRAFTED,
                "human_approval_required": True,
                "approval_basis": (
                    "proposed amendment; requires a recorded human approval"
                    if status == "PROPOSED_REQUIRES_HUMAN_APPROVAL"
                    else "implemented without data change; requires human ratification as part "
                    "of the protocol freeze"
                ),
                "approval_recorded": False,
            }
        )
    return {
        "schema_version": "m5.4.2-protocol-amendment-register-v1",
        "source": f"{V2_OUTPUT.as_posix()}/revised_prospective_protocol_draft.json",
        "source_protocol_fingerprint": protocol["protocol_fingerprint"],
        "source_motivation": "docs/milestone_5_4/M5.4.1_STATISTICAL_AND_SAMPLING_CORRECTIONS.md",
        "amendments": rows,
        "approvals_recorded": 0,
        "approval_mechanism": (
            "No approval event exists for any amendment. Approval must be recorded by the "
            "researcher (for example in the protocol-freeze decision); this register records "
            "none."
        ),
        "status": "AWAITING_HUMAN_DECISIONS",
    }


def _workload_costs() -> dict[str, dict[str, dict[str, float]]]:
    budget = _json(V1_BUDGET)
    groups = budget["by_cohort_and_workload"]
    output: dict[str, dict[str, dict[str, float]]] = {}
    for group in groups.values():
        for key, row in group.items():
            cohort, workload = key.split("|")
            output.setdefault(cohort, {})[workload] = {
                field: row[field] / row["records"]
                for field in (
                    "physical_actions",
                    "maximum_http_attempts",
                    "forecast_token_priced_cost_usd",
                    "maximum_reserved_cost_usd",
                )
            }
    return output


def _items_per_record() -> dict[str, int]:
    from semanticflow.optimizer.m531_protocol import _workloads

    return {str(row["id"]): len(row["predicate_ids"]) for row in _workloads()}


def _execution(cohort_costs: Mapping[str, Mapping[str, float]], per_workload: int) -> dict:
    totals = Counter()
    for costs in cohort_costs.values():
        for field, value in costs.items():
            totals[field] += value * per_workload
    return {
        "records": per_workload * len(cohort_costs),
        "physical_actions": round(totals["physical_actions"]),
        "maximum_http_attempts": round(totals["maximum_http_attempts"]),
        "forecast_token_priced_cost_usd": round(totals["forecast_token_priced_cost_usd"], 6),
        "maximum_reserved_cost_usd": round(totals["maximum_reserved_cost_usd"], 6),
    }


def _labeling(per_workload: int, items_per_record: Mapping[str, int]) -> dict[str, Any]:
    items = per_workload * sum(items_per_record.values())
    return {
        "records": per_workload * len(items_per_record),
        "predicate_items": items,
        "independent_judgments_two_reviewers": 2 * items,
    }


SCENARIO_KEYS = (
    ("stage_d_point_neutral", "stage_d_point_no_difference"),
    ("stage_d_upper_neutral", "stage_d_upper_no_difference"),
    ("stage_d_upper_adverse_1_to_3", "stage_d_upper_adverse_1_to_3"),
    ("stage_d_upper_all_adverse", "stage_d_upper_worst_case"),
    ("d_1pct_neutral", "one_percent_no_difference"),
    ("d_1pct_adverse_1_to_3", "one_percent_adverse_1_to_3"),
    ("d_2pct_neutral", "v1_planning_value_2pct_no_difference"),
)


def _scenarios(key_cases: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The M5.4.1 key cases exactly as published (discordance and paired difference)."""

    return [
        {
            "id": identifier,
            "m541_key_case": source,
            "discordance": key_cases[source]["discordance"],
            "difference": key_cases[source]["difference"],
            "published_power_450_at_10pct_unresolved": key_cases[source][
                "exact_probability_declared_planned_recruited"
            ],
        }
        for identifier, source in SCENARIO_KEYS
    ]


def _power_rows(recruited: int, scenarios: Sequence[Mapping[str, Any]], cache: dict) -> list:
    rows = []
    for scenario in scenarios:
        key = (scenario["discordance"], scenario["difference"])
        if key not in cache:
            cache[key] = PowerFunction(PairedScenario.from_discordance(*key))
        function = cache[key]
        d, difference = key
        rows.append(
            {
                "scenario": scenario["id"],
                "discordance": d,
                "paired_difference": difference,
                "share_of_discordant_records_where_policy_is_correct": (d + difference) / (2 * d),
                "power_at_10pct_unresolved": function.recruited(
                    recruited, PLANNING_UNRESOLVED_RATE
                ),
                "power_at_20pct_unresolved": function.recruited(
                    recruited, SENSITIVITY_UNRESOLVED_RATE
                ),
            }
        )
    return rows


def _supported(recruited: int) -> dict[str, float]:
    return {
        label: maximum_supported_discordance(
            math.floor(recruited * (1 - PLANNING_UNRESOLVED_RATE)),
            policy_share=share,
            recruited=recruited,
            unresolved_rate=PLANNING_UNRESOLVED_RATE,
        )
        for label, share in (
            ("neutral_1_to_1", NEUTRAL_SHARE),
            ("adverse_1_to_3", ADVERSE_SHARE),
            ("all_adverse", 0.0),
        )
    }


def sample_size_memo() -> dict[str, Any]:
    analysis = _v2("paired_noninferiority_power_analysis.json")
    characteristics = _v2("pilot_operating_characteristics.json")
    anchors = analysis["is_450_sufficient"]["stage_d_anchor_assessment"]
    upper = anchors["exact_97_5_upper"]
    scenarios = _scenarios(analysis["key_cases"])
    cache: dict = {}
    reference = {row["scenario"]: row for row in _power_rows(450, scenarios, cache)}
    cross_check = {
        scenario["id"]: abs(
            reference[scenario["id"]]["power_at_10pct_unresolved"]
            - scenario["published_power_450_at_10pct_unresolved"]
        )
        < 1e-12
        for scenario in scenarios
    }
    if not all(cross_check.values()):
        raise M542IntegrityError(f"reused power functions disagree with v2: {cross_check}")
    costs = _workload_costs()
    items_per_record = _items_per_record()
    recommended = analysis["recommended_sample_size_range"]
    sampling = _json(V1_SAMPLING)["per_workload_accounting"]
    availability = {}
    for workload, row in sorted(sampling.items()):
        unexamined = row["raw_valid_records"] - row["ranked_candidates_examined"]
        yield_rate = row["eligible_records_retained"] / row["ranked_candidates_examined"]
        availability[workload] = {
            "raw_valid_records": row["raw_valid_records"],
            "ranked_candidates_examined_for_v1": row["ranked_candidates_examined"],
            "eligible_records_in_examined_ranks": row["eligible_records_retained"],
            "unexamined_raw_records": unexamined,
            "eligibility_yield_in_examined_ranks": yield_rate,
            "rough_estimate_of_further_eligible_records": math.floor(unexamined * yield_rate),
        }
    fixed_labeling = {
        "reviewer_calibration": {"predicate_items": 160, "independent_judgments": 320},
        "targeted_stress_diagnostic": {"predicate_items": 400, "independent_judgments": 800},
    }
    stress_execution = _execution(costs["targeted_stress_diagnostic"], 50)

    def option(
        identifier: str,
        name: str,
        recruited: int,
        *,
        pilot_per_workload: int,
        confirmatory: bool,
        extra: Mapping[str, Any],
    ) -> dict[str, Any]:
        per_workload = recruited // 3
        labeling = _labeling(per_workload, items_per_record)
        execution = _execution(costs["representative_confirmatory"], per_workload)
        pilot_execution = _execution(costs["exploratory_pilot"], pilot_per_workload)
        judgments = labeling["independent_judgments_two_reviewers"] + sum(
            v["independent_judgments"] for v in fixed_labeling.values()
        )
        actions = (
            execution["physical_actions"]
            + stress_execution["physical_actions"]
            + pilot_execution["physical_actions"]
        )
        return {
            "option": identifier,
            "name": name,
            "representative_recruited": recruited,
            "representative_per_workload": per_workload,
            "assumed_unresolved_label_rate": PLANNING_UNRESOLVED_RATE,
            "expected_effective_records": round(recruited * (1 - PLANNING_UNRESOLVED_RATE), 1),
            "expected_effective_records_at_20pct_unresolved": round(
                recruited * (1 - SENSITIVITY_UNRESOLVED_RATE), 1
            ),
            "confirmatory_claim_possible": confirmatory,
            "paired_noninferiority_power": _power_rows(recruited, scenarios, cache),
            "maximum_supported_discordance_80pct_power_at_10pct_unresolved": _supported(recruited),
            "human_labeling": {
                "representative": labeling,
                **fixed_labeling,
                "total_independent_judgments": judgments,
                "illustrative_hours_two_reviewers_combined": {
                    f"at_{minutes}_minutes_per_judgment_ASSUMPTION": round(
                        judgments * minutes / 60, 1
                    )
                    for minutes in ASSUMED_MINUTES_PER_JUDGMENT
                },
            },
            "physical_execution": {
                "representative": execution,
                "targeted_stress_diagnostic": stress_execution,
                "exploratory_pilot": pilot_execution,
                "total_physical_actions": actions,
                "total_maximum_http_attempts": execution["maximum_http_attempts"]
                + stress_execution["maximum_http_attempts"]
                + pilot_execution["maximum_http_attempts"],
            },
            "provider_budget_usd": {
                "forecast_token_priced_cost": round(
                    execution["forecast_token_priced_cost_usd"]
                    + stress_execution["forecast_token_priced_cost_usd"]
                    + pilot_execution["forecast_token_priced_cost_usd"],
                    6,
                ),
                "maximum_reserved_cost": round(
                    execution["maximum_reserved_cost_usd"]
                    + stress_execution["maximum_reserved_cost_usd"]
                    + pilot_execution["maximum_reserved_cost_usd"],
                    6,
                ),
                "basis": (
                    "per-record means of the M5.4 v1 budget forecast (reconciled M5.3.1 live "
                    "per-action costs; reservation = maximum x 1.15; 3 attempts per action). "
                    "A forecast, not a spending cap."
                ),
            },
            **extra,
        }

    options = [
        option(
            "A",
            "Retain 450 representative records",
            450,
            pilot_per_workload=20,
            confirmatory=True,
            extra={
                "suitable_only_if": [
                    "a recorded justification, made before any confirmatory outcome, that "
                    "prospective discordance is at most 1.30% with no true difference, or at "
                    "most 0.60% if discordant records favour always-separate 3:1",
                    "the 60-record pilot cannot supply that justification (it can never reach "
                    "PROCEED_TO_DESIGN_REVIEW); only the historical Stage D decision "
                    "discordance (0.17%, exact 97.5% upper bound 0.60%) supports it, and that "
                    "is decision disagreement on exposed records, not correctness evidence",
                ],
                "statistical_limitations": [
                    "power 0.56 if the Stage D upper bound holds and every discordant record "
                    "favours always-separate",
                    "power 0.68 at the v1 planning value of 2% discordance",
                ],
                "sampling_and_independence": (
                    "No new sampling; uses the frozen candidate holdout (fingerprint "
                    f"{V1_HOLDOUT_FINGERPRINT[:8]}...)."
                ),
            },
        ),
        *(
            option(
                f"B{index}",
                f"Expand the representative cohort to {recruited} ({label})",
                recruited,
                pilot_per_workload=20,
                confirmatory=True,
                extra={
                    "sized_for": label,
                    "m541_recommended_recruited": target,
                    "statistical_limitations": [
                        "adequacy still rests on an assumed discordance and direction; "
                        "a larger discordance or a stronger adverse split lowers power"
                    ],
                    "sampling_and_independence": (
                        "Requires a new versioned holdout. Recommended append-only expansion: "
                        "draw the extra representative records from seeded ranks beyond the "
                        "ranks examined for v1, so no calibration, pilot, or stress record "
                        "changes cohort. Drawing from the unselected v1 ranking window would "
                        "under-represent lexicon-rich texts (boundary and stress picks were "
                        "removed from it). Every new record needs the same exposure, prior-"
                        "snapshot, and near-duplicate screening, and a recorded human decision "
                        "before any representative outcome is analysed."
                    ),
                    "source_data_availability": availability,
                    "additional_records_per_workload": recruited // 3 - REPRESENTATIVE_PER_WORKLOAD,
                },
            )
            for index, (recruited, label, target) in enumerate(
                (
                    (
                        3 * math.ceil(recommended["if_discordance_2pct_no_difference"] / 3),
                        "2% discordance, no difference",
                        recommended["if_discordance_2pct_no_difference"],
                    ),
                    (
                        3
                        * math.ceil(recommended["if_stage_d_upper_bound_worst_case_direction"] / 3),
                        "Stage D upper bound, every discordance adverse",
                        recommended["if_stage_d_upper_bound_worst_case_direction"],
                    ),
                    (
                        3 * math.ceil(recommended["if_discordance_1pct_adverse_1_to_3"] / 3),
                        "1% discordance, 1:3 adverse",
                        recommended["if_discordance_1pct_adverse_1_to_3"],
                    ),
                ),
                start=1,
            )
        ),
        option(
            "C",
            "Larger independent pilot (360 records), then a recorded sizing decision",
            450,
            pilot_per_workload=PILOT_PER_WORKLOAD_OPTION_C,
            confirmatory=True,
            extra={
                "pilot": {
                    "records": 3 * PILOT_PER_WORKLOAD_OPTION_C,
                    "per_workload": PILOT_PER_WORKLOAD_OPTION_C,
                    "quantity_measured": characteristics["quantity"],
                    "exact_bounds_by_observed_discordant": characteristics[
                        "recommended_pilot_operating_characteristics"
                    ]["exact_bounds_by_observed_count"],
                    "gate_outcome_probabilities_by_true_discordance": [
                        {
                            "true_discordance": row["true_discordance"],
                            **row["revised_gate_outcome_probabilities"],
                        }
                        for row in characteristics["recommended_pilot_operating_characteristics"][
                            "scenarios"
                        ]
                    ],
                    "pilot_size_for_80pct_probability_of_proceed": characteristics[
                        "pilot_size_for_80pct_probability_of_proceed"
                    ],
                    "labeling": {
                        "execution_only_minimum": (
                            "Decision discordance needs no human labels. Without labels the "
                            "gate keeps the 10% planning unresolved rate and the neutral or "
                            "conservative direction assumption."
                        ),
                        "optional_full_labeling": _labeling(
                            PILOT_PER_WORKLOAD_OPTION_C, items_per_record
                        ),
                    },
                    "source": f"{V2_OUTPUT.as_posix()}/pilot_operating_characteristics.json",
                },
                "confirmatory_size_note": (
                    "The confirmatory size stays 450 only if the pilot gate returns "
                    "PROCEED_TO_DESIGN_REVIEW; otherwise the recorded decision moves to "
                    "Option B or D. Power and workload figures shown are for 450."
                ),
                "statistical_limitations": [
                    "even 360 pilot records proceed only with modest probability unless true "
                    "discordance is near the Stage D point estimate (see "
                    "gate_outcome_probabilities_by_true_discordance)",
                    "pilot discordance is decision disagreement; its correctness direction "
                    "remains unidentified unless discordant records are labelled",
                ],
                "sampling_and_independence": (
                    "Requires a new holdout version with a separately sampled pilot cohort "
                    "(the existing 60 never-executed pilot records may be included by "
                    "decision). Contamination controls: pilot records are disjoint from the "
                    "representative cohort; only the pilot is executed first; the gate is "
                    "evaluated and its outcome recorded and hash-pinned before any "
                    "representative record is executed or labelled; pilot labels and outcomes "
                    "are never pooled into the confirmatory analysis (amendment A4)."
                ),
            },
        ),
        option(
            "D",
            "Treat the planned study as exploratory",
            450,
            pilot_per_workload=20,
            confirmatory=False,
            extra={
                "analysis": (
                    "Report the paired difference with the Tango score interval and the cost "
                    "ratio with its bootstrap interval descriptively; no non-inferiority "
                    "claim. The power rows are shown for reference only."
                ),
                "statistical_limitations": [
                    "no confirmatory conclusion about non-inferiority is possible",
                    "results could motivate, but not replace, a later confirmatory study on a "
                    "fresh holdout",
                ],
                "sampling_and_independence": (
                    "No new sampling. A later confirmatory study would need a fresh holdout "
                    "not used here."
                ),
            },
        ),
    ]
    return {
        "schema_version": "m5.4.2-sample-size-decision-memo-v1",
        "status": "DECISION_REQUIRED_NO_OPTION_SELECTED",
        "selected_option": None,
        "requires_explicit_researcher_selection": True,
        "method": {
            "test": "one-sided Tango score test at delta0 = -0.02 (M5.4.1, validated)",
            "power": "exact enumeration (m541_statistics.PowerFunction.recruited); reused, not new",
            "cross_check_against_v2_at_450": cross_check,
            "target_power": TARGET_POWER,
            "non_inferiority_margin": NON_INFERIORITY_MARGIN,
            "scenario_basis": (
                "Stage D decision discordance of cost_risk_aware versus always_separate "
                "(2/1,200; exact 97.5% upper bound "
                f"{upper:.4f}) bounds correctness discordance from above. Its direction is "
                "unidentified, so neutral, 1:3 adverse, and all-adverse splits are assumptions. "
                "It is not human-grounded correctness evidence."
            ),
            "unresolved_rates": [PLANNING_UNRESOLVED_RATE, SENSITIVITY_UNRESOLVED_RATE],
        },
        "options": options,
        "common_constraints": [
            "the choice is recorded by the researcher before any confirmatory outcome is "
            "analysed (A4)",
            "no option changes the frozen candidate holdout in place; any new records need a "
            "new versioned snapshot",
            "pilot records are never pooled into the confirmatory analysis",
            "workload-stratified design; not weighted to real-world traffic",
        ],
        "recommendation": {
            "text": _recommendation_text(options),
            "provenance": AI_DRAFTED,
        },
    }


def _recommendation_text(options: Sequence[Mapping[str, Any]]) -> str:
    by_id = {row["option"]: row for row in options}
    largest = by_id["B3"]
    lowest = min(
        largest["paired_noninferiority_power"], key=lambda r: r["power_at_10pct_unresolved"]
    )
    lowest_20 = min(r["power_at_20pct_unresolved"] for r in largest["paired_noninferiority_power"])
    gate = {
        row["true_discordance"]: row["PROCEED_TO_DESIGN_REVIEW"]
        for row in by_id["C"]["pilot"]["gate_outcome_probabilities_by_true_discordance"]
    }
    return (
        f"For a confirmatory claim, Option B3 ({largest['representative_recruited']} recruited) "
        "keeps power at or above 0.80 in every examined scenario at 10% unresolved labels "
        f"(lowest {lowest['power_at_10pct_unresolved']:.3f}, {lowest['scenario']}); at 20% "
        f"unresolved its lowest power is {lowest_20:.3f}. Option C keeps Option A's labeling "
        "load (the pilot needs no labels) but adds pilot executions, and its "
        f"360-record pilot proceeds with probability {gate[0.005]:.2f} at 0.5% true discordance "
        f"and {gate[0.01]:.2f} at 1%, so an inconclusive gate is likely unless discordance is "
        "near the Stage D point estimate. Option A rests on an unvalidated assumption. If "
        "labeling capacity is the binding constraint, Option D avoids an unsupported "
        "confirmatory claim."
    )


def overlap_memo(candidate_report: Mapping[str, Any], packages: Mapping[str, Any]) -> dict:
    integrity = _v2("holdout_integrity_verification.json")
    finding = integrity["self_path_contamination"]["cross_cohort_template_overlap"]
    affected = finding["evaluated_records_affected"]
    if sorted(affected) != sorted(candidate_report["evaluated_records_involved"]):
        raise M542IntegrityError("the overlap finding differs from the published v2 finding")
    current = packages[calibration.VARIANT_CURRENT]
    revised = packages[calibration.VARIANT_REVISED]
    retained_items = sorted(set(current["item_ids"]) & set(revised["item_ids"]))
    return {
        "schema_version": "m5.4.2-sms-overlap-decision-memo-v1",
        "status": "DECISION_REQUIRED_NO_OPTION_SELECTED",
        "selected_option": None,
        "requires_explicit_researcher_selection": True,
        "finding": {
            "source": f"{V2_OUTPUT.as_posix()}/holdout_integrity_verification.json",
            "rule": finding["rule"],
            "directed_pairs_with_calibration_records": len(
                finding["pairs_with_calibration_records"]
            ),
            "evaluated_records_affected": affected,
            "evaluated_records_affected_by_cohort": finding["affected_by_cohort"],
            "calibration_records_involved": candidate_report["calibration_records_replaced"],
            "near_duplicate_under_frozen_rules": False,
            "risk": finding["risk"],
        },
        "options": [
            {
                "option": "1",
                "name": "Retain the current calibration set; pre-register a sensitivity analysis",
                "reviewer_package": VARIANT_DIRECTORIES[calibration.VARIANT_CURRENT],
                "package_id": current["package_id"],
                "preregistered_sensitivity_analysis": {
                    "primary_analysis": "unchanged; includes every representative record",
                    "sensitivity": (
                        "repeat both co-primary endpoints excluding the affected "
                        "representative records listed here; report both results; if the "
                        "conclusions differ, the primary conclusion is reported as sensitive "
                        "to template exposure"
                    ),
                    "excluded_evaluation_ids": affected,
                    "exclusion_set_fingerprint": canonical_hash(sorted(affected)),
                },
                "consequences": [
                    "calibration can start with the existing v1 item set (160 items)",
                    "reviewers meet the shared SMS template opening during calibration and "
                    f"again in {len(affected)} representative records; their labels there may "
                    "be anchored by the calibration discussion",
                    f"excluding {len(affected)} of 450 records changes the effective size by "
                    f"{len(affected)} and can move the paired difference estimate by at most "
                    f"about {len(affected)}/n",
                ],
            },
            {
                "option": "2",
                "name": "Use the revised calibration candidate (shared-template records replaced)",
                "reviewer_package": VARIANT_DIRECTORIES[calibration.VARIANT_REVISED],
                "package_id": revised["package_id"],
                "candidate": REVISED_CANDIDATE_PARQUET,
                "replacements": candidate_report["per_workload"],
                "consequences": [
                    f"{len(candidate_report['calibration_records_replaced'])} calibration "
                    f"records replaced; {len(retained_items)} of 160 items unchanged; "
                    f"{len(revised['item_ids']) - len(retained_items)} new items",
                    "remaining calibration-to-evaluated template overlap: "
                    f"{candidate_report['remaining_cross_cohort_overlap_pairs']} pairs",
                    "holdout snapshot and representative membership unchanged; the v1 "
                    "calibration package stays preserved as a superseded draft",
                    "replacements follow the replaced records' own selection rules from the "
                    "same frozen ranking window, so the calibration design is preserved",
                    "the candidate is a new versioned draft; it replaces nothing until the "
                    "researcher selects it",
                ],
            },
        ],
        "common": [
            "neither option changes the representative holdout or its membership",
            "the single representative-to-representative template pair is unaffected by "
            "either option and is not a calibration issue",
            "calibration has not started, so either option can still be applied cleanly",
        ],
        "recommendation": {
            "text": (
                "Option 2 removes the exposure before calibration starts at the cost of "
                "replacing three calibration records; Option 1 keeps the existing set and "
                "relies on a sensitivity analysis. Either is defensible; Option 2 is cleaner."
            ),
            "provenance": AI_DRAFTED,
        },
    }


def review_protocol(rubric: Mapping[str, Any], gates: Mapping[str, Any], packages: Mapping) -> dict:
    return {
        "schema_version": calibration.SCHEMA_VERSION,
        "rubric": {
            "version": rubric["schema_version"],
            "fingerprint": rubric["rubric_fingerprint"],
            "status": rubric["status"],
            "source": RUBRIC_PATH.as_posix(),
            "frozen_v3_rubric_modified": rubric["base_rubric"]["modified"],
            "predicate_instructions_changed_from_v3": False,
        },
        "allowed_judgments": list(calibration.ALLOWED_JUDGMENTS),
        "gates": gates,
        "submission_requirements": [
            "one workbook (or filled CSV import template) per reviewer slot",
            "the reviewer's own identifier (not a slot name, role, or automated agent)",
            "the actual UTC submission time, not before the package date and not in the future",
            f"the independence attestation answered {calibration.ATTESTATION_RESPONSE}",
            "a judgment from the five allowed values and a non-empty rationale for every item",
            "no locked cell changed; item, package, and submission identities intact",
        ],
        "independence_rules": [
            "reviewers work alone and do not discuss items until both submissions are recorded",
            "no model predictions, policy results, provisional labels, or other reviewer's "
            "judgments are shown or consulted",
            "no AI assistant is used to make or word a judgment or rationale",
            "calibration records are never used as evaluation records",
        ],
        "blinding": {
            "model_outputs_shown": False,
            "policy_outputs_shown": False,
            "provisional_or_historical_labels_shown": False,
            "other_reviewer_judgments_shown": False,
            "representative_pilot_or_stress_records_included": False,
        },
        "variants": {
            variant: {key: value for key, value in summary.items() if key != "item_ids"}
            for variant, summary in packages.items()
        },
        "distribution_rule": (
            "Distribute only the variant the researcher selects in the SMS overlap decision. "
            "Give each reviewer only their own slot's workbook."
        ),
        "intake": "m54_calibration.validate_workbook_submission / validate_csv_submission",
        "freeze": (
            "rubric v4 is frozen only by a recorded human decision (validate_freeze_decision)"
        ),
    }


def agreement_plan() -> dict[str, Any]:
    return {
        "schema_version": "m5.4.2-agreement-evaluation-plan-v1",
        "unit": "predicate item, matched by calibration_item_id (never row position)",
        "metrics": [
            "raw agreement with exact 95% Clopper-Pearson interval (overall, by workload, by "
            "predicate)",
            "Cohen's kappa over the five judgment categories (m536_adjudication.cohens_kappa)",
            "unresolved-judgment rates (AMBIGUOUS, INSUFFICIENT_EVIDENCE, INVALID_ITEM) per "
            "reviewer, overall and by predicate",
            "disagreement kinds: direct TRUE/FALSE conflicts, conflicts involving AMBIGUOUS or "
            "INSUFFICIENT_EVIDENCE, conflicts involving INVALID_ITEM",
            "rubric-interpretation disagreements: disagreements on focus predicates or on items "
            "governed by v4 case rules, with both rationales",
        ],
        "gates": {
            "thresholds": dict(CALIBRATION_GATES),
            "focus_predicates": list(FOCUS_PREDICATES),
            "verified_against": V1_CALIBRATION_PROTOCOL.as_posix(),
            "evaluation": "m54_rubric.calibration_agreement (unchanged)",
            "note": (
                "The frozen draft protocol requires kappa >= 0.60 overall AND for each focus "
                "predicate, and raw agreement >= 0.80 for each focus predicate."
            ),
        },
        "after_gates": [
            "every disagreement is adjudicated by a human (validate_calibration_adjudications)",
            "the researcher records a rubric decision (validate_freeze_decision): "
            "FREEZE_RUBRIC_V4 only if the gates are met and every disagreement is adjudicated",
            "meeting the gates never freezes the rubric automatically",
        ],
        "if_gates_fail": [
            "the agreement report adds a rubric-calibration report grouping disputes by "
            "predicate and kind",
            "a revised wording becomes a new rubric draft version and is calibrated on fresh "
            "calibration records; no confirmatory data are touched",
        ],
        "limitations": [
            "20 records per workload give wide intervals; the gates screen for gross "
            "misunderstanding, and disagreement review is the main purpose",
            "calibration judgments are never used as evaluation labels",
        ],
    }


def readiness_checklist(memo: Mapping[str, Any], packages: Mapping[str, Any]) -> dict[str, Any]:
    protocol = _v2("revised_prospective_protocol_draft.json")
    universe = _json(V1_OUTPUT / "draft_action_universe.json")
    gates = [
        (
            "researcher_source_exposure_attestation",
            "READY_FOR_HUMAN_ACTION",
            "Only the researcher can attest that raw sources were not browsed outside prepared "
            "snapshots and that no representative, pilot, or stress text was inspected.",
            [],
            "record the attestation",
        ),
        (
            "representative_holdout_independence",
            "COMPLETE",
            "450 representative records VERIFIED_ABSENT_FROM_DOCUMENTED_EXPOSURE; 0 duplicate "
            "or near-duplicate pairs; 0 prior-snapshot overlap (M5.4.1 v2). Qualified by gate 1 "
            "and by unknown pretraining exposure.",
            ["researcher_source_exposure_attestation"],
            None,
        ),
        (
            "sms_calibration_overlap_decision",
            "READY_FOR_HUMAN_ACTION",
            "Both alternatives prepared (sms_overlap_decision_memo.json; reviewer packages for "
            "variants A and B).",
            [],
            "select option 1 or option 2",
        ),
        (
            "reviewer_calibration_completion",
            "BLOCKED",
            "Blank workbooks for both variants and both slots are ready; distribution waits "
            "for the variant selection.",
            ["sms_calibration_overlap_decision"],
            "distribute the selected variant; two genuine reviewers submit",
        ),
        (
            "rubric_v4_freeze",
            "BLOCKED",
            "Rubric v4 is DRAFT_PENDING_CALIBRATION.",
            ["reviewer_calibration_completion"],
            "adjudicate disagreements; record the freeze decision",
        ),
        (
            "statistical_sample_size_decision",
            "READY_FOR_HUMAN_ACTION",
            "Options A-D compared in sample_size_decision_memo.json; status "
            "CONFIRMATORY_SAMPLE_SIZE_NOT_YET_VALIDATED.",
            [],
            "select and record an option before any confirmatory outcome",
        ),
        (
            "holdout_freeze",
            "BLOCKED",
            f"Candidate holdout {V1_HOLDOUT_FINGERPRINT[:8]}... is NOT_FROZEN; Options B and C "
            "need a new holdout version.",
            [
                "researcher_source_exposure_attestation",
                "sms_calibration_overlap_decision",
                "statistical_sample_size_decision",
            ],
            "record the freeze of the final holdout version",
        ),
        (
            "protocol_amendments_a1_to_a6",
            "READY_FOR_HUMAN_ACTION",
            "Register prepared (protocol_amendment_register.json); 0 approvals recorded.",
            [],
            "approve, reject, or modify each amendment",
        ),
        (
            "frozen_policy_and_prompt_identities",
            "COMPLETE",
            "Development profile "
            f"{protocol['development_profile']['development_profile_fingerprint'][:8]}... and "
            f"policy specification {protocol['policy_specification_fingerprint'][:8]}... are "
            "frozen from M5.3.3 and reproduced by replay; rubric v4 changes no predicate "
            "instruction, so model prompt identities are unchanged. They enter the protocol "
            "freeze unchanged.",
            [],
            None,
        ),
        (
            "authorized_action_universe",
            "BLOCKED",
            f"Draft universe {universe['confirmatory_and_diagnostic']['actions']} confirmatory/"
            f"diagnostic and {universe['exploratory_pilot']['actions']} pilot actions; "
            f"{universe['authorization_status']}. It depends on the final cohort.",
            ["statistical_sample_size_decision", "holdout_freeze"],
            "regenerate for the final cohort, then authorize",
        ),
        (
            "budget_controller",
            "NOT_STARTED",
            "No M5.5 executor budget controller exists. Earlier components (for example "
            "m52_authorization.AtomicAttemptBudget, m522_budget.BudgetLedger) could be reused.",
            ["authorized_action_universe"],
            None,
        ),
        (
            "provider_receipt_and_durable_event_log_verification",
            "BLOCKED",
            "Offline contract exists (m534_evaluation.verify_durable_event_log); live "
            "integration NOT_VALIDATED since M5.3.4. Validation needs a separately authorized "
            "live run.",
            ["explicit_live_jev_authorization"],
            None,
        ),
        (
            "failure_and_retry_accounting",
            "NOT_STARTED",
            "Rules drafted (at most 2 retries per action within its reservation; failed records "
            "PARTIAL, never substituted; budget exhaustion stops new actions) but not "
            "implemented in an M5.5 executor.",
            ["budget_controller"],
            None,
        ),
        (
            "human_labeling_capacity",
            "READY_FOR_HUMAN_ACTION",
            "Judgment counts per option are in the sample-size memo (e.g. Option A: "
            f"{memo['options'][0]['human_labeling']['total_independent_judgments']} "
            "independent judgments across two reviewers).",
            ["statistical_sample_size_decision"],
            "confirm two reviewers' capacity for the chosen option",
        ),
        (
            "explicit_live_jev_authorization",
            "BLOCKED",
            "ABSENT. Live execution is disabled.",
            [
                "holdout_freeze",
                "rubric_v4_freeze",
                "protocol_amendments_a1_to_a6",
                "authorized_action_universe",
                "budget_controller",
                "failure_and_retry_accounting",
                "human_labeling_capacity",
            ],
            "exact authorization with hard request, attempt, and dollar caps",
        ),
    ]
    rows = [
        {
            "number": number,
            "gate": gate,
            "status": status,
            "evidence": evidence,
            "blocked_by": blocked,
            "required_human_action": action,
            "approval_recorded": False,
        }
        for number, (gate, status, evidence, blocked, action) in enumerate(gates, start=1)
    ]
    return {
        "schema_version": "m5.4.2-m55-readiness-checklist-v1",
        "status": "NOT_READY_FOR_M5_5_LIVE_EXECUTION",
        "gates": rows,
        "status_counts": dict(sorted(Counter(row["status"] for row in rows).items())),
        "rule": "A draft artifact is never treated as a recorded approval.",
        "live_execution_enabled": not live_execution_is_disabled(),
        "provider_requests_made": 0,
        "human_approvals_recorded": 0,
    }


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

README = """# M5.4.2 calibration preparation (draft, not frozen)

Prepared offline by `experiments/milestone_5_4/run_m542_preparation.py`. Nothing here records a
human decision, freezes the rubric, the holdout, or the protocol, or authorizes execution.

- `reviewer_packages/variant_A_current_calibration_set/`: blank workbooks and import templates
  for the current (v1) calibration set.
- `reviewer_packages/variant_B_revised_calibration_candidate/`: the same for the revised
  candidate without the SMS template overlap.
- Distribute only the variant selected in `sms_overlap_decision_memo.json`, and give each
  reviewer only their own slot's workbook.

Decision materials: `sample_size_decision_memo.json`, `sms_overlap_decision_memo.json`,
`protocol_amendment_register.json`, `m55_readiness_checklist.json`.
"""


def prepare() -> PreparedOutput:
    if not live_execution_is_disabled():
        raise M542IntegrityError("live execution must remain disabled")
    implementation = implementation_hashes()
    checkpoint("source_loading")
    closed = verify_closed_outputs()
    rubric = load_rubric()
    gates = verified_gates()
    holdout, snapshot = load_v1_holdout()
    current_records = [r for r in holdout if r.cohort == COHORT_CALIBRATION]

    checkpoint("sampling")
    snapshots = load_snapshot_index()
    registry = build_exposure_registry(snapshot_rows=snapshots.ids)
    scope = registry_summary(registry)
    v2_scope = _v2("holdout_integrity_verification.json")["exposure_recheck"]["scan"]
    scope_check = {
        key: scope[key] == v2_scope[key]
        for key in (
            "files_scanned",
            "distinct_referenced_record_ids",
            "quotation_corpus_fingerprint",
        )
    }
    revised_records, candidate_report = calibration.revised_calibration_candidate(
        holdout, snapshots, registry
    )

    checkpoint("duplicate_validation")
    replaced = set(candidate_report["calibration_records_replaced"])
    union = [r for r in holdout if r.evaluation_id not in replaced] + [
        r for r in revised_records if r.evaluation_id not in {h.evaluation_id for h in holdout}
    ]
    union_validation = validate_holdout(
        union, snapshots, expected_cohort_counts=EXPECTED_COHORT_COUNTS
    )
    identity = {
        "variant_A": source_identity_verification(current_records)["status"],
        "variant_B": source_identity_verification(revised_records)["status"],
    }

    checkpoint("statistical_analysis")
    memo = sample_size_memo()
    register = amendment_register()

    current_items = calibration.build_variant_items(current_records, rubric)
    revised_items = calibration.build_variant_items(revised_records, rubric)
    reproduction = v1_item_reproduction(current_items)
    files: dict[str, bytes] = {}
    packages = {}
    for variant, items in (
        (calibration.VARIANT_CURRENT, current_items),
        (calibration.VARIANT_REVISED, revised_items),
    ):
        package_files, summary = _package_files(variant, items, rubric)
        files.update(package_files)
        packages[variant] = {**summary, "item_ids": [i.calibration_item_id for i in items]}
    overlap = overlap_memo(candidate_report, packages)
    checklist = readiness_checklist(memo, packages)
    files[REVISED_CANDIDATE_PARQUET] = _parquet_bytes(revised_records)
    files["README.md"] = README.encode("utf-8")
    files["review_protocol.json"] = json_bytes(review_protocol(rubric, gates, packages))
    files["agreement_evaluation_plan.json"] = json_bytes(agreement_plan())
    files["sample_size_decision_memo.json"] = json_bytes(memo)
    files["sms_overlap_decision_memo.json"] = json_bytes(overlap)
    files["protocol_amendment_register.json"] = json_bytes(register)
    files["m55_readiness_checklist.json"] = json_bytes(checklist)
    files["calibration_provenance_manifest.json"] = json_bytes(
        {
            "schema_version": "m5.4.2-calibration-provenance-v1",
            "holdout": {
                "snapshot": snapshot["snapshot"],
                "snapshot_sha256": snapshot["snapshot_sha256"],
                "holdout_fingerprint": snapshot["holdout_fingerprint"],
                "modified": False,
            },
            "variants": {
                calibration.VARIANT_CURRENT: {
                    "package_id": packages[calibration.VARIANT_CURRENT]["package_id"],
                    "item_set_fingerprint": packages[calibration.VARIANT_CURRENT][
                        "item_set_fingerprint"
                    ],
                    "records": _provenance_rows(current_records, current_items),
                    "v1_reproduction": reproduction,
                },
                calibration.VARIANT_REVISED: {
                    "package_id": packages[calibration.VARIANT_REVISED]["package_id"],
                    "item_set_fingerprint": packages[calibration.VARIANT_REVISED][
                        "item_set_fingerprint"
                    ],
                    "records": _provenance_rows(revised_records, revised_items),
                    "candidate_snapshot": REVISED_CANDIDATE_PARQUET,
                    "construction": candidate_report,
                    "status": "DRAFT_CANDIDATE_NOT_SELECTED",
                },
            },
            "exposure_scope": {**scope_check, "scan": {k: scope[k] for k in scope_check}},
            "exposure_scope_identical_to_m541_v2": all(scope_check.values()),
            "union_with_holdout_validation": {
                key: value for key, value in union_validation.items() if key != "problems"
            },
            "raw_source_identity": identity,
        }
    )
    files["source_integrity_hashes.json"] = json_bytes(
        {
            "schema_version": "m5.4.2-source-integrity-v1",
            "closed_outputs": closed,
            "pinned_inputs": {
                RUBRIC_PATH.as_posix(): file_hash(ROOT / RUBRIC_PATH),
                V1_CALIBRATION_SHEET.as_posix(): file_hash(ROOT / V1_CALIBRATION_SHEET),
                V1_CALIBRATION_PROTOCOL.as_posix(): file_hash(ROOT / V1_CALIBRATION_PROTOCOL),
                V1_BUDGET.as_posix(): file_hash(ROOT / V1_BUDGET),
                V1_SNAPSHOT.as_posix(): snapshot["snapshot_sha256"],
                V1_SNAPSHOT_MANIFEST.as_posix(): snapshot["snapshot_manifest_sha256"],
                **{source.raw_path.as_posix(): source.raw_sha256 for source in WORKLOAD_SOURCES},
            },
            "rubric_fingerprint": rubric["rubric_fingerprint"],
            "gates_verification": gates,
        }
    )
    summary = {
        "variants": {
            variant: {
                "package_id": value["package_id"],
                "items": value["items"],
                "records": value["records"],
            }
            for variant, value in packages.items()
        },
        "calibration_records_replaced_in_variant_B": len(replaced),
        "exposure_scope_identical_to_m541_v2": all(scope_check.values()),
        "m541_manifest_fingerprint": closed["m541_v2"]["manifest_fingerprint"],
        "provider_requests_made": 0,
        "live_execution_enabled": False,
    }
    return PreparedOutput(
        files=files,
        manifest_fields={
            "experiment_id": EXPERIMENT_ID,
            "schema_version": SCHEMA_VERSION,
            "implementation_sha256": implementation,
            "provider_requests_made": 0,
            "live_execution_enabled": False,
            "human_approvals_recorded": 0,
            "human_judgments_recorded": 0,
            "rubric_frozen": False,
            "holdout_frozen": False,
            "protocol_frozen": False,
            "option_selected": None,
            "m541_v2_manifest_fingerprint": V2_MANIFEST_FINGERPRINT,
            "status": "DRAFT_PREPARATION_AWAITING_HUMAN_DECISIONS",
        },
        summary=summary,
    )


EXPECTED_ARTIFACTS = frozenset(
    {
        "README.md",
        "review_protocol.json",
        "agreement_evaluation_plan.json",
        "sample_size_decision_memo.json",
        "sms_overlap_decision_memo.json",
        "protocol_amendment_register.json",
        "m55_readiness_checklist.json",
        "calibration_provenance_manifest.json",
        "source_integrity_hashes.json",
        REVISED_CANDIDATE_PARQUET,
        *(
            f"{directory}/reviewer_{slot[-1]}/{name}_{slot}.{suffix}"
            for directory in VARIANT_DIRECTORIES.values()
            for slot in calibration.REVIEWER_SLOTS
            for name, suffix in (
                ("M5.4.2_calibration_workbook", "xlsx"),
                ("M5.4.2_import_template", "csv"),
            )
        ),
    }
)


def _resolve(output: Path | str) -> Path:
    path = Path(output)
    return path if path.is_absolute() else ROOT / path


def generate(output: Path | str = DEFAULT_OUTPUT, *, prepare_function=prepare) -> dict[str, Any]:
    final = _resolve(output)
    for protected in (V1_OUTPUT, V2_OUTPUT):
        if final.resolve() == (ROOT / protected).resolve():
            raise ValueError(f"refusing to write into the closed output {protected.as_posix()}")
    return staged_generate(
        final,
        prepare_function,
        repository_root=ROOT,
        source_hashes=source_hashes,
        implementation_hashes=implementation_hashes,
    )


def verify(output: Path | str = DEFAULT_OUTPUT) -> dict[str, Any]:
    final = _resolve(output)
    result = verify_published(final, ROOT)
    if result["status"] != "PASS":
        return result
    manifest = json.loads((final / "artifact_integrity_manifest.json").read_text("utf-8"))
    checks = {
        "experiment_id": manifest.get("experiment_id") == EXPERIMENT_ID,
        "expected_artifacts": set(manifest["generated_artifact_sha256"]) == EXPECTED_ARTIFACTS,
        "no_decisions_recorded": manifest.get("human_approvals_recorded") == 0
        and manifest.get("rubric_frozen") is False
        and manifest.get("option_selected") is None,
    }
    return {**result, "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}


__all__ = [
    "DEFAULT_OUTPUT",
    "EXPECTED_ARTIFACTS",
    "GenerationFailure",
    "amendment_register",
    "generate",
    "prepare",
    "sample_size_memo",
    "verify",
]
