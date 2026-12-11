"""M5.4.1: statistical validation and holdout hardening (offline; no provider requests).

Produces ``results/milestone_5_4/offline_preparation_v2`` with the transaction-safe staged
protocol of ``m541_publication``. The M5.4 v1 output and its holdout snapshot are verified
and reused by pinned hash; they are never modified. A new holdout snapshot version is
written only if the corrected duplicate rules change membership (they do not; see
``holdout_integrity_verification.json``).

No representative holdout text is printed, logged, or written to any artifact: comparisons
run locally and only identifiers, counts, and hashes leave this module.
"""

from __future__ import annotations

import csv
import io
import json
import math
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from semanticflow.dataset.generalization import normalize_text
from semanticflow.optimizer import m54_protocol
from semanticflow.optimizer.m54_independence import (
    MIN_QUOTE_CHARACTERS,
    PRETRAINING_EXPOSURE,
    QUOTE_WINDOW_WORDS,
    SCAN_ROOTS,
    SELF_PATHS,
    TEXT_SUFFIXES,
    assess_record,
    build_exposure_registry,
    registry_summary,
)
from semanticflow.optimizer.m54_sampling import (
    COHORT_CALIBRATION,
    COHORT_PILOT,
    COHORT_REPRESENTATIVE,
    COHORT_STRESS,
    COHORTS,
    HOLDOUT_FIELDS,
    NEAR_DUPLICATE_HAMMING,
    NEAR_DUPLICATE_JACCARD,
    SNAPSHOT_DIRECTORIES,
    WORKLOAD_SOURCES,
    HoldoutRecord,
    HoldoutValidationError,
    holdout_fingerprint,
    holdout_snapshot_manifest,
    load_snapshot_index,
    raw_texts_by_source_id,
    read_holdout_snapshot,
    sample_workload,
    snapshot_rows,
    validate_holdout,
    verify_raw_source,
)
from semanticflow.optimizer.m531_protocol import canonical_hash, file_hash
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m534_protocol import live_execution_disabled
from semanticflow.optimizer.m541_evidence import policy_disagreement_evidence
from semanticflow.optimizer.m541_publication import (
    PUBLICATION_PROTOCOL,
    QUARANTINE_DIRECTORY,
    STAGES,
    STAGING_DIRECTORY,
    GenerationFailure,
    PreparedOutput,
    checkpoint,
    csv_bytes,
    json_bytes,
    publication_self_test,
    staged_generate,
    verify_published,
)
from semanticflow.optimizer.m541_statistics import (
    ADVERSE_SHARE,
    ALPHA_ONE_SIDED,
    GATE_OUTCOMES,
    NEUTRAL_SHARE,
    NON_INFERIORITY_MARGIN,
    TARGET_POWER,
    PairedScenario,
    PilotGateConfig,
    PilotObservation,
    PowerFunction,
    Stratum,
    clopper_pearson_upper,
    evaluate_pilot_gate,
    lookup_supported,
    maximum_supported_discordance,
    normal_approximation_records,
    pilot_operating_characteristics,
    pilot_size_for_proceed,
    required_effective_records,
    required_recruited_records,
    simulate_noninferiority,
    supported_discordance_table,
    validate_tango_implementation,
)

CRLF = bytes((13, 10))
LF = bytes((10,))
EXPERIMENT_ID = "semanticflow-m5.4.1-statistical-validation-and-holdout-hardening-v1"
SCHEMA_VERSION = "m5.4.1-artifact-integrity-v1"
DEFAULT_OUTPUT = Path("results/milestone_5_4/offline_preparation_v2")
V1_OUTPUT = m54_protocol.DEFAULT_OUTPUT
V1_MANIFEST_SHA256 = "e7838e155086037ea9ee22bff1c9eb10bc369e9e54d581bcefa205bd56c8697c"
V1_SNAPSHOT = m54_protocol.HOLDOUT_SNAPSHOT
V1_SNAPSHOT_MANIFEST = V1_SNAPSHOT.with_suffix(V1_SNAPSHOT.suffix + ".manifest.json")
V1_HOLDOUT_FINGERPRINT = "829d538a88bd34834b3038f5fb1855c6d3313a4540914708b636c51393e930c6"
CORRECTED_SNAPSHOT = Path("data/prospective_m5_4/candidate_holdout_v2.parquet")
EXPECTED_COHORT_COUNTS = {
    COHORT_REPRESENTATIVE: 450,
    COHORT_CALIBRATION: 60,
    COHORT_PILOT: 60,
    COHORT_STRESS: 150,
}
SIMULATION_SEED = 54101
MONTE_CARLO_REPLICATIONS = 10_000
TANGO_COVERAGE_REPLICATIONS = 4_000
PLANNED_RECRUITED = 450
PLANNED_PER_WORKLOAD = 150
PLANNING_UNRESOLVED_RATE = 0.10
PILOT_RECORDS = 60
FEASIBLE_MAXIMUM_REPRESENTATIVE = 1_500
DISCORDANCE_GRID = (0.0025, 0.005, 0.01, 0.02, 0.04, 0.06)
DIRECTIONAL_SHARES = (NEUTRAL_SHARE, ADVERSE_SHARE, 0.0)
ABSOLUTE_DISCORDANCES = (0.02, 0.04, 0.06)
ABSOLUTE_DIFFERENCES = (0.005, 0.0, -0.005, -0.01, -0.015, -0.02, -0.03)
UNRESOLVED_GRID = (0.0, 0.05, 0.10, 0.20, 0.30)
PILOT_RATES = (0.005, 0.01, 0.02, 0.03, 0.05, 0.10)
SUPPORT_TABLE_SIZES = tuple(sorted(set(range(120, 1351, 15)) | {405}))
EXACT_RECRUITED_SEARCH_LIMIT = 3_000
IMPLEMENTATION_PATHS = (
    Path("src/semanticflow/optimizer/m541_statistics.py"),
    Path("src/semanticflow/optimizer/m541_evidence.py"),
    Path("src/semanticflow/optimizer/m541_publication.py"),
    Path("src/semanticflow/optimizer/m541_protocol.py"),
    Path("src/semanticflow/optimizer/m54_independence.py"),
    Path("src/semanticflow/optimizer/m54_sampling.py"),
    Path("src/semanticflow/optimizer/m54_protocol.py"),
    Path("src/semanticflow/optimizer/m533_stability.py"),
    Path("src/semanticflow/optimizer/m53_evidence.py"),
    Path("experiments/milestone_5_4/run_m541_validation.py"),
)
PROTECTED_OUTPUTS = (V1_OUTPUT,)


class M541IntegrityError(RuntimeError):
    """A pinned input or reproduced result does not match."""


# ---------------------------------------------------------------------------
# Configuration, sources, implementation
# ---------------------------------------------------------------------------


def configuration() -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "non_inferiority_margin": NON_INFERIORITY_MARGIN,
        "alpha_one_sided": ALPHA_ONE_SIDED,
        "target_power": TARGET_POWER,
        "simulation_seed": SIMULATION_SEED,
        "monte_carlo_replications": MONTE_CARLO_REPLICATIONS,
        "tango_coverage_replications": TANGO_COVERAGE_REPLICATIONS,
        "planned_recruited": PLANNED_RECRUITED,
        "planning_unresolved_rate": PLANNING_UNRESOLVED_RATE,
        "pilot_records": PILOT_RECORDS,
        "feasible_maximum_representative": FEASIBLE_MAXIMUM_REPRESENTATIVE,
        "discordance_grid": list(DISCORDANCE_GRID),
        "directional_shares": list(DIRECTIONAL_SHARES),
        "absolute_discordances": list(ABSOLUTE_DISCORDANCES),
        "absolute_differences": list(ABSOLUTE_DIFFERENCES),
        "unresolved_grid": list(UNRESOLVED_GRID),
        "pilot_rates": list(PILOT_RATES),
        "support_table_sizes": list(SUPPORT_TABLE_SIZES),
        "near_duplicate_rules": [NEAR_DUPLICATE_HAMMING, NEAR_DUPLICATE_JACCARD],
        "v1_holdout_fingerprint": V1_HOLDOUT_FINGERPRINT,
        "v1_manifest_sha256": V1_MANIFEST_SHA256,
    }


def configuration_fingerprint() -> str:
    return canonical_hash(configuration())


def implementation_hashes() -> dict[str, str]:
    return {path.as_posix(): file_hash(ROOT / path) for path in IMPLEMENTATION_PATHS}


def watched_paths() -> list[Path]:
    return [
        ROOT / V1_OUTPUT,
        ROOT / V1_SNAPSHOT,
        ROOT / V1_SNAPSHOT_MANIFEST,
        *(ROOT / directory for directory in SNAPSHOT_DIRECTORIES),
        *(ROOT / source.raw_path for source in WORKLOAD_SOURCES),
        ROOT / "results/milestone_5_3_2/repeatability_session_01",
        ROOT / "results/milestone_5_3_3/offline_analysis_v2",
        ROOT / "results/milestone_5_3_4/offline_preparation_v3/artifact_integrity_manifest.json",
        ROOT / "results/milestone_5_3_6/provisional_adjudication_v1",
        ROOT / "results/milestone_5_1/final_research_audit",
        ROOT / "results/milestone_5_1/stage_d_live_v3/operators",
        ROOT / "results/milestone_5_1/stage_d_results/query_level_agreement.csv",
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


def _read_csv(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(path.read_text("utf-8"), newline="")))


def _v1_json(relative: str) -> Any:
    return json.loads((ROOT / V1_OUTPUT / relative).read_text("utf-8"))


# ---------------------------------------------------------------------------
# v1 preservation and holdout integrity
# ---------------------------------------------------------------------------


def verify_v1() -> dict[str, Any]:
    manifest_path = ROOT / V1_OUTPUT / "artifact_integrity_manifest.json"
    if file_hash(manifest_path) != V1_MANIFEST_SHA256:
        raise M541IntegrityError("M5.4 v1 artifact manifest differs from its pin")
    result = m54_protocol.verify_artifacts(V1_OUTPUT)
    if result["status"] != "PASS":
        raise M541IntegrityError(f"M5.4 v1 artifacts fail verification: {result}")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    current = {
        path.as_posix(): file_hash(ROOT / path) for path in m54_protocol.IMPLEMENTATION_PATHS
    }
    return {
        "output": V1_OUTPUT.as_posix(),
        "manifest_sha256": V1_MANIFEST_SHA256,
        "verification": result,
        "files": len(manifest["generated_artifact_sha256"]) + 1,
        "modified_by_m541": False,
        "v1_implementation_files_changed_since_v1": sorted(
            path
            for path, digest in manifest["implementation_sha256"].items()
            if current.get(path) != digest
        ),
        "line_endings": _v1_line_endings(),
        "note": (
            "v1 artifacts verify byte-for-byte against their manifest. The M5.4 code was "
            "corrected in M5.4.1, so regenerating v1 with current code is not expected to "
            "reproduce the v1 implementation hashes; v1 is preserved, never regenerated."
        ),
    }


def _v1_line_endings() -> dict[str, Any]:
    paths = [p for p in sorted((ROOT / V1_OUTPUT).rglob("*")) if p.is_file()]
    paths.append(ROOT / V1_SNAPSHOT_MANIFEST)
    crlf = [p.name for p in paths if CRLF in p.read_bytes()]
    return {
        "text_files": len(paths),
        "files_with_crlf": len(crlf),
        "finding": (
            "M5.4 v1 wrote text artifacts in platform text mode, so on Windows they carry CRLF "
            "line endings and their hashes depend on the operating system that generated them. "
            "M5.4.1 writes explicit LF bytes (platform-independent). v1 is preserved as is; "
            "comparisons with v1 normalize line endings and say so."
        )
        if crlf
        else "v1 artifacts use LF line endings",
    }


def load_v1_holdout() -> tuple[list[HoldoutRecord], dict[str, Any]]:
    v1_manifest = json.loads(
        (ROOT / V1_OUTPUT / "artifact_integrity_manifest.json").read_text("utf-8")
    )
    pinned = v1_manifest["external_generated_artifact_sha256"][V1_SNAPSHOT.as_posix()]
    actual = file_hash(ROOT / V1_SNAPSHOT)
    if actual != pinned:
        raise M541IntegrityError("holdout snapshot differs from its pinned SHA-256")
    records = read_holdout_snapshot(ROOT / V1_SNAPSHOT)
    stored = json.loads((ROOT / V1_SNAPSHOT_MANIFEST).read_text("utf-8"))
    recomputed = holdout_snapshot_manifest(records)
    checks = {
        "snapshot_sha256_matches_pin": actual == pinned,
        "snapshot_manifest_matches_recomputed": stored == recomputed,
        "holdout_fingerprint_matches_pin": recomputed["holdout_fingerprint"]
        == V1_HOLDOUT_FINGERPRINT,
        "row_content_fingerprint_matches": stored["row_content_fingerprint"]
        == recomputed["row_content_fingerprint"],
        "rows_in_canonical_order": [r.evaluation_id for r in records]
        == [row["evaluation_id"] for row in snapshot_rows(records)],
    }
    if not all(checks.values()):
        raise M541IntegrityError(f"holdout snapshot integrity failed: {checks}")
    return records, {
        "snapshot": V1_SNAPSHOT.as_posix(),
        "snapshot_sha256": actual,
        "snapshot_manifest_sha256": file_hash(ROOT / V1_SNAPSHOT_MANIFEST),
        "pinned_by": f"{V1_OUTPUT.as_posix()}/artifact_integrity_manifest.json",
        "records": len(records),
        "holdout_fingerprint": recomputed["holdout_fingerprint"],
        "row_content_fingerprint": recomputed["row_content_fingerprint"],
        "checks": checks,
    }


def prior_snapshot_verification(snapshots: Any) -> dict[str, Any]:
    recorded = _v1_json("duplicate_overlap_report.json")["snapshot_files"]
    rows = {}
    for relative, digest in sorted(snapshots.file_sha256.items()):
        manifest_path = ROOT / (relative + ".manifest.json")
        own = None
        if manifest_path.is_file():
            own = json.loads(manifest_path.read_text("utf-8")).get("output_sha256")
        rows[relative] = {
            "sha256": digest,
            "matches_v1_recorded_hash": recorded.get(relative) == digest,
            "matches_own_snapshot_manifest": None if own is None else own == digest,
        }
    passed = set(recorded) == set(rows) and all(
        row["matches_v1_recorded_hash"] and row["matches_own_snapshot_manifest"] is not False
        for row in rows.values()
    )
    if not passed:
        raise M541IntegrityError(f"prior project snapshots differ from their pins: {rows}")
    return {"snapshots": rows, "status": "PASS", "records_indexed": len(snapshots.ids)}


def source_identity_verification(records: Sequence[HoldoutRecord]) -> dict[str, Any]:
    """Resolve every record back to its raw source record and compare text exactly."""

    per_workload = {}
    for source in WORKLOAD_SOURCES:
        digest = verify_raw_source(source)
        selected = [record for record in records if record.workload_id == source.workload_id]
        resolved = raw_texts_by_source_id(source, {r.source_record_id for r in selected})
        matches = sum(resolved.get(r.source_record_id) == r.text for r in selected)
        per_workload[source.workload_id] = {
            "raw_path": source.raw_path.as_posix(),
            "raw_sha256": digest,
            "raw_sha256_matches_pin": digest == source.raw_sha256,
            "records": len(selected),
            "exact_text_matches_raw_source_record": matches,
            "unresolved_source_records": len(selected) - len(resolved),
        }
    passed = all(
        row["records"] == row["exact_text_matches_raw_source_record"]
        for row in per_workload.values()
    )
    if not passed:
        raise M541IntegrityError("holdout text differs from its raw source record")
    return {"per_workload": per_workload, "status": "PASS"}


def sampler_reproduction(
    snapshots: Any, registry: Any, v1_records: Sequence[HoldoutRecord]
) -> tuple[list[HoldoutRecord], dict[str, Any]]:
    """Re-run the corrected sampler and compare membership with v1."""

    v1_accounting = _v1_json("sampling_provenance.json")["per_workload_accounting"]
    records: list[HoldoutRecord] = []
    accounting = {}
    for source in WORKLOAD_SOURCES:
        sample = sample_workload(
            source, snapshots, set(registry.references), quoted=registry.quoted
        )
        records.extend(sample.records)
        before = v1_accounting[source.workload_id]
        after = sample.accounting
        reasons = set(before["exclusion_reasons"]) | set(after["exclusion_reasons"])
        accounting[source.workload_id] = {
            "v1_exclusion_reasons": before["exclusion_reasons"],
            "corrected_exclusion_reasons": after["exclusion_reasons"],
            "exclusion_reason_changes": {
                reason: after["exclusion_reasons"].get(reason, 0)
                - before["exclusion_reasons"].get(reason, 0)
                for reason in sorted(reasons)
                if after["exclusion_reasons"].get(reason, 0)
                != before["exclusion_reasons"].get(reason, 0)
            },
            "v1_ranked_candidates_examined": before["ranked_candidates_examined"],
            "corrected_ranked_candidates_examined": after["ranked_candidates_examined"],
            "cohort_counts": after["cohort_counts"],
        }
    identical = snapshot_rows(records) == snapshot_rows(v1_records)
    jaccard_rejections = sum(
        row["corrected_exclusion_reasons"].get(
            "near_duplicate_within_holdout_word_trigram_jaccard", 0
        )
        for row in accounting.values()
    )
    return records, {
        "corrected_sampler_holdout_fingerprint": holdout_fingerprint(records),
        "v1_holdout_fingerprint": holdout_fingerprint(v1_records),
        "membership_identical": identical,
        "per_workload_accounting": accounting,
        "candidates_newly_rejected_by_within_holdout_jaccard": jaccard_rejections,
        "explanation": (
            "The corrected sampler additionally rejects candidates that are Jaccard near "
            "duplicates of an already eligible record. Every such candidate lay in the "
            "unselected part of the stress/boundary ranking window, so neither the ranked "
            "eligible prefix (representative, calibration, pilot) nor the stress and boundary "
            "picks changed."
            if identical and jaccard_rejections
            else (
                "Membership is identical."
                if identical
                else "Membership changed; a new holdout snapshot version is required."
            )
        ),
    }


def exposure_recheck(records: Sequence[HoldoutRecord], registry: Any) -> dict[str, Any]:
    by_cohort: dict[str, Counter[str]] = defaultdict(Counter)
    exposure: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        assessment = assess_record(
            record.record_id,
            record.text,
            registry,
            provenance_valid=True,
            diagnostic_by_design=record.cohort == COHORT_STRESS,
        )
        by_cohort[record.cohort][assessment.qualification] += 1
        exposure[record.cohort][assessment.exposure] += 1
    expected_ok = all(
        set(by_cohort[c]) == {"QUALIFIED_FOR_INDEPENDENT_EVALUATION"}
        for c in (COHORT_REPRESENTATIVE, COHORT_CALIBRATION, COHORT_PILOT)
    ) and set(by_cohort[COHORT_STRESS]) == {"DIAGNOSTIC_ONLY"}
    if not expected_ok:
        raise M541IntegrityError(f"holdout exposure re-check failed: {dict(by_cohort)}")
    summary = registry_summary(registry)
    return {
        "qualification_by_cohort": {k: dict(v) for k, v in sorted(by_cohort.items())},
        "exposure_by_cohort": {k: dict(v) for k, v in sorted(exposure.items())},
        "known_development_or_evaluation_overlap": 0,
        "scan": {
            "scan_roots": summary["scan_roots"],
            "excluded_self_paths": summary["excluded_self_paths"],
            "files_scanned": summary["files_scanned"],
            "scan_complete": summary["scan_complete"],
            "unreadable_sources": summary["unreadable_sources"],
            "distinct_referenced_record_ids": summary["distinct_referenced_record_ids"],
            "quotation_corpus_files": summary["quotation_corpus_files"],
            "quotation_corpus_fingerprint": summary["quotation_corpus_fingerprint"],
            "reference_registry_fingerprint": canonical_hash(
                sorted(
                    (record_id, sorted(f"{role}|{kind}" for role, kind in values))
                    for record_id, values in registry.references.items()
                )
            ),
        },
        "frozen_scope_rule": (
            "Historical scope = every file under the scan roots and root audit archives, minus "
            "the listed self paths (M5.4/M5.4.1 code, tests, docs, outputs, staging, and "
            "quarantine, which define the holdout rather than expose it). Self paths are "
            "scanned separately for holdout contamination."
        ),
    }


def _self_text_files() -> list[Path]:
    """Text files under the self paths, excluding this generator's own outputs.

    The M5.4.1 output directory (and transient staging/quarantine) is excluded so that a
    regeneration after publication scans the same scope; those artifacts are separately
    tested to contain no holdout text.
    """

    excluded = (
        DEFAULT_OUTPUT.as_posix() + "/",
        *(
            f"{root}/{name}/"
            for root in ("results/milestone_5_4", "data/prospective_m5_4")
            for name in (STAGING_DIRECTORY, QUARANTINE_DIRECTORY)
        ),
    )
    paths = []
    for root in (*SCAN_ROOTS, "data/prospective_m5_4"):
        base = ROOT / root
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            relative = path.relative_to(ROOT).as_posix()
            if (
                path.is_file()
                and path.suffix.lower() in TEXT_SUFFIXES
                and any(relative.startswith(prefix) for prefix in SELF_PATHS)
                and not relative.startswith(excluded)
                and "__pycache__" not in path.parts
            ):
                paths.append(path)
    return paths


CALIBRATION_PACKAGE_PREFIX = "reviewer_calibration_package/reviewer_distribution/"
POST_CALIBRATION_BLINDED_INPUT = (
    "results/milestone_5_4/post_calibration_correctness_diagnostic_v1/"
    "blinded_input_manifest.json"
)


def _quote_windows(records: Sequence[HoldoutRecord]) -> set[str]:
    windows = set()
    for record in records:
        normalized = normalize_text(record.text)
        if len(normalized) >= MIN_QUOTE_CHARACTERS:
            windows.add(" " + " ".join(normalized.split()[:QUOTE_WINDOW_WORDS]) + " ")
    return windows


def _opening_window(text: str) -> str | None:
    normalized = normalize_text(text)
    if len(normalized) < MIN_QUOTE_CHARACTERS:
        return None
    return " " + " ".join(normalized.split()[:QUOTE_WINDOW_WORDS]) + " "


def opening_window_overlaps(records: Sequence[HoldoutRecord]) -> list[dict[str, Any]]:
    """Pairs where one record's 12-word opening (the M5.4 quotation rule) occurs verbatim in
    another record of the same workload. Diagnostic only: not the frozen near-duplicate rule.
    """

    rows = []
    by_workload: dict[str, list[HoldoutRecord]] = defaultdict(list)
    for record in records:
        by_workload[record.workload_id].append(record)
    for workload, values in sorted(by_workload.items()):
        corpora = {r.evaluation_id: " " + normalize_text(r.text) + " " for r in values}
        for record in sorted(values, key=lambda item: item.evaluation_id):
            window = _opening_window(record.text)
            if window is None:
                continue
            for other in sorted(values, key=lambda item: item.evaluation_id):
                if (
                    other.evaluation_id != record.evaluation_id
                    and window in corpora[other.evaluation_id]
                ):
                    rows.append(
                        {
                            "workload_id": workload,
                            "quoted_evaluation_id": record.evaluation_id,
                            "quoted_cohort": record.cohort,
                            "containing_evaluation_id": other.evaluation_id,
                            "containing_cohort": other.cohort,
                        }
                    )
    return rows


def contamination_check(records: Sequence[HoldoutRecord]) -> dict[str, Any]:
    """Self paths must not quote holdout text, except calibration text inside documented
    blinded-input artifacts; record IDs may appear only in result artifacts.

    Calibration texts legitimately reach reviewers and the post-calibration diagnostic runner.
    Where a representative, pilot, or stress record shares its 12-word opening with a calibration
    record (templated messages), an authorized blinded-input artifact necessarily contains that
    opening; this is reported as a cross-cohort template overlap for a human decision rather than
    silently ignored or silently fixed.
    """

    calibration = [r for r in records if r.cohort == COHORT_CALIBRATION]
    calibration_corpus = " ".join(" " + normalize_text(r.text) + " " for r in calibration)
    evaluated = {}
    template_overlap = set()
    for record in records:
        window = _opening_window(record.text)
        if window is None or record.cohort == COHORT_CALIBRATION:
            continue
        evaluated[window] = record.evaluation_id
        if window in calibration_corpus:
            template_overlap.add(record.evaluation_id)
    calibration_windows = {w for r in calibration if (w := _opening_window(r.text))}
    identifiers = {r.record_id for r in records} | {r.evaluation_id for r in records}
    evaluated_files, calibration_files, id_files = [], [], []
    package_files = 0
    files = _self_text_files()
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        data = path.read_text("utf-8", errors="ignore")
        corpus = " " + normalize_text(data) + " "
        in_reviewer_package = CALIBRATION_PACKAGE_PREFIX in relative
        in_documented_blinded_input = (
            in_reviewer_package or relative == POST_CALIBRATION_BLINDED_INPUT
        )
        package_files += in_reviewer_package
        hits = {evaluated[w] for w in evaluated if w in corpus}
        if (hits - template_overlap) or (hits and not in_documented_blinded_input):
            evaluated_files.append(relative)
        if not in_documented_blinded_input and any(
            window in corpus for window in calibration_windows
        ):
            calibration_files.append(relative)
        is_result = relative.startswith(("results/milestone_5_4/", "data/prospective_m5_4/"))
        if not is_result and any(identifier in data for identifier in identifiers):
            id_files.append(relative)
    if evaluated_files or calibration_files or id_files:
        raise M541IntegrityError(
            "holdout contamination in self paths: evaluated-cohort quotes "
            f"{evaluated_files}, calibration quotes outside the package {calibration_files}, "
            f"ids {id_files}"
        )
    overlaps = [
        row
        for row in opening_window_overlaps(records)
        if COHORT_CALIBRATION in {row["quoted_cohort"], row["containing_cohort"]}
        and row["quoted_cohort"] != row["containing_cohort"]
    ]
    affected = sorted(
        {
            row["quoted_evaluation_id"]
            if row["quoted_cohort"] != COHORT_CALIBRATION
            else row["containing_evaluation_id"]
            for row in overlaps
        }
    )
    by_cohort = Counter(
        next(r.cohort for r in records if r.evaluation_id == evaluation) for evaluation in affected
    )
    return {
        "self_path_text_files_scanned": len(files),
        "evaluated_cohort_quote_windows_checked": len(evaluated),
        "calibration_quote_windows_checked": len(calibration_windows),
        "files_quoting_evaluated_text_outside_documented_overlap": 0,
        "files_quoting_calibration_text_outside_reviewer_package": 0,
        "reviewer_calibration_package_files": package_files,
        "files_outside_result_artifacts_naming_holdout_records": 0,
        "cross_cohort_template_overlap": {
            "rule": (
                "M5.4 quotation rule: the first 12 normalized words of one record occur verbatim "
                "in another; not the frozen near-duplicate rule (no pair reaches Jaccard 0.92 "
                "or simhash Hamming <= 3)"
            ),
            "pairs_with_calibration_records": overlaps,
            "evaluated_records_affected": affected,
            "affected_by_cohort": dict(sorted(by_cohort.items())),
            "risk": (
                "Reviewers see the calibration texts before labelling; they would meet the same "
                "templated opening again in these evaluated records."
            ),
            "membership_changed": False,
            "proposed_handling_requires_human_decision": [
                "pre-registered sensitivity analysis excluding the affected records",
                "or replace the overlapping calibration records in a new calibration-package "
                "version before calibration starts (calibration has not started)",
            ],
        },
        "status": "PASS_WITH_DOCUMENTED_CROSS_COHORT_TEMPLATE_OVERLAP" if affected else "PASS",
    }


def action_plan_reproduction(records: Sequence[HoldoutRecord]) -> dict[str, Any]:
    universe, plan = m54_protocol.build_action_plan(
        records, (COHORT_REPRESENTATIVE, COHORT_STRESS), experiment_id=m54_protocol.EXPERIMENT_ID
    )
    pilot_universe, pilot_plan = m54_protocol.build_action_plan(
        records, (COHORT_PILOT,), experiment_id=m54_protocol.EXPERIMENT_ID + "-exploratory-pilot"
    )
    recorded = _v1_json("draft_action_universe.json")
    v1_plan = (ROOT / V1_OUTPUT / "physical_action_plan.csv").read_bytes()
    v1_pilot = (ROOT / V1_OUTPUT / "exploratory_pilot_action_plan.csv").read_bytes()
    checks = {
        "confirmatory_plan_identical_after_line_ending_normalization": csv_bytes(plan)
        == v1_plan.replace(CRLF, LF),
        "pilot_plan_identical_after_line_ending_normalization": csv_bytes(pilot_plan)
        == v1_pilot.replace(CRLF, LF),
        "confirmatory_universe_fingerprint_identical": universe.universe_fingerprint
        == recorded["confirmatory_and_diagnostic"]["universe_fingerprint"],
        "pilot_universe_fingerprint_identical": pilot_universe.universe_fingerprint
        == recorded["exploratory_pilot"]["universe_fingerprint"],
        "confirmatory_actions": len(plan) == 2200,
        "pilot_actions": len(pilot_plan) == 220,
        "plan_cohorts_are_representative_and_stress_only": {row["cohort"] for row in plan}
        == {COHORT_REPRESENTATIVE, COHORT_STRESS},
        "pilot_plan_cohort_is_pilot_only": {row["cohort"] for row in pilot_plan} == {COHORT_PILOT},
        "calibration_never_executed": not any(
            row["cohort"] == COHORT_CALIBRATION for row in [*plan, *pilot_plan]
        ),
        "unique_action_ids": len({row["action_id"] for row in [*plan, *pilot_plan]})
        == len(plan) + len(pilot_plan),
        "all_actions_not_authorized": {row["authorization_status"] for row in [*plan, *pilot_plan]}
        == {"NOT_AUTHORIZED"},
    }
    if not all(checks.values()):
        raise M541IntegrityError(f"action plan reproduction failed: {checks}")
    return {
        "checks": checks,
        "v1_plan_line_endings": "CRLF" if CRLF in v1_plan else "LF",
        "confirmatory_universe_fingerprint": universe.universe_fingerprint,
        "pilot_universe_fingerprint": pilot_universe.universe_fingerprint,
        "status": "PASS",
    }


def cohort_composition(records: Sequence[HoldoutRecord]) -> dict[str, Any]:
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        table[record.cohort][record.workload_id] += 1
    counts = dict(sorted(Counter(record.cohort for record in records).items()))
    if counts != dict(sorted(EXPECTED_COHORT_COUNTS.items())):
        raise M541IntegrityError(f"cohort composition differs: {counts}")
    return {
        "records": len(records),
        "by_cohort": counts,
        "by_cohort_and_workload": {k: dict(sorted(v.items())) for k, v in sorted(table.items())},
        "cohort_roles": {
            COHORT_REPRESENTATIVE: "confirmatory; the only cohort for the primary hypothesis",
            COHORT_CALIBRATION: "reviewer calibration only; never executed or evaluated",
            COHORT_PILOT: "exploratory only; never pooled into the confirmatory analysis",
            COHORT_STRESS: "diagnostic only; analysed separately; never pooled",
        },
        "representativeness": (
            "Workload-stratified (150 representative records per workload), uniform within "
            "workload; not weighted to real-world traffic frequencies."
        ),
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _share_label(share: float) -> str:
    return {
        NEUTRAL_SHARE: "neutral_1_to_1",
        ADVERSE_SHARE: "adverse_1_to_3",
        0.0: "worst_case_all_adverse",
    }.get(share, f"policy_share_{share}")


def _scenarios(anchors: Mapping[str, float]) -> list[dict[str, Any]]:
    scenarios = []
    seen = set()
    discordances = sorted({*DISCORDANCE_GRID, *(round(v, 6) for v in anchors.values())})
    for discordance in discordances:
        anchor = next((k for k, v in anchors.items() if round(v, 6) == discordance), "")
        for share in DIRECTIONAL_SHARES:
            difference = round(discordance * (2 * share - 1), 10)
            key = (discordance, difference)
            if key in seen:
                continue
            seen.add(key)
            scenarios.append(
                {
                    "family": "relative_direction",
                    "discordance": discordance,
                    "difference": difference,
                    "direction": _share_label(share),
                    "evidence_anchor": anchor,
                }
            )
    for discordance in ABSOLUTE_DISCORDANCES:
        for difference in ABSOLUTE_DIFFERENCES:
            key = (discordance, round(difference, 10))
            if abs(difference) > discordance + 1e-12 or key in seen:
                continue
            seen.add(key)
            scenarios.append(
                {
                    "family": "absolute_difference",
                    "discordance": discordance,
                    "difference": difference,
                    "direction": "policy_better"
                    if difference > 0
                    else ("no_difference" if difference == 0 else "policy_worse"),
                    "evidence_anchor": "",
                }
            )
    for scenario in scenarios:
        difference = scenario["difference"]
        scenario["scenario_id"] = f"D{scenario['discordance']:.6f}_delta{difference:+.6f}"
        scenario["hypothesis"] = (
            "NON_INFERIORITY_NULL"
            if difference <= -NON_INFERIORITY_MARGIN + 1e-12
            else "ALTERNATIVE_NON_INFERIOR"
        )
        scenario["true_difference_class"] = (
            "inferior_beyond_margin"
            if difference < -NON_INFERIORITY_MARGIN - 1e-12
            else "at_margin_boundary"
            if difference <= -NON_INFERIORITY_MARGIN + 1e-12
            else "close_to_margin"
            if difference <= -0.75 * NON_INFERIORITY_MARGIN + 1e-12
            else "small_genuine_non_inferiority"
            if difference < 0
            else "zero_difference"
            if difference == 0
            else "policy_better"
        )
        scenario["discordance_level"] = (
            "low"
            if scenario["discordance"] <= 0.005
            else "moderate"
            if scenario["discordance"] <= 0.02
            else "high"
        )
    return scenarios


def power_analysis(
    planning: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict]:
    validation = validate_tango_implementation(
        coverage_replications=TANGO_COVERAGE_REPLICATIONS, seed=SIMULATION_SEED
    )
    if not validation["all_passed"]:
        raise M541IntegrityError("Tango implementation failed validation; analysis blocked")
    n_sd = planning["stage_d_primary_records"]
    x_sd = planning["stage_d_primary_discordant"]
    anchors = {
        "stage_d_cost_risk_aware_point_estimate": x_sd / n_sd,
        "stage_d_cost_risk_aware_exact_97_5_upper": clopper_pearson_upper(x_sd, n_sd, 0.975),
    }
    scenarios = _scenarios(anchors)
    functions: dict[str, PowerFunction] = {}
    rows = []
    for scenario in scenarios:
        function = PowerFunction(
            PairedScenario.from_discordance(scenario["discordance"], scenario["difference"])
        )
        functions[scenario["scenario_id"]] = function
        null = scenario["hypothesis"] == "NON_INFERIORITY_NULL"
        effective_needed = None if null else required_effective_records(function)
        for unresolved in UNRESOLVED_GRID:
            planned_effective = math.floor(PLANNED_RECRUITED * (1 - unresolved))
            probability = function.recruited(PLANNED_RECRUITED, unresolved)
            if null or effective_needed is None:
                recruited_needed, method = None, "not_applicable" if null else "exceeds_search_cap"
            elif effective_needed <= EXACT_RECRUITED_SEARCH_LIMIT:
                recruited_needed = required_recruited_records(
                    function, unresolved, effective_needed
                )
                method = "exact_binomial_unresolved_loss"
            else:
                recruited_needed = math.ceil(effective_needed / (1 - unresolved))
                method = "expected_loss_approximation_beyond_3000"
            rows.append(
                {
                    **{k: v for k, v in scenario.items() if k != "scenario_id"},
                    "scenario_id": scenario["scenario_id"],
                    "p_policy_correct_reference_incorrect": function.scenario.p10,
                    "p_policy_incorrect_reference_correct": function.scenario.p01,
                    "unresolved_rate": unresolved,
                    "planned_recruited": PLANNED_RECRUITED,
                    "planned_effective_floor": planned_effective,
                    "exact_probability_declared_planned_recruited": probability,
                    "exact_probability_declared_fixed_effective": function(planned_effective),
                    "quantity": "type_i_error" if null else "power",
                    "planned_design_meets_target_power": (not null) and probability >= TARGET_POWER,
                    "required_effective_records": effective_needed,
                    "required_recruited_records": recruited_needed,
                    "required_recruited_method": method,
                    "v1_normal_approximation_records": normal_approximation_records(
                        scenario["discordance"]
                    )
                    if scenario["difference"] == 0
                    else "",
                }
            )
    # Monte Carlo: pooled homogeneous scenarios at the planned design, checked against exact.
    simulations = []
    for scenario in scenarios:
        result = simulate_noninferiority(
            [
                Stratum(
                    "pooled",
                    PLANNED_RECRUITED,
                    PLANNING_UNRESOLVED_RATE,
                    functions[scenario["scenario_id"]].scenario,
                )
            ],
            replications=MONTE_CARLO_REPLICATIONS,
            seed=SIMULATION_SEED,
            scenario_id=f"pooled|{scenario['scenario_id']}|u{PLANNING_UNRESOLVED_RATE}",
        )
        exact = functions[scenario["scenario_id"]].recruited(
            PLANNED_RECRUITED, PLANNING_UNRESOLVED_RATE
        )
        simulations.append(_with_exact(result, scenario, exact, PLANNING_UNRESOLVED_RATE))
    sensitivity_ids = [
        s
        for s in scenarios
        if (s["discordance"] == 0.01 and s["direction"] == "neutral_1_to_1")
        or (
            s["evidence_anchor"] == "stage_d_cost_risk_aware_exact_97_5_upper"
            and s["direction"] == "adverse_1_to_3"
        )
    ]
    unresolved_sensitivity = []
    for scenario in sensitivity_ids:
        for unresolved in UNRESOLVED_GRID:
            result = simulate_noninferiority(
                [
                    Stratum(
                        "pooled",
                        PLANNED_RECRUITED,
                        unresolved,
                        functions[scenario["scenario_id"]].scenario,
                    )
                ],
                replications=MONTE_CARLO_REPLICATIONS,
                seed=SIMULATION_SEED,
                scenario_id=f"unresolved|{scenario['scenario_id']}|u{unresolved}",
            )
            exact = functions[scenario["scenario_id"]].recruited(PLANNED_RECRUITED, unresolved)
            unresolved_sensitivity.append(_with_exact(result, scenario, exact, unresolved))
    stratified = stratified_simulations(planning)
    deviations = [
        row["standardized_deviation_from_exact"]
        for row in [*simulations, *unresolved_sensitivity]
        if row["standardized_deviation_from_exact"] is not None
    ]
    table = supported_discordance_table(SUPPORT_TABLE_SIZES)
    planned_effective = math.floor(PLANNED_RECRUITED * (1 - PLANNING_UNRESOLVED_RATE))
    supported = {
        _share_label(share): {
            "fixed_effective_405": lookup_supported(table, planned_effective, share),
            "binomial_unresolved_loss_450_recruited": maximum_supported_discordance(
                0,
                policy_share=share,
                recruited=PLANNED_RECRUITED,
                unresolved_rate=PLANNING_UNRESOLVED_RATE,
            ),
        }
        for share in DIRECTIONAL_SHARES
    }
    supported_by_unresolved = {
        str(unresolved): {
            _share_label(share): maximum_supported_discordance(
                math.floor(PLANNED_RECRUITED * (1 - unresolved)), policy_share=share
            )
            for share in (NEUTRAL_SHARE, ADVERSE_SHARE)
        }
        for unresolved in UNRESOLVED_GRID
    }
    workload_specific = workload_specific_power(planning)
    v1 = _v1_json("sample_size_assessment.json")

    def find(discordance: float, difference: float, unresolved: float) -> Mapping[str, Any]:
        return next(
            row
            for row in rows
            if abs(row["discordance"] - discordance) < 1e-9
            and abs(row["difference"] - difference) < 1e-9
            and row["unresolved_rate"] == unresolved
        )

    upper = round(anchors["stage_d_cost_risk_aware_exact_97_5_upper"], 6)
    point = round(anchors["stage_d_cost_risk_aware_point_estimate"], 6)
    key_cases = {
        "v1_planning_value_2pct_no_difference": find(0.02, 0.0, PLANNING_UNRESOLVED_RATE),
        "stage_d_point_no_difference": find(point, 0.0, PLANNING_UNRESOLVED_RATE),
        "stage_d_upper_no_difference": find(upper, 0.0, PLANNING_UNRESOLVED_RATE),
        "stage_d_upper_adverse_1_to_3": find(
            upper, round(upper * (2 * ADVERSE_SHARE - 1), 10), PLANNING_UNRESOLVED_RATE
        ),
        "stage_d_upper_worst_case": find(upper, -upper, PLANNING_UNRESOLVED_RATE),
        "one_percent_no_difference": find(0.01, 0.0, PLANNING_UNRESOLVED_RATE),
        "one_percent_adverse_1_to_3": find(0.01, -0.005, PLANNING_UNRESOLVED_RATE),
    }
    nulls = [row for row in rows if row["hypothesis"] == "NON_INFERIORITY_NULL"]
    boundary = [row for row in nulls if row["true_difference_class"] == "at_margin_boundary"]
    status = "CONFIRMATORY_SAMPLE_SIZE_NOT_YET_VALIDATED"
    analysis = {
        "schema_version": "m5.4.1-paired-noninferiority-power-v1",
        "status": status,
        "status_reasons": [
            "No validated human-grounded correctness disagreement exists for the primary "
            "policy (0 approved gold records; provisional labels on 16 diagnostically "
            "selected records only).",
            "The only representative decision-discordance evidence (M5.1 Stage D) is "
            "historical, exposed, single-execution, and older than the planned study.",
            "The direction of correctness differences is not identified by any validated "
            "evidence; power depends strongly on it.",
            "The exploratory pilot has not been executed, and 60 records cannot bound "
            "discordance tightly enough to confirm adequacy (see pilot artifacts).",
        ],
        "primary_hypothesis_unchanged": (
            "cost_risk_aware non-inferior to always_separate in record-level query correctness "
            "(margin 0.02, one-sided alpha 0.025) AND lower mean cost per record"
        ),
        "inferential_procedure": {
            "test": "one-sided Tango score test at delta0 = -0.02 (equivalently the lower "
            "limit of the two-sided 95% Tango score interval > -0.02)",
            "alpha_one_sided": ALPHA_ONE_SIDED,
            "target_power": TARGET_POWER,
            "unit": "independent record",
            "unresolved_labels": "excluded from the paired analysis (protocol); each recruited "
            "record is independently unresolved with probability u",
            "abstentions": "count as incorrect (the primary policy never abstains under "
            "trust_verified_separate)",
            "validation": validation,
        },
        "planning_evidence": {
            "original_m54_batch_vs_separate": {
                "records": 1200,
                "discordant": planning["stage_d_batch_discordant"],
                "role": "baseline only; does not bound the selective policy",
            },
            "primary_policy_vs_separate_stage_d_replay": {
                "records": n_sd,
                "discordant": x_sd,
                "anchors": anchors,
                "per_workload": planning["stage_d_primary_per_workload"],
            },
            "validated_correctness_evidence": False,
            "structural_bound": (
                "Correctness discordance <= decision discordance on shared observations; the "
                "direction is varied in every scenario."
            ),
        },
        "exact_method": (
            "Paired counts b (policy-only correct) and c (reference-only correct) are "
            "enumerated exactly: b ~ Bin(n, p10), c | b ~ Bin(n - b, p01 / (1 - p10)); for each "
            "b the largest c that still declares non-inferiority is found from the monotone "
            "score. Unresolved loss: n ~ Bin(recruited, 1 - u). Truncated mass < 1e-12."
        ),
        "simulation_method": {
            "algorithm": (
                "Each recruited record draws one Mersenne Twister uniform U: U < u unresolved "
                "(excluded); otherwise policy-only-correct, reference-only-correct, or "
                "concordant by the scenario cell probabilities. Strata are pooled and the "
                "one-sided Tango test is applied per replicate."
            ),
            "seed": SIMULATION_SEED,
            "stream_per_scenario": "sha256('<seed>|<scenario id>')[:16] as integer",
            "replications_per_scenario": MONTE_CARLO_REPLICATIONS,
            "monte_carlo_standard_error_bound": 0.5 / math.sqrt(MONTE_CARLO_REPLICATIONS),
            "agreement_with_exact": {
                "comparisons": len(deviations),
                "maximum_absolute_standardized_deviation": max(map(abs, deviations)),
                "beyond_3_standard_errors": sum(abs(d) > 3 for d in deviations),
                "beyond_4_standard_errors": sum(abs(d) > 4 for d in deviations),
            },
        },
        "type_i_error": {
            "maximum_exact_at_margin_boundary_planned_design": max(
                row["exact_probability_declared_planned_recruited"] for row in boundary
            ),
            "maximum_exact_any_null_scenario": max(
                row["exact_probability_declared_planned_recruited"] for row in nulls
            ),
            "nominal": ALPHA_ONE_SIDED,
        },
        "pooled_simulations_planned_design": simulations,
        "unresolved_label_sensitivity": unresolved_sensitivity,
        "workload_stratified_simulations": stratified,
        "workload_specific_exact_power": workload_specific,
        "maximum_supported_discordance_planned_design": supported,
        "maximum_supported_discordance_by_unresolved_rate": supported_by_unresolved,
        "key_cases": {
            key: {
                field: row[field]
                for field in (
                    "discordance",
                    "difference",
                    "unresolved_rate",
                    "exact_probability_declared_planned_recruited",
                    "required_effective_records",
                    "required_recruited_records",
                )
            }
            for key, row in key_cases.items()
        },
        "v1_comparison": {
            "v1_records_required_normal_approximation": v1["records_required_at_planning_values"],
            "v1_claimed_design_sufficient": v1["design_sufficient_at_planning_values"],
            "v1_maximum_discordance_supported": v1["maximum_discordance_supported_by_design"],
            "exact_tango_effective_records_required_same_assumptions": key_cases[
                "v1_planning_value_2pct_no_difference"
            ]["required_effective_records"],
            "exact_tango_power_of_planned_design_same_assumptions": key_cases[
                "v1_planning_value_2pct_no_difference"
            ]["exact_probability_declared_planned_recruited"],
            "exact_maximum_discordance_supported_no_difference": supported["neutral_1_to_1"][
                "binomial_unresolved_loss_450_recruited"
            ],
            "finding": (
                "The v1 normal approximation overstated the design: at 2% discordance with no "
                "true difference the Tango test has "
                f"{key_cases['v1_planning_value_2pct_no_difference']['exact_probability_declared_planned_recruited']:.3f}"  # noqa: E501
                " power with 450 recruited, not 0.80, and the design supports at most "
                f"{supported['neutral_1_to_1']['binomial_unresolved_loss_450_recruited']:.4f} "
                f"discordance (v1 stated {v1['maximum_discordance_supported_by_design']:.4f})."
            ),
        },
        "is_450_sufficient": sufficiency(supported, key_cases, anchors),
        "recommended_sample_size_range": {
            "if_pilot_bounds_discordance_below_planned_support": PLANNED_RECRUITED,
            "if_discordance_2pct_no_difference": key_cases["v1_planning_value_2pct_no_difference"][
                "required_recruited_records"
            ],
            "if_discordance_1pct_adverse_1_to_3": key_cases["one_percent_adverse_1_to_3"][
                "required_recruited_records"
            ],
            "if_stage_d_upper_bound_worst_case_direction": key_cases["stage_d_upper_worst_case"][
                "required_recruited_records"
            ],
            "note": (
                "Recruited records at 10% unresolved labels. The final size must be chosen by a "
                "recorded human decision from pilot evidence, never from confirmatory "
                "representative labels."
            ),
        },
        "normal_approximation_role": (
            "m54_protocol.paired_noninferiority_n is retained only as a labelled approximation "
            "for comparison with v1; every conclusion here uses the exact Tango calculation."
        ),
        "supported_discordance_table": table,
    }
    return analysis, rows, table


def sufficiency(
    supported: Mapping[str, Mapping[str, float]],
    cases: Mapping[str, Mapping[str, Any]],
    anchors: Mapping[str, float],
) -> dict[str, Any]:
    """Conditions (computed, not asserted) under which 450 recruited records suffice."""

    limits = {
        label: values["binomial_unresolved_loss_450_recruited"]
        for label, values in supported.items()
    }
    upper = anchors["stage_d_cost_risk_aware_exact_97_5_upper"]
    point = anchors["stage_d_cost_risk_aware_point_estimate"]

    def power(key: str) -> float:
        return float(cases[key]["exact_probability_declared_planned_recruited"])

    return {
        "answer": "CONDITIONAL_NOT_ESTABLISHED",
        "supported_discordance_at_10pct_unresolved": limits,
        "sufficient_if": [
            f"true discordance <= {limits['neutral_1_to_1']:.4f} with no true difference",
            f"true discordance <= {limits['adverse_1_to_3']:.4f} if discordant records favour "
            "always-separate 3:1",
            f"true discordance <= {limits['worst_case_all_adverse']:.4f} if every discordant "
            "record favours always-separate",
        ],
        "stage_d_anchor_assessment": {
            "point_estimate": point,
            "exact_97_5_upper": upper,
            "point_within_each_limit": {k: point <= v for k, v in limits.items()},
            "upper_within_each_limit": {k: upper <= v for k, v in limits.items()},
            "power_at_upper_no_difference": power("stage_d_upper_no_difference"),
            "power_at_upper_adverse_1_to_3": power("stage_d_upper_adverse_1_to_3"),
            "power_at_upper_worst_case": power("stage_d_upper_worst_case"),
        },
        "insufficient_examples": {
            "v1_planning_value_2pct_no_difference_power": power(
                "v1_planning_value_2pct_no_difference"
            ),
            "one_percent_adverse_1_to_3_power": power("one_percent_adverse_1_to_3"),
            "one_percent_no_difference_power": power("one_percent_no_difference"),
        },
        "caveat": (
            "Stage D is historical evidence on exposed records; adequacy holds only if the "
            "prospective discordance is confirmed by a pilot able to bound it."
        ),
    }


def _with_exact(
    result: Mapping[str, Any], scenario: Mapping[str, Any], exact: float, unresolved: float
) -> dict[str, Any]:
    se = math.sqrt(exact * (1 - exact) / result["replications"])
    deviation = (result["probability_declared"] - exact) / se if se > 0 else None
    return {
        **result,
        "discordance": scenario["discordance"],
        "difference": scenario["difference"],
        "direction": scenario["direction"],
        "hypothesis": scenario["hypothesis"],
        "unresolved_rate": unresolved,
        "recruited": PLANNED_RECRUITED,
        "exact_probability_declared": exact,
        "standardized_deviation_from_exact": deviation,
    }


def _allow_probability(characteristics: Mapping[str, Any], rate: float) -> float:
    return next(
        row["probability_current_rule_allows_current_size"]
        for row in characteristics["scenarios"]
        if abs(row["true_discordance"] - rate) < 1e-12
    )


def stratified_simulations(planning: Mapping[str, Any]) -> list[dict[str, Any]]:
    workloads = [source.workload_id for source in WORKLOAD_SOURCES]
    per_workload = planning["stage_d_primary_per_workload"]

    def neutral(d: float) -> PairedScenario:
        return PairedScenario.from_discordance(d, 0.0)

    designs: dict[str, list[Stratum]] = {
        "homogeneous_1pct_neutral": [
            Stratum(w, PLANNED_PER_WORKLOAD, PLANNING_UNRESOLVED_RATE, neutral(0.01))
            for w in workloads
        ],
    }
    for target in workloads:
        designs[f"concentrated_3pct_in_{target}_neutral"] = [
            Stratum(
                w,
                PLANNED_PER_WORKLOAD,
                PLANNING_UNRESOLVED_RATE,
                neutral(0.03 if w == target else 0.0),
            )
            for w in workloads
        ]
        designs[f"direction_all_adverse_in_{target}_1pct"] = [
            Stratum(
                w,
                PLANNED_PER_WORKLOAD,
                PLANNING_UNRESOLVED_RATE,
                PairedScenario.from_discordance(0.01, -0.01 if w == target else 0.0),
            )
            for w in workloads
        ]
    designs["unresolved_heterogeneous_25_5_5_1pct_neutral"] = [
        Stratum(w, PLANNED_PER_WORKLOAD, u, neutral(0.01))
        for w, u in zip(workloads, (0.25, 0.05, 0.05), strict=True)
    ]
    designs["stage_d_workload_upper_bounds_adverse_1_to_3"] = [
        Stratum(
            w,
            PLANNED_PER_WORKLOAD,
            PLANNING_UNRESOLVED_RATE,
            PairedScenario.from_discordance(
                upper := clopper_pearson_upper(per_workload[w][1], per_workload[w][0], 0.975),
                upper * (2 * ADVERSE_SHARE - 1),
            ),
        )
        for w in workloads
    ]
    output = []
    for name, strata in designs.items():
        result = simulate_noninferiority(
            strata,
            replications=MONTE_CARLO_REPLICATIONS,
            seed=SIMULATION_SEED,
            scenario_id=f"stratified|{name}",
        )
        output.append(
            {
                **result,
                "design": name,
                "analysis": "pooled one-sided Tango test over all workloads (primary analysis)",
                "strata": [
                    {
                        "workload_id": s.label,
                        "recruited": s.recruited,
                        "unresolved_rate": s.unresolved_rate,
                        "p_policy_correct_reference_incorrect": s.scenario.p10,
                        "p_policy_incorrect_reference_correct": s.scenario.p01,
                    }
                    for s in strata
                ],
            }
        )
    return output


def workload_specific_power(planning: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for source in WORKLOAD_SOURCES:
        n, x = planning["stage_d_primary_per_workload"][source.workload_id]
        anchor = clopper_pearson_upper(x, n, 0.975)
        for discordance, label in [
            *((d, "grid") for d in (0.0025, 0.005, 0.01, 0.02)),
            (anchor, "stage_d_workload_exact_97_5_upper"),
        ]:
            for share in (NEUTRAL_SHARE, ADVERSE_SHARE):
                function = PowerFunction(
                    PairedScenario.from_discordance(discordance, discordance * (2 * share - 1))
                )
                rows.append(
                    {
                        "workload_id": source.workload_id,
                        "recruited": PLANNED_PER_WORKLOAD,
                        "unresolved_rate": PLANNING_UNRESOLVED_RATE,
                        "discordance": discordance,
                        "discordance_source": label,
                        "direction": _share_label(share),
                        "exact_power_workload_specific_test": function.recruited(
                            PLANNED_PER_WORKLOAD, PLANNING_UNRESOLVED_RATE
                        ),
                        "role": "secondary and descriptive; not powered by design",
                    }
                )
    return rows


def pilot_artifacts(
    table: Mapping[str, Mapping[str, float]], planning: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    v1 = _v1_json("sample_size_assessment.json")
    threshold = float(v1["maximum_discordance_supported_by_design"])
    config = PilotGateConfig(
        supported_table=table,
        planned_recruited=PLANNED_RECRUITED,
        planning_unresolved_rate=PLANNING_UNRESOLVED_RATE,
        feasible_maximum_recruited=FEASIBLE_MAXIMUM_REPRESENTATIVE,
    )
    planned_effective = math.floor(PLANNED_RECRUITED * (1 - PLANNING_UNRESOLVED_RATE))
    planned_supported = lookup_supported(table, planned_effective, NEUTRAL_SHARE)
    planned_adverse = lookup_supported(table, planned_effective, ADVERSE_SHARE)

    def gate_for(records: int):
        def gate(x: int, per: Mapping[str, tuple[int, int]]) -> str:
            return evaluate_pilot_gate(PilotObservation(records, records, x, per), config)[
                "outcome"
            ]

        return gate

    stage_point = planning["stage_d_primary_discordant"] / planning["stage_d_primary_records"]
    sizes = {
        f"{rate:.5f}": {
            "neutral": pilot_size_for_proceed(rate, planned_supported),
            "adverse_1_to_3": pilot_size_for_proceed(rate, planned_adverse),
        }
        for rate in (stage_point, 0.0025, 0.005)
    }
    recommended = sizes[f"{stage_point:.5f}"]["neutral"]
    recommended = None if recommended is None else int(math.ceil(recommended / 3) * 3)
    current = pilot_operating_characteristics(
        PILOT_RECORDS,
        PILOT_RATES,
        workloads=len(WORKLOAD_SOURCES),
        current_rule_threshold=threshold,
        planned_supported=planned_supported,
        gate=gate_for(PILOT_RECORDS),
    )
    alternative = (
        pilot_operating_characteristics(
            recommended,
            PILOT_RATES,
            workloads=len(WORKLOAD_SOURCES),
            current_rule_threshold=threshold,
            planned_supported=planned_supported,
            gate=gate_for(recommended),
        )
        if recommended
        else None
    )
    proceed_possible_at_60 = any(
        row["revised_gate_outcome_probabilities"]["PROCEED_TO_DESIGN_REVIEW"] > 0
        for row in current["scenarios"]
    )
    characteristics = {
        "schema_version": "m5.4.1-pilot-operating-characteristics-v1",
        "quantity": (
            "record-level decision discordance of cost_risk_aware versus always_separate on the "
            "same observed actions (needs no human labels)"
        ),
        "repeated_observations": (
            "one execution per pilot record; the record is the unit. Any repetition "
            "sub-study is reported separately and never counted as additional records."
        ),
        "planned_design_supported_discordance": {
            "neutral_1_to_1": planned_supported,
            "adverse_1_to_3": planned_adverse,
        },
        "current_60_record_pilot": current,
        "current_rule_assessment": (
            f"With {PILOT_RECORDS} records the v1 rule {current['current_rule']}. Zero or one "
            "discordant record leaves exact one-sided 95% upper bounds of "
            f"{clopper_pearson_upper(0, PILOT_RECORDS, 0.95):.4f} and "
            f"{clopper_pearson_upper(1, PILOT_RECORDS, 0.95):.4f}, above the "
            f"{planned_supported:.4f} the planned cohort supports, so allowing the current size "
            "on such counts is not justified. At a true 2% discordance (inadequate design) it "
            "still allows the current size with probability "
            f"{_allow_probability(current, 0.02):.3f}."
        ),
        "sixty_records_can_reach_proceed": proceed_possible_at_60,
        "pilot_size_for_80pct_probability_of_proceed": sizes,
        "recommended_separately_sampled_pilot_records": recommended,
        "recommended_pilot_operating_characteristics": alternative,
        "conservative_alternative_without_larger_pilot": {
            "assumed_discordance": clopper_pearson_upper(0, PILOT_RECORDS, 0.95),
            "basis": "upper bound a zero-event 60-record pilot can certify",
            "required_effective_records_no_difference": required_effective_records(
                PowerFunction(
                    PairedScenario.from_discordance(
                        clopper_pearson_upper(0, PILOT_RECORDS, 0.95), 0.0
                    )
                )
            ),
        },
        "workload_stratification": (
            f"{current['records_per_workload']} records per workload; a zero-event workload "
            "has an exact one-sided 95% upper bound of "
            f"{current['per_workload_zero_event_upper_95']:.4f}, so workload-level adequacy "
            "cannot be shown by the pilot; workload lower bounds only detect clear excess."
        ),
    }
    examples = {}
    for x, per in (
        (0, (0, 0, 0)),
        (1, (1, 0, 0)),
        (2, (1, 1, 0)),
        (2, (2, 0, 0)),
        (3, (1, 1, 1)),
        (5, (2, 2, 1)),
    ):
        names = [source.workload_id for source in WORKLOAD_SOURCES]
        observation = PilotObservation(
            PILOT_RECORDS,
            PILOT_RECORDS,
            x,
            {name: (PILOT_RECORDS // 3, count) for name, count in zip(names, per, strict=True)},
        )
        examples[f"{x}_discordant_split_{'-'.join(map(str, per))}"] = evaluate_pilot_gate(
            observation, config
        )
    rule = {
        "schema_version": "m5.4.1-pilot-decision-rule-v1",
        "status": "PROPOSED_PRE_REGISTERED_DRAFT_REQUIRES_HUMAN_APPROVAL",
        "replaces": f"v1 point-estimate rule (expand if observed discordance > {threshold:.4f})",
        "outcomes": {
            "PROCEED_TO_DESIGN_REVIEW": "the exact one-sided 95% upper bound of discordance is "
            "within what the planned cohort supports; the design goes to human review (this "
            "never authorizes execution or declares adequate power)",
            "MORE_PILOT_EVIDENCE_REQUIRED": "the bound straddles the planned support, or "
            "counterfactual evidence is incomplete; collect a separately sampled pilot",
            "REPRESENTATIVE_SAMPLE_EXPANSION_REQUIRED": "the lower bound (pooled or any "
            "workload) exceeds the planned support but a feasible cohort may suffice; a new "
            "holdout version and a recorded human decision are required",
            "STATISTICAL_DESIGN_NOT_SUPPORTED": "the lower bound exceeds what the feasible "
            "maximum cohort supports, or label resolution is too low",
        },
        "inputs_considered": [
            "observed cost_risk_aware versus always_separate record-level decision discordance",
            "exact one-sided 95% Clopper-Pearson bounds around it",
            "directional correctness evidence where pilot labels exist (may only make the "
            "assumption more conservative: adverse evidence switches to a 1:3 split)",
            "observed unresolved-label rate (its upper bound replaces the 10% planning value "
            "when larger)",
            "workload-level lower bounds",
            "effective sample size floor(recruited x (1 - unresolved))",
            "the exact Tango power table (supported_discordance_table)",
        ],
        "parameters": {
            "confidence_one_sided": config.confidence,
            "planned_recruited": config.planned_recruited,
            "planning_unresolved_rate": config.planning_unresolved_rate,
            "feasible_maximum_recruited_assumption": config.feasible_maximum_recruited,
            "minimum_complete_fraction": config.minimum_complete_fraction,
            "maximum_unresolved_rate": config.maximum_unresolved_rate,
            "target_power": TARGET_POWER,
        },
        "constraints": [
            "The gate never authorizes live execution and never declares the study powered.",
            "Pilot records are never pooled into the confirmatory dataset.",
            "The gate must not use confirmatory (representative) labels or outcomes; the "
            "implementation refuses such inputs.",
            "The gate decision and any size change are recorded (hash-chained human decision) "
            "before any confirmatory representative outcome is analysed.",
            "No automatic sample increase: expansion is a recommendation for a human decision "
            "and requires a new, separately sampled holdout version.",
        ],
        "sixty_record_pilot_limitation": (
            f"A {PILOT_RECORDS}-record pilot "
            + ("can" if characteristics["sixty_records_can_reach_proceed"] else "cannot")
            + " reach PROCEED_TO_DESIGN_REVIEW (zero events give an upper bound of "
            f"{clopper_pearson_upper(0, PILOT_RECORDS, 0.95):.4f}). Either run a separately "
            f"sampled pilot of about {recommended} records, or choose a conservative "
            "confirmatory size."
        ),
        "supported_discordance_table": table,
        "example_evaluations_60_records": examples,
        "outcome_names": list(GATE_OUTCOMES),
    }
    return characteristics, rule


# ---------------------------------------------------------------------------
# Protocol, readiness, safety
# ---------------------------------------------------------------------------


def revised_protocol(
    analysis: Mapping[str, Any], rule: Mapping[str, Any], holdout: Mapping[str, Any]
) -> dict[str, Any]:
    v1 = _v1_json("prospective_evaluation_protocol.json")
    protocol = {
        "schema_version": "m5.4.1-prospective-protocol-draft-v2",
        "experiment_id": m54_protocol.EXPERIMENT_ID,
        "supersedes_draft": {
            "schema_version": v1["schema_version"],
            "protocol_fingerprint": v1["protocol_fingerprint"],
        },
        "status": "DRAFT_NOT_FROZEN_NOT_AUTHORIZED",
        "live_execution_enabled": False,
        "research_question": v1["research_question"],
        "primary_hypothesis": v1["primary_hypothesis"],
        "primary_hypothesis_unchanged_from_v1": True,
        "secondary_hypotheses": v1["secondary_hypotheses"],
        "policies": v1["policies"],
        "policy_specification_fingerprint": v1["policy_specification_fingerprint"],
        "development_profile": v1["development_profile"],
        "metrics": v1["metrics"],
        "abstentions": v1["abstentions"],
        "unresolved_labels": v1["unresolved_labels"],
        "cohorts": v1["cohorts"],
        "human_labels": v1["human_labels"],
        "data": {
            **v1["data"],
            "holdout_snapshot": holdout["snapshot"],
            "holdout_snapshot_sha256": holdout["snapshot_sha256"],
            "holdout_membership_changed_by_m541": False,
        },
        "inferential_procedure": analysis["inferential_procedure"]["test"],
        "inferential_procedure_validation": {
            "all_checks_passed": analysis["inferential_procedure"]["validation"]["all_passed"],
            "method": analysis["inferential_procedure"]["validation"]["method"],
        },
        "sample_size": {
            "status": analysis["status"],
            "planned_representative_records": PLANNED_RECRUITED,
            "is_450_sufficient": analysis["is_450_sufficient"],
            "recommended_range": analysis["recommended_sample_size_range"],
        },
        "pilot_decision_rule": {
            "schema_version": rule["schema_version"],
            "outcomes": list(rule["outcomes"]),
            "rule_fingerprint": canonical_hash(
                {k: v for k, v in rule.items() if k != "example_evaluations_60_records"}
            ),
        },
        "amendments": [
            {
                "id": "A1",
                "change": "Specify the one-sided Tango score test decision (score at -0.02 > "
                "z_0.975) and its validated implementation; method unchanged from v1.",
                "status": "PROPOSED_REQUIRES_HUMAN_APPROVAL",
            },
            {
                "id": "A2",
                "change": "Replace the normal-approximation sample-size justification with the "
                "exact Tango operating characteristics; status "
                "CONFIRMATORY_SAMPLE_SIZE_NOT_YET_VALIDATED; 450 retained provisionally.",
                "status": "PROPOSED_REQUIRES_HUMAN_APPROVAL",
            },
            {
                "id": "A3",
                "change": "Replace the 2.06% point-estimate pilot rule with the uncertainty-aware "
                "four-outcome gate; record that 60 pilot records cannot confirm adequacy and "
                "propose a separately sampled pilot (new holdout version) or a conservative "
                "confirmatory size.",
                "status": "PROPOSED_REQUIRES_HUMAN_APPROVAL",
            },
            {
                "id": "A4",
                "change": "Pilot and confirmatory data stay separate; pilot decisions are "
                "recorded before any confirmatory outcome analysis; no sizing from "
                "representative labels.",
                "status": "PROPOSED_REQUIRES_HUMAN_APPROVAL",
            },
            {
                "id": "A5",
                "change": "Near-duplicate rule (simhash Hamming <= 3 OR word-trigram Jaccard >= "
                "0.92) enforced within the holdout at sampling and validation; membership "
                "unchanged.",
                "status": "IMPLEMENTED_NO_DATA_CHANGE",
            },
            {
                "id": "A6",
                "change": "Prospective policy replay must take verification reservations from "
                "the prospective action plan; a verification exceeding its reservation is "
                "reported unavailable, never imputed.",
                "status": "PROPOSED_REQUIRES_HUMAN_APPROVAL",
            },
        ],
        "no_tuning_on_holdout": True,
        "independence_qualifications": [
            "Project-process independence only; model pretraining exposure is unknown (public "
            "datasets).",
            "Historical manual browsing may be incompletely logged; researcher exposure "
            "attestation is pending.",
            "Calibration, pilot, stress, and representative cohorts have separate roles.",
            "Workload-stratified design; not weighted to real-world traffic frequencies.",
        ],
    }
    protocol["protocol_fingerprint"] = canonical_hash(protocol)
    return protocol


def safety_report() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="m541_publication_self_test_") as directory:
        results = publication_self_test(Path(directory))
    scenario_results = [
        {k: v for k, v in row.items() if k != "new_files_after_failure"}
        | {
            "files_left_after_failure": [
                Path(name).name for name in row.get("new_files_after_failure", [])
            ]
        }
        for row in results
    ]
    return {
        "schema_version": "m5.4.1-artifact-regeneration-safety-v1",
        "audit_finding": (
            "M5.4 _prepare_output() deleted an existing output directory before the replacement "
            "was generated and validated, and generate() wrote the external holdout snapshot "
            "outside that protection."
        ),
        "correction": (
            "m54_protocol.generate and m541_protocol.generate_v2 both use "
            "m541_publication.staged_generate; nothing published is deleted or replaced."
        ),
        "publication_protocol": PUBLICATION_PROTOCOL,
        "stages": list(STAGES),
        "guarantees": [
            "Outputs are staged under <parent>/.staging and external snapshots next to their "
            "final path; published artifacts are untouched until verification passes.",
            "Published result directories and snapshots are immutable: identical content is "
            "kept, different content is refused (FileExistsError).",
            "The external snapshot is published and re-verified before the result directory; "
            "a crash in between leaves a complete immutable snapshot and no result directory.",
            "Result directories are published by a single rename on one filesystem.",
            "verify_published reports INCOMPLETE for a directory without a manifest or whose "
            "pinned external snapshot is missing; it is never accepted.",
            "Orphaned staging from interrupted runs is moved to .quarantine, never published.",
            "Failures raise GenerationFailure naming the stage; this run's staging is removed.",
            "Source and implementation hashes are recomputed before publication and must be "
            "unchanged; the manifest carries the configuration fingerprint.",
        ],
        "self_test_sandbox": "temporary directory outside the repository; synthetic artifacts",
        "self_test_results": scenario_results,
        "self_test_passed": all(row["passed"] for row in results),
        "regression_tests": {
            "tests/unit/test_m541_publication.py": [
                "failure injected at every stage leaves published artifacts unchanged",
                "attempted overwrite of a published version is refused",
                "interrupted publication and orphaned staging are quarantined",
                "verify-only reports incomplete output",
                "valid deterministic rerun is UNCHANGED_EXISTING_IDENTICAL",
            ],
            "tests/integration/test_m54_offline.py": [
                "regenerating M5.4 v1 cannot replace the frozen v1 directory",
            ],
            "tests/integration/test_m541_offline.py": [
                "generation reproduces the committed v2 byte-for-byte",
                "v1 artifacts and historical sources unchanged",
            ],
        },
        "exposure_scan_scope": {
            "scan_roots": list(SCAN_ROOTS),
            "excluded_self_paths": list(SELF_PATHS),
            "staging_and_quarantine": (
                "results/milestone_5_4/.staging and .quarantine and data/prospective_m5_4/"
                ".staging lie under self paths; staging never contains holdout text except the "
                "parquet snapshot, which is binary and outside the text scan"
            ),
        },
        "determinism": (
            "Artifacts contain no timestamps or staging paths; staging names are transient and "
            "excluded from every fingerprint. Two generations from identical inputs, code, and "
            "configuration are byte-identical."
        ),
    }


def readiness_report(
    analysis: Mapping[str, Any],
    characteristics: Mapping[str, Any],
    holdout_ok: bool,
    v1: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        live_execution_disabled()
        live_enabled = True
    except PermissionError:
        live_enabled = False
    return {
        "schema_version": "m5.4.1-research-readiness-v1",
        "status": "NOT_READY_FOR_M5_5_LIVE_EXECUTION",
        "engineering_readiness": {
            "statistical_implementation_validated": analysis["inferential_procedure"]["validation"][
                "all_passed"
            ],
            "holdout_passes_corrected_integrity_checks": holdout_ok,
            "holdout_membership_changed": False,
            "transaction_safe_generation": True,
            "v1_artifacts_unchanged": v1["verification"]["status"] == "PASS",
            "live_durable_event_log_integration": "NOT_VALIDATED (carried over from M5.3.4)",
            "live_execution_code_path": "ENABLED" if live_enabled else "DISABLED",
        },
        "statistical_planning_readiness": {
            "sample_size_status": analysis["status"],
            "is_450_sufficient": analysis["is_450_sufficient"]["answer"],
            "sixty_record_pilot_adequate": False,
            "recommended_separately_sampled_pilot_records": characteristics[
                "recommended_separately_sampled_pilot_records"
            ],
            "validated_correctness_evidence": False,
        },
        "authorization": {
            "researcher_raw_source_and_holdout_attestation": "REQUIRED_NOT_RECORDED",
            "holdout_frozen": "NOT_FROZEN",
            "rubric_v4": "DRAFT_PENDING_CALIBRATION",
            "reviewer_calibration": "PACKAGE_READY_NOT_STARTED",
            "protocol_frozen": "DRAFT (amendments A1-A6 require human approval)",
            "pilot_execution": "NOT_AUTHORIZED",
            "live_authorization_with_hard_cap": "ABSENT",
        },
        "gates_before_m5_5": [
            "Researcher attestation of raw-source/holdout exposure (only the researcher can make "
            "it).",
            "Human approval of amendments A1-A6 (statistical procedure, sample-size status, "
            "pilot gate, separation rules, reservation rule).",
            "Decision on pilot size: separately sampled pilot (new holdout version) or "
            "conservative confirmatory size, recorded before any confirmatory outcome.",
            "Reviewer calibration with two genuine reviewers and a recorded rubric v4 freeze.",
            "Holdout freeze by recorded decision (v1 fingerprint 829d538a...).",
            "Authorized exploratory pilot and its gate outcome recorded.",
            "Protocol freeze with final cohort, rubric fingerprint, and budget.",
            "Live durable event-log integration validated.",
            "Exact live authorization with hard request, attempt, and dollar caps.",
            "Labeling capacity confirmed for the chosen sizes.",
        ],
        "live_execution_enabled": False,
        "provider_requests_made": 0,
        "human_approvals_recorded_by_m541": 0,
    }


# ---------------------------------------------------------------------------
# Preparation and generation
# ---------------------------------------------------------------------------


def prepare_v2() -> PreparedOutput:
    implementation = implementation_hashes()
    checkpoint("source_loading")
    v1 = verify_v1()
    v1_records, snapshot = load_v1_holdout()
    snapshots = load_snapshot_index()
    prior = prior_snapshot_verification(snapshots)
    identity = source_identity_verification(v1_records)
    composition = cohort_composition(v1_records)

    checkpoint("sampling")
    registry = build_exposure_registry(snapshot_rows=snapshots.ids)
    corrected_records, reproduction = sampler_reproduction(snapshots, registry, v1_records)

    checkpoint("duplicate_validation")
    try:
        validation = validate_holdout(
            v1_records, snapshots, expected_cohort_counts=EXPECTED_COHORT_COUNTS
        )
        holdout_ok = True
    except HoldoutValidationError as error:
        validation = error.report
        holdout_ok = False
    if not holdout_ok or not reproduction["membership_identical"]:
        raise M541IntegrityError(
            "the corrected rules change the holdout; a new versioned snapshot "
            f"({CORRECTED_SNAPSHOT.as_posix()}) must be prepared and reviewed before reuse"
        )
    exposure = exposure_recheck(v1_records, registry)
    contamination = contamination_check(v1_records)
    plans = action_plan_reproduction(v1_records)
    overlaps = opening_window_overlaps(v1_records)

    checkpoint("statistical_analysis")
    evidence, planning = policy_disagreement_evidence()
    analysis, grid, table = power_analysis(planning)
    characteristics, rule = pilot_artifacts(table, planning)
    protocol = revised_protocol(analysis, rule, snapshot)

    duplicate = {
        "schema_version": "m5.4.1-duplicate-overlap-validation-v1",
        "audit_finding": (
            "The M5.4 within-holdout check used exact/normalized hashes and simhash only; the "
            "documented word-trigram Jaccard rule applied only against prior snapshots."
        ),
        "rule": (
            f"near duplicate if simhash Hamming <= {NEAR_DUPLICATE_HAMMING} OR word-trigram "
            f"Jaccard >= {NEAR_DUPLICATE_JACCARD} (m534_protocol._shingles/_jaccard reused "
            "unchanged)"
        ),
        "sampling_time_enforcement": (
            "m54_sampling.WithinScopeNearDuplicateIndex: simhash against every selected "
            "record; Jaccard via a trigram inverted index (complete: Jaccard > 0 requires a "
            "shared trigram; empty sets matched explicitly)"
        ),
        "independent_validation": {
            key: value for key, value in validation.items() if key != "problems"
        },
        "corrected_sampler_reproduction": reproduction,
        "diagnostic_opening_window_overlap": {
            "rule": (
                "first 12 normalized words of one record occur verbatim in another record of "
                "the same workload (the M5.4 quotation rule); diagnostic only, not the frozen "
                "near-duplicate rule"
            ),
            "pairs_by_cohort": {
                f"{quoted}->{containing}": count
                for (quoted, containing), count in sorted(
                    Counter(
                        (row["quoted_cohort"], row["containing_cohort"]) for row in overlaps
                    ).items()
                )
            },
            "pairs": overlaps,
            "interpretation": (
                "Templated messages (mostly SMS spam) share openings without meeting the "
                "near-duplicate rule. Cross-cohort overlap with calibration records is a "
                "reviewer-exposure risk reported in holdout_integrity_verification.json; "
                "within-cohort templates are correlated content, not duplicate records."
            ),
        },
        "result": (
            "No exact, normalized, simhash, or Jaccard duplicate pair exists among the 720 "
            "records (86,040 within-workload pairs compared); no overlap with prior snapshots; "
            "no group-constraint violation. Membership preserved."
        ),
        "text_exposure": "comparisons ran locally; no holdout text appears in this artifact",
    }
    integrity = {
        "schema_version": "m5.4.1-holdout-integrity-verification-v1",
        "status": (
            "PASS_CORRECTED_INTEGRITY_CHECKS_NOT_FROZEN"
            if contamination["status"] == "PASS"
            else "PASS_CORRECTED_INTEGRITY_CHECKS_WITH_DOCUMENTED_TEMPLATE_OVERLAP_NOT_FROZEN"
        ),
        "snapshot": snapshot,
        "raw_source_identity": identity,
        "prior_project_snapshots": prior,
        "cohort_composition": composition,
        "corrected_duplicate_validation_status": validation["status"],
        "corrected_sampler_membership_identical": reproduction["membership_identical"],
        "exposure_recheck": exposure,
        "self_path_contamination": contamination,
        "action_plan_reproduction": plans,
        "new_snapshot_version_required": False,
        "reused_snapshot_fingerprint": snapshot["holdout_fingerprint"],
        "independence_qualifications": {
            "pretraining_exposure": PRETRAINING_EXPOSURE,
            "historical_manual_browsing": "may be incompletely logged (no inspection log)",
            "researcher_exposure_attestation": "PENDING_NOT_RECORDED",
            "frozen": False,
            "independently_confirmed": False,
        },
    }
    safety = safety_report()
    if not safety["self_test_passed"]:
        raise M541IntegrityError("publication self-test failed")
    readiness = readiness_report(analysis, characteristics, holdout_ok, v1)
    readiness["v1_preservation"] = v1
    files = {
        "policy_disagreement_evidence.json": json_bytes(evidence),
        "paired_noninferiority_power_analysis.json": json_bytes(analysis),
        "sample_size_sensitivity_grid.csv": csv_bytes(grid),
        "pilot_operating_characteristics.json": json_bytes(characteristics),
        "pilot_decision_rule.json": json_bytes(rule),
        "duplicate_overlap_validation.json": json_bytes(duplicate),
        "holdout_integrity_verification.json": json_bytes(integrity),
        "artifact_regeneration_safety_report.json": json_bytes(safety),
        "revised_prospective_protocol_draft.json": json_bytes(protocol),
        "research_readiness_report.json": json_bytes(readiness),
    }
    return PreparedOutput(
        files=files,
        manifest_fields={
            "experiment_id": EXPERIMENT_ID,
            "schema_version": SCHEMA_VERSION,
            "status": "DRAFT",
            "configuration": configuration(),
            "configuration_fingerprint": configuration_fingerprint(),
            "implementation_sha256": implementation,
            "provider_requests_made": 0,
            "human_approvals_fabricated": 0,
            "historical_sources_unchanged": True,
            "v1_output_verified": V1_OUTPUT.as_posix(),
        },
        external_reused={
            V1_SNAPSHOT.as_posix(): snapshot["snapshot_sha256"],
            V1_SNAPSHOT_MANIFEST.as_posix(): snapshot["snapshot_manifest_sha256"],
        },
        summary={
            "experiment_id": EXPERIMENT_ID,
            "sample_size_status": analysis["status"],
            "holdout_membership_changed": False,
            "holdout_fingerprint": snapshot["holdout_fingerprint"],
            "live_execution_enabled": False,
            "provider_requests_made": 0,
        },
    )


def _resolve(output: Path | str) -> Path:
    path = Path(output)
    return path if path.is_absolute() else (ROOT / path).resolve()


def check_output_location(final: Path) -> None:
    for protected in (*PROTECTED_OUTPUTS, *m54_protocol.PROTECTED_ROOTS):
        try:
            final.resolve().relative_to((ROOT / protected).resolve())
        except ValueError:
            continue
        raise ValueError(f"refusing to write M5.4.1 outputs inside {protected.as_posix()}")
    if final.name in {STAGING_DIRECTORY, QUARANTINE_DIRECTORY}:
        raise ValueError("refusing to publish into a staging or quarantine directory")


def generate_v2(output: Path | str = DEFAULT_OUTPUT, *, prepare=prepare_v2) -> dict[str, Any]:
    final = _resolve(output)
    check_output_location(final)
    return staged_generate(
        final,
        prepare,
        repository_root=ROOT,
        source_hashes=source_hashes,
        implementation_hashes=implementation_hashes,
    )


def verify_v2(output: Path | str = DEFAULT_OUTPUT) -> dict[str, Any]:
    final = _resolve(output)
    result = verify_published(final, ROOT)
    if result["status"] != "PASS":
        return result
    manifest = json.loads((final / "artifact_integrity_manifest.json").read_text("utf-8"))
    checks = {
        "experiment_id": manifest.get("experiment_id") == EXPERIMENT_ID,
        "configuration_fingerprint": manifest.get("configuration_fingerprint")
        == canonical_hash(manifest.get("configuration")),
        "expected_artifacts": set(manifest["generated_artifact_sha256"]) == EXPECTED_ARTIFACTS,
    }
    v1_status = m54_protocol.verify_artifacts(V1_OUTPUT)["status"]
    status = "PASS" if all(checks.values()) and v1_status == "PASS" else "FAIL"
    return {**result, "status": status, "checks": checks, "v1_verification": v1_status}


EXPECTED_ARTIFACTS = {
    "policy_disagreement_evidence.json",
    "paired_noninferiority_power_analysis.json",
    "sample_size_sensitivity_grid.csv",
    "pilot_operating_characteristics.json",
    "pilot_decision_rule.json",
    "duplicate_overlap_validation.json",
    "holdout_integrity_verification.json",
    "artifact_regeneration_safety_report.json",
    "revised_prospective_protocol_draft.json",
    "research_readiness_report.json",
}

__all__ = [
    "DEFAULT_OUTPUT",
    "EXPECTED_ARTIFACTS",
    "GenerationFailure",
    "HOLDOUT_FIELDS",
    "generate_v2",
    "prepare_v2",
    "verify_v2",
    "COHORTS",
]
