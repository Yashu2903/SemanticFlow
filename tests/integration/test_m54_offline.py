from __future__ import annotations

import csv
import hashlib
import json
import socket
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from semanticflow.optimizer.m54_protocol import (
    DEFAULT_OUTPUT,
    HOLDOUT_SNAPSHOT,
    generate,
    run_preparation,
    verify_artifacts,
)
from semanticflow.optimizer.m54_sampling import write_holdout_snapshot
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m541_publication import GenerationFailure

PROTECTED = (
    ROOT / "results/milestone_5_3_2",
    ROOT / "results/milestone_5_3_3",
    ROOT / "results/milestone_5_3_4",
    ROOT / "results/milestone_5_3_5",
    ROOT / "results/milestone_5_3_6",
    ROOT / "data/milestone_5",
    ROOT / "data/milestone_5_1",
)


def _hashes(roots) -> dict[str, str]:
    output = {}
    for root in roots:
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            output[path.relative_to(ROOT).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return output


def _tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _refuse(*_: object, **__: object) -> None:
    raise AssertionError("M5.4 must not open network connections or provider requests")


@pytest.fixture(scope="module")
def offline() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("TYPESAFE_API_KEY", raising=False)
        patch.setattr(socket.socket, "connect", _refuse)
        patch.setattr(socket, "create_connection", _refuse)
        patch.setattr(httpx.Client, "send", _refuse)
        patch.setattr(httpx.AsyncClient, "send", _refuse)
        yield


@pytest.fixture(scope="module")
def generated(offline: None, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    before = _hashes(PROTECTED)
    output = tmp_path_factory.mktemp("m54") / "first"
    result = generate(output)
    assert _hashes(PROTECTED) == before
    return output, result


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.controlled_evidence("complete_corpus")
def test_generation_is_offline_and_draft(generated) -> None:
    output, result = generated
    assert result["status"] == "COMPLETE"
    assert result["live_execution_enabled"] is False
    assert verify_artifacts(output)["status"] == "PASS"
    readiness = json.loads((output / "research_readiness_report.json").read_text("utf-8"))
    assert readiness["status"].endswith("NOT_READY_FOR_LIVE_EXECUTION")
    assert readiness["provider_requests_made"] == 0
    assert readiness["new_holdout_required"] is True


# M5.4.1 corrections that legitimately change regenerated v1-format artifacts. The committed
# v1 directory is preserved as historical evidence and is never regenerated in place.
DECLARED_M541_DIFFERENCES = {
    "artifact_integrity_manifest.json": "implementation hashes, publication protocol fields",
    "duplicate_overlap_report.json": "validate_holdout now reports per-rule pair counts",
    "sampling_provenance.json": "within-holdout Jaccard rejections in the unselected window",
    "historical_exposure_audit.json": "M5.4.1 code and tests listed as excluded self paths",
}


def _lf(data: bytes) -> bytes:
    # M5.4 v1 was written in platform text mode (CRLF on Windows); M5.4.1 writes LF bytes.
    return data.replace(bytes((13, 10)), bytes((10,)))


@pytest.mark.controlled_evidence("complete_corpus")
def test_regeneration_is_byte_identical_and_matches_committed(generated, tmp_path) -> None:
    output, _ = generated
    second = tmp_path / "second"
    generate(second)
    assert _tree(output) == _tree(second)
    committed = ROOT / DEFAULT_OUTPUT
    assert verify_artifacts(committed)["status"] == "PASS"
    assert set(_tree(committed)) == set(_tree(output))
    for relative in _tree(committed):
        if relative in DECLARED_M541_DIFFERENCES:
            continue
        assert _lf((committed / relative).read_bytes()) == (output / relative).read_bytes(), (
            relative
        )
    old = json.loads((committed / "sampling_provenance.json").read_text("utf-8"))
    new = json.loads((output / "sampling_provenance.json").read_text("utf-8"))
    assert old["holdout_fingerprint"] == new["holdout_fingerprint"]
    old_dup = json.loads((committed / "duplicate_overlap_report.json").read_text("utf-8"))
    new_dup = json.loads((output / "duplicate_overlap_report.json").read_text("utf-8"))
    for key, value in old_dup["holdout_validation"].items():
        assert new_dup["holdout_validation"][key] == value
    old_audit = json.loads((committed / "historical_exposure_audit.json").read_text("utf-8"))
    new_audit = json.loads((output / "historical_exposure_audit.json").read_text("utf-8"))
    for key in ("distinct_referenced_record_ids", "existing_cohort_summary"):
        assert new_audit[key] == old_audit[key]
    # The scanned file count is point-in-time: later milestones add files outside the M5.4
    # self paths (for example M5.5-M5.6), so it may only grow. References must not change.
    assert new_audit["files_scanned"] >= old_audit["files_scanned"]


@pytest.mark.controlled_evidence("complete_corpus")
def test_regeneration_cannot_replace_the_frozen_v1_directory(offline) -> None:
    committed = ROOT / DEFAULT_OUTPUT
    before = _tree(committed)
    snapshot = _hashes([ROOT / "data/prospective_m5_4"])
    with pytest.raises(GenerationFailure) as error:
        generate(DEFAULT_OUTPUT)
    assert error.value.stage == "results_publication"
    assert isinstance(error.value.cause, FileExistsError)
    assert _tree(committed) == before
    assert _hashes([ROOT / "data/prospective_m5_4"]) == snapshot
    assert not (committed.parent / ".staging").exists()


@pytest.mark.controlled_evidence("complete_corpus")
def test_existing_300_are_not_reclassified_as_independent(generated) -> None:
    output, result = generated
    rows = _csv(output / "existing_cohort_independence.csv")
    assert len(rows) == 300
    assert result["existing_300"]["independently_qualified"] == 0
    assert {row["qualification"] for row in rows} <= {"CONFIRMED_EXPOSED", "DIAGNOSTIC_ONLY"}
    assert all(row["provenance_raw_source_text_matches"] == "True" for row in rows)
    stage_b = [
        row for row in rows if "historical_execution_or_offline_analysis" in row["reference_roles"]
    ]
    assert stage_b and all(row["qualification"] == "CONFIRMED_EXPOSED" for row in stage_b)


@pytest.mark.controlled_evidence("complete_corpus")
def test_holdout_is_disjoint_from_history_and_cohorts_are_separate(generated) -> None:
    output, _ = generated
    holdout = _csv(output / "candidate_holdout_manifest.csv")
    existing = {row["record_id"] for row in _csv(output / "existing_cohort_independence.csv")}
    assert not {row["record_id"] for row in holdout} & existing
    assert len({row["evaluation_id"] for row in holdout}) == len(holdout) == 720
    representative = [r for r in holdout if r["cohort"] == "representative_confirmatory"]
    assert len(representative) == 450
    assert {r["qualification"] for r in representative} == {"QUALIFIED_FOR_INDEPENDENT_EVALUATION"}
    assert {r["selection_rule"] for r in representative} == {"seeded_sha256_rank_uniform"}
    stress = [r for r in holdout if r["cohort"] == "targeted_stress_diagnostic"]
    assert {r["qualification"] for r in stress} == {"DIAGNOSTIC_ONLY"}
    plan = _csv(output / "physical_action_plan.csv")
    calibration = {r["evaluation_id"] for r in holdout if r["cohort"] == "reviewer_calibration"}
    pilot = {r["evaluation_id"] for r in holdout if r["cohort"] == "exploratory_pilot"}
    planned = {row["evaluation_id"] for row in plan}
    assert not planned & (calibration | pilot)
    assert len(plan) == 2200
    sheet = _csv(
        output / "reviewer_calibration_package/reviewer_distribution/blinded_calibration_sheet.csv"
    )
    assert {row["evaluation_id"] for row in sheet} == calibration
    assert not any("model" in column or "probability" in column for column in sheet[0])


@pytest.mark.controlled_evidence("complete_corpus")
def test_exposure_scan_is_complete(generated) -> None:
    output, _ = generated
    audit = json.loads((output / "historical_exposure_audit.json").read_text("utf-8"))
    assert audit["scan_complete"] is True
    assert audit["unreadable_sources"] == []
    assert audit["files_scanned"] > 1000


@pytest.mark.controlled_evidence("complete_corpus")
def test_holdout_snapshot_cannot_be_silently_replaced(offline, tmp_path) -> None:
    prep = run_preparation()
    records = prep["records"][:5]
    path = tmp_path / "holdout.parquet"
    write_holdout_snapshot(path, records)
    write_holdout_snapshot(path, records)  # identical content is accepted
    with pytest.raises(FileExistsError, match="refusing to replace"):
        write_holdout_snapshot(
            path, [replace(records[0], cohort="exploratory_pilot"), *records[1:]]
        )
    assert (ROOT / HOLDOUT_SNAPSHOT).is_file()


def test_outputs_refuse_protected_locations(offline) -> None:
    with pytest.raises(ValueError, match="protected"):
        generate(ROOT / "results/milestone_5_3_6/m54_should_not_be_here")
