from __future__ import annotations

import csv
import hashlib
import json
import socket
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m535_retrospective import (
    EXPERIMENT_ID,
    HUMAN_REVIEW_CSV,
    HUMAN_REVIEW_CSV_SHA256,
    LABEL_STATUS,
    REFERENCE_ZIP,
    generate,
    verify_artifacts,
)

PROTECTED = (
    ROOT / "results/milestone_5_3_2",
    ROOT / "results/milestone_5_3_3",
    ROOT / "results/milestone_5_3_4",
    ROOT / HUMAN_REVIEW_CSV,
    ROOT / REFERENCE_ZIP,
)


def _tree_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for root in PROTECTED:
        paths = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for path in paths:
            hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return hashes


def _refuse(*_: object, **__: object) -> None:
    raise AssertionError("M5.3.5 must not open network connections or provider requests")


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
    before = _tree_hashes()
    output = tmp_path_factory.mktemp("m535") / "first"
    result = generate(output)
    assert _tree_hashes() == before
    return output, result


@pytest.mark.controlled_evidence("m532_replay", "m535_reference_package")
def test_generation_is_offline_complete_and_preserves_history(
    generated: tuple[Path, dict],
) -> None:
    output, result = generated
    assert result["status"] == "COMPLETE"
    assert result["label_status"] == LABEL_STATUS
    assert result["reference_reconciliation"] == "CONSISTENT"
    assert result["findings"]["net_selective_policy_correctness_gain_observed"] is False
    assert result["findings"]["demonstrated_semantic_correctness_advantage"] is False
    assert verify_artifacts(output)["status"] == "PASS"

    provenance = json.loads((output / "input_provenance_manifest.json").read_text("utf-8"))
    human = provenance["human_review_input"]
    assert human["sha256"] == HUMAN_REVIEW_CSV_SHA256
    assert human["label_status"] == LABEL_STATUS
    assert human["reviewer_id"] is None and human["rationale"] is None
    assert human["timestamp_utc"] is None
    assert human["approval_events"] == [] and human["adjudication_records"] == []
    assert provenance["provider_requests_made"] == 0
    assert provenance["frozen_v3_review_source"]["approved_gold_items"] == 0

    coverage = json.loads((output / "label_coverage_report.json").read_text("utf-8"))
    assert coverage["judgment_counts"] == {"AMBIGUOUS": 7, "FALSE": 19, "TRUE": 14}
    assert coverage["unique_records"] == 16
    assert coverage["determinate_query_truth_records"] == 11
    assert coverage["m533_coverage"]["covered_records"] == 10
    assert coverage["m533_coverage"]["covered_records_with_determinate_truth"] == 6

    with (output / "policy_level_comparison.csv").open(encoding="utf-8", newline="") as handle:
        rows = {(row["source"], row["policy"]): row for row in csv.DictReader(handle)}
    for policy in ("always_batch", "always_separate"):
        row = rows[("M5.3.2_executed_repeatability", policy)]
        assert (row["correct_observations"], row["scored_dependent_observations"]) == ("27", "33")
    assert all(row["label_status"] == LABEL_STATUS for row in rows.values())

    report = (output / "M5.3.5_RETROSPECTIVE_RESEARCH_REPORT.md").read_text("utf-8")
    for statement in (
        "unadjudicated human labels",
        "diagnostically selected",
        "Three repeated executions of one record are not three independent records",
        "No policy shows a demonstrated semantic-correctness advantage",
        "cannot establish population-level superiority or equivalence",
        "Adjudication could materially change the observed results",
    ):
        assert statement in report
    assert "accuracy improvement" not in report.replace("not an accuracy improvement", "")


@pytest.mark.controlled_evidence("m532_replay", "m535_reference_package")
def test_rerun_is_byte_identical(
    generated: tuple[Path, dict], tmp_path: Path, offline: None
) -> None:
    first_output, first = generated
    second = generate(tmp_path / "second")
    assert second["manifest_fingerprint"] == first["manifest_fingerprint"]
    first_manifest = json.loads(
        (first_output / "artifact_integrity_manifest.json").read_text("utf-8")
    )
    second_manifest = json.loads(
        (tmp_path / "second/artifact_integrity_manifest.json").read_text("utf-8")
    )
    assert first_manifest == second_manifest
    assert first_manifest["experiment_id"] == EXPERIMENT_ID


@pytest.mark.controlled_evidence("m532_replay", "m535_reference_package")
def test_regenerating_into_own_output_is_allowed(tmp_path: Path, offline: None) -> None:
    output = tmp_path / "out"
    first = generate(output)
    again = generate(output)
    assert again["manifest_fingerprint"] == first["manifest_fingerprint"]


@pytest.mark.controlled_evidence("m532_replay", "m535_reference_package")
def test_verification_detects_mutation_and_extra_files(
    generated: tuple[Path, dict], tmp_path: Path
) -> None:
    source, _ = generated
    output = tmp_path / "copy"
    output.mkdir()
    for path in source.iterdir():
        (output / path.name).write_bytes(path.read_bytes())
    assert verify_artifacts(output)["status"] == "PASS"
    (output / "results_summary.json").write_text("{}\n", encoding="utf-8")
    (output / "unexpected.txt").write_text("x", encoding="utf-8")
    result = verify_artifacts(output)
    assert result["status"] == "FAIL"
    assert result["generated_artifact_mismatches"] == ["results_summary.json"]
    assert result["unexpected_files"] == ["unexpected.txt"]


@pytest.mark.parametrize(
    "target",
    [
        "results/milestone_5_3_2/m535",
        "results/milestone_5_3_3/offline_analysis_v2",
        "results/milestone_5_3_4/offline_preparation_v3/m535",
        "experiments/milestone_5_3_5/inputs",
    ],
)
def test_outputs_cannot_overwrite_frozen_artifacts_or_inputs(target: str) -> None:
    before = _tree_hashes()
    with pytest.raises(ValueError, match="protected|overlaps"):
        generate(target)
    assert _tree_hashes() == before


def test_foreign_nonempty_output_directory_is_refused(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        generate(tmp_path)
    assert (tmp_path / "notes.txt").read_text("utf-8") == "keep me"
