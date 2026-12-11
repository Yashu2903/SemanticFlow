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
from semanticflow.optimizer.m536_adjudication import APPROVAL_LOG, EXPERIMENT_ID, SOURCE_PACKAGE
from semanticflow.optimizer.m536_evaluation import (
    CLASSIFICATION,
    DEFAULT_OUTPUT,
    AdjudicationInputs,
    MissingHistoricalSourceError,
    NoApprovedLabelsError,
    generate,
    generate_approved,
    verify_artifacts,
)

PROTECTED = (
    ROOT / "results/milestone_5_3_2",
    ROOT / "results/milestone_5_3_3",
    ROOT / "results/milestone_5_3_4",
    ROOT / "results/milestone_5_3_5",
    ROOT / "experiments/milestone_5_3_5",
    ROOT / SOURCE_PACKAGE,
    ROOT / "experiments/milestone_5_3_6/evidence",
)
MODEL_OUTPUT_COLUMNS = {
    "model_decision",
    "model_probability",
    "model_query_decision",
    "policy",
    "correct_if_scorable",
}

CONTROLLED = pytest.mark.controlled_evidence(
    "m532_replay", "m535_reference_package", "m536_coding_input_package"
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


def _output_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _refuse(*_: object, **__: object) -> None:
    raise AssertionError("M5.3.6 must not open network connections or provider requests")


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
    assert not (ROOT / APPROVAL_LOG).exists(), "tests assume no recorded approvals"
    before = _tree_hashes()
    output = tmp_path_factory.mktemp("m536") / "first"
    result = generate(output)
    assert _tree_hashes() == before
    return output, result


@CONTROLLED
def test_generation_is_offline_complete_and_provisional(generated) -> None:
    output, result = generated
    assert result["status"] == "COMPLETE"
    assert result["experiment_id"] == EXPERIMENT_ID
    assert result["classification"] == CLASSIFICATION
    assert result["approved_items"] == 0
    assert result["m535_reconciliation"] == "REPRODUCED"
    summary = json.loads((output / "results_summary.json").read_text("utf-8"))
    assert summary["combined_label_status_counts"] == {
        "REVIEWER_AGREEMENT": 26,
        "ADJUDICATION_SELECTED_PROVISIONAL": 14,
        "HUMAN_APPROVED": 0,
        "UNRESOLVED": 0,
    }
    assert summary["approval_status"] == "NO_HUMAN_APPROVALS_RECORDED"
    assert summary["demonstrated_semantic_correctness_advantage"] is False
    assert summary["population_level_claims"] == "NONE"
    assert summary["workbook_reconciliation"] == "CONSISTENT"
    integrity = json.loads((output / "source_integrity_manifest.json").read_text("utf-8"))
    assert integrity["provider_requests_made"] == 0
    assert integrity["source_package"]["original_zip"]["status"] == (
        "VERIFIED_BYTE_IDENTICAL_TO_COPIES"
    )


@CONTROLLED
def test_regeneration_is_byte_identical(generated, tmp_path: Path) -> None:
    output, _ = generated
    second = tmp_path / "second"
    generate(second)
    assert _output_hashes(output) == _output_hashes(second)
    assert verify_artifacts(second)["status"] == "PASS"


@CONTROLLED
def test_committed_results_verify(generated) -> None:
    output, _ = generated
    committed = ROOT / DEFAULT_OUTPUT
    assert verify_artifacts(committed)["status"] == "PASS"
    manifest = "artifact_integrity_manifest.json"
    fresh = _output_hashes(output)
    frozen = _output_hashes(committed)
    # Every research artifact is reproduced byte-for-byte by the current code.
    assert {k: v for k, v in frozen.items() if k != manifest} == {
        k: v for k, v in fresh.items() if k != manifest
    }
    # The committed manifest is not regenerated; only the recorded implementation hashes
    # (and the fingerprint over them) may differ as the code evolves.
    old = json.loads((committed / manifest).read_text("utf-8"))
    new = json.loads((output / manifest).read_text("utf-8"))
    volatile = {"implementation_sha256", "manifest_fingerprint"}
    assert {k: v for k, v in old.items() if k not in volatile} == {
        k: v for k, v in new.items() if k not in volatile
    }


@CONTROLLED
def test_verification_detects_tampering(generated, tmp_path: Path) -> None:
    output, _ = generated
    copy = tmp_path / "copy"
    for relative, _digest in _output_hashes(output).items():
        target = copy / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((output / relative).read_bytes())
    labels = copy / "combined_provisional_labels.csv"
    labels.write_text(labels.read_text("utf-8").replace("NOT_APPROVED", "HUMAN_APPROVED", 1))
    result = verify_artifacts(copy)
    assert result["status"] == "FAIL"
    assert result["generated_artifact_mismatches"] == ["combined_provisional_labels.csv"]
    (copy / "extra.json").write_text("{}", "utf-8")
    assert "extra.json" in verify_artifacts(copy)["unexpected_files"]


@CONTROLLED
def test_combined_labels_file_contains_no_human_approval(generated) -> None:
    output, _ = generated
    with (output / "combined_provisional_labels.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 40
    assert {row["approval_status"] for row in rows} == {"NOT_APPROVED"}
    assert "HUMAN_APPROVED" not in {row["label_status"] for row in rows}
    disputed = [r for r in rows if r["label_status"] == "ADJUDICATION_SELECTED_PROVISIONAL"]
    assert {r["rationale_provenance"] for r in disputed} == {"AI_DRAFT_RATIONALE"}
    assert {r["judgment_provenance"] for r in disputed} == {"USER_SELECTED_PROVISIONAL"}


@CONTROLLED
def test_adjudicator_packet_reveals_no_model_outputs(generated) -> None:
    output, _ = generated
    with (output / "adjudicator_packet/approval_worklist.csv").open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        rows = list(reader)
    assert not columns & MODEL_OUTPUT_COLUMNS
    assert len(rows) == 40
    assert rows[0]["interpretation_sensitive"] == "True"  # card items come first


def test_missing_historical_session_is_reported_clearly(offline: None, tmp_path: Path) -> None:
    inputs = AdjudicationInputs(m532_session=tmp_path / "absent_session")
    with pytest.raises(MissingHistoricalSourceError, match="validate-sources-only"):
        generate(tmp_path / "out", inputs)
    from experiments.milestone_5_3_6 import run_adjudication

    code = run_adjudication.main(
        ["--m532-session", str(tmp_path / "absent_session"), "--output", str(tmp_path / "o2")]
    )
    assert code == 2


def test_validate_sources_only_needs_no_execution_evidence(offline: None) -> None:
    from experiments.milestone_5_3_6 import run_adjudication

    assert run_adjudication.main(["--validate-sources-only"]) == 0


def test_approved_analysis_refuses_without_real_approvals(offline: None, tmp_path: Path) -> None:
    with pytest.raises(NoApprovedLabelsError, match="no validated human approval events"):
        generate_approved(tmp_path / "approved")
    assert not (tmp_path / "approved").exists()


def test_outputs_refuse_protected_locations(offline: None) -> None:
    with pytest.raises(ValueError, match="protected"):
        generate(ROOT / "results/milestone_5_3_5/m536_should_not_be_here")
