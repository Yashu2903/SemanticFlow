from __future__ import annotations

import csv
import hashlib
import io
import json
import socket
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m534_protocol import RECORD_ID_PATTERN
from semanticflow.optimizer.m541_publication import GenerationFailure, PreparedOutput
from semanticflow.optimizer.m556_report import (
    DEFAULT_OUTPUT,
    EXPECTED_ARTIFACTS,
    WATCHED,
    generate,
    implementation_hashes,
    source_hashes,
    verify,
)

COMMITTED = ROOT / DEFAULT_OUTPUT


def _tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _refuse(*_: object, **__: object) -> None:
    raise AssertionError("M5.5-M5.6 must not open network connections or provider requests")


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
    sources = source_hashes()
    output = tmp_path_factory.mktemp("m556") / "evaluation"
    result = generate(output)
    assert source_hashes() == sources
    return output, result


def _json(root: Path, name: str):
    return json.loads((root / name).read_text("utf-8"))


def _rows(root: Path, name: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO((root / name).read_text("utf-8"))))


@pytest.mark.controlled_evidence("complete_corpus")
def test_generation_reproduces_committed_output_byte_for_byte(generated) -> None:
    output, result = generated
    assert result["status"] == "COMPLETE"
    assert result["reconciliation"] == "PASS"
    assert verify(COMMITTED)["status"] == "PASS"
    assert _tree(output) == _tree(COMMITTED)
    assert set(_tree(output)) == EXPECTED_ARTIFACTS | {"artifact_integrity_manifest.json"}


@pytest.mark.controlled_evidence("complete_corpus")
def test_reconciliation_and_history_are_recorded(generated) -> None:
    output, _ = generated
    provenance = _json(output, "source_provenance_manifest.json")
    checks = provenance["reconciliation"]["checks"]
    assert provenance["reconciliation"]["status"] == "PASS"
    assert all(not check["mismatches"] for check in checks.values())
    assert checks["m533_v2_primary_trial_rows"]["rows"] == 240
    assert checks["m51_final_audit_per_workload_costs_requests_tokens"]["workloads"] == 9
    history = provenance["historical_integrity"]
    assert history["m542_calibration_preparation"] == "PASS"
    assert history["m541_v2_manifest_fingerprint"].startswith("8cb936c8")
    manifest = _json(output, "artifact_integrity_manifest.json")
    assert manifest["provider_requests_made"] == 0
    assert manifest["human_labels_created_or_approved"] == 0
    assert manifest["frozen_policies_modified"] is False
    assert set(manifest["source_artifact_sha256"]) == set(source_hashes())


@pytest.mark.controlled_evidence("complete_corpus")
def test_human_labels_are_never_presented_as_ground_truth(generated) -> None:
    output, _ = generated
    results = _json(output, "consolidated_results.json")
    human = results["human_label_diagnostics"]
    assert human["approved_ground_truth_labels"] == 0
    assert human["status"] == "DIAGNOSTIC_PROVISIONAL_NOT_GROUND_TRUTH"
    statuses = {
        row["label_status"] for row in _rows(output, "tables/human_label_policy_correctness.csv")
    }
    assert "HUMAN_APPROVED_LEDGER_VALIDATED" not in statuses
    assert {
        "REVIEWER_1_INDEPENDENT_UNADJUDICATED",
        "REVIEWER_2_INDEPENDENT_UNADJUDICATED",
        "PROVISIONAL_ADJUDICATED_NOT_APPROVED",
    } <= statuses
    assert "not correctness" in results["interpretation"]["agreement_with_separate"]


@pytest.mark.controlled_evidence("complete_corpus")
def test_tables_respect_record_units_and_coverage(generated) -> None:
    output, _ = generated
    policies = _rows(output, "tables/policy_comparison.csv")
    m532 = [
        r for r in policies if r["source"] == "m532_repeatability_targeted" and r["scope"] == "ALL"
    ]
    assert {int(r["records"]) for r in m532} == {32}
    assert {int(r["trials"]) for r in m532} == {96}
    stage_d = [r for r in policies if r["source"] == "m51_stage_d_heldout" and r["scope"] == "ALL"]
    assert {int(r["records"]) for r in stage_d} == {1200}
    orders = _rows(output, "tables/stage_d_reordering_ablation.csv")
    assert all(r["query_decisions_identical_to_frozen_order"] == "True" for r in orders)
    coverage = _json(output, "coverage_and_limitations.json")
    assert coverage["unsupported_or_partial_comparisons"]


@pytest.mark.controlled_evidence("complete_corpus")
def test_every_figure_has_a_table_view_and_no_record_identifiers(generated) -> None:
    output, _ = generated
    figures = sorted((output / "figures").glob("*.svg"))
    assert len(figures) == 9
    for figure in figures:
        data = output / "figure_data" / (figure.stem + ".csv")
        assert data.is_file() and _rows(output, f"figure_data/{figure.stem}.csv")
        assert b"<title>" in figure.read_bytes()
    for path in output.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".csv", ".md", ".svg"}:
            assert not RECORD_ID_PATTERN.search(path.read_text("utf-8")), path.name


@pytest.mark.controlled_evidence("complete_corpus")
def test_regeneration_keeps_identical_output_and_refuses_different_content(offline) -> None:
    before = _tree(COMMITTED)

    def different() -> PreparedOutput:
        return PreparedOutput(
            files={"REPRODUCIBILITY.md": b"different"},
            manifest_fields={"implementation_sha256": implementation_hashes()},
        )

    with pytest.raises(GenerationFailure) as error:
        generate(DEFAULT_OUTPUT, prepare_function=different)
    assert error.value.stage == "results_publication"
    assert isinstance(error.value.cause, FileExistsError)
    assert _tree(COMMITTED) == before
    for protected in WATCHED[:3]:
        with pytest.raises(ValueError, match="refusing"):
            generate(protected)


@pytest.mark.controlled_evidence("complete_corpus")
def test_runner_verify_only(capsys) -> None:
    from experiments.milestone_5_5_6.run_consolidated_evaluation import main

    assert main(["--verify-only"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"
