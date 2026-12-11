from __future__ import annotations

import hashlib
import json
import shutil
import socket
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from semanticflow.dataset.generalization import normalize_text
from semanticflow.optimizer.m54_sampling import read_holdout_snapshot
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m541_protocol import (
    DEFAULT_OUTPUT,
    EXPECTED_ARTIFACTS,
    V1_MANIFEST_SHA256,
    V1_OUTPUT,
    V1_SNAPSHOT,
    generate_v2,
    source_hashes,
    verify_v2,
)


def _tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _refuse(*_: object, **__: object) -> None:
    raise AssertionError("M5.4.1 must not open network connections or provider requests")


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
    v1 = _tree(ROOT / V1_OUTPUT)
    output = tmp_path_factory.mktemp("m541") / "v2"
    result = generate_v2(output)
    assert source_hashes() == sources
    assert _tree(ROOT / V1_OUTPUT) == v1
    return output, result


def _json(root: Path, name: str):
    return json.loads((root / name).read_text("utf-8"))


# The contamination check scans every text file under the M5.4 self paths, and v2 records
# how many it scanned. Later milestones (M5.4.2) add files there, so a regeneration today
# differs from the committed v2 in that one count (and therefore in that artifact's hash and
# the manifest). Everything else must stay byte-identical.
SCOPE_COUNT_ARTIFACT = "holdout_integrity_verification.json"
MANIFEST = "artifact_integrity_manifest.json"


# The historical exposure scan (exposure_recheck.scan) likewise records the size of the
# repository it scanned. Files added by later milestones outside the M5.4 self paths (for
# example M5.5-M5.6) change the file count and the quotation-corpus fingerprint. The record
# references (count and registry fingerprint) and every holdout classification must not change.
SCAN_SCOPE_FIELDS = ("files_scanned", "quotation_corpus_files", "quotation_corpus_fingerprint")
DOCUMENTED_IMPLEMENTATION_MIGRATIONS = {"src/semanticflow/optimizer/m541_protocol.py"}


def _without_scope_count(document: dict) -> tuple[dict, int]:
    count = document["self_path_contamination"].pop("self_path_text_files_scanned")
    scan = document["exposure_recheck"]["scan"]
    count += scan["files_scanned"]
    for field in SCAN_SCOPE_FIELDS:
        scan.pop(field)
    return document, count


@pytest.mark.controlled_evidence("complete_corpus")
def test_generation_reproduces_committed_v2_byte_for_byte(generated) -> None:
    output, result = generated
    assert result["status"] == "COMPLETE"
    assert result["live_execution_enabled"] is False
    assert result["provider_requests_made"] == 0
    committed = ROOT / DEFAULT_OUTPUT
    assert verify_v2(committed)["status"] == "PASS"
    regenerated, published = _tree(output), _tree(committed)
    assert set(regenerated) == set(published)
    assert set(regenerated) == EXPECTED_ARTIFACTS | {MANIFEST}
    differing = {name for name in published if published[name] != regenerated[name]}
    assert differing <= {SCOPE_COUNT_ARTIFACT, MANIFEST}
    if differing:
        old, old_count = _without_scope_count(_json(committed, SCOPE_COUNT_ARTIFACT))
        new, new_count = _without_scope_count(_json(output, SCOPE_COUNT_ARTIFACT))
        assert old == new
        assert new_count >= old_count
        old_manifest, new_manifest = _json(committed, MANIFEST), _json(output, MANIFEST)
        for manifest in (old_manifest, new_manifest):
            manifest.pop("manifest_fingerprint")
            manifest["generated_artifact_sha256"].pop(SCOPE_COUNT_ARTIFACT)
        implementation_changes = {
            path
            for path in old_manifest["implementation_sha256"]
            if old_manifest["implementation_sha256"][path]
            != new_manifest["implementation_sha256"][path]
        }
        assert implementation_changes <= DOCUMENTED_IMPLEMENTATION_MIGRATIONS
        for path in implementation_changes:
            old_manifest["implementation_sha256"].pop(path)
            new_manifest["implementation_sha256"].pop(path)
        assert old_manifest == new_manifest


@pytest.mark.controlled_evidence("complete_corpus")
def test_v1_is_preserved_and_reused_by_pinned_hash(generated) -> None:
    output, _ = generated
    assert (
        hashlib.sha256(
            (ROOT / V1_OUTPUT / "artifact_integrity_manifest.json").read_bytes()
        ).hexdigest()
        == V1_MANIFEST_SHA256
    )
    manifest = _json(output, "artifact_integrity_manifest.json")
    assert manifest["external_generated_artifact_sha256"] == {}
    assert V1_SNAPSHOT.as_posix() in manifest["external_reused_artifact_sha256"]
    integrity = _json(output, "holdout_integrity_verification.json")
    assert integrity["new_snapshot_version_required"] is False
    assert integrity["corrected_sampler_membership_identical"] is True
    assert integrity["independence_qualifications"]["frozen"] is False


@pytest.mark.controlled_evidence("complete_corpus")
def test_statistical_conclusions_are_not_overstated(generated) -> None:
    output, _ = generated
    analysis = _json(output, "paired_noninferiority_power_analysis.json")
    assert analysis["status"] == "CONFIRMATORY_SAMPLE_SIZE_NOT_YET_VALIDATED"
    assert analysis["inferential_procedure"]["validation"]["all_passed"] is True
    assert analysis["is_450_sufficient"]["answer"] == "CONDITIONAL_NOT_ESTABLISHED"
    assert analysis["type_i_error"]["maximum_exact_at_margin_boundary_planned_design"] <= 0.03
    agreement = analysis["simulation_method"]["agreement_with_exact"]
    assert agreement["beyond_4_standard_errors"] == 0
    rule = _json(output, "pilot_decision_rule.json")
    assert rule["status"].startswith("PROPOSED")
    characteristics = _json(output, "pilot_operating_characteristics.json")
    assert characteristics["sixty_records_can_reach_proceed"] is False
    readiness = _json(output, "research_readiness_report.json")
    assert readiness["status"] == "NOT_READY_FOR_M5_5_LIVE_EXECUTION"
    assert readiness["live_execution_enabled"] is False
    assert readiness["human_approvals_recorded_by_m541"] == 0
    protocol = _json(output, "revised_prospective_protocol_draft.json")
    v1_protocol = _json(ROOT / V1_OUTPUT, "prospective_evaluation_protocol.json")
    assert protocol["primary_hypothesis"] == v1_protocol["primary_hypothesis"]
    assert protocol["status"] == "DRAFT_NOT_FROZEN_NOT_AUTHORIZED"


@pytest.mark.controlled_evidence("complete_corpus")
def test_artifacts_contain_no_holdout_text(generated) -> None:
    output, _ = generated
    records = read_holdout_snapshot(ROOT / V1_SNAPSHOT)
    windows = {
        " " + " ".join(normalize_text(r.text).split()[:12]) + " "
        for r in records
        if len(normalize_text(r.text)) >= 20
    }
    for path in sorted(output.rglob("*")):
        if path.is_file():
            corpus = " " + normalize_text(path.read_text("utf-8")) + " "
            assert not any(window in corpus for window in windows), path.name


def test_generation_refuses_the_v1_location(offline) -> None:
    with pytest.raises(ValueError, match="refusing"):
        generate_v2(V1_OUTPUT)


@pytest.mark.controlled_evidence("complete_corpus")
def test_verify_only_reports_an_incomplete_copy(tmp_path: Path) -> None:
    copy = tmp_path / "v2_copy"
    shutil.copytree(ROOT / DEFAULT_OUTPUT, copy)
    assert verify_v2(copy)["status"] == "PASS"
    (copy / "pilot_decision_rule.json").unlink()
    assert verify_v2(copy)["status"] == "INCOMPLETE"
    (copy / "artifact_integrity_manifest.json").unlink()
    assert verify_v2(copy)["status"] == "INCOMPLETE"


@pytest.mark.controlled_evidence("complete_corpus")
def test_runner_verify_only(capsys) -> None:
    from experiments.milestone_5_4.run_m541_validation import main

    assert main(["--verify-only"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"
