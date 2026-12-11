from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from semanticflow.optimizer.m534_analysis import generate, verify_artifacts


@pytest.mark.controlled_evidence("m532_replay")
def test_offline_pipeline_is_deterministic_and_preserves_historical_evidence(
    tmp_path: Path,
) -> None:
    historical = Path(
        "results/milestone_5_3_3/offline_analysis_v2/artifact_integrity_manifest.json"
    )
    historical_hash = hashlib.sha256(historical.read_bytes()).hexdigest()
    first = generate(tmp_path / "first")
    second = generate(tmp_path / "second")
    assert first["configuration_fingerprint"] == second["configuration_fingerprint"]
    assert first["action_universe_fingerprint"] == second["action_universe_fingerprint"]
    assert first["selected_records"] == 300
    assert first["planned_requests"] == 1100
    assert verify_artifacts(tmp_path / "first")["status"] == "PASS"
    assert verify_artifacts(tmp_path / "second")["status"] == "PASS"
    assert hashlib.sha256(historical.read_bytes()).hexdigest() == historical_hash
    readiness = json.loads((tmp_path / "first/evaluation_readiness_report.json").read_text("utf-8"))
    assert readiness["human_approved_labels"] == 0
    assert readiness["live_validation_completed"] is False
    assert readiness["human_adjudication_completed"] is False
    assert readiness["cohort_independently_qualified"] is False
    assert readiness["experiment_status"] == "DRAFT_NOT_AUTHORIZED"
    assert (tmp_path / "first/historical_human_review/reviewer_distribution_package").is_dir()
    assert (tmp_path / "first/historical_human_review/restricted_research_audit_package").is_dir()


@pytest.mark.controlled_evidence("m532_replay")
def test_artifact_verification_detects_mutation(tmp_path: Path) -> None:
    output = tmp_path / "output"
    generate(output)
    (output / "dry_run_report.json").write_text("{}\n", encoding="utf-8")
    result = verify_artifacts(output)
    assert result["status"] == "FAIL"
    assert "dry_run_report.json" in result["generated_artifact_mismatches"]
