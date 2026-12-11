from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m533_analysis import generate
from semanticflow.optimizer.m533_stability import SESSION, load_replay_trials, split_manifest


@pytest.mark.controlled_evidence("m532_replay")
def test_real_repeatability_evidence_reconstructs_and_generates_deterministically(
    tmp_path: Path,
) -> None:
    trials, metadata = load_replay_trials()
    assert metadata["physical_requests"] == 357
    assert metadata["http_attempts"] == 357
    assert len({trial.record_id for trial in trials}) == 32
    assert len(trials) == 96
    assert sum(len(trial.predicate_ids) for trial in trials) == 261
    assert sum(
        trial.batch.decisions[predicate]
        != trial.separate[predicate].decisions[predicate]
        for trial in trials
        for predicate in trial.predicate_ids
    ) == 12
    assert sum(trial.batch_query != trial.separate_query for trial in trials) == 4

    rows, first_split_fingerprint = split_manifest()
    group_partitions = Counter(
        (row["diagnostic_group"], row["partition"]) for row in rows
    )
    assert set(group_partitions.values()) == {4}
    evaluation_workloads = Counter(
        row["workload_id"] for row in rows if row["partition"] == "evaluation"
    )
    assert sorted(evaluation_workloads.values()) == [3, 4, 9]

    source_hash = hashlib.sha256(
        (SESSION / "execution_events.jsonl").read_bytes()
    ).hexdigest()
    v1 = ROOT / "results" / "milestone_5_3_3" / "offline_analysis_v1"
    v1_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in v1.iterdir()
        if path.is_file()
    }
    historical_docs = ROOT / "docs" / "milestone_5_3_3"
    doc_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in historical_docs.glob("M5.3.3_*.md")
        if path.name
        not in {"M5.3.3_IMPLEMENTATION_CORRECTIONS.md", "M5.3.3_V1_V2_COMPARISON.md"}
    }
    first = generate(tmp_path / "first", tmp_path / "docs-first")
    second = generate(tmp_path / "second", tmp_path / "docs-second")
    assert first["experiment_fingerprint"] == second["experiment_fingerprint"]
    assert first["source_evidence"]["predicate_disagreements"] == 12
    assert first["source_evidence"]["complete_query_disagreements"] == 4
    expected = {
        "always_batch": (4, 0.5),
        "fixed_margin_0_05": (1, 1 / 6),
        "cost_risk_aware": (2, 1 / 3),
        "stability_aware": (0, 0.0),
        "always_separate": (0, 0.0),
    }
    for policy, (mismatches, cvar) in expected.items():
        result = first["primary_policy_results"][policy]
        assert result["query_mismatch_count_relative_to_separate"] == mismatches
        assert result["record_level_consistency_loss_cvar_90"] == pytest.approx(cvar)
    manifest = json.loads(
        (tmp_path / "first" / "artifact_integrity_manifest.json").read_text("utf-8")
    )
    for relative, expected_hash in manifest["generated_artifact_hashes"].items():
        assert hashlib.sha256((tmp_path / "first" / relative).read_bytes()).hexdigest() == (
            expected_hash
        )
    assert split_manifest()[1] == first_split_fingerprint
    assert hashlib.sha256(
        (SESSION / "execution_events.jsonl").read_bytes()
    ).hexdigest() == source_hash
    assert v1_hashes == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in v1.iterdir()
        if path.is_file()
    }
    assert doc_hashes == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in historical_docs.glob("M5.3.3_*.md")
        if path.name
        not in {"M5.3.3_IMPLEMENTATION_CORRECTIONS.md", "M5.3.3_V1_V2_COMPARISON.md"}
    }


@pytest.mark.controlled_evidence("m532_replay")
def test_custom_session_identity_is_isolated_and_v1_is_immutable(tmp_path: Path) -> None:
    copied_session = tmp_path / "isolated-session"
    shutil.copytree(SESSION, copied_session)
    _, default_metadata = load_replay_trials(SESSION)
    _, copied_metadata = load_replay_trials(copied_session)
    assert copied_metadata["resolved_source_session"] == str(copied_session.resolve())
    assert copied_metadata["resolved_source_session"] != default_metadata[
        "resolved_source_session"
    ]
    assert copied_metadata["source_session_identity"] == default_metadata[
        "source_session_identity"
    ]
    isolated = generate(
        tmp_path / "isolated-output",
        tmp_path / "isolated-docs",
        session=copied_session,
    )
    assert isolated["source_evidence"]["predicate_disagreements"] == 12
    config = json.loads(
        (tmp_path / "isolated-output" / "frozen_experiment_config.json").read_text(
            "utf-8"
        )
    )
    assert config["resolved_source_session"] == str(copied_session.resolve())
    with pytest.raises(ValueError, match="immutable"):
        generate(
            ROOT / "results" / "milestone_5_3_3" / "offline_analysis_v1",
            tmp_path / "blocked-docs",
        )
