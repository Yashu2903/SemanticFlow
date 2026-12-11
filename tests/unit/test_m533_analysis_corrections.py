from __future__ import annotations

from pathlib import Path

from semanticflow.optimizer import m533_analysis
from semanticflow.optimizer.m533_analysis import _full_evidence_summary, source_code_hashes
from semanticflow.optimizer.m533_stability import (
    ActionObservation,
    DevelopmentProfile,
    ReplayTrial,
    experiment_fingerprint,
)


def _trial() -> ReplayTrial:
    batch = ActionObservation(
        action_id="batch",
        predicate_ids=("p",),
        probabilities={"p": 0.51},
        decisions={"p": True},
        input_tokens=10,
        output_tokens=2,
        cost_usd=0.1,
        reserved_cost_usd=0.2,
    )
    separate = ActionObservation(
        action_id="separate",
        predicate_ids=("p",),
        probabilities={"p": 0.49},
        decisions={"p": False},
        input_tokens=8,
        output_tokens=2,
        cost_usd=0.2,
        reserved_cost_usd=0.3,
    )
    return ReplayTrial(
        record_id="record",
        workload_id="workload",
        group="group",
        source_stratum="stratum",
        repetition=1,
        predicate_ids=("p",),
        batch=batch,
        separate={"p": separate},
    )


def test_full_summary_uses_requested_session_only(
    tmp_path: Path, monkeypatch
) -> None:
    session_a = tmp_path / "session-a"
    session_b = tmp_path / "session-b"
    calls: list[Path] = []

    def analyze(session: Path) -> dict[str, object]:
        calls.append(session)
        unstable = session == session_b
        return {
            "within_operator_metrics": [
                {"all_decisions_identical": not unstable},
                {"all_decisions_identical": True},
            ]
        }

    monkeypatch.setattr(m533_analysis, "analyze_repeatability_session", analyze)
    summary_a = _full_evidence_summary([_trial()], session_a)
    summary_b = _full_evidence_summary([_trial()], session_b)
    assert calls == [session_a, session_b]
    assert summary_a["unstable_within_operator_series"] == 0
    assert summary_b["unstable_within_operator_series"] == 1


def test_source_hash_and_experiment_fingerprint_change_with_code(tmp_path: Path) -> None:
    implementation = tmp_path / "implementation.py"
    implementation.write_text("version = 1\n", encoding="utf-8")
    first_hashes = source_code_hashes({"implementation.py": implementation})
    implementation.write_text("version = 2\n", encoding="utf-8")
    second_hashes = source_code_hashes({"implementation.py": implementation})
    assert first_hashes != second_hashes

    profile = DevelopmentProfile(
        estimates={},
        predicted_costs={},
        reserved_costs={},
        global_ordinal_risk=0.0,
        source_record_ids=("development",),
        fingerprint="profile",
    )
    metadata = {"source_session_identity": "session"}
    first = experiment_fingerprint(
        metadata,
        "split",
        profile,
        {"executed_source_sha256": first_hashes},
    )
    second = experiment_fingerprint(
        metadata,
        "split",
        profile,
        {"executed_source_sha256": second_hashes},
    )
    assert first != second
