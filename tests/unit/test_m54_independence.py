from __future__ import annotations

import pytest

from semanticflow.optimizer.m54_independence import (
    Exposure,
    ExposureRegistry,
    Qualification,
    _role,
    _scan_text,
    assess_record,
    summarize_assessments,
)

RID = "banking77_queries:" + "a" * 24
TEXT = "Why was I charged twice for topping up my account with my debit card yesterday?"


def _registry(**kwargs) -> ExposureRegistry:
    registry = ExposureRegistry()
    registry.quote_corpus = kwargs.get("corpus", " unrelated words only ")
    registry.snapshot_membership = kwargs.get("snapshots", {})
    registry.unreadable = kwargs.get("unreadable", [])
    for role, kind in kwargs.get("refs", []):
        registry.references[RID].add((role, kind))
    return registry


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("results/milestone_5_1/stage_d_live_v3/operators/x/decisions.jsonl", "evaluation"),
        ("results/milestone_5/live_fusion_pilot_x/decisions.jsonl", "development"),
        (
            "results/milestone_5_3_2/offline_analysis/frozen_targeted_validation_request_plan.csv",
            "planning",
        ),
        (
            "results/milestone_5_3_2/offline_analysis/independent_candidate_selection_manifest.csv",
            "planning",
        ),
        (
            "results/milestone_5_3_2/offline_analysis/repeatability_sample_manifest.csv",
            "development",
        ),
        (
            "results/milestone_5_3_4/offline_preparation_v3/prospective_cohort_manifest.csv",
            "planning",
        ),
        (
            "results/milestone_5_3_4/offline_preparation_v3/historical_human_review/x.csv",
            "evaluation",
        ),
        ("results/milestone_5_3_6/provisional_adjudication_v1/x.csv", "evaluation"),
        ("docs/milestone_5_report.md", "development"),
        ("configs/milestone_5_1/workloads.yaml", "development"),
        ("m534_v3_final_audit.zip", "planning"),
    ],
)
def test_documented_file_roles(path: str, kind: str) -> None:
    assert _role(path)[1] == kind


def test_scan_records_references_by_role() -> None:
    registry = ExposureRegistry()
    found = _scan_text("docs/notes.md", f"see {RID} and {RID}", registry, container="file")
    assert found == 1
    assert registry.kinds(RID) == {"development"}


def test_development_reference_is_confirmed_exposure() -> None:
    registry = _registry(refs=[("documentation_or_manual_inspection", "development")])
    result = assess_record(RID, TEXT, registry, provenance_valid=True)
    assert (result.exposure, result.qualification) == (
        Exposure.CONFIRMED_DEVELOPMENT,
        Qualification.CONFIRMED_EXPOSED,
    )


def test_evaluation_reference_is_confirmed_evaluation_exposure() -> None:
    registry = _registry(refs=[("m5.1_stage_d_held_out_execution", "evaluation")])
    result = assess_record(RID, TEXT, registry, provenance_valid=True)
    assert result.exposure == Exposure.CONFIRMED_EVALUATION
    assert result.qualification == Qualification.CONFIRMED_EXPOSED


def test_development_partition_membership_is_confirmed_exposure() -> None:
    registry = _registry(snapshots={RID: ("data/milestone_5", "selection")})
    result = assess_record(RID, TEXT, registry, provenance_valid=True)
    assert result.exposure == Exposure.CONFIRMED_DEVELOPMENT


def test_absence_from_incomplete_registries_is_not_independence() -> None:
    # In a working snapshot, referenced only by planning files: never "independent".
    registry = _registry(
        snapshots={RID: ("data/milestone_5", "evaluation")},
        refs=[("m5.3.4_prospective_planning_without_outcomes", "planning")],
    )
    result = assess_record(RID, TEXT, registry, provenance_valid=True)
    assert result.exposure == Exposure.UNKNOWN
    assert result.qualification == Qualification.DIAGNOSTIC_ONLY
    assert result.row()["project_process_independence"] == "NOT_ESTABLISHED"


def test_incomplete_scan_prevents_qualification() -> None:
    registry = _registry(unreadable=["results/broken.json"])
    result = assess_record(RID, TEXT, registry, provenance_valid=True)
    assert result.qualification == Qualification.UNQUALIFIED


def test_quoted_text_is_development_exposure() -> None:
    corpus = " why was i charged twice for topping up my account with my debit card yesterday "
    registry = _registry(corpus=corpus)
    result = assess_record(RID, TEXT, registry, provenance_valid=True)
    assert result.quoted_in_repository is True
    assert result.exposure == Exposure.CONFIRMED_DEVELOPMENT


def test_unreferenced_unquoted_record_outside_snapshots_is_qualified() -> None:
    result = assess_record(RID, TEXT, _registry(), provenance_valid=True)
    assert result.exposure == Exposure.VERIFIED_ABSENT
    assert result.qualification == Qualification.QUALIFIED
    row = result.row()
    assert row["project_process_independence"] == "ESTABLISHED"
    assert row["pretraining_exposure"].startswith("UNKNOWN")


def test_stress_records_are_diagnostic_by_design() -> None:
    result = assess_record(RID, TEXT, _registry(), provenance_valid=True, diagnostic_by_design=True)
    assert result.qualification == Qualification.DIAGNOSTIC_ONLY


def test_invalid_provenance_is_invalid() -> None:
    result = assess_record(RID, TEXT, _registry(), provenance_valid=False)
    assert (result.exposure, result.qualification) == (Exposure.INVALID, Qualification.INVALID)


def test_summary_counts() -> None:
    results = [
        assess_record(RID, TEXT, _registry(), provenance_valid=True),
        assess_record(RID, TEXT, _registry(), provenance_valid=False),
    ]
    summary = summarize_assessments(results)
    assert summary["independently_qualified"] == 1
    assert summary["records"] == 2
