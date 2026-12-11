from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from semanticflow.dataset.generalization import IndependentRecord
from semanticflow.optimizer.m54_sampling import (
    COHORT_CALIBRATION,
    COHORT_PILOT,
    COHORT_REPRESENTATIVE,
    COHORT_STRESS,
    HoldoutShortfallError,
    RawSourceError,
    SnapshotIndex,
    WorkloadSource,
    evaluation_id,
    exact_text_sha256,
    rank_key,
    sample_workload,
    stable_record_id,
    validate_holdout,
    verify_raw_source,
)

QUOTAS = {
    "representative": 6,
    "calibration_random": 2,
    "pilot": 2,
    "window": 8,
    "calibration_boundary": 2,
    "stress": 3,
}
WORDS = (
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
    "mike",
    "november",
    "oscar",
    "papa",
    "quebec",
    "romeo",
    "sierra",
    "tango",
    "uniform",
    "victor",
    "whiskey",
    "xray",
    "yankee",
    "zulu",
)


def _text(index: int) -> str:
    # Distinct vocabularies keep simhash signatures far apart.
    words = [f"{WORDS[(index * 7 + k) % len(WORDS)]}{index}w{k}" for k in range(12)]
    return " ".join(words)


def _source(group_constrained: bool = False) -> WorkloadSource:
    return WorkloadSource(
        "m51_banking_card_unauthorized_refund",
        "banking77_queries",
        Path("unused.csv"),
        "0" * 64,
        lambda _: iter(()),
        "test",
        "test",
        group_constrained,
    )


def _records(count: int, *, prefix: str = "src") -> list[IndependentRecord]:
    return [
        IndependentRecord(f"{prefix}:{i}", _text(i), f"g:{i}", None, {"upstream_split": "test"})
        for i in range(count)
    ]


def _ranked(records, seed: int = 1):
    return sorted(((rank_key(seed, r.source_id), r) for r in records), key=lambda x: x[0])


def _sample(records, snapshots=None, referenced=None, **kwargs):
    return sample_workload(
        _source(kwargs.pop("group_constrained", False)),
        snapshots or SnapshotIndex(),
        referenced or set(),
        quotas=QUOTAS,
        ranked=_ranked(records, kwargs.pop("seed", 1)),
        pool_stats={},
        **kwargs,
    )


def test_cohorts_are_disjoint_and_sized() -> None:
    sample = _sample(_records(60))
    cohorts = [record.cohort for record in sample.records]
    assert cohorts.count(COHORT_REPRESENTATIVE) == 6
    assert cohorts.count(COHORT_CALIBRATION) == 4
    assert cohorts.count(COHORT_PILOT) == 2
    assert cohorts.count(COHORT_STRESS) == 3
    assert len({record.evaluation_id for record in sample.records}) == len(sample.records)


def test_representative_cohort_is_the_first_eligible_ranks() -> None:
    records = _records(60)
    sample = _sample(records)
    ranked_ids = [r.source_id for _, r in _ranked(records)]
    representative = [
        r.source_record_id for r in sample.records if r.cohort == COHORT_REPRESENTATIVE
    ]
    assert representative == ranked_ids[:6]
    assert {r.selection_rule for r in sample.records if r.cohort == COHORT_REPRESENTATIVE} == {
        "seeded_sha256_rank_uniform"
    }


def test_sampling_is_deterministic_and_seed_dependent() -> None:
    records = _records(60)
    first = [r.evaluation_id for r in _sample(records).records]
    again = [r.evaluation_id for r in _sample(list(reversed(records))).records]
    other = [r.evaluation_id for r in _sample(records, seed=2).records]
    assert first == again
    assert first != other


def test_evaluation_ids_are_stable_and_cohort_independent() -> None:
    record = _records(1)[0]
    digest = exact_text_sha256(record.text)
    assert evaluation_id("banking77_queries", record.source_id, digest) == evaluation_id(
        "banking77_queries", record.source_id, digest
    )
    sample = _sample(_records(60))
    holdout = sample.records[0]
    assert holdout.evaluation_id == evaluation_id(
        holdout.dataset, holdout.source_record_id, holdout.exact_text_sha256
    )
    assert holdout.record_id == stable_record_id(holdout.dataset, holdout.source_record_id)


def test_prior_snapshot_and_referenced_records_are_excluded() -> None:
    records = _records(21)  # 18 needed + 3 planted exclusions: every record is examined
    snapshots = SnapshotIndex()
    in_snapshot = records[0]
    snapshots.add(
        "banking77_queries",
        stable_record_id("banking77_queries", in_snapshot.source_id),
        in_snapshot.text,
        "data/milestone_5",
        "evaluation",
    )
    duplicate_text = records[1]
    snapshots.add(
        "banking77_queries",
        "banking77_queries:" + "f" * 24,
        duplicate_text.text.upper(),  # same normalized text, different ID
        "data/milestone_5_1",
        "evaluation",
    )
    referenced = {stable_record_id("banking77_queries", records[2].source_id)}
    sample = _sample(records, snapshots=snapshots, referenced=referenced)
    chosen = {r.source_record_id for r in sample.records}
    assert not chosen & {records[0].source_id, records[1].source_id, records[2].source_id}
    reasons = sample.accounting["exclusion_reasons"]
    assert reasons["in_prior_snapshot_by_id"] == 1
    assert reasons["exact_or_normalized_duplicate_of_snapshot_text"] == 1
    assert reasons["referenced_in_repository"] == 1
    validate_holdout(list(sample.records), snapshots, sources=(_source(),))


def test_near_duplicates_and_quotes_are_excluded() -> None:
    records = _records(20)  # 18 needed + 2 planted exclusions (plus the near copy)
    near = IndependentRecord("src:near", records[5].text + " extra", "g:near", None, {})
    quoted_record = records[7]
    snapshots = SnapshotIndex()
    snapshots.add("banking77_queries", "banking77_queries:" + "e" * 24, records[5].text, "s", "p")
    sample = _sample(
        [near, *records],
        snapshots=snapshots,
        quoted=lambda text: text == quoted_record.text,
    )
    chosen = {r.source_record_id for r in sample.records}
    assert "src:near" not in chosen and records[5].source_id not in chosen
    assert quoted_record.source_id not in chosen
    reasons = sample.accounting["exclusion_reasons"]
    assert reasons["text_quoted_in_repository_or_uncheckable"] == 1


def test_duplicates_within_holdout_and_short_texts_are_excluded() -> None:
    records = _records(80)
    copy = IndependentRecord("src:copy", records[3].text, "g:copy", None, {})
    short = IndependentRecord("src:short", "ok thanks", "g:short", None, {})
    sample = _sample([*records, copy, short])
    texts = [r.text for r in sample.records]
    assert len(texts) == len(set(texts))
    assert "src:short" not in {r.source_record_id for r in sample.records}


def test_group_constraint_prevents_shared_products() -> None:
    records = [
        IndependentRecord(
            f"src:{i}", _text(i), "product:same" if i < 10 else f"product:{i}", None, {}
        )
        for i in range(80)
    ]
    sample = _sample(records, group_constrained=True)
    groups = [r.primary_group for r in sample.records]
    assert len(groups) == len(set(groups))


def test_shortfall_is_reported_not_recycled() -> None:
    with pytest.raises(HoldoutShortfallError, match="Not recycling"):
        _sample(_records(10))


def test_validation_detects_tampering() -> None:
    sample = _sample(_records(60))
    records = list(sample.records)
    records[0] = replace(records[0], text=records[0].text + " changed")
    with pytest.raises(ValueError, match="exact text hash"):
        validate_holdout(records, SnapshotIndex(), sources=(_source(),))
    duplicated = [sample.records[0], sample.records[0]]
    with pytest.raises(ValueError, match="duplicate"):
        validate_holdout(duplicated, SnapshotIndex(), sources=(_source(),))


def test_raw_source_must_match_its_pin(tmp_path: Path) -> None:
    path = tmp_path / "raw.csv"
    path.write_text("text,category\nhello,x\n", "utf-8")
    source = replace(_source(), raw_path=path)
    with pytest.raises(RawSourceError, match="pinned hash"):
        verify_raw_source(source)
    with pytest.raises(RawSourceError, match="missing"):
        verify_raw_source(replace(_source(), raw_path=tmp_path / "absent.csv"))
