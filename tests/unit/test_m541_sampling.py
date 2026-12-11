from __future__ import annotations

import hashlib
import random
from dataclasses import replace
from pathlib import Path

import pytest

from semanticflow.dataset.generalization import IndependentRecord, simhash64
from semanticflow.dataset.generalization import text_sha256 as normalized_text_sha256
from semanticflow.optimizer import m54_sampling
from semanticflow.optimizer.m54_sampling import (
    COHORT_CALIBRATION,
    COHORT_REPRESENTATIVE,
    COHORT_STRESS,
    WORKLOAD_SOURCES,
    HoldoutRecord,
    HoldoutValidationError,
    SnapshotIndex,
    WithinScopeNearDuplicateIndex,
    WorkloadSource,
    evaluation_id,
    exact_text_sha256,
    holdout_pair_report,
    rank_key,
    sample_workload,
    stable_record_id,
    validate_holdout,
)
from semanticflow.optimizer.m534_protocol import _jaccard, _shingles

SMS = next(source for source in WORKLOAD_SOURCES if source.dataset == "sms_spam")
BEAUTY = next(source for source in WORKLOAD_SOURCES if source.group_constrained)
VOCABULARY = [f"word{index}" for index in range(400)]


def _far_simhash(text: str) -> int:
    """Pseudo-random 64-bit signature: unrelated texts are never within Hamming 3."""

    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


@pytest.fixture
def signatures(monkeypatch):
    """Control simhash per text so each rule can be exercised in isolation."""

    table: dict[str, int] = {}

    def fake(text: str) -> int:
        return table.get(text, _far_simhash(text))

    monkeypatch.setattr(m54_sampling, "simhash64", fake)
    return table


def _text(seed: int, words: int = 60) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(VOCABULARY) for _ in range(words))


def _record(
    text: str,
    source_id: str,
    *,
    cohort: str = COHORT_REPRESENTATIVE,
    source: WorkloadSource = SMS,
    group: str | None = None,
) -> HoldoutRecord:
    exact = exact_text_sha256(text)
    return HoldoutRecord(
        evaluation_id=evaluation_id(source.dataset, source_id, exact),
        record_id=stable_record_id(source.dataset, source_id),
        dataset=source.dataset,
        workload_id=source.workload_id,
        cohort=cohort,
        source_record_id=source_id,
        source_partition="single_source_collection",
        source_path=source.raw_path.as_posix(),
        source_sha256=source.raw_sha256,
        exact_text_sha256=exact,
        normalized_text_sha256=normalized_text_sha256(text),
        simhash64=f"{m54_sampling.simhash64(text):016x}",
        rank_position=0,
        selection_rule="seeded_sha256_rank_uniform",
        selection_score=0.0,
        primary_group=group or f"group:{source_id}",
        secondary_group=None,
        text=text,
    )


def _near_copy(text: str) -> str:
    words = text.split()
    words[-1] = "changedword"
    return " ".join(words)


def _validation_error(records, snapshots=None) -> dict:
    with pytest.raises(HoldoutValidationError) as error:
        validate_holdout(records, snapshots or SnapshotIndex())
    return error.value.report


def test_clean_holdout_passes(signatures) -> None:
    records = [_record(_text(i), f"s{i}") for i in range(6)]
    report = validate_holdout(records, SnapshotIndex())
    assert report["status"] == "PASS"
    assert report["pairwise"]["pairs_compared"] == 15
    assert report["pairwise"]["unique_duplicate_or_near_duplicate_pairs"] == 0


def test_exact_duplicates_are_counted_once(signatures) -> None:
    text = _text(1)
    report = _validation_error([_record(text, "a"), _record(text, "b"), _record(_text(2), "c")])
    pairs = report["pairwise"]
    assert pairs["exact_duplicate_pairs"] == 1
    assert pairs["normalized_duplicate_pairs"] == 1
    assert pairs["unique_duplicate_or_near_duplicate_pairs"] == 1


def test_normalized_duplicates(signatures) -> None:
    text = _text(3)
    report = _validation_error([_record(text, "a"), _record(text.upper() + "!", "b")])
    pairs = report["pairwise"]
    assert pairs["exact_duplicate_pairs"] == 0
    assert pairs["normalized_duplicate_pairs"] == 1


def test_simhash_only_near_duplicates(signatures) -> None:
    left, right = _text(4), _text(5)
    signatures[left], signatures[right] = 0, 0b111  # Hamming distance 3
    assert _jaccard(_shingles(left), _shingles(right)) < 0.92
    pairs = _validation_error([_record(left, "a"), _record(right, "b")])["pairwise"]
    assert pairs["simhash_near_duplicate_pairs"] == 1
    assert pairs["simhash_only_pairs"] == 1
    assert pairs["jaccard_near_duplicate_pairs"] == 0


def test_jaccard_only_near_duplicates(signatures) -> None:
    left = _text(6)
    right = _near_copy(left)
    assert _jaccard(_shingles(left), _shingles(right)) >= 0.92
    signatures[left], signatures[right] = 0, (1 << 64) - 1
    pairs = _validation_error([_record(left, "a"), _record(right, "b")])["pairwise"]
    assert pairs["jaccard_near_duplicate_pairs"] == 1
    assert pairs["jaccard_only_pairs"] == 1
    assert pairs["simhash_near_duplicate_pairs"] == 0
    assert pairs["unique_duplicate_or_near_duplicate_pairs"] == 1


def test_pairs_satisfying_both_rules_are_not_double_counted(signatures) -> None:
    left = _text(7)
    right = _near_copy(left)
    signatures[left], signatures[right] = 0, 1
    pairs = _validation_error([_record(left, "a"), _record(right, "b")])["pairwise"]
    assert pairs["pairs_caught_by_both_simhash_and_jaccard"] == 1
    assert pairs["simhash_only_pairs"] == pairs["jaccard_only_pairs"] == 0
    assert pairs["unique_duplicate_or_near_duplicate_pairs"] == 1


def test_cross_cohort_near_duplicates(signatures) -> None:
    left = _text(8)
    records = [
        _record(left, "a", cohort=COHORT_REPRESENTATIVE),
        _record(_near_copy(left), "b", cohort=COHORT_CALIBRATION),
        _record(_text(9), "c", cohort=COHORT_STRESS),
    ]
    pairs = _validation_error(records)["pairwise"]
    assert pairs["cross_cohort_duplicate_or_near_duplicate_pairs"] == 1


def test_records_in_different_workloads_are_not_compared(signatures) -> None:
    text = _text(10)
    report = validate_holdout(
        [_record(text, "a"), _record(text + " beauty", "b", source=BEAUTY)], SnapshotIndex()
    )
    assert report["pairwise"]["pairs_compared"] == 0


def test_forged_signatures_are_rejected(signatures) -> None:
    record = _record(_text(11), "a")
    forged = replace(record, simhash64="0" * 16)
    report = _validation_error([forged])
    assert report["stored_signature_mismatches"] == {"simhash64": 1}
    tampered = replace(record, text=record.text + " extra")
    with pytest.raises(HoldoutValidationError, match="exact text hash"):
        validate_holdout([tampered], SnapshotIndex())
    wrong_pin = replace(record, source_sha256="0" * 64)
    with pytest.raises(HoldoutValidationError, match="source path or hash"):
        validate_holdout([wrong_pin], SnapshotIndex())


def test_prior_snapshot_overlap_is_rejected(signatures) -> None:
    record = _record(_text(12), "a")
    snapshots = SnapshotIndex()
    snapshots.add(SMS.dataset, record.record_id, record.text, "data/milestone_5", "evaluation")
    report = _validation_error([record], snapshots)
    assert report["overlap_with_prior_snapshots_by_rule"]["record_id"] == 1
    assert report["overlap_with_prior_snapshots_by_rule"]["exact_text"] == 1
    near = SnapshotIndex()
    near.add(SMS.dataset, "sms_spam:" + "f" * 24, _near_copy(record.text), "s", "p")
    report = _validation_error([record], near)
    assert "near_duplicate:word_trigram_jaccard" in report["overlap_with_prior_snapshots_by_rule"]


def test_group_constraint_is_enforced(signatures) -> None:
    records = [
        _record(_text(13), "a", source=BEAUTY, group="product:1"),
        _record(_text(14), "b", source=BEAUTY, group="product:1"),
    ]
    assert _validation_error(records)["pairwise"]["group_constraint_violations"] == 1


def test_expected_cohort_counts_are_checked(signatures) -> None:
    records = [_record(_text(15), "a")]
    with pytest.raises(HoldoutValidationError, match="cohort counts"):
        validate_holdout(records, SnapshotIndex(), expected_cohort_counts={"other": 1})


def test_pair_report_recomputes_from_text_not_stored_values(signatures) -> None:
    left = _text(16)
    right = _near_copy(left)
    signatures[left], signatures[right] = 0, (1 << 64) - 1
    records = [_record(left, "a"), replace(_record(right, "b"), simhash64="f" * 16)]
    assert holdout_pair_report(records)["jaccard_near_duplicate_pairs"] == 1


# ---------------------------------------------------------------------------
# Sampling-time enforcement and completeness
# ---------------------------------------------------------------------------

QUOTAS = {
    "representative": 6,
    "calibration_random": 2,
    "pilot": 2,
    "window": 8,
    "calibration_boundary": 2,
    "stress": 3,
}


def _test_source() -> WorkloadSource:
    return WorkloadSource(
        SMS.workload_id, SMS.dataset, Path("unused"), "0" * 64, lambda _: iter(()), "t", "t", False
    )


def _sample(records):
    ranked = sorted(((rank_key(1, r.source_id), r) for r in records), key=lambda x: x[0])
    return sample_workload(
        _test_source(), SnapshotIndex(), set(), quotas=QUOTAS, ranked=ranked, pool_stats={}
    )


def test_sampling_rejects_jaccard_near_duplicates_and_continues(signatures) -> None:
    base = [IndependentRecord(f"src:{i}", _text(100 + i), f"g{i}", None, {}) for i in range(18)]
    ranked_ids = [r.source_id for _, r in sorted((rank_key(1, r.source_id), r) for r in base)]
    first = next(r for r in base if r.source_id == ranked_ids[0])
    copy = IndependentRecord("src:copy", _near_copy(first.text), "gcopy", None, {})
    sample = _sample([*base, copy])
    reasons = sample.accounting["exclusion_reasons"]
    chosen = {record.source_record_id for record in sample.records}
    if rank_key(1, "src:copy") > rank_key(1, first.source_id):
        assert "src:copy" not in chosen
    assert reasons["near_duplicate_within_holdout_word_trigram_jaccard"] == 1
    assert sample.accounting["eligible_records_retained"] == 18
    again = _sample(list(reversed([*base, copy])))
    assert [r.evaluation_id for r in again.records] == [r.evaluation_id for r in sample.records]


def test_sampling_never_fills_quotas_with_near_duplicates(signatures) -> None:
    base = [IndependentRecord(f"src:{i}", _text(200 + i), f"g{i}", None, {}) for i in range(10)]
    copies = [
        IndependentRecord(f"copy:{i}", _near_copy(r.text), f"c{i}", None, {})
        for i, r in enumerate(base)
    ]
    with pytest.raises(m54_sampling.HoldoutShortfallError, match="Not recycling"):
        _sample([*base, *copies])


def test_index_is_complete_against_brute_force(signatures) -> None:
    rng = random.Random(54)
    small = [f"t{index}" for index in range(12)]  # many shared trigrams
    texts = []
    for _ in range(150):
        base = [rng.choice(small) for _ in range(rng.randint(3, 40))]
        texts.append(" ".join(base))
        if rng.random() < 0.3:
            mutated = list(base)
            mutated[rng.randrange(len(mutated))] = rng.choice(small)
            texts.append(" ".join(mutated))
    index = WithinScopeNearDuplicateIndex()
    added: list[tuple[str, set]] = []
    for position, text in enumerate(texts):
        words = _shingles(text)
        signature = _far_simhash(text)
        found = index.match(signature, words)
        brute = any(_jaccard(words, other) >= 0.92 for _, other in added)
        brute_simhash = False  # far signatures never collide within Hamming 3 here
        assert (found is not None) == (brute or brute_simhash), text
        if found is None:
            index.add(str(position), signature, words)
            added.append((str(position), words))


def test_index_matches_empty_trigram_sets(signatures) -> None:
    index = WithinScopeNearDuplicateIndex()
    assert _shingles("!!! ???") == set()
    assert index.match(1, set()) is None
    index.add("empty", 1, set())
    far = ((1 << 64) - 1) ^ 1  # Hamming distance 63 from the stored signature
    assert index.match(far, set()) == ("word_trigram_jaccard", "empty")
    assert index.match(1 | (1 << 1), {("a", "b", "c")}) == ("simhash", "empty")


def test_real_simhash_is_used_by_default() -> None:
    text = _text(300)
    assert m54_sampling.simhash64(text) == simhash64(text)
