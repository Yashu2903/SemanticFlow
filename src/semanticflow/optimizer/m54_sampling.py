"""M5.4 candidate holdout sampling from trusted raw sources never used by the project.

The three M5.3.x workloads (Banking77, Amazon All Beauty, SMS Spam) are sampled again from
the same pinned raw source files used by the M5/M5.1 snapshots. A raw record is eligible only
if it is outside every prepared project snapshot (by stable ID, exact text, normalized text,
and near-duplicate similarity) and is not referenced anywhere in the repository (checked by
``m54_independence``).

Sampling is a seeded SHA-256 ranking of each record's source identity. It never looks at
model outputs, optimizer behaviour, or human labels, so the representative cohort is
independent of observed errors. Targeted stress and boundary-enriched calibration records are
chosen with frozen lexical rules from a separate window of the ranking and are diagnostic or
calibration-only by construction.
"""

from __future__ import annotations

import hashlib
import heapq
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from semanticflow.dataset.fusion_benchmark import iter_sms_spam
from semanticflow.dataset.generalization import (
    IndependentRecord,
    hamming_distance,
    iter_amazon_reviews,
    iter_banking77,
    normalize_text,
    simhash64,
)
from semanticflow.dataset.generalization import (
    text_sha256 as normalized_text_sha256,
)
from semanticflow.optimizer.m531_protocol import _enrichment_score, canonical_hash, file_hash
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m534_protocol import _jaccard, _shingles

SAMPLING_SCHEMA = "m5.4-candidate-holdout-sampling-v1"
SAMPLING_SEED = 54001
NEAR_DUPLICATE_HAMMING = 3
NEAR_DUPLICATE_JACCARD = 0.92
MINIMUM_NORMALIZED_CHARACTERS = 20
CANDIDATE_HEAP_SIZE = 25_000

REPRESENTATIVE_PER_WORKLOAD = 150
CALIBRATION_RANDOM_PER_WORKLOAD = 10
CALIBRATION_BOUNDARY_PER_WORKLOAD = 10
PILOT_PER_WORKLOAD = 20
STRESS_PER_WORKLOAD = 50
LEXICAL_WINDOW_PER_WORKLOAD = 2_000

COHORT_REPRESENTATIVE = "representative_confirmatory"
COHORT_CALIBRATION = "reviewer_calibration"
COHORT_PILOT = "exploratory_pilot"
COHORT_STRESS = "targeted_stress_diagnostic"
COHORTS = (COHORT_REPRESENTATIVE, COHORT_CALIBRATION, COHORT_PILOT, COHORT_STRESS)


@dataclass(frozen=True)
class WorkloadSource:
    workload_id: str
    dataset: str
    raw_path: Path
    raw_sha256: str
    loader: Callable[[Path], Iterator[IndependentRecord]]
    source_url: str
    usage_rights: str
    group_constrained: bool


def _banking(path: Path) -> Iterator[IndependentRecord]:
    return iter_banking77(path)


def _beauty(path: Path) -> Iterator[IndependentRecord]:
    return iter_amazon_reviews(path)


def _sms(path: Path) -> Iterator[IndependentRecord]:
    return iter_sms_spam(path)


# Raw sources are the exact files (pinned by SHA-256) behind the M5 and M5.1 snapshots.
WORKLOAD_SOURCES = (
    WorkloadSource(
        "m51_beauty_failure_usability",
        "amazon_all_beauty",
        Path("data/raw/milestone_4_6/All_Beauty.jsonl.gz"),
        "ee00e66835567c3f12fde6a482f8d7055c22cac2d0924f677263affdd8a0e349",
        _beauty,
        "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz",
        "Public research dataset; cite Hou et al. 2024 and McAuley Lab.",
        True,
    ),
    WorkloadSource(
        "m51_banking_card_unauthorized_refund",
        "banking77_queries",
        Path("data/raw/milestone_5/banking77_combined.csv"),
        "018e986b9290561ab932d519bb1368b321e544d116cdbe4ee8ead7304dc61110",
        _banking,
        "https://github.com/PolyAI-LDN/task-specific-datasets (commit 9d08145)",
        "CC BY 4.0; cite Casanueva et al. 2020 and PolyAI.",
        False,
    ),
    WorkloadSource(
        "m51_sms_prize_urgency_contact",
        "sms_spam",
        Path("data/raw/milestone_5/SMSSpamCollection"),
        "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d",
        _sms,
        "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
        "CC BY 4.0; cite Almeida and Hidalgo 2011 and UCI.",
        False,
    ),
)

# Every prepared project snapshot. Membership in any of them disqualifies a raw record.
SNAPSHOT_DIRECTORIES = (
    Path("data/milestone_4_6"),
    Path("data/milestone_5"),
    Path("data/milestone_5_1"),
)

# Frozen boundary-enrichment lexicons for reviewer calibration (no model outputs involved).
CALIBRATION_LEXICONS = {
    "m51_banking_card_unauthorized_refund": (
        "card",
        "top up",
        "top-up",
        "topup",
        "fee",
        "charge",
        "atm",
        "payment",
    ),
    "m51_beauty_failure_usability": (
        "apply",
        "applic",
        "broke",
        "broken",
        "hard to",
        "difficult",
        "didn't work",
        "did not work",
        "stick",
        "fit",
        "leak",
    ),
    "m51_sms_prize_urgency_contact": (
        "call",
        "claim",
        "prize",
        "won",
        "urgent",
        "now",
        "txt",
        "reply",
    ),
}


class RawSourceError(ValueError):
    """A raw source is missing or differs from its pinned hash."""


class HoldoutShortfallError(RuntimeError):
    """Not enough credible, unexposed records exist to fill a cohort."""


def exact_text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_record_id(dataset: str, source_id: str) -> str:
    """Same identity scheme as the M5/M5.1 snapshots (``prepare_fusion_dataset``)."""

    return f"{dataset}:" + hashlib.sha256(source_id.encode()).hexdigest()[:24]


def evaluation_id(dataset: str, source_id: str, exact_sha256: str) -> str:
    """Immutable M5.4 evaluation identity, independent of cohort assignment."""

    digest = hashlib.sha256(f"m5.4|{dataset}|{source_id}|{exact_sha256}".encode()).hexdigest()
    return f"m54eval_{digest[:24]}"


def rank_key(seed: int, source_id: str) -> str:
    return hashlib.sha256(f"{seed}:{source_id}".encode()).hexdigest()


def verify_raw_source(source: WorkloadSource) -> str:
    path = ROOT / source.raw_path
    if not path.is_file():
        raise RawSourceError(f"raw source is missing: {source.raw_path.as_posix()}")
    digest = file_hash(path)
    if digest != source.raw_sha256:
        raise RawSourceError(f"raw source differs from its pinned hash: {source.raw_path}")
    return digest


# ---------------------------------------------------------------------------
# Exclusion index over prepared snapshots
# ---------------------------------------------------------------------------


@dataclass
class SnapshotIndex:
    ids: dict[str, tuple[str, str]] = field(default_factory=dict)
    exact_hashes: set[str] = field(default_factory=set)
    normalized_hashes: set[str] = field(default_factory=set)
    simhash_bands: dict[tuple[str, int, int], set[int]] = field(
        default_factory=lambda: defaultdict(set)
    )
    shingles: dict[str, list[tuple[str, set[tuple[str, ...]]]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    texts: dict[str, str] = field(default_factory=dict)
    file_sha256: dict[str, str] = field(default_factory=dict)

    def add(self, dataset: str, record_id: str, text: str, snapshot: str, partition: str) -> None:
        self.ids[record_id] = (snapshot, partition)
        self.texts[record_id] = text
        self.exact_hashes.add(exact_text_sha256(text))
        self.normalized_hashes.add(normalized_text_sha256(text))
        signature = simhash64(text)
        for band in range(4):
            self.simhash_bands[(dataset, band, (signature >> (band * 16)) & 0xFFFF)].add(signature)
        self.shingles[dataset].append((record_id, _shingles(text)))

    def near_duplicate(self, dataset: str, text: str) -> str | None:
        signature = simhash64(text)
        for band in range(4):
            for candidate in self.simhash_bands.get(
                (dataset, band, (signature >> (band * 16)) & 0xFFFF), ()
            ):
                if hamming_distance(signature, candidate) <= NEAR_DUPLICATE_HAMMING:
                    return "simhash"
        words = _shingles(text)
        for _, historical in self.shingles.get(dataset, ()):
            if not words or not historical:
                continue
            ratio = len(words) / len(historical)
            if 0.5 <= ratio <= 2.0 and _jaccard(words, historical) >= NEAR_DUPLICATE_JACCARD:
                return "word_trigram_jaccard"
        return None


class WithinScopeNearDuplicateIndex:
    """Complete near-duplicate search among records already selected in one scope.

    Applies the documented rule used against prior snapshots: two texts are near duplicates
    when their 64-bit simhashes differ in at most ``NEAR_DUPLICATE_HAMMING`` bits OR the
    Jaccard similarity of their word-trigram sets (``m534_protocol._shingles``, the frozen
    normalization and tokenization contract) is at least ``NEAR_DUPLICATE_JACCARD``.

    Completeness: simhash is compared against every selected signature. Jaccard candidates
    come from an inverted index over trigrams; any pair with Jaccard > 0 shares a trigram,
    so no qualifying pair is skipped. Two empty trigram sets have Jaccard 1 under the frozen
    ``_jaccard`` and are matched explicitly.
    """

    def __init__(self) -> None:
        self._signatures: list[tuple[str, int]] = []
        self._shingles: dict[str, set[tuple[str, ...]]] = {}
        self._postings: dict[tuple[str, ...], set[str]] = defaultdict(set)
        self._empty: set[str] = set()

    def match(self, signature: int, shingles: set[tuple[str, ...]]) -> tuple[str, str] | None:
        """Return (rule, key) of the first conflicting selected record, simhash first."""

        for key, other in self._signatures:
            if hamming_distance(signature, other) <= NEAR_DUPLICATE_HAMMING:
                return "simhash", key
        if not shingles:
            return ("word_trigram_jaccard", min(self._empty)) if self._empty else None
        candidates: set[str] = set()
        for shingle in shingles:
            candidates |= self._postings.get(shingle, set())
        for key in sorted(candidates):
            if _jaccard(shingles, self._shingles[key]) >= NEAR_DUPLICATE_JACCARD:
                return "word_trigram_jaccard", key
        return None

    def add(self, key: str, signature: int, shingles: set[tuple[str, ...]]) -> None:
        self._signatures.append((key, signature))
        self._shingles[key] = shingles
        if not shingles:
            self._empty.add(key)
        for shingle in shingles:
            self._postings[shingle].add(key)


def load_snapshot_index(directories: Sequence[Path] = SNAPSHOT_DIRECTORIES) -> SnapshotIndex:
    index = SnapshotIndex()
    for directory in directories:
        for path in sorted((ROOT / directory).glob("*.parquet")):
            dataset = path.stem
            index.file_sha256[path.relative_to(ROOT).as_posix()] = file_hash(path)
            table = pq.read_table(path, columns=["review_id", "review_text", "partition"])
            for row in table.to_pylist():
                index.add(
                    dataset,
                    str(row["review_id"]),
                    str(row["review_text"]),
                    directory.as_posix(),
                    str(row["partition"]),
                )
    return index


# ---------------------------------------------------------------------------
# Holdout sampling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HoldoutRecord:
    evaluation_id: str
    record_id: str
    dataset: str
    workload_id: str
    cohort: str
    source_record_id: str
    source_partition: str
    source_path: str
    source_sha256: str
    exact_text_sha256: str
    normalized_text_sha256: str
    simhash64: str
    rank_position: int
    selection_rule: str
    selection_score: float
    primary_group: str
    secondary_group: str | None
    text: str

    def manifest_row(self) -> dict[str, Any]:
        row = {key: value for key, value in self.__dict__.items() if key != "text"}
        row["characters"] = len(self.text)
        return row


@dataclass(frozen=True)
class WorkloadSample:
    workload_id: str
    dataset: str
    records: tuple[HoldoutRecord, ...]
    accounting: Mapping[str, Any]
    resolved_source_texts: Mapping[str, str] = field(default_factory=dict)


def _ranked_candidates(
    source: WorkloadSource, seed: int, heap_size: int, wanted: set[str] | None = None
) -> tuple[list[tuple[str, IndependentRecord]], dict[str, Any]]:
    """Smallest ``heap_size`` seeded ranks plus pool-wide duplicate statistics."""

    heap: list[tuple[str, str, int, IndependentRecord]] = []
    normalized_counts: Counter[bytes] = Counter()
    seen_sources: Counter[str] = Counter()
    total = 0
    resolved: dict[str, str] = {}
    wanted = wanted or set()
    for record in source.loader(ROOT / source.raw_path):
        total += 1
        if record.source_id in wanted:
            resolved[record.source_id] = record.text
        seen_sources[record.source_id] += 1
        normalized_counts[hashlib.sha256(normalize_text(record.text).encode()).digest()[:8]] += 1
        key = rank_key(seed, record.source_id)
        # Max-heap on the rank (via inverted key) keeps the smallest ranks.
        item = (_invert(key), record.source_id, -total, record)
        if len(heap) < heap_size:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    ranked = sorted(
        ((_invert(k), r) for k, _, _, r in heap), key=lambda pair: (pair[0], pair[1].source_id)
    )
    duplicate_sources = sum(count - 1 for count in seen_sources.values() if count > 1)
    return ranked, {
        "raw_valid_records": total,
        "duplicate_source_identities": duplicate_sources,
        "pool_normalized_duplicate_records": sum(
            count - 1 for count in normalized_counts.values() if count > 1
        ),
        "normalized_text_counts": normalized_counts,
        "resolved_source_texts": resolved,
    }


def _invert(hex_key: str) -> str:
    return "".join("0123456789abcdef"[15 - int(ch, 16)] for ch in hex_key)


def _calibration_score(workload_id: str, text: str) -> int:
    lowered = text.lower()
    return sum(term in lowered for term in CALIBRATION_LEXICONS[workload_id])


def sample_workload(
    source: WorkloadSource,
    snapshots: SnapshotIndex,
    referenced_ids: set[str],
    *,
    seed: int = SAMPLING_SEED,
    quotas: Mapping[str, int] | None = None,
    heap_size: int = CANDIDATE_HEAP_SIZE,
    ranked: list[tuple[str, IndependentRecord]] | None = None,
    pool_stats: Mapping[str, Any] | None = None,
    quoted: Callable[[str], bool | None] | None = None,
    resolve_source_ids: set[str] | None = None,
) -> WorkloadSample:
    quotas = dict(
        quotas
        or {
            "representative": REPRESENTATIVE_PER_WORKLOAD,
            "calibration_random": CALIBRATION_RANDOM_PER_WORKLOAD,
            "pilot": PILOT_PER_WORKLOAD,
            "window": LEXICAL_WINDOW_PER_WORKLOAD,
            "calibration_boundary": CALIBRATION_BOUNDARY_PER_WORKLOAD,
            "stress": STRESS_PER_WORKLOAD,
        }
    )
    source_sha = verify_raw_source(source) if ranked is None else source.raw_sha256
    if ranked is None:
        ranked, pool_stats = _ranked_candidates(source, seed, heap_size, resolve_source_ids)
    pool_stats = dict(pool_stats or {})
    normalized_counts: Counter[bytes] = pool_stats.pop("normalized_text_counts", Counter())
    resolved: dict[str, str] = pool_stats.pop("resolved_source_texts", {})
    reasons: Counter[str] = Counter()
    eligible: list[tuple[int, IndependentRecord, dict[str, Any]]] = []
    used_norm: set[str] = set()
    used_ids: set[str] = set()
    within = WithinScopeNearDuplicateIndex()
    used_groups: set[str] = set()
    needed = (
        quotas["representative"] + quotas["calibration_random"] + quotas["pilot"] + quotas["window"]
    )
    for position, (_, record) in enumerate(ranked):
        if len(eligible) >= needed:
            break
        text = record.text
        normalized = normalize_text(text)
        if len(normalized) < MINIMUM_NORMALIZED_CHARACTERS:
            reasons["malformed_or_too_short"] += 1
            continue
        record_id = stable_record_id(source.dataset, record.source_id)
        exact = exact_text_sha256(text)
        norm = normalized_text_sha256(text)
        if record_id in snapshots.ids:
            reasons["in_prior_snapshot_by_id"] += 1
            continue
        if exact in snapshots.exact_hashes or norm in snapshots.normalized_hashes:
            reasons["exact_or_normalized_duplicate_of_snapshot_text"] += 1
            continue
        if record_id in referenced_ids:
            reasons["referenced_in_repository"] += 1
            continue
        if quoted is not None and quoted(text) is not False:
            reasons["text_quoted_in_repository_or_uncheckable"] += 1
            continue
        near = snapshots.near_duplicate(source.dataset, text)
        if near is not None:
            reasons[f"near_duplicate_of_snapshot_text:{near}"] += 1
            continue
        if record_id in used_ids:
            reasons["duplicate_source_identity"] += 1
            continue
        if norm in used_norm:
            reasons["duplicate_within_holdout"] += 1
            continue
        signature = simhash64(text)
        words = _shingles(text)
        conflict = within.match(signature, words)
        if conflict is not None:
            # Key kept from M5.4 v1 for the simhash rule; the Jaccard rule is reported apart.
            reasons[
                "near_duplicate_within_holdout"
                if conflict[0] == "simhash"
                else "near_duplicate_within_holdout_word_trigram_jaccard"
            ] += 1
            continue
        groups = {record.primary_group, record.secondary_group} - {None}
        if source.group_constrained and groups & used_groups:
            reasons["shares_product_or_author_with_selected_record"] += 1
            continue
        used_norm.add(norm)
        used_ids.add(record_id)
        within.add(record_id, signature, words)
        if source.group_constrained:
            used_groups.update(str(group) for group in groups)
        eligible.append(
            (
                position,
                record,
                {
                    "record_id": record_id,
                    "exact": exact,
                    "normalized": norm,
                    "simhash": f"{signature:016x}",
                    "pool_copies": normalized_counts.get(
                        hashlib.sha256(normalized.encode()).digest()[:8], 1
                    ),
                },
            )
        )
    if len(eligible) < needed:
        raise HoldoutShortfallError(
            f"{source.workload_id}: only {len(eligible)} credible unexposed records among the "
            f"first {len(ranked)} ranked candidates; {needed} are required. Not recycling records."
        )
    cuts = {}
    start = 0
    for name in ("representative", "calibration_random", "pilot", "window"):
        cuts[name] = eligible[start : start + quotas[name]]
        start += quotas[name]
    window = cuts["window"]
    boundary = sorted(
        window,
        key=lambda item: (-_calibration_score(source.workload_id, item[1].text), item[0]),
    )[: quotas["calibration_boundary"]]
    boundary_ids = {item[1].source_id for item in boundary}
    stress = sorted(
        (item for item in window if item[1].source_id not in boundary_ids),
        key=lambda item: (-_enrichment_score(source.workload_id, item[1].text), item[0]),
    )[: quotas["stress"]]
    assignments = [
        *[
            (COHORT_REPRESENTATIVE, "seeded_sha256_rank_uniform", item, 0.0)
            for item in cuts["representative"]
        ],
        *[
            (COHORT_CALIBRATION, "seeded_sha256_rank_uniform", item, 0.0)
            for item in cuts["calibration_random"]
        ],
        *[(COHORT_PILOT, "seeded_sha256_rank_uniform", item, 0.0) for item in cuts["pilot"]],
        *[
            (
                COHORT_CALIBRATION,
                "frozen_boundary_lexicon_in_rank_window",
                item,
                float(_calibration_score(source.workload_id, item[1].text)),
            )
            for item in boundary
        ],
        *[
            (
                COHORT_STRESS,
                "frozen_m5.3.1_enrichment_score_in_rank_window",
                item,
                _enrichment_score(source.workload_id, item[1].text),
            )
            for item in stress
        ],
    ]
    records = []
    for cohort, rule, (position, record, facts), score in assignments:
        records.append(
            HoldoutRecord(
                evaluation_id=evaluation_id(source.dataset, record.source_id, facts["exact"]),
                record_id=facts["record_id"],
                dataset=source.dataset,
                workload_id=source.workload_id,
                cohort=cohort,
                source_record_id=record.source_id,
                source_partition=str(
                    record.metadata.get("upstream_split") or "single_source_collection"
                ),
                source_path=source.raw_path.as_posix(),
                source_sha256=source_sha,
                exact_text_sha256=facts["exact"],
                normalized_text_sha256=facts["normalized"],
                simhash64=facts["simhash"],
                rank_position=position,
                selection_rule=rule,
                selection_score=score,
                primary_group=record.primary_group,
                secondary_group=record.secondary_group,
                text=record.text,
            )
        )
    pool_copies = {facts["record_id"]: facts["pool_copies"] for _, _, facts in eligible}
    accounting = {
        **pool_stats,
        "ranked_candidates_examined": eligible[-1][0] + 1 if eligible else 0,
        "eligible_records_retained": len(eligible),
        "exclusion_reasons": dict(sorted(reasons.items())),
        "selected_records_with_pool_text_duplicates": sum(
            1 for record in records if pool_copies.get(record.record_id, 1) > 1
        ),
        "cohort_counts": dict(sorted(Counter(record.cohort for record in records).items())),
    }
    return WorkloadSample(source.workload_id, source.dataset, tuple(records), accounting, resolved)


class HoldoutValidationError(ValueError):
    """The holdout violates an identity, duplicate, overlap, or group constraint."""

    def __init__(self, message: str, report: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.report = dict(report)


def holdout_pair_report(records: Sequence[HoldoutRecord]) -> dict[str, Any]:
    """Exact pairwise duplicate and near-duplicate census within each workload.

    Every signature is recomputed from the actual text; stored values are not trusted. All
    cohorts of a workload are compared with each other (cross-cohort pairs included). A pair
    is counted once per rule and once in the union, so nothing is double-counted.
    """

    pairs: dict[str, set[tuple[str, str]]] = {
        "exact": set(),
        "normalized": set(),
        "simhash": set(),
        "word_trigram_jaccard": set(),
        "shared_product_or_author_group": set(),
    }
    cohort_of = {record.evaluation_id: record.cohort for record in records}
    minimum_hamming: int | None = None
    maximum_jaccard = 0.0
    constrained = {source.workload_id for source in WORKLOAD_SOURCES if source.group_constrained}
    by_workload: dict[str, list[HoldoutRecord]] = defaultdict(list)
    for record in records:
        by_workload[record.workload_id].append(record)
    for workload, values in sorted(by_workload.items()):
        facts = [
            (
                record,
                exact_text_sha256(record.text),
                normalized_text_sha256(record.text),
                simhash64(record.text),
                _shingles(record.text),
                {record.primary_group, record.secondary_group} - {None},
            )
            for record in sorted(values, key=lambda value: value.evaluation_id)
        ]
        for index, (left, l_exact, l_norm, l_sig, l_words, l_groups) in enumerate(facts):
            for right, r_exact, r_norm, r_sig, r_words, r_groups in facts[index + 1 :]:
                key = (left.evaluation_id, right.evaluation_id)
                distance = hamming_distance(l_sig, r_sig)
                similarity = _jaccard(l_words, r_words)
                minimum_hamming = (
                    distance if minimum_hamming is None else min(minimum_hamming, distance)
                )
                maximum_jaccard = max(maximum_jaccard, similarity)
                if l_exact == r_exact:
                    pairs["exact"].add(key)
                if l_norm == r_norm:
                    pairs["normalized"].add(key)
                if distance <= NEAR_DUPLICATE_HAMMING:
                    pairs["simhash"].add(key)
                if similarity >= NEAR_DUPLICATE_JACCARD:
                    pairs["word_trigram_jaccard"].add(key)
                if workload in constrained and {str(g) for g in l_groups} & {
                    str(g) for g in r_groups
                }:
                    pairs["shared_product_or_author_group"].add(key)
    duplicate_union = (
        pairs["exact"] | pairs["normalized"] | pairs["simhash"] | pairs["word_trigram_jaccard"]
    )
    both = pairs["simhash"] & pairs["word_trigram_jaccard"]
    return {
        "scope": "all cohorts within each workload, exact pairwise comparison",
        "workload_record_counts": {key: len(value) for key, value in sorted(by_workload.items())},
        "pairs_compared": sum(len(v) * (len(v) - 1) // 2 for v in by_workload.values()),
        "exact_duplicate_pairs": len(pairs["exact"]),
        "normalized_duplicate_pairs": len(pairs["normalized"]),
        "simhash_near_duplicate_pairs": len(pairs["simhash"]),
        "jaccard_near_duplicate_pairs": len(pairs["word_trigram_jaccard"]),
        "pairs_caught_by_both_simhash_and_jaccard": len(both),
        "simhash_only_pairs": len(pairs["simhash"] - pairs["word_trigram_jaccard"]),
        "jaccard_only_pairs": len(pairs["word_trigram_jaccard"] - pairs["simhash"]),
        "unique_duplicate_or_near_duplicate_pairs": len(duplicate_union),
        "cross_cohort_duplicate_or_near_duplicate_pairs": sum(
            1 for left, right in duplicate_union if cohort_of[left] != cohort_of[right]
        ),
        "group_constraint_violations": len(pairs["shared_product_or_author_group"]),
        "minimum_simhash_hamming_distance": minimum_hamming,
        "maximum_word_trigram_jaccard": maximum_jaccard,
        "conflicting_pairs": sorted(
            [list(pair) for pair in duplicate_union | pairs["shared_product_or_author_group"]]
        ),
        "rules": {
            "simhash_hamming_maximum": NEAR_DUPLICATE_HAMMING,
            "word_trigram_jaccard_minimum": NEAR_DUPLICATE_JACCARD,
            "combination": "near duplicate if EITHER rule holds",
            "tokenization": "m534_protocol._shingles (normalized words, trigrams)",
        },
    }


def validate_holdout(
    records: Sequence[HoldoutRecord],
    snapshots: SnapshotIndex,
    *,
    expected_cohort_counts: Mapping[str, int] | None = None,
    sources: Sequence[WorkloadSource] = WORKLOAD_SOURCES,
) -> dict[str, Any]:
    """Independent re-check of the holdout; raises ``HoldoutValidationError`` on violation.

    Recomputes identities and signatures from the text, rejects mismatched stored values,
    and checks within-holdout duplicates (both near-duplicate rules), prior-snapshot overlap,
    source pins, cohort membership, and product/author group constraints.
    """

    problems: list[str] = []
    pins = {source.workload_id: source for source in sources}
    signature_mismatches = Counter()
    for key in ("evaluation_id", "record_id", "exact_text_sha256", "normalized_text_sha256"):
        counts = Counter(getattr(record, key) for record in records)
        duplicates = sorted(value for value, count in counts.items() if count > 1)
        if duplicates:
            problems.append(f"duplicate {key}: {duplicates[:3]}")
    overlap = Counter()
    for record in records:
        source = pins.get(record.workload_id)
        if source is None or source.dataset != record.dataset:
            problems.append(f"{record.evaluation_id}: unknown workload or dataset")
            continue
        if record.source_path != source.raw_path.as_posix() or record.source_sha256 != (
            source.raw_sha256
        ):
            problems.append(f"{record.evaluation_id}: source path or hash differs from its pin")
        if record.cohort not in COHORTS:
            problems.append(f"{record.evaluation_id}: unknown cohort {record.cohort}")
        recomputed = {
            "exact_text_sha256": exact_text_sha256(record.text),
            "normalized_text_sha256": normalized_text_sha256(record.text),
            "simhash64": f"{simhash64(record.text):016x}",
            "record_id": stable_record_id(record.dataset, record.source_record_id),
        }
        recomputed["evaluation_id"] = evaluation_id(
            record.dataset, record.source_record_id, recomputed["exact_text_sha256"]
        )
        for field_name, value in recomputed.items():
            if getattr(record, field_name) != value:
                signature_mismatches[field_name] += 1
                label = "exact text hash" if field_name == "exact_text_sha256" else field_name
                problems.append(f"{record.evaluation_id}: {label} mismatch (stored value forged)")
        if record.record_id in snapshots.ids:
            overlap["record_id"] += 1
            problems.append(f"{record.evaluation_id}: present in a prior snapshot")
        if recomputed["exact_text_sha256"] in snapshots.exact_hashes:
            overlap["exact_text"] += 1
            problems.append(f"{record.evaluation_id}: exact duplicate of a prior snapshot text")
        if recomputed["normalized_text_sha256"] in snapshots.normalized_hashes:
            overlap["normalized_text"] += 1
            problems.append(f"{record.evaluation_id}: duplicates a prior snapshot text")
        near = snapshots.near_duplicate(record.dataset, record.text)
        if near is not None:
            overlap[f"near_duplicate:{near}"] += 1
            problems.append(f"{record.evaluation_id}: near duplicate of a snapshot text ({near})")
    pair_report = holdout_pair_report(records)
    if pair_report["unique_duplicate_or_near_duplicate_pairs"]:
        problems.append(
            f"{pair_report['unique_duplicate_or_near_duplicate_pairs']} duplicate or near-"
            "duplicate pairs within the holdout"
        )
    if pair_report["group_constraint_violations"]:
        problems.append(f"{pair_report['group_constraint_violations']} group constraint violations")
    cohort_counts = dict(sorted(Counter(record.cohort for record in records).items()))
    if expected_cohort_counts is not None and cohort_counts != dict(
        sorted(expected_cohort_counts.items())
    ):
        problems.append(f"cohort counts {cohort_counts} differ from {expected_cohort_counts}")
    report = {
        "records": len(records),
        "unique_evaluation_ids": len({r.evaluation_id for r in records}),
        "exact_duplicates_within_holdout": pair_report["exact_duplicate_pairs"],
        "normalized_duplicates_within_holdout": pair_report["normalized_duplicate_pairs"],
        "near_duplicate_pairs_within_holdout": pair_report[
            "unique_duplicate_or_near_duplicate_pairs"
        ],
        "overlap_with_prior_snapshots": sum(overlap.values()),
        "overlap_with_prior_snapshots_by_rule": dict(sorted(overlap.items())),
        "stored_signature_mismatches": dict(sorted(signature_mismatches.items())),
        "cohort_counts": cohort_counts,
        "pairwise": pair_report,
        "problems": problems[:50],
        "status": "FAIL" if problems else "PASS",
    }
    if problems:
        raise HoldoutValidationError(
            "holdout validation failed: " + "; ".join(problems[:10]), report
        )
    return report


def holdout_fingerprint(records: Iterable[HoldoutRecord]) -> str:
    return canonical_hash(
        [
            {
                "evaluation_id": record.evaluation_id,
                "cohort": record.cohort,
                "exact_text_sha256": record.exact_text_sha256,
            }
            for record in sorted(records, key=lambda value: value.evaluation_id)
        ]
    )


def sampling_procedure() -> dict[str, Any]:
    return {
        "schema_version": SAMPLING_SCHEMA,
        "seed": SAMPLING_SEED,
        "ranking": "ascending SHA-256 of '<seed>:<source_record_id>' over every valid raw record",
        "eligibility_filters_in_order": [
            f"normalized text at least {MINIMUM_NORMALIZED_CHARACTERS} characters",
            "stable record ID absent from every prepared project snapshot",
            "exact and normalized text hash absent from every prepared snapshot",
            "stable record ID not referenced in any repository file",
            "text not quoted verbatim in documentation, prompts, configuration, code, tests, or "
            "result reports",
            f"no simhash neighbour (Hamming <= {NEAR_DUPLICATE_HAMMING}) or word-trigram Jaccard "
            f">= {NEAR_DUPLICATE_JACCARD} with a snapshot text of the same dataset",
            "no exact, normalized, or near duplicate of an already selected holdout record",
            "Amazon reviews: no product or author shared with an already selected record",
        ],
        "cohort_assignment": {
            COHORT_REPRESENTATIVE: (
                f"first {REPRESENTATIVE_PER_WORKLOAD} eligible ranks per workload (uniform)"
            ),
            COHORT_CALIBRATION: (
                f"next {CALIBRATION_RANDOM_PER_WORKLOAD} eligible ranks (uniform) plus "
                f"{CALIBRATION_BOUNDARY_PER_WORKLOAD} boundary-lexicon records from the window"
            ),
            COHORT_PILOT: f"next {PILOT_PER_WORKLOAD} eligible ranks (uniform), exploratory only",
            COHORT_STRESS: (
                f"{STRESS_PER_WORKLOAD} highest frozen M5.3.1 enrichment scores within the next "
                f"{LEXICAL_WINDOW_PER_WORKLOAD} eligible ranks, after calibration picks"
            ),
        },
        "uses_model_outputs": False,
        "uses_optimizer_behaviour": False,
        "uses_human_labels": False,
        "boundary_lexicons": {key: list(value) for key, value in CALIBRATION_LEXICONS.items()},
        "fingerprint": canonical_hash(
            {
                "seed": SAMPLING_SEED,
                "quotas": [
                    REPRESENTATIVE_PER_WORKLOAD,
                    CALIBRATION_RANDOM_PER_WORKLOAD,
                    PILOT_PER_WORKLOAD,
                    LEXICAL_WINDOW_PER_WORKLOAD,
                    CALIBRATION_BOUNDARY_PER_WORKLOAD,
                    STRESS_PER_WORKLOAD,
                ],
                "lexicons": {key: list(value) for key, value in CALIBRATION_LEXICONS.items()},
                "near_duplicate": [NEAR_DUPLICATE_HAMMING, NEAR_DUPLICATE_JACCARD],
            }
        ),
    }


def raw_texts_by_source_id(source: WorkloadSource, wanted: set[str]) -> dict[str, str]:
    """Resolve snapshot records back to their raw source text (provenance check)."""

    found: dict[str, str] = {}
    if not wanted:
        return found
    for record in source.loader(ROOT / source.raw_path):
        if record.source_id in wanted:
            found[record.source_id] = record.text
            if len(found) == len(wanted):
                break
    return found


HOLDOUT_FIELDS = tuple(name for name in HoldoutRecord.__dataclass_fields__)


def snapshot_rows(records: Sequence[HoldoutRecord]) -> list[dict[str, Any]]:
    """Canonical snapshot row order and content (also used for the content fingerprint)."""

    return [
        {**record.manifest_row(), "text": record.text}
        for record in sorted(records, key=lambda value: (value.cohort, value.evaluation_id))
    ]


def read_holdout_snapshot(path: Path) -> list[HoldoutRecord]:
    """Rebuild holdout records from a snapshot; the derived ``characters`` field is checked."""

    records = []
    for row in pq.read_table(path).to_pylist():
        record = HoldoutRecord(**{name: row[name] for name in HOLDOUT_FIELDS})
        if int(row["characters"]) != len(record.text):
            raise ValueError(f"{record.evaluation_id}: stored character count differs")
        records.append(record)
    return records


def holdout_snapshot_manifest(records: Sequence[HoldoutRecord]) -> dict[str, Any]:
    rows = snapshot_rows(records)
    return {
        "schema_version": SAMPLING_SCHEMA,
        "holdout_fingerprint": holdout_fingerprint(records),
        "records": len(rows),
        "status": "CANDIDATE_DRAFT_NOT_FROZEN",
        "row_content_fingerprint": canonical_hash(rows),
        "contains_model_outputs": False,
        "access_rule": (
            "Do not browse confirmatory or stress texts outside blinded labeling; doing so is "
            "manual-inspection exposure and must be logged."
        ),
    }


def holdout_manifest_bytes(records: Sequence[HoldoutRecord]) -> bytes:
    manifest = holdout_snapshot_manifest(records)
    return (json.dumps(manifest, indent=2, sort_keys=True) + chr(10)).encode("utf-8")


def write_snapshot_parquet(path: Path, records: Sequence[HoldoutRecord]) -> None:
    """Write a new snapshot file; refuses to write over any existing file."""

    import pyarrow as pa

    if path.exists():
        raise FileExistsError(f"refusing to write over existing snapshot {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(snapshot_rows(records)), path, compression="zstd")


def verify_snapshot_file(path: Path, records: Sequence[HoldoutRecord]) -> None:
    """Read a snapshot back and require exactly the expected rows."""

    if pq.read_table(path).to_pylist() != snapshot_rows(records):
        raise ValueError(f"snapshot {path.name} does not contain exactly the holdout rows")


def snapshots_logically_equal(left: Path, right: Path) -> bool:
    return pq.read_table(left).to_pylist() == pq.read_table(right).to_pylist()


def write_holdout_snapshot(path: Path, records: Sequence[HoldoutRecord]) -> dict[str, Any]:
    """Write the text snapshot and its manifest; never replace different existing content.

    An existing snapshot with identical rows is left untouched (its manifest is written only
    if absent). New files are written to a temporary name and moved into place without
    overwriting.
    """

    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    if path.exists():
        if pq.read_table(path).to_pylist() != snapshot_rows(records):
            raise FileExistsError(f"refusing to replace a different holdout snapshot at {path}")
    else:
        temporary = path.with_name(path.name + ".part")
        if temporary.exists():
            temporary.unlink()
        write_snapshot_parquet(temporary, records)
        verify_snapshot_file(temporary, records)
        temporary.rename(path)
    content = holdout_manifest_bytes(records)
    if manifest_path.exists():
        if manifest_path.read_bytes() != content:
            raise FileExistsError(f"refusing to replace a different snapshot manifest at {path}")
    else:
        manifest_path.write_bytes(content)
    return holdout_snapshot_manifest(records)
