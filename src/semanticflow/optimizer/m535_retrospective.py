"""M5.3.5 exploratory retrospective overlay of unadjudicated human labels.

The experiment scores frozen M5.3.2 repeatability observations and frozen M5.3.3
corrected-v2 policy replays against human judgments submitted for the frozen M5.3.4
v3 historical blinded review sheet.

The judgments are classified ``HUMAN_REVIEWED_UNADJUDICATED``. They are never written
to, or validated as, an approved gold ledger and never construct ``TrustedGoldLabels``;
the trusted M5.3.4 evaluation entry point therefore remains blocked. Everything here
is offline: no provider client is constructed and no historical artifact is written.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from statistics import mean
from typing import Any

from semanticflow.optimizer.m531_protocol import canonical_hash, file_hash
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m533_stability import (
    ReplayTrial,
    fit_development_profile,
    frozen_policy_specs,
    load_replay_trials,
    replay_policies,
    split_manifest,
)
from semanticflow.optimizer.m534_evaluation import (
    M533_V2_EXPERIMENT_FINGERPRINT,
    M533_V2_REPLAY_AUTHORITY_SHA256,
    verify_replay_source_session,
)
from semanticflow.optimizer.m534_review import (
    GOLD_LEDGER_SCHEMA_VERSION,
    REVIEW_SCHEMA_VERSION,
    RUBRIC_VERSION,
    BlindedReviewItem,
    HumanJudgment,
    QueryTruth,
    derive_conjunctive_truth,
    review_items_fingerprint,
)

EXPERIMENT_ID = "semanticflow-m5.3.5-retrospective-human-label-diagnostic-v1"
SCHEMA_VERSION = "m5.3.5-retrospective-diagnostic-v1"
LABEL_STATUS = "HUMAN_REVIEWED_UNADJUDICATED"
JUDGMENT_COLUMN = "My judgement"
QUERY_OPERATOR = "AND"
BASELINE_POLICY = "always_batch"
M532_SOURCE = "M5.3.2_executed_repeatability"
M533_SOURCE = "M5.3.3_corrected_v2_replay"
M532_POLICIES = ("always_batch", "always_separate")
M533_POLICIES = tuple(spec.name for spec in frozen_policy_specs())
EXPECTED_REPETITIONS = (1, 2, 3)
BINARY_JUDGMENTS = frozenset({HumanJudgment.TRUE, HumanJudgment.FALSE})
SENSITIVITY_ALTERNATIVES = (HumanJudgment.TRUE, HumanJudgment.FALSE, HumanJudgment.AMBIGUOUS)
COST_TOLERANCE_USD = 1e-12

# Repository-relative defaults. Inputs are pinned by SHA-256 so a silently replaced
# file cannot be analyzed under this experiment identity.
HUMAN_REVIEW_CSV = Path("experiments/milestone_5_3_5/inputs/human_reviewed_labels.csv")
HUMAN_REVIEW_CSV_SHA256 = "e0deb14d7b22589c84e3426c372db277f77f34190e3bdc1c8ad48c3b91a19876"
REFERENCE_ZIP = Path(
    "experiments/milestone_5_3_5/reference/semanticflow_m534_human_retrospective_diagnostic.zip"
)
REFERENCE_ZIP_SHA256 = "5d158e907a3deba3004325c75527993689e5cf2b6ea36bfb394c8048d3c81176"
V3_OUTPUT = Path("results/milestone_5_3_4/offline_preparation_v3")
V3_ARTIFACT_MANIFEST_SHA256 = "d816d2b291de0e5fb98955acc55404ce624369d299b554728858b1ada0c86ee3"
V3_SHEET = "historical_human_review/reviewer_distribution_package/blinded_human_review_sheet.csv"
V3_REVIEW_MANIFEST = (
    "historical_human_review/restricted_research_audit_package/review_manifest.json"
)
V3_PENDING_LEDGER = (
    "historical_human_review/restricted_research_audit_package/pending_adjudication_ledger.json"
)
M532_SESSION = Path("results/milestone_5_3_2/repeatability_session_01")
M533_V2_OUTPUT = Path("results/milestone_5_3_3/offline_analysis_v2")
M533_V2_ARTIFACT_MANIFEST_SHA256 = (
    "f7fa0bdf3611753f9c589baa581a14156c3fefb4154799fa58bfd949b4846352"
)
DEFAULT_OUTPUT = Path("results/milestone_5_3_5/retrospective_diagnostic_v1")
PROTECTED_ROOTS = (
    Path("results/milestone_5_3_2"),
    Path("results/milestone_5_3_3"),
    Path("results/milestone_5_3_4"),
    Path("experiments"),
    Path("docs"),
    Path("src"),
    Path("tests"),
)
IMPLEMENTATION_PATHS = (
    Path("src/semanticflow/optimizer/m535_retrospective.py"),
    Path("experiments/milestone_5_3_5/run_retrospective.py"),
)
M533_IMPLEMENTATION_PATHS = (
    "experiments/milestone_5_3_3/run_offline.py",
    "src/semanticflow/optimizer/m533_analysis.py",
    "src/semanticflow/optimizer/m533_stability.py",
)


class HumanReviewValidationError(ValueError):
    """The submitted review sheet does not match the frozen v3 review items."""


class EvidenceIntegrityError(ValueError):
    """A frozen source artifact differs from its integrity authority."""


class EvidenceJoinError(ValueError):
    """Policy evidence cannot be joined exactly to its source observations."""


class MissingCounterfactualError(EvidenceJoinError):
    """A record/repetition lacks an observation required for paired comparison."""


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def resolve_repo_path(value: Path | str) -> Path:
    """Resolve a repository-relative path (absolute paths are accepted unchanged)."""

    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return f"<outside-repository>/{path.name}"


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------
# Frozen v3 review source and human review validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrozenReviewSource:
    header: tuple[str, ...]
    rows: tuple[Mapping[str, str], ...]
    items_fingerprint: str
    sheet_sha256: str
    review_manifest_sha256: str
    pending_ledger_sha256: str
    pending_ledger_status: str
    pending_ledger_approved_items: int
    artifact_manifest_sha256: str


@dataclass(frozen=True)
class HumanReviewLabel:
    review_item_id: str
    record_id: str
    dataset: str
    workload_id: str
    predicate_id: str
    query_predicate_ids: tuple[str, ...]
    judgment: HumanJudgment
    label_status: str = LABEL_STATUS


@dataclass(frozen=True)
class ValidatedHumanReview:
    labels: tuple[HumanReviewLabel, ...]
    sha256: str
    bytes: int
    items_fingerprint: str
    label_status: str = LABEL_STATUS

    def judgments_by_record(self) -> dict[str, dict[str, HumanJudgment]]:
        output: dict[str, dict[str, HumanJudgment]] = defaultdict(dict)
        for label in self.labels:
            output[label.record_id][label.predicate_id] = label.judgment
        return dict(output)

    def query_predicates(self) -> dict[str, tuple[str, ...]]:
        return {label.record_id: label.query_predicate_ids for label in self.labels}

    def record_metadata(self) -> dict[str, tuple[str, str]]:
        return {label.record_id: (label.dataset, label.workload_id) for label in self.labels}


def _read_csv_text(text: str) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration as error:
        raise HumanReviewValidationError("review sheet is empty") from error
    rows: list[dict[str, str]] = []
    for line_number, values in enumerate(reader, start=2):
        if not values:
            continue
        if len(values) != len(header):
            raise HumanReviewValidationError(
                f"review sheet row {line_number} has {len(values)} fields; expected {len(header)}"
            )
        rows.append(dict(zip(header, values, strict=True)))
    return header, rows


def load_frozen_review_source(
    v3_output: Path | str = V3_OUTPUT,
    *,
    expected_manifest_sha256: str | None = V3_ARTIFACT_MANIFEST_SHA256,
) -> FrozenReviewSource:
    root = resolve_repo_path(v3_output)
    manifest_path = root / "artifact_integrity_manifest.json"
    manifest_sha = file_hash(manifest_path)
    if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
        raise EvidenceIntegrityError("M5.3.4 v3 artifact manifest differs from its pinned hash")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    generated = manifest.get("generated_artifact_sha256")
    if manifest.get("schema_version") != "m5.3.4-artifact-integrity-v3" or not isinstance(
        generated, Mapping
    ):
        raise EvidenceIntegrityError("M5.3.4 v3 artifact manifest has an unexpected schema")
    hashes: dict[str, str] = {}
    for relative in (V3_SHEET, V3_REVIEW_MANIFEST, V3_PENDING_LEDGER):
        actual = file_hash(root / relative)
        if generated.get(relative) != actual:
            raise EvidenceIntegrityError(
                f"frozen v3 artifact differs from its manifest: {relative}"
            )
        hashes[relative] = actual
    review_manifest = json.loads((root / V3_REVIEW_MANIFEST).read_text("utf-8"))
    if (
        review_manifest.get("schema_version") != REVIEW_SCHEMA_VERSION
        or review_manifest.get("rubric_version") != RUBRIC_VERSION
    ):
        raise EvidenceIntegrityError("frozen v3 review manifest has an unexpected identity")
    ledger = json.loads((root / V3_PENDING_LEDGER).read_text("utf-8"))
    if ledger.get("schema_version") != GOLD_LEDGER_SCHEMA_VERSION:
        raise EvidenceIntegrityError("frozen v3 adjudication ledger has an unexpected schema")
    if ledger.get("review_items_fingerprint") != review_manifest.get("items_fingerprint"):
        raise EvidenceIntegrityError("frozen v3 ledger and review manifest disagree")
    header, rows = _read_csv_text((root / V3_SHEET).read_text("utf-8"))
    if len(rows) != int(review_manifest.get("item_count", -1)):
        raise EvidenceIntegrityError("frozen v3 sheet row count differs from its manifest")
    return FrozenReviewSource(
        header=tuple(header),
        rows=tuple(rows),
        items_fingerprint=str(review_manifest["items_fingerprint"]),
        sheet_sha256=hashes[V3_SHEET],
        review_manifest_sha256=hashes[V3_REVIEW_MANIFEST],
        pending_ledger_sha256=hashes[V3_PENDING_LEDGER],
        pending_ledger_status=str(ledger.get("status")),
        pending_ledger_approved_items=int(ledger.get("approved_item_count", -1)),
        artifact_manifest_sha256=manifest_sha,
    )


def _review_item_from_row(row: Mapping[str, str]) -> BlindedReviewItem:
    values: dict[str, Any] = {}
    for item_field in fields(BlindedReviewItem):
        raw = row[item_field.name]
        values[item_field.name] = (
            tuple(raw.split("|")) if item_field.name == "query_predicate_ids" else raw
        )
    return BlindedReviewItem(**values)


def validate_human_review(
    path: Path | str,
    frozen: FrozenReviewSource,
    *,
    expected_sha256: str | None = HUMAN_REVIEW_CSV_SHA256,
) -> ValidatedHumanReview:
    """Validate the reviewer's sheet against the frozen v3 items without altering it."""

    data = resolve_repo_path(path).read_bytes()
    digest = canonical_bytes_hash(data)
    if expected_sha256 is not None and digest != expected_sha256:
        raise HumanReviewValidationError(
            "human review sheet differs from its pinned SHA-256 "
            f"(expected {expected_sha256}, found {digest})"
        )
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise HumanReviewValidationError("human review sheet is not valid UTF-8") from error
    header, rows = _read_csv_text(text)
    expected_header = [*frozen.header, JUDGMENT_COLUMN]
    if header != expected_header:
        raise HumanReviewValidationError(
            "human review header must equal the frozen v3 header plus "
            f"'{JUDGMENT_COLUMN}'; found {header}"
        )
    frozen_by_id = {row["review_item_id"]: row for row in frozen.rows}
    seen: Counter[str] = Counter(row["review_item_id"] for row in rows)
    duplicates = sorted(item for item, count in seen.items() if count > 1)
    if duplicates:
        raise HumanReviewValidationError(f"duplicate review item judgments: {duplicates}")
    unknown = sorted(set(seen) - set(frozen_by_id))
    if unknown:
        raise HumanReviewValidationError(f"unknown review item identities: {unknown}")
    missing = sorted(set(frozen_by_id) - set(seen))
    if missing:
        raise HumanReviewValidationError(f"missing judgments for review items: {missing}")
    for row in rows:
        frozen_row = frozen_by_id[row["review_item_id"]]
        changed = sorted(key for key in frozen.header if row[key] != frozen_row[key])
        if changed:
            raise HumanReviewValidationError(
                f"review item {row['review_item_id']} differs from the frozen v3 sheet in {changed}"
            )
    allowed = {judgment.value for judgment in HumanJudgment}
    for row in rows:
        value = row[JUDGMENT_COLUMN]
        if value == "":
            raise HumanReviewValidationError(f"missing judgment for {row['review_item_id']}")
        if value not in allowed:
            raise HumanReviewValidationError(
                f"invalid judgment {value!r} for {row['review_item_id']}; "
                f"allowed values are {sorted(allowed)}"
            )
    items = [_review_item_from_row(row) for row in rows]
    try:
        items_fingerprint = review_items_fingerprint(items)
    except ValueError as error:
        raise HumanReviewValidationError(f"review item provenance failed: {error}") from error
    if items_fingerprint != frozen.items_fingerprint:
        raise HumanReviewValidationError("review items fingerprint differs from the frozen v3 set")

    labels = tuple(
        HumanReviewLabel(
            review_item_id=item.review_item_id,
            record_id=item.source_record_id,
            dataset=item.dataset,
            workload_id=item.workload_id,
            predicate_id=item.predicate_id,
            query_predicate_ids=item.query_predicate_ids,
            judgment=HumanJudgment(row[JUDGMENT_COLUMN]),
        )
        for item, row in zip(items, rows, strict=True)
    )
    _validate_record_completeness(labels)
    return ValidatedHumanReview(
        labels=tuple(sorted(labels, key=lambda label: (label.record_id, label.predicate_id))),
        sha256=digest,
        bytes=len(data),
        items_fingerprint=items_fingerprint,
    )


def canonical_bytes_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_record_completeness(labels: Sequence[HumanReviewLabel]) -> None:
    by_record: dict[str, list[HumanReviewLabel]] = defaultdict(list)
    for label in labels:
        by_record[label.record_id].append(label)
    for record_id, values in by_record.items():
        groups = {value.query_predicate_ids for value in values}
        workloads = {(value.dataset, value.workload_id) for value in values}
        if len(groups) != 1 or len(workloads) != 1:
            raise HumanReviewValidationError(f"inconsistent query metadata for {record_id}")
        predicates = [value.predicate_id for value in values]
        if sorted(predicates) != sorted(next(iter(groups))):
            raise HumanReviewValidationError(
                f"record {record_id} lacks exactly one judgment per query predicate"
            )


def derive_query_truths(review: ValidatedHumanReview) -> dict[str, QueryTruth]:
    predicates = review.query_predicates()
    return {
        record_id: derive_conjunctive_truth(
            predicates[record_id], judgments, query_operator=QUERY_OPERATOR
        )
        for record_id, judgments in sorted(review.judgments_by_record().items())
    }


# ---------------------------------------------------------------------------
# Frozen M5.3.2 and M5.3.3 evidence
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class M532Evidence:
    trials: Mapping[tuple[str, int], ReplayTrial]
    provenance: Mapping[str, Any]


def _manifest_artifact_checks(root: Path, artifacts: Mapping[str, Any]) -> dict[str, Any]:
    matched: list[str] = []
    mismatched: list[str] = []
    for name, value in sorted(artifacts.items()):
        expected = value["sha256"] if isinstance(value, Mapping) else value
        path = root / name
        if path.is_file() and file_hash(path) == expected:
            matched.append(name)
        else:
            mismatched.append(name)
    return {"expected": len(artifacts), "matched": len(matched), "mismatched": mismatched}


def _trial_signature(trial: ReplayTrial) -> dict[str, Any]:
    def action(observation: Any) -> dict[str, Any]:
        return {
            "action_id": observation.action_id,
            "predicate_ids": list(observation.predicate_ids),
            "probabilities": dict(observation.probabilities),
            "decisions": dict(observation.decisions),
            "input_tokens": observation.input_tokens,
            "output_tokens": observation.output_tokens,
            "cost_usd": observation.cost_usd,
            "reserved_cost_usd": observation.reserved_cost_usd,
        }

    return {
        "record_id": trial.record_id,
        "workload_id": trial.workload_id,
        "group": trial.group,
        "repetition": trial.repetition,
        "predicate_ids": list(trial.predicate_ids),
        "batch": action(trial.batch),
        "separate": {name: action(value) for name, value in sorted(trial.separate.items())},
    }


def load_m532_evidence(session: Path | str = M532_SESSION) -> M532Evidence:
    """Bind M5.3.2 observations through the durable trusted replay authority."""

    session_path = resolve_repo_path(session)
    authority = verify_replay_source_session(session_path)
    integrity = json.loads((session_path / "artifact_integrity_manifest.json").read_text("utf-8"))
    artifact_check = _manifest_artifact_checks(session_path, integrity["artifacts"])
    if artifact_check["mismatched"]:
        raise EvidenceIntegrityError(
            f"M5.3.2 session artifacts differ from manifest: {artifact_check['mismatched']}"
        )
    trials, metadata = load_replay_trials(session_path)
    indexed: dict[tuple[str, int], ReplayTrial] = {}
    for trial in trials:
        key = (trial.record_id, trial.repetition)
        if key in indexed:
            raise EvidenceIntegrityError(f"duplicate M5.3.2 trial {key}")
        verified = authority.trial(trial.record_id, trial.repetition)
        if _trial_signature(verified) != _trial_signature(trial):
            raise EvidenceIntegrityError(
                f"M5.3.2 trial {key} differs between the replay loader and durable authority"
            )
        indexed[key] = trial
    provenance = {
        "source_experiment_id": authority.source_experiment_id,
        "source_configuration_fingerprint": authority.source_configuration_fingerprint,
        "source_action_universe_fingerprint": authority.source_action_universe_fingerprint,
        "durable_authority_session_identity": authority.source_session_identity,
        "replay_loader_session_identity": metadata["source_session_identity"],
        "authority_anchor_sha256": authority.authority_anchor_sha256,
        "session_artifact_integrity": artifact_check,
        "physical_requests": metadata["physical_requests"],
        "http_attempts": metadata["http_attempts"],
        "source_token_priced_cost_usd": metadata["source_token_priced_cost_usd"],
        "records": metadata["records"],
        "trials": metadata["trials"],
        "predicate_comparisons": metadata["predicate_comparisons"],
        "loader_matches_durable_authority_for_all_trials": True,
    }
    return M532Evidence(trials=indexed, provenance=provenance)


@dataclass(frozen=True)
class M533TrialRow:
    record_id: str
    workload_id: str
    diagnostic_group: str
    repetition: int
    policy: str
    reconciliation: str
    selected_predicates: tuple[str, ...]
    verification_requests: int
    physical_requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    batch_query: bool
    final_query: bool | None
    unsupported_counterfactual: bool


@dataclass(frozen=True)
class M533Evidence:
    rows: tuple[M533TrialRow, ...]
    partitions: Mapping[str, str]
    provenance: Mapping[str, Any]


def _csv_cell(value: Any) -> str:
    return "" if value is None else str(value)


def _strict_bool(value: str, field_name: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise EvidenceJoinError(f"invalid boolean {value!r} in {field_name}")


def parse_m533_row(row: Mapping[str, str]) -> M533TrialRow:
    final = row["final_query"]
    return M533TrialRow(
        record_id=row["record_id"],
        workload_id=row["workload_id"],
        diagnostic_group=row["diagnostic_group"],
        repetition=int(row["repetition"]),
        policy=row["policy"],
        reconciliation=row["reconciliation"],
        selected_predicates=tuple(filter(None, row["selected_predicates"].split("|"))),
        verification_requests=int(row["verification_requests"]),
        physical_requests=int(row["physical_requests"]),
        input_tokens=int(row["input_tokens"]),
        output_tokens=int(row["output_tokens"]),
        cost_usd=float(row["cost_usd"]),
        batch_query=_strict_bool(row["batch_query"], "batch_query"),
        final_query=None if final == "ABSTAIN" else _strict_bool(final, "final_query"),
        unsupported_counterfactual=_strict_bool(
            row["unsupported_counterfactual"], "unsupported_counterfactual"
        ),
    )


def _read_csv_file(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_m533_evidence(
    m533_output: Path | str = M533_V2_OUTPUT,
    session: Path | str = M532_SESSION,
    *,
    expected_manifest_sha256: str | None = M533_V2_ARTIFACT_MANIFEST_SHA256,
) -> M533Evidence:
    """Validate frozen M5.3.3 v2 replay rows and re-derive them with the trusted replay."""

    root = resolve_repo_path(m533_output)
    session_path = resolve_repo_path(session)
    manifest_path = root / "artifact_integrity_manifest.json"
    manifest_sha = file_hash(manifest_path)
    if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
        raise EvidenceIntegrityError("M5.3.3 v2 artifact manifest differs from its pinned hash")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    if manifest.get("schema_version") != "m5.3.3-artifact-integrity-v2":
        raise EvidenceIntegrityError("M5.3.3 artifact manifest has an unexpected schema")
    generated_check = _manifest_artifact_checks(root, manifest["generated_artifact_hashes"])
    if generated_check["mismatched"]:
        raise EvidenceIntegrityError(
            f"M5.3.3 v2 artifacts differ from manifest: {generated_check['mismatched']}"
        )
    source_check = _manifest_artifact_checks(ROOT, manifest["source_artifact_hashes"])
    if source_check["mismatched"]:
        raise EvidenceIntegrityError(
            f"M5.3.3 v2 source evidence changed: {source_check['mismatched']}"
        )
    config_path = root / "frozen_experiment_config.json"
    config = json.loads(config_path.read_text("utf-8"))
    if (
        file_hash(config_path) != M533_V2_REPLAY_AUTHORITY_SHA256
        or config.get("experiment_fingerprint") != M533_V2_EXPERIMENT_FINGERPRINT
    ):
        raise EvidenceIntegrityError("M5.3.3 v2 configuration differs from the trusted anchor")

    trials, metadata = load_replay_trials(session_path)
    if config["source_session_identity"] != metadata["source_session_identity"]:
        raise EvidenceIntegrityError("M5.3.3 v2 was not generated from this M5.3.2 session")
    partition_rows, split_fingerprint = split_manifest(session_path)
    if split_fingerprint != config["record_partition_fingerprint"]:
        raise EvidenceIntegrityError("M5.3.3 record partition cannot be reproduced")
    development = {row["record_id"] for row in partition_rows if row["partition"] == "development"}
    evaluation = {row["record_id"] for row in partition_rows if row["partition"] == "evaluation"}
    profile = fit_development_profile(trials, development)
    if profile.fingerprint != config["development_profile_fingerprint"]:
        raise EvidenceIntegrityError("M5.3.3 development profile cannot be reproduced")
    native = replay_policies(trials, evaluation, profile, frozen_policy_specs())
    frozen_rows = _read_csv_file(root / "primary_trial_results.csv")
    native_cells = sorted(
        tuple((key, _csv_cell(value)) for key, value in row.items()) for row in native
    )
    frozen_cells = sorted(tuple(row.items()) for row in frozen_rows)
    if native_cells != frozen_cells:
        raise EvidenceIntegrityError(
            "native M5.3.3 replay differs from the frozen v2 primary trial results"
        )
    current_code = {name: file_hash(ROOT / name) for name in M533_IMPLEMENTATION_PATHS}
    executed_code = dict(manifest["code_provenance"]["executed_source_sha256"])
    provenance = {
        "experiment_id": config["experiment_id"],
        "experiment_fingerprint": config["experiment_fingerprint"],
        "source_session_identity": config["source_session_identity"],
        "record_partition_fingerprint": split_fingerprint,
        "development_profile_fingerprint": profile.fingerprint,
        "artifact_manifest_sha256": manifest_sha,
        "artifact_manifest_fingerprint": manifest["manifest_fingerprint"],
        "generated_artifact_integrity": generated_check,
        "source_artifact_integrity": source_check,
        "native_replay_rows": len(native),
        "frozen_primary_trial_rows": len(frozen_rows),
        "native_replay_matches_frozen_rows_exactly": True,
        "replay_implementation_matches_v2_executed_source": current_code == executed_code,
        "development_records": len(development),
        "evaluation_records": len(evaluation),
    }
    return M533Evidence(
        rows=tuple(parse_m533_row(row) for row in frozen_rows),
        partitions={row["record_id"]: row["partition"] for row in partition_rows},
        provenance=provenance,
    )


def join_m533_rows(
    rows: Sequence[M533TrialRow],
    trials: Mapping[tuple[str, int], ReplayTrial],
    review: ValidatedHumanReview,
) -> list[M533TrialRow]:
    """Return exactly-joined policy rows for human-reviewed records."""

    metadata = review.record_metadata()
    seen: set[tuple[str, int, str]] = set()
    by_trial: dict[tuple[str, int], dict[str, M533TrialRow]] = defaultdict(dict)
    for row in rows:
        key = (row.record_id, row.repetition, row.policy)
        if key in seen:
            raise EvidenceJoinError(f"duplicate M5.3.3 policy observation {key}")
        seen.add(key)
        if row.policy not in M533_POLICIES:
            raise EvidenceJoinError(f"unknown M5.3.3 policy {row.policy!r}")
        if row.unsupported_counterfactual:
            raise MissingCounterfactualError(
                f"M5.3.3 row {key} is marked as an unsupported counterfactual"
            )
        trial = trials.get((row.record_id, row.repetition))
        if trial is None:
            raise EvidenceJoinError(f"M5.3.3 row {key} has no M5.3.2 source trial")
        if row.workload_id != trial.workload_id or row.diagnostic_group != trial.group:
            raise EvidenceJoinError(f"M5.3.3 row {key} workload or group differs from M5.3.2")
        if row.batch_query != trial.batch_query:
            raise EvidenceJoinError(f"M5.3.3 row {key} batch decision differs from M5.3.2")
        if row.policy == "always_batch" and row.final_query != trial.batch_query:
            raise EvidenceJoinError(f"M5.3.3 always_batch row {key} differs from M5.3.2")
        if row.policy == "always_separate" and row.final_query != trial.separate_query:
            raise EvidenceJoinError(f"M5.3.3 always_separate row {key} differs from M5.3.2")
        unknown_predicates = set(row.selected_predicates) - set(trial.predicate_ids)
        if unknown_predicates:
            raise EvidenceJoinError(f"M5.3.3 row {key} selected unknown predicates")
        if row.record_id in metadata and metadata[row.record_id][1] != row.workload_id:
            raise EvidenceJoinError(f"M5.3.3 row {key} workload differs from the review item")
        by_trial[(row.record_id, row.repetition)][row.policy] = row
    by_record: dict[str, set[int]] = defaultdict(set)
    for (record_id, repetition), policies in by_trial.items():
        missing = sorted(set(M533_POLICIES) - set(policies))
        if missing:
            raise MissingCounterfactualError(
                f"M5.3.3 trial {record_id}/{repetition} lacks policies {missing}"
            )
        by_record[record_id].add(repetition)
    for record_id, repetitions in by_record.items():
        if tuple(sorted(repetitions)) != EXPECTED_REPETITIONS:
            raise MissingCounterfactualError(
                f"M5.3.3 record {record_id} lacks repetitions "
                f"{sorted(set(EXPECTED_REPETITIONS) - repetitions)}"
            )
    return sorted(
        (row for row in rows if row.record_id in metadata),
        key=lambda row: (row.record_id, row.repetition, M533_POLICIES.index(row.policy)),
    )


# ---------------------------------------------------------------------------
# Observations and scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryObservation:
    source: str
    record_id: str
    dataset: str
    workload_id: str
    diagnostic_group: str
    repetition: int
    policy: str
    human_query_truth: QueryTruth
    model_query_decision: bool | None
    physical_requests: int
    input_tokens: int
    output_tokens: int
    token_priced_cost_usd: float

    @property
    def scorable(self) -> bool:
        return self.human_query_truth != QueryTruth.UNRESOLVED and isinstance(
            self.model_query_decision, bool
        )

    @property
    def correct(self) -> bool | None:
        if not self.scorable:
            return None
        return self.model_query_decision == (self.human_query_truth == QueryTruth.TRUE)


@dataclass(frozen=True)
class PredicateObservation:
    review_item_id: str
    record_id: str
    dataset: str
    predicate_id: str
    repetition: int
    operator: str
    human_judgment: HumanJudgment
    model_probability: float
    model_decision: bool

    @property
    def scorable(self) -> bool:
        return self.human_judgment in BINARY_JUDGMENTS

    @property
    def correct(self) -> bool | None:
        if not self.scorable:
            return None
        return self.model_decision == (self.human_judgment == HumanJudgment.TRUE)


def _require_trials(
    review: ValidatedHumanReview, trials: Mapping[tuple[str, int], ReplayTrial]
) -> None:
    predicates = review.query_predicates()
    metadata = review.record_metadata()
    for record_id in sorted(predicates):
        for repetition in EXPECTED_REPETITIONS:
            trial = trials.get((record_id, repetition))
            if trial is None:
                raise MissingCounterfactualError(
                    f"M5.3.2 lacks repetition {repetition} for reviewed record {record_id}"
                )
            if trial.workload_id != metadata[record_id][1]:
                raise EvidenceJoinError(f"M5.3.2 workload differs from review for {record_id}")
            if tuple(trial.predicate_ids) != predicates[record_id]:
                raise EvidenceJoinError(
                    f"M5.3.2 predicate group differs from review for {record_id}"
                )
            if set(trial.separate) != set(trial.predicate_ids):
                raise MissingCounterfactualError(
                    f"M5.3.2 lacks separate observations for {record_id}/{repetition}"
                )


def m532_query_observations(
    review: ValidatedHumanReview,
    trials: Mapping[tuple[str, int], ReplayTrial],
    truths: Mapping[str, QueryTruth],
) -> list[QueryObservation]:
    _require_trials(review, trials)
    metadata = review.record_metadata()
    output: list[QueryObservation] = []
    for record_id in sorted(truths):
        dataset, workload = metadata[record_id]
        for repetition in EXPECTED_REPETITIONS:
            trial = trials[(record_id, repetition)]
            separates = [trial.separate[name] for name in trial.predicate_ids]
            for policy, decision, actions in (
                ("always_batch", trial.batch_query, [trial.batch]),
                ("always_separate", trial.separate_query, separates),
            ):
                output.append(
                    QueryObservation(
                        source=M532_SOURCE,
                        record_id=record_id,
                        dataset=dataset,
                        workload_id=workload,
                        diagnostic_group=trial.group,
                        repetition=repetition,
                        policy=policy,
                        human_query_truth=truths[record_id],
                        model_query_decision=decision,
                        physical_requests=len(actions),
                        input_tokens=sum(action.input_tokens for action in actions),
                        output_tokens=sum(action.output_tokens for action in actions),
                        token_priced_cost_usd=sum(action.cost_usd for action in actions),
                    )
                )
    return output


def m533_query_observations(
    review: ValidatedHumanReview,
    rows: Sequence[M533TrialRow],
    truths: Mapping[str, QueryTruth],
) -> list[QueryObservation]:
    metadata = review.record_metadata()
    return [
        QueryObservation(
            source=M533_SOURCE,
            record_id=row.record_id,
            dataset=metadata[row.record_id][0],
            workload_id=row.workload_id,
            diagnostic_group=row.diagnostic_group,
            repetition=row.repetition,
            policy=row.policy,
            human_query_truth=truths[row.record_id],
            model_query_decision=row.final_query,
            physical_requests=row.physical_requests,
            input_tokens=row.input_tokens,
            output_tokens=row.output_tokens,
            token_priced_cost_usd=row.cost_usd,
        )
        for row in rows
        if row.record_id in truths
    ]


def m532_predicate_observations(
    review: ValidatedHumanReview, trials: Mapping[tuple[str, int], ReplayTrial]
) -> list[PredicateObservation]:
    _require_trials(review, trials)
    output: list[PredicateObservation] = []
    for label in review.labels:
        for repetition in EXPECTED_REPETITIONS:
            trial = trials[(label.record_id, repetition)]
            separate = trial.separate[label.predicate_id]
            for operator, observation in (("batch", trial.batch), ("separate", separate)):
                output.append(
                    PredicateObservation(
                        review_item_id=label.review_item_id,
                        record_id=label.record_id,
                        dataset=label.dataset,
                        predicate_id=label.predicate_id,
                        repetition=repetition,
                        operator=operator,
                        human_judgment=label.judgment,
                        model_probability=float(observation.probabilities[label.predicate_id]),
                        model_decision=bool(observation.decisions[label.predicate_id]),
                    )
                )
    return output


def _rate(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def summarize_policy(observations: Sequence[QueryObservation]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[QueryObservation]] = defaultdict(list)
    for observation in observations:
        grouped[(observation.source, observation.policy)].append(observation)
    output: list[dict[str, Any]] = []
    for (source, policy), values in sorted(
        grouped.items(), key=lambda item: (item[0][0], _policy_order(item[0][1]))
    ):
        scored = [value for value in values if value.scorable]
        correct = sum(bool(value.correct) for value in scored)
        by_record: dict[str, list[bool]] = defaultdict(list)
        for value in scored:
            by_record[value.record_id].append(bool(value.correct))
        output.append(
            {
                "source": source,
                "policy": policy,
                "label_status": LABEL_STATUS,
                "covered_records": len({value.record_id for value in values}),
                "covered_observations": len(values),
                "scored_records": len(by_record),
                "scored_dependent_observations": len(scored),
                "unresolved_observations_excluded": len(values) - len(scored),
                "correct_observations": correct,
                "incorrect_observations": len(scored) - correct,
                "observation_match_rate": _rate(correct, len(scored)),
                "record_clustered_match_rate": (
                    mean(mean(map(float, flags)) for flags in by_record.values())
                    if by_record
                    else None
                ),
                "false_positive_observations": sum(
                    bool(value.model_query_decision) and value.correct is False for value in scored
                ),
                "false_negative_observations": sum(
                    value.model_query_decision is False and value.correct is False
                    for value in scored
                ),
                "physical_requests_scored": sum(value.physical_requests for value in scored),
                "mean_physical_requests_scored": _mean_or_none(
                    value.physical_requests for value in scored
                ),
                "token_priced_cost_usd_scored": sum(
                    value.token_priced_cost_usd for value in scored
                ),
                "mean_token_priced_cost_usd_scored": _mean_or_none(
                    value.token_priced_cost_usd for value in scored
                ),
                "physical_requests_all_covered": sum(value.physical_requests for value in values),
                "mean_physical_requests_all_covered": _mean_or_none(
                    value.physical_requests for value in values
                ),
                "input_tokens_all_covered": sum(value.input_tokens for value in values),
                "output_tokens_all_covered": sum(value.output_tokens for value in values),
                "token_priced_cost_usd_all_covered": sum(
                    value.token_priced_cost_usd for value in values
                ),
                "mean_token_priced_cost_usd_all_covered": _mean_or_none(
                    value.token_priced_cost_usd for value in values
                ),
            }
        )
    return output


def _mean_or_none(values: Iterable[float]) -> float | None:
    materialized = list(values)
    return mean(materialized) if materialized else None


def _policy_order(policy: str) -> int:
    return M533_POLICIES.index(policy) if policy in M533_POLICIES else len(M533_POLICIES)


def paired_comparison(
    observations: Sequence[QueryObservation],
    source: str,
    left_policy: str,
    right_policy: str,
) -> dict[str, Any]:
    """Compare two policies on identical record/repetition observations.

    Observations of one record are dependent repetitions; record-level counts and the
    record-clustered difference keep the record as the independent unit.
    """

    left = {
        (value.record_id, value.repetition): value
        for value in observations
        if value.source == source and value.policy == left_policy
    }
    right = {
        (value.record_id, value.repetition): value
        for value in observations
        if value.source == source and value.policy == right_policy
    }
    if not left or not right:
        raise MissingCounterfactualError(
            f"{source} lacks observations for {left_policy} or {right_policy}"
        )
    if set(left) != set(right):
        missing = sorted(set(left) ^ set(right))
        raise MissingCounterfactualError(
            f"{source} {left_policy}/{right_policy} are not paired on {missing}"
        )
    for key in left:
        if left[key].human_query_truth != right[key].human_query_truth:
            raise EvidenceJoinError(f"paired observations disagree on human truth for {key}")
    keys = sorted(key for key in left if left[key].scorable and right[key].scorable)
    both_correct = left_only = right_only = both_wrong = 0
    record_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for key in keys:
        left_correct, right_correct = bool(left[key].correct), bool(right[key].correct)
        both_correct += int(left_correct and right_correct)
        left_only += int(left_correct and not right_correct)
        right_only += int(right_correct and not left_correct)
        both_wrong += int(not left_correct and not right_correct)
        counts = record_counts[key[0]]
        counts[0] += int(left_correct)
        counts[1] += int(right_correct)
        counts[2] += 1
    record_differences = [
        (right_correct - left_correct) / total
        for left_correct, right_correct, total in record_counts.values()
    ]
    left_cost = _mean_or_none(left[key].token_priced_cost_usd for key in keys)
    right_cost = _mean_or_none(right[key].token_priced_cost_usd for key in keys)
    return {
        "source": source,
        "left_policy": left_policy,
        "right_policy": right_policy,
        "label_status": LABEL_STATUS,
        "paired_independent_records": len(record_counts),
        "paired_dependent_observations": len(keys),
        "unresolved_paired_observations_excluded": len(left) - len(keys),
        "both_correct": both_correct,
        "left_only_correct": left_only,
        "right_only_correct": right_only,
        "both_incorrect": both_wrong,
        "left_errors_corrected_by_right": right_only,
        "new_errors_introduced_by_right": left_only,
        "net_correct_observation_change": right_only - left_only,
        "records_right_better": sum(diff > 0 for diff in record_differences),
        "records_left_better": sum(diff < 0 for diff in record_differences),
        "records_tied": sum(diff == 0 for diff in record_differences),
        "record_clustered_match_rate_difference": _mean_or_none(record_differences),
        "left_mean_physical_requests": _mean_or_none(left[key].physical_requests for key in keys),
        "right_mean_physical_requests": _mean_or_none(right[key].physical_requests for key in keys),
        "left_mean_token_priced_cost_usd": left_cost,
        "right_mean_token_priced_cost_usd": right_cost,
        "mean_cost_change_usd": (
            right_cost - left_cost if left_cost is not None and right_cost is not None else None
        ),
        "cost_change_pct": (
            (right_cost / left_cost - 1) * 100 if left_cost and right_cost is not None else None
        ),
        "inferential_claim": "NONE_DESCRIPTIVE_ONLY",
    }


def summarize_predicates(observations: Sequence[PredicateObservation]) -> dict[str, Any]:
    by_operator: dict[str, dict[str, Any]] = {}
    for operator in ("batch", "separate"):
        values = [value for value in observations if value.operator == operator]
        scored = [value for value in values if value.scorable]
        tp = sum(value.model_decision and value.correct is True for value in scored)
        tn = sum((not value.model_decision) and value.correct is True for value in scored)
        fp = sum(value.model_decision and value.correct is False for value in scored)
        fn = sum((not value.model_decision) and value.correct is False for value in scored)
        by_operator[operator] = {
            "operator": operator,
            "label_status": LABEL_STATUS,
            "records": len({value.record_id for value in values}),
            "review_items": len({value.review_item_id for value in values}),
            "binary_scorable_review_items": len({value.review_item_id for value in scored}),
            "dependent_observations": len(values),
            "scored_dependent_observations": len(scored),
            "non_binary_observations_excluded": len(values) - len(scored),
            "matches": tp + tn,
            "match_rate": _rate(tp + tn, len(scored)),
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
        }
    batch = {
        (value.review_item_id, value.repetition): value
        for value in observations
        if value.operator == "batch" and value.scorable
    }
    separate = {
        (value.review_item_id, value.repetition): value
        for value in observations
        if value.operator == "separate" and value.scorable
    }
    if set(batch) != set(separate):
        raise MissingCounterfactualError("predicate observations are not paired by operator")
    keys = sorted(batch)
    paired = {
        "paired_dependent_observations": len(keys),
        "both_correct": sum(bool(batch[k].correct and separate[k].correct) for k in keys),
        "batch_only_correct": sum(bool(batch[k].correct and not separate[k].correct) for k in keys),
        "separate_only_correct": sum(
            bool(separate[k].correct and not batch[k].correct) for k in keys
        ),
        "both_incorrect": sum(not batch[k].correct and not separate[k].correct for k in keys),
        "operator_decision_disagreements": sum(
            batch[k].model_decision != separate[k].model_decision for k in keys
        ),
    }
    return {"by_operator": by_operator, "paired_operator_comparison": paired}


def compute_results(
    review: ValidatedHumanReview,
    trials: Mapping[tuple[str, int], ReplayTrial],
    m533_rows: Sequence[M533TrialRow],
) -> dict[str, Any]:
    truths = derive_query_truths(review)
    m532 = m532_query_observations(review, trials, truths)
    m533 = m533_query_observations(review, m533_rows, truths)
    observations = [*m532, *m533]
    comparisons = [paired_comparison(m532, M532_SOURCE, BASELINE_POLICY, "always_separate")]
    comparisons.extend(
        paired_comparison(m533, M533_SOURCE, BASELINE_POLICY, policy)
        for policy in M533_POLICIES
        if policy != BASELINE_POLICY
    )
    return {
        "truths": truths,
        "observations": observations,
        "policy_summary": summarize_policy(observations),
        "paired_comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# Coverage, sensitivity, record-level rows
# ---------------------------------------------------------------------------


def label_coverage(
    review: ValidatedHumanReview,
    truths: Mapping[str, QueryTruth],
    partitions: Mapping[str, str],
    m533_rows: Sequence[M533TrialRow],
) -> dict[str, Any]:
    judgments = Counter(label.judgment.value for label in review.labels)
    by_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    for label in review.labels:
        by_dataset[label.dataset][label.judgment.value] += 1
    m533_records = {row.record_id for row in m533_rows}
    unresolved = {
        record_id: sorted(
            label.predicate_id
            for label in review.labels
            if label.record_id == record_id and label.judgment not in BINARY_JUDGMENTS
        )
        for record_id, truth in truths.items()
        if truth == QueryTruth.UNRESOLVED
    }
    false_dominated = sorted(
        record_id
        for record_id, truth in truths.items()
        if truth == QueryTruth.FALSE
        and any(
            label.record_id == record_id and label.judgment not in BINARY_JUDGMENTS
            for label in review.labels
        )
    )
    determinate = {record for record, truth in truths.items() if truth != QueryTruth.UNRESOLVED}
    return {
        "label_status": LABEL_STATUS,
        "inserted_into_approved_gold_ledger": False,
        "trusted_gold_labels_constructed": False,
        "reviewer_identity_supplied": False,
        "rationales_supplied": False,
        "timestamps_supplied": False,
        "adjudication_records": 0,
        "submitted_judgments": len(review.labels),
        "judgment_counts": {key: judgments.get(key, 0) for key in sorted(judgments)},
        "judgment_counts_by_dataset": {
            dataset: dict(sorted(counts.items())) for dataset, counts in sorted(by_dataset.items())
        },
        "binary_review_items": sum(label.judgment in BINARY_JUDGMENTS for label in review.labels),
        "non_binary_review_items": sum(
            label.judgment not in BINARY_JUDGMENTS for label in review.labels
        ),
        "unique_records": len(truths),
        "query_truth_counts": dict(sorted(Counter(t.value for t in truths.values()).items())),
        "determinate_query_truth_records": len(determinate),
        "unresolved_query_truth_records": len(truths) - len(determinate),
        "unresolved_records_and_non_binary_predicates": dict(sorted(unresolved.items())),
        "false_dominant_records_with_non_binary_co_predicates": false_dominated,
        "m532_coverage": {
            "covered_records": len(truths),
            "repetitions_per_record": len(EXPECTED_REPETITIONS),
            "scored_records": len(determinate),
        },
        "m533_coverage": {
            "covered_records": len(m533_records & set(truths)),
            "covered_records_with_determinate_truth": len(m533_records & determinate),
            "reviewed_records_by_m533_partition": dict(
                sorted(Counter(partitions.get(record, "absent") for record in truths).items())
            ),
            "reason_uncovered": (
                "M5.3.3 replays only its held-out evaluation partition; development-partition "
                "records fitted the stability profile and have no policy replay rows"
            ),
        },
        "query_truth_rule": (
            "AND: any FALSE predicate makes the query FALSE; TRUE requires every predicate "
            "TRUE; otherwise UNRESOLVED (never silently FALSE)"
        ),
    }


def label_sensitivity(
    review: ValidatedHumanReview,
    trials: Mapping[tuple[str, int], ReplayTrial],
    m533_rows: Sequence[M533TrialRow],
) -> list[dict[str, Any]]:
    """Recompute headline counts after changing one submitted label at a time.

    This quantifies how much a single adjudication could move the diagnostic results.
    It never alters or replaces the submitted labels.
    """

    def headline(results: Mapping[str, Any]) -> dict[str, Any]:
        summary = {(row["source"], row["policy"]): row for row in results["policy_summary"]}
        nets = {
            row["right_policy"]: row["net_correct_observation_change"]
            for row in results["paired_comparisons"]
            if row["source"] == M533_SOURCE
        }
        values: dict[str, Any] = {}
        for policy in M532_POLICIES:
            row = summary[(M532_SOURCE, policy)]
            values[f"m532_{policy}_correct"] = row["correct_observations"]
            values[f"m532_{policy}_scored"] = row["scored_dependent_observations"]
        values["m533_scored_observations_per_policy"] = summary[(M533_SOURCE, BASELINE_POLICY)][
            "scored_dependent_observations"
        ]
        for policy in M533_POLICIES:
            if policy != BASELINE_POLICY:
                values[f"m533_{policy}_net_vs_batch"] = nets[policy]
        return values

    base_results = compute_results(review, trials, m533_rows)
    base = headline(base_results)
    output: list[dict[str, Any]] = []
    for index, label in enumerate(review.labels):
        for alternative in SENSITIVITY_ALTERNATIVES:
            if alternative == label.judgment:
                continue
            changed = list(review.labels)
            changed[index] = replace(label, judgment=alternative)
            variant = ValidatedHumanReview(
                labels=tuple(changed),
                sha256=review.sha256,
                bytes=review.bytes,
                items_fingerprint=review.items_fingerprint,
                label_status="SENSITIVITY_SCENARIO_NOT_A_LABEL",
            )
            results = compute_results(variant, trials, m533_rows)
            values = headline(results)
            row: dict[str, Any] = {
                "review_item_id": label.review_item_id,
                "record_id": label.record_id,
                "predicate_id": label.predicate_id,
                "submitted_judgment": label.judgment.value,
                "scenario_judgment": alternative.value,
                "submitted_query_truth": base_results["truths"][label.record_id].value,
                "scenario_query_truth": results["truths"][label.record_id].value,
                "scenario_is_label_correction": False,
            }
            for key, value in values.items():
                row[f"scenario_{key}"] = value
                row[f"delta_{key}"] = value - base[key]
            output.append(row)
    return output


def record_level_rows(
    review: ValidatedHumanReview,
    truths: Mapping[str, QueryTruth],
    trials: Mapping[tuple[str, int], ReplayTrial],
    observations: Sequence[QueryObservation],
    partitions: Mapping[str, str],
) -> list[dict[str, Any]]:
    metadata = review.record_metadata()
    by_record: dict[str, list[HumanReviewLabel]] = defaultdict(list)
    for label in review.labels:
        by_record[label.record_id].append(label)
    output: list[dict[str, Any]] = []
    for record_id in sorted(truths):
        labels = sorted(by_record[record_id], key=lambda value: value.predicate_id)
        reps = [trials[(record_id, repetition)] for repetition in EXPECTED_REPETITIONS]
        row: dict[str, Any] = {
            "record_id": record_id,
            "dataset": metadata[record_id][0],
            "workload_id": metadata[record_id][1],
            "diagnostic_group": reps[0].group,
            "label_status": LABEL_STATUS,
            "human_predicate_judgments": " | ".join(
                f"{value.predicate_id}={value.judgment.value}" for value in labels
            ),
            "non_binary_predicates": "|".join(
                value.predicate_id for value in labels if value.judgment not in BINARY_JUDGMENTS
            ),
            "human_query_truth": truths[record_id].value,
            "query_truth_determinate": truths[record_id] != QueryTruth.UNRESOLVED,
            "m532_batch_query_by_repetition": "".join(str(int(t.batch_query)) for t in reps),
            "m532_separate_query_by_repetition": "".join(str(int(t.separate_query)) for t in reps),
            "m533_partition": partitions.get(record_id, "absent"),
        }
        for source, policies in ((M532_SOURCE, M532_POLICIES), (M533_SOURCE, M533_POLICIES)):
            prefix = "m532" if source == M532_SOURCE else "m533"
            for policy in policies:
                values = [
                    value
                    for value in observations
                    if value.source == source
                    and value.policy == policy
                    and value.record_id == record_id
                ]
                scored = [value for value in values if value.scorable]
                row[f"{prefix}_{policy}_correct_of_scored"] = (
                    f"{sum(bool(value.correct) for value in scored)}/{len(scored)}"
                    if scored
                    else ""
                )
        output.append(row)
    return output


# ---------------------------------------------------------------------------
# Reference package reconciliation (read in memory; never extracted or executed)
# ---------------------------------------------------------------------------


def reconcile_reference(
    path: Path | str,
    *,
    expected_sha256: str | None,
    review: ValidatedHumanReview,
    truths: Mapping[str, QueryTruth],
    observations: Sequence[QueryObservation],
    predicate_observations: Sequence[PredicateObservation],
    policy_summary: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
    predicate_summary: Mapping[str, Any],
) -> dict[str, Any]:
    zip_path = resolve_repo_path(path)
    digest = file_hash(zip_path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise EvidenceIntegrityError("reference package differs from its pinned SHA-256")
    discrepancies: list[str] = []
    checks = 0

    def compare(label: str, native: Any, reference: Any, tolerance: float = 0.0) -> None:
        nonlocal checks
        checks += 1
        if isinstance(native, float) or isinstance(reference, float):
            same = (
                native is not None
                and reference not in (None, "")
                and abs(float(native) - float(reference)) <= tolerance
            )
        else:
            same = native == reference
        if not same:
            discrepancies.append(f"{label}: native={native!r} reference={reference!r}")

    with zipfile.ZipFile(zip_path) as archive:
        members = sorted(archive.namelist())

        def member_csv(name: str) -> list[dict[str, str]]:
            return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8"))))

        summary = json.loads(archive.read("summary.json").decode("utf-8"))
        script_sha = canonical_bytes_hash(
            archive.read("semanticflow_m534_retrospective_reproduce.py")
        )
        compare(
            "judgment_counts",
            dict(Counter(x.judgment.value for x in review.labels)),
            summary["labels"],
        )
        compare("human_review_items", len(review.labels), summary["human_review_items"])
        compare("unique_records", len(truths), summary["unique_records"])
        compare(
            "query_truth_counts",
            dict(Counter(t.value for t in truths.values())),
            summary["derived_query_truth_counts"],
        )
        native_summary = {(row["source"], row["policy"]): row for row in policy_summary}
        for reference in summary["m532_query_policy_summary"]:
            native = native_summary[(M532_SOURCE, reference["policy"])]
            prefix = f"m532.{reference['policy']}"
            compare(f"{prefix}.records", native["scored_records"], reference["records"])
            compare(
                f"{prefix}.observations",
                native["scored_dependent_observations"],
                reference["dependent_observations"],
            )
            compare(
                f"{prefix}.correct",
                native["correct_observations"],
                reference["correct_observations"],
            )
        for reference in summary["m533_policy_summary"]:
            native = native_summary[(M533_SOURCE, reference["policy"])]
            prefix = f"m533.{reference['policy']}"
            compare(f"{prefix}.records", native["scored_records"], reference["records"])
            compare(
                f"{prefix}.observations",
                native["scored_dependent_observations"],
                reference["dependent_observations"],
            )
            compare(
                f"{prefix}.correct",
                native["correct_observations"],
                reference["correct_observations"],
            )
            compare(
                f"{prefix}.mean_requests",
                float(native["mean_physical_requests_scored"]),
                float(reference["mean_physical_requests"]),
                1e-12,
            )
            compare(
                f"{prefix}.mean_cost",
                native["mean_token_priced_cost_usd_scored"],
                float(reference["mean_token_priced_cost_usd"]),
                COST_TOLERANCE_USD,
            )
        native_pairs = {
            row["right_policy"]: row for row in comparisons if row["source"] == M533_SOURCE
        }
        for reference in summary["m533_paired_policy_changes"]:
            native = native_pairs[reference["policy"]]
            prefix = f"m533.paired.{reference['policy']}"
            compare(
                f"{prefix}.records",
                native["paired_independent_records"],
                reference["paired_independent_records"],
            )
            compare(
                f"{prefix}.trials",
                native["paired_dependent_observations"],
                reference["dependent_trials"],
            )
            compare(
                f"{prefix}.corrected",
                native["left_errors_corrected_by_right"],
                reference["batch_errors_corrected"],
            )
            compare(
                f"{prefix}.introduced",
                native["new_errors_introduced_by_right"],
                reference["new_errors_introduced"],
            )
            compare(
                f"{prefix}.net",
                native["net_correct_observation_change"],
                reference["net_accuracy_gain_observations"],
            )
            compare(
                f"{prefix}.cost_change_pct",
                native["cost_change_pct"],
                float(reference["cost_change_vs_batch_pct"]),
                1e-9,
            )
        for reference in summary["m532_predicate_summary"]:
            native = predicate_summary["by_operator"][
                "batch" if reference["policy"] == "always_batch" else "separate"
            ]
            prefix = f"m532.predicate.{reference['policy']}"
            compare(
                f"{prefix}.items",
                native["binary_scorable_review_items"],
                reference["unique_scorable_predicates"],
            )
            compare(
                f"{prefix}.observations",
                native["scored_dependent_observations"],
                reference["dependent_predicate_observations"],
            )
            compare(f"{prefix}.matches", native["matches"], reference["matches"])

        # Row-level overlays.
        native_query = {
            (value.source, value.record_id, value.repetition, value.policy): value
            for value in observations
        }
        row_checks = {"m532_query_rows": 0, "m533_query_rows": 0, "m532_predicate_rows": 0}
        for name, source, key in (
            ("m532_query_decision_overlay.csv", M532_SOURCE, "m532_query_rows"),
            ("m533_policy_trial_overlay.csv", M533_SOURCE, "m533_query_rows"),
        ):
            reference_rows = member_csv(name)
            native_keys = {k for k in native_query if k[0] == source}
            reference_keys = {
                (source, row["record_id"], int(row["repetition"]), row["policy"])
                for row in reference_rows
            }
            compare(f"{name}.row_keys", sorted(native_keys), sorted(reference_keys))
            for row in reference_rows:
                native = native_query.get(
                    (source, row["record_id"], int(row["repetition"]), row["policy"])
                )
                if native is None:
                    continue
                row_checks[key] += 1
                label = f"{name}:{row['record_id']}:{row['repetition']}:{row['policy']}"
                compare(f"{label}.truth", native.human_query_truth.value, row["human_query_truth"])
                compare(
                    f"{label}.decision",
                    str(native.model_query_decision).upper(),
                    row["model_query_decision"],
                )
                compare(
                    f"{label}.match",
                    "" if native.correct is None else str(int(native.correct)),
                    row["matches_human_if_scorable"],
                )
                if source == M533_SOURCE:
                    compare(
                        f"{label}.requests", native.physical_requests, int(row["physical_requests"])
                    )
                    compare(
                        f"{label}.cost",
                        native.token_priced_cost_usd,
                        float(row["token_priced_cost_usd"]),
                        COST_TOLERANCE_USD,
                    )
        native_predicates = {
            (value.review_item_id, value.repetition, value.operator): value
            for value in predicate_observations
        }
        for row in member_csv("m532_predicate_decision_overlay.csv"):
            operator = "batch" if row["policy"] == "always_batch" else "separate"
            native = native_predicates.get(
                (row["review_item_id"], int(row["repetition"]), operator)
            )
            label = f"predicate:{row['review_item_id']}:{row['repetition']}:{operator}"
            if native is None:
                compare(f"{label}.present", False, True)
                continue
            row_checks["m532_predicate_rows"] += 1
            compare(f"{label}.judgment", native.human_judgment.value, row["human_judgment"])
            compare(
                f"{label}.decision",
                str(native.model_decision).upper(),
                row["model_predicate_decision"],
            )
            compare(
                f"{label}.probability",
                native.model_probability,
                float(row["model_probability"]),
                1e-12,
            )

    return {
        "reference_package": display_path(zip_path),
        "reference_package_sha256": digest,
        "reference_members": members,
        "reference_reproduction_script_sha256": script_sha,
        "reference_script_executed": False,
        "reference_package_extracted_to_disk": False,
        "reference_inputs_not_in_repository": [
            "m532_repeatability_independent_analysis.json (replaced by the durable M5.3.2 "
            "session through verify_replay_source_session)",
            "primary_trial_results(3).csv (replaced by the hash-verified and natively "
            "re-derived M5.3.3 v2 primary_trial_results.csv)",
        ],
        "row_level_checks": row_checks,
        "comparisons": checks,
        "discrepancies": discrepancies,
        "status": "CONSISTENT" if not discrepancies else "DISCREPANCIES_FOUND",
    }


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def _query_observation_row(value: QueryObservation) -> dict[str, Any]:
    return {
        "source": value.source,
        "record_id": value.record_id,
        "dataset": value.dataset,
        "workload_id": value.workload_id,
        "diagnostic_group": value.diagnostic_group,
        "repetition": value.repetition,
        "policy": value.policy,
        "label_status": LABEL_STATUS,
        "human_query_truth": value.human_query_truth.value,
        "model_query_decision": (
            "ABSTAIN" if value.model_query_decision is None else value.model_query_decision
        ),
        "scorable": value.scorable,
        "correct_if_scorable": "" if value.correct is None else value.correct,
        "physical_requests": value.physical_requests,
        "input_tokens": value.input_tokens,
        "output_tokens": value.output_tokens,
        "token_priced_cost_usd": value.token_priced_cost_usd,
    }


def _predicate_observation_row(value: PredicateObservation) -> dict[str, Any]:
    return {
        "review_item_id": value.review_item_id,
        "record_id": value.record_id,
        "dataset": value.dataset,
        "predicate_id": value.predicate_id,
        "repetition": value.repetition,
        "operator": value.operator,
        "label_status": LABEL_STATUS,
        "human_judgment": value.human_judgment.value,
        "model_probability": value.model_probability,
        "model_decision": value.model_decision,
        "scorable": value.scorable,
        "correct_if_scorable": "" if value.correct is None else value.correct,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path.name}")
    columns: list[str] = []
    for row in rows:
        columns.extend(key for key in row if key not in columns)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _protected_source_hashes(paths: Iterable[Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for root in paths:
        if root.is_file():
            hashes[display_path(root)] = file_hash(root)
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file():
                hashes[display_path(path)] = file_hash(path)
    return hashes


def _prepare_output(output: Path, inputs: Sequence[Path]) -> None:
    for root in PROTECTED_ROOTS:
        if _is_within(output, ROOT / root):
            raise ValueError(f"refusing to write M5.3.5 outputs inside protected {root.as_posix()}")
    for source in inputs:
        if _is_within(output, source) or _is_within(source, output):
            raise ValueError("output directory overlaps an input artifact")
    if output.exists() and any(output.iterdir()):
        manifest_path = output / "artifact_integrity_manifest.json"
        if not manifest_path.is_file():
            raise ValueError("output directory is non-empty and not a prior M5.3.5 output")
        manifest = json.loads(manifest_path.read_text("utf-8"))
        if manifest.get("experiment_id") != EXPERIMENT_ID:
            raise ValueError("output directory belongs to another experiment")
        known = set(manifest.get("generated_artifact_sha256", {})) | {manifest_path.name}
        present = {
            path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()
        }
        unknown = sorted(present - known)
        if unknown:
            raise ValueError(f"output directory contains unrecognized files: {unknown}")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrospectiveInputs:
    human_review: Path | str = HUMAN_REVIEW_CSV
    human_review_sha256: str | None = HUMAN_REVIEW_CSV_SHA256
    v3_output: Path | str = V3_OUTPUT
    m532_session: Path | str = M532_SESSION
    m533_output: Path | str = M533_V2_OUTPUT
    reference_zip: Path | str | None = REFERENCE_ZIP
    reference_zip_sha256: str | None = REFERENCE_ZIP_SHA256


def generate(
    output: Path | str = DEFAULT_OUTPUT,
    inputs: RetrospectiveInputs | None = None,
) -> dict[str, Any]:
    inputs = inputs or RetrospectiveInputs()
    output_path = resolve_repo_path(output)
    human_path = resolve_repo_path(inputs.human_review)
    v3_path = resolve_repo_path(inputs.v3_output)
    session_path = resolve_repo_path(inputs.m532_session)
    m533_path = resolve_repo_path(inputs.m533_output)
    reference_path = (
        resolve_repo_path(inputs.reference_zip) if inputs.reference_zip is not None else None
    )
    source_roots = [human_path, v3_path, session_path, m533_path]
    if reference_path is not None:
        source_roots.append(reference_path)
    _prepare_output(output_path, source_roots)
    before = _protected_source_hashes(source_roots)

    frozen = load_frozen_review_source(v3_path)
    if frozen.pending_ledger_status != "PENDING_HUMAN_ADJUDICATION" or (
        frozen.pending_ledger_approved_items != 0
    ):
        raise EvidenceIntegrityError("frozen v3 ledger is no longer pending; refuse to overlay")
    review = validate_human_review(human_path, frozen, expected_sha256=inputs.human_review_sha256)
    m532 = load_m532_evidence(session_path)
    m533 = load_m533_evidence(m533_path, session_path)
    joined = join_m533_rows(m533.rows, m532.trials, review)

    results = compute_results(review, m532.trials, joined)
    truths: dict[str, QueryTruth] = results["truths"]
    observations: list[QueryObservation] = results["observations"]
    predicate_observations = m532_predicate_observations(review, m532.trials)
    predicate_summary = summarize_predicates(predicate_observations)
    coverage = label_coverage(review, truths, m533.partitions, joined)
    sensitivity = label_sensitivity(review, m532.trials, joined)
    records = record_level_rows(review, truths, m532.trials, observations, m533.partitions)
    reference = (
        reconcile_reference(
            reference_path,
            expected_sha256=inputs.reference_zip_sha256,
            review=review,
            truths=truths,
            observations=observations,
            predicate_observations=predicate_observations,
            policy_summary=results["policy_summary"],
            comparisons=results["paired_comparisons"],
            predicate_summary=predicate_summary,
        )
        if reference_path is not None
        else {"status": "NOT_REQUESTED"}
    )
    selective = [
        row
        for row in results["paired_comparisons"]
        if row["source"] == M533_SOURCE and row["right_policy"] != "always_separate"
    ]
    findings = {
        "selective_policies_with_net_correctness_gain": sorted(
            row["right_policy"] for row in selective if row["net_correct_observation_change"] > 0
        ),
        "selective_policies_with_net_correctness_loss": sorted(
            row["right_policy"] for row in selective if row["net_correct_observation_change"] < 0
        ),
        "net_selective_policy_correctness_gain_observed": any(
            row["net_correct_observation_change"] > 0 for row in selective
        ),
        "demonstrated_semantic_correctness_advantage": False,
        "max_single_label_change_in_m532_batch_correct": max(
            abs(row["delta_m532_always_batch_correct"]) for row in sensitivity
        ),
        "max_single_label_change_in_m533_net_vs_batch": max(
            abs(value)
            for row in sensitivity
            for key, value in row.items()
            if key.startswith("delta_m533_") and key.endswith("_net_vs_batch")
        ),
    }
    provenance = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": SCHEMA_VERSION,
        "human_review_input": {
            "path": display_path(human_path),
            "sha256": review.sha256,
            "bytes": review.bytes,
            "pinned_sha256": inputs.human_review_sha256,
            "preserved_unchanged": True,
            "label_status": LABEL_STATUS,
            "judgment_column": JUDGMENT_COLUMN,
            "review_items_fingerprint": review.items_fingerprint,
            "matches_frozen_v3_items_fingerprint": True,
            "content_validated_against_trusted_source_text": True,
            "reviewer_id": None,
            "rationale": None,
            "timestamp_utc": None,
            "approval_events": [],
            "adjudication_records": [],
        },
        "frozen_v3_review_source": {
            "path": display_path(v3_path),
            "artifact_manifest_sha256": frozen.artifact_manifest_sha256,
            "blinded_sheet_sha256": frozen.sheet_sha256,
            "review_manifest_sha256": frozen.review_manifest_sha256,
            "items_fingerprint": frozen.items_fingerprint,
            "pending_adjudication_ledger_sha256": frozen.pending_ledger_sha256,
            "pending_adjudication_ledger_status": frozen.pending_ledger_status,
            "approved_gold_items": frozen.pending_ledger_approved_items,
        },
        "m532_evidence": {"path": display_path(session_path), **m532.provenance},
        "m533_evidence": {"path": display_path(m533_path), **m533.provenance},
        "reference_package": {
            key: reference.get(key)
            for key in (
                "reference_package",
                "reference_package_sha256",
                "reference_reproduction_script_sha256",
                "reference_script_executed",
                "reference_package_extracted_to_disk",
                "status",
            )
        },
        "provider_requests_made": 0,
        "provider_credentials_required": False,
        "historical_artifacts_modified": False,
    }
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": SCHEMA_VERSION,
        "classification": "EXPLORATORY_RETROSPECTIVE_DIAGNOSTIC_NOT_GOLD_EVALUATION",
        "label_status": LABEL_STATUS,
        "label_coverage": {
            key: coverage[key]
            for key in (
                "submitted_judgments",
                "judgment_counts",
                "unique_records",
                "query_truth_counts",
                "determinate_query_truth_records",
                "m533_coverage",
            )
        },
        "policy_summary": results["policy_summary"],
        "paired_comparisons": results["paired_comparisons"],
        "predicate_summary": predicate_summary,
        "findings": findings,
        "reference_reconciliation_status": reference["status"],
        "input_fingerprints": {
            "human_review_sha256": review.sha256,
            "review_items_fingerprint": review.items_fingerprint,
            "m532_durable_session_identity": m532.provenance["durable_authority_session_identity"],
            "m533_experiment_fingerprint": m533.provenance["experiment_fingerprint"],
            "m533_artifact_manifest_sha256": m533.provenance["artifact_manifest_sha256"],
            "v3_artifact_manifest_sha256": frozen.artifact_manifest_sha256,
        },
    }
    limitations = research_limitations(coverage)

    _write_csv(output_path / "per_record_query_results.csv", records)
    _write_csv(
        output_path / "query_observations.csv", [_query_observation_row(v) for v in observations]
    )
    _write_csv(
        output_path / "predicate_level_comparisons.csv",
        [_predicate_observation_row(v) for v in predicate_observations],
    )
    _write_json(output_path / "predicate_level_summary.json", predicate_summary)
    _write_csv(output_path / "policy_level_comparison.csv", results["policy_summary"])
    _write_csv(output_path / "paired_error_changes.csv", results["paired_comparisons"])
    _write_csv(output_path / "cost_correctness_summary.csv", cost_correctness_rows(results))
    _write_json(output_path / "label_coverage_report.json", coverage)
    _write_csv(output_path / "label_sensitivity.csv", sensitivity)
    _write_json(output_path / "reference_reconciliation.json", reference)
    _write_json(output_path / "input_provenance_manifest.json", provenance)
    _write_json(output_path / "results_summary.json", summary)
    _write_json(output_path / "research_limitations.json", limitations)
    (output_path / "REPRODUCTION.md").write_text(reproduction_document(provenance), "utf-8")
    (output_path / "M5.3.5_RETROSPECTIVE_RESEARCH_REPORT.md").write_text(
        research_report(summary, coverage, provenance, reference, sensitivity, limitations),
        "utf-8",
    )

    after = _protected_source_hashes(source_roots)
    if after != before:
        changed = sorted(
            key for key in set(before) | set(after) if before.get(key) != after.get(key)
        )
        raise RuntimeError(f"input or historical evidence changed during generation: {changed}")
    manifest = artifact_manifest(output_path, before)
    _write_json(output_path / "artifact_integrity_manifest.json", manifest)
    return {
        "status": "COMPLETE",
        "experiment_id": EXPERIMENT_ID,
        "label_status": LABEL_STATUS,
        "manifest_fingerprint": manifest["manifest_fingerprint"],
        "generated_artifacts": len(manifest["generated_artifact_sha256"]),
        "reference_reconciliation": reference["status"],
        "findings": findings,
    }


def cost_correctness_rows(results: Mapping[str, Any]) -> list[dict[str, Any]]:
    pairs = {(row["source"], row["right_policy"]): row for row in results["paired_comparisons"]}
    output: list[dict[str, Any]] = []
    for row in results["policy_summary"]:
        pair = pairs.get((row["source"], row["policy"]))
        output.append(
            {
                "source": row["source"],
                "policy": row["policy"],
                "label_status": LABEL_STATUS,
                "scored_records": row["scored_records"],
                "scored_dependent_observations": row["scored_dependent_observations"],
                "correct_observations": row["correct_observations"],
                "observation_match_rate": row["observation_match_rate"],
                "mean_physical_requests_scored": row["mean_physical_requests_scored"],
                "mean_token_priced_cost_usd_scored": row["mean_token_priced_cost_usd_scored"],
                "batch_errors_corrected": (
                    pair["left_errors_corrected_by_right"] if pair else None
                ),
                "new_errors_introduced": pair["new_errors_introduced_by_right"] if pair else None,
                "net_correct_change_vs_batch": (
                    pair["net_correct_observation_change"] if pair else None
                ),
                "cost_change_vs_batch_pct": pair["cost_change_pct"] if pair else None,
                "cost_basis": (
                    "executed historical token-priced cost"
                    if row["source"] == M532_SOURCE
                    else "token-priced replay of recorded M5.3.2 actions"
                ),
            }
        )
    return output


def research_limitations(coverage: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "label_status": LABEL_STATUS,
        "limitations": [
            "These are unadjudicated human labels from a single submitted sheet with no "
            "reviewer identity, rationale, timestamp, second review, or approval event.",
            "The 16 records were diagnostically selected (disagreement, instability, and a "
            "small control sample); they do not represent production traffic.",
            "Three repeated executions of one record are dependent observations, not three "
            "independent records; the record is the independent unit.",
            f"Only {coverage['determinate_query_truth_records']} of "
            f"{coverage['unique_records']} records have determinate query truth; unresolved "
            "records are excluded from binary match-rate denominators.",
            f"M5.3.3 policy replays cover {coverage['m533_coverage']['covered_records']} "
            "reviewed records, of which "
            f"{coverage['m533_coverage']['covered_records_with_determinate_truth']} are scorable.",
            "M5.3.3 policies are counterfactual replays of recorded M5.3.2 actions, not new "
            "executions; selective-policy costs are token-priced replay estimates.",
            "No policy shows a demonstrated semantic-correctness advantage in the scored subset.",
            "The findings cannot establish population-level superiority or equivalence.",
            "Adjudication could materially change the observed results (see "
            "label_sensitivity.csv).",
        ],
        "not_supported": [
            "approved-gold accuracy",
            "statistically established superiority, inferiority, or equivalence",
            "population error rates or production cost-quality claims",
            "any prospective M5.3.4 result",
        ],
    }


def artifact_manifest(output: Path, sources: Mapping[str, str]) -> dict[str, Any]:
    generated = {
        path.relative_to(output).as_posix(): file_hash(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "artifact_integrity_manifest.json"
    }
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": "m5.3.5-artifact-integrity-v1",
        "label_status": LABEL_STATUS,
        "source_artifact_sha256": dict(sorted(sources.items())),
        "implementation_sha256": {
            path.as_posix(): file_hash(ROOT / path) for path in IMPLEMENTATION_PATHS
        },
        "generated_artifact_sha256": generated,
        "provider_requests_made": 0,
        "human_approvals_fabricated": 0,
        "historical_sources_unchanged": True,
    }
    payload["manifest_fingerprint"] = canonical_hash(payload)
    return payload


def verify_artifacts(output: Path | str = DEFAULT_OUTPUT) -> dict[str, Any]:
    """Check generated outputs and their recorded sources without regenerating."""

    output_path = resolve_repo_path(output)
    manifest = json.loads((output_path / "artifact_integrity_manifest.json").read_text("utf-8"))
    payload = dict(manifest)
    fingerprint = payload.pop("manifest_fingerprint")
    generated_mismatches = sorted(
        relative
        for relative, expected in manifest["generated_artifact_sha256"].items()
        if not (output_path / relative).is_file() or file_hash(output_path / relative) != expected
    )
    present = {
        path.relative_to(output_path).as_posix()
        for path in output_path.rglob("*")
        if path.is_file() and path.name != "artifact_integrity_manifest.json"
    }
    unexpected = sorted(present - set(manifest["generated_artifact_sha256"]))
    source_mismatches = sorted(
        label
        for label, expected in manifest["source_artifact_sha256"].items()
        if not resolve_repo_path(label).is_file() or file_hash(resolve_repo_path(label)) != expected
    )
    fingerprint_valid = canonical_hash(payload) == fingerprint
    passed = (
        not generated_mismatches and not unexpected and not source_mismatches and fingerprint_valid
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "generated_artifact_mismatches": generated_mismatches,
        "unexpected_files": unexpected,
        "source_artifact_mismatches": source_mismatches,
        "manifest_fingerprint_valid": fingerprint_valid,
        "manifest_fingerprint": fingerprint,
    }


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def reproduction_document(provenance: Mapping[str, Any]) -> str:
    human = provenance["human_review_input"]
    return "\n".join(
        [
            "# M5.3.5 retrospective diagnostic: reproduction",
            "",
            "Offline only. No provider credentials, network access, or paid inference are used.",
            "",
            "## Regenerate",
            "",
            "```bash",
            "uv run python experiments/milestone_5_3_5/run_retrospective.py",
            "```",
            "",
            "Every input and output path is repository-relative and can be overridden:",
            "",
            "```bash",
            "uv run python experiments/milestone_5_3_5/run_retrospective.py \\",
            f"  --human-review {human['path']} \\",
            f"  --v3-output {provenance['frozen_v3_review_source']['path']} \\",
            f"  --m532-session {provenance['m532_evidence']['path']} \\",
            f"  --m533-output {provenance['m533_evidence']['path']} \\",
            f"  --output {DEFAULT_OUTPUT.as_posix()}",
            "```",
            "",
            "## Verify without regenerating",
            "",
            "```bash",
            "uv run python experiments/milestone_5_3_5/run_retrospective.py --verify-only",
            "```",
            "",
            "## Required local inputs",
            "",
            f"- `{human['path']}`: the reviewer's sheet as submitted (SHA-256 "
            f"`{human['sha256']}`). The runner refuses any other bytes unless "
            "`--human-review-sha256` is supplied explicitly.",
            "- `results/milestone_5_3_4/offline_preparation_v3/`: the frozen v3 review items.",
            "- `results/milestone_5_3_2/repeatability_session_01/`: the durable M5.3.2 session. "
            "It is excluded from git by `.gitignore`, so it must be present locally.",
            "- `results/milestone_5_3_3/offline_analysis_v2/`: frozen M5.3.3 corrected-v2 results.",
            "- Local dataset source text under `data/` (used to check reviewer-visible content).",
            "",
            "Reruns with the same inputs and implementation produce byte-identical artifacts; "
            "`artifact_integrity_manifest.json` records every hash.",
            "",
        ]
    )


def research_report(
    summary: Mapping[str, Any],
    coverage: Mapping[str, Any],
    provenance: Mapping[str, Any],
    reference: Mapping[str, Any],
    sensitivity: Sequence[Mapping[str, Any]],
    limitations: Mapping[str, Any],
) -> str:
    policies = {(row["source"], row["policy"]): row for row in summary["policy_summary"]}
    pairs = {(row["source"], row["right_policy"]): row for row in summary["paired_comparisons"]}
    predicate = summary["predicate_summary"]
    counts = coverage["judgment_counts"]
    truth = coverage["query_truth_counts"]
    m533_cov = coverage["m533_coverage"]
    lines: list[str] = []
    add = lines.append
    add("# M5.3.5: exploratory retrospective evaluation with unadjudicated human labels")
    add("")
    add(
        f"**Label status: `{LABEL_STATUS}`.** This is an exploratory, retrospective diagnostic. "
        "It is not an approved human-gold evaluation, not confirmatory, and not an accuracy "
        "improvement claim."
    )
    add("")
    add("## Inputs and integrity")
    add("")
    human = provenance["human_review_input"]
    m532 = provenance["m532_evidence"]
    m533 = provenance["m533_evidence"]
    add(
        f"- Human review sheet: `{human['path']}`, SHA-256 `{human['sha256']}`, kept unchanged. "
        f"All {coverage['submitted_judgments']} review identities and reviewer-visible fields "
        "match the frozen v3 sheet. The item fingerprint matches the frozen v3 manifest, and "
        "each item's content was checked against trusted source text. No reviewer ID, "
        "rationale, timestamp, approval, or adjudication was supplied or created."
    )
    add(
        f"- M5.3.2: durable session checked through `verify_replay_source_session` "
        f"({m532['session_artifact_integrity']['matched']}/"
        f"{m532['session_artifact_integrity']['expected']} session artifacts match their "
        f"manifest; {m532['physical_requests']} recorded requests). The replay loader agrees "
        "with the durable authority on every trial."
    )
    add(
        f"- M5.3.3: corrected-v2 results "
        f"({m533['generated_artifact_integrity']['matched']}/"
        f"{m533['generated_artifact_integrity']['expected']} artifacts match their manifest). "
        f"A native re-run of the frozen replay reproduces all {m533['native_replay_rows']} "
        "primary trial rows exactly. Baseline rows match the M5.3.2 observations."
    )
    add(
        f"- The frozen v3 adjudication ledger is still "
        f"`{provenance['frozen_v3_review_source']['pending_adjudication_ledger_status']}` with "
        f"{provenance['frozen_v3_review_source']['approved_gold_items']} approved items. "
        "These judgments were not added to it."
    )
    add(
        f"- Reference package reconciliation: **{reference['status']}** "
        f"({reference.get('comparisons', 0)} comparisons, "
        f"{len(reference.get('discrepancies', []))} discrepancies). The reference script was "
        "read but not executed."
    )
    add("- Provider requests made: 0.")
    add("")
    add("## Human judgments and query truth")
    add("")
    add("| Judgment | Count |")
    add("|---|---:|")
    for key in sorted(counts):
        add(f"| {key} | {counts[key]} |")
    add(f"| **Total** | **{coverage['submitted_judgments']}** |")
    add("")
    add(
        f"Query truth uses the frozen three-valued AND rule: any FALSE makes the query FALSE, "
        f"TRUE needs every predicate TRUE, and anything else is UNRESOLVED. Across "
        f"{coverage['unique_records']} records this gives "
        + ", ".join(f"{truth.get(k, 0)} {k}" for k in ("TRUE", "FALSE", "UNRESOLVED"))
        + f" ({coverage['determinate_query_truth_records']} determinate). Unresolved records "
        "are left out of match-rate denominators and counted in the coverage report. "
        "Records that are FALSE despite a non-binary co-predicate, because FALSE dominates: "
        f"{len(coverage['false_dominant_records_with_non_binary_co_predicates'])}."
    )
    add("")
    add("## A. M5.3.2 executed batch versus separate")
    add("")
    add(
        "| Policy | Matches / scored observations | Records scored | Record-clustered rate | "
        "Mean requests | Mean cost / trial (USD) |"
    )
    add("|---|---:|---:|---:|---:|---:|")
    for policy in M532_POLICIES:
        row = policies[(M532_SOURCE, policy)]
        add(
            f"| {policy} | {row['correct_observations']}/"
            f"{row['scored_dependent_observations']} ({_pct(row['observation_match_rate'])}) | "
            f"{row['scored_records']} | {_pct(row['record_clustered_match_rate'])} | "
            f"{row['mean_physical_requests_scored']:.3f} | "
            f"{row['mean_token_priced_cost_usd_scored']:.9f} |"
        )
    pair = pairs[(M532_SOURCE, "always_separate")]
    add("")
    add(
        f"On the same {pair['paired_dependent_observations']} record–repetition observations: "
        f"{pair['both_correct']} both correct, {pair['left_only_correct']} batch-only correct, "
        f"{pair['right_only_correct']} separate-only correct, {pair['both_incorrect']} both "
        f"incorrect. Net change for separate: {pair['net_correct_observation_change']:+d}."
    )
    batch_pred = predicate["by_operator"]["batch"]
    sep_pred = predicate["by_operator"]["separate"]
    paired_pred = predicate["paired_operator_comparison"]
    add("")
    add(
        f"Predicate level: {batch_pred['binary_scorable_review_items']} of "
        f"{batch_pred['review_items']} review items have binary labels. Batch matches "
        f"{batch_pred['matches']}/{batch_pred['scored_dependent_observations']} "
        f"({_pct(batch_pred['match_rate'])}) and separate matches {sep_pred['matches']}/"
        f"{sep_pred['scored_dependent_observations']} ({_pct(sep_pred['match_rate'])}). "
        f"Paired: {paired_pred['both_correct']} both correct, "
        f"{paired_pred['batch_only_correct']} batch-only, "
        f"{paired_pred['separate_only_correct']} separate-only, "
        f"{paired_pred['both_incorrect']} both incorrect."
    )
    add("")
    add("## B. M5.3.3 policy replays on the overlapping records")
    add("")
    add(
        f"M5.3.3 covers {m533_cov['covered_records']} of the {coverage['unique_records']} "
        f"reviewed records, and {m533_cov['covered_records_with_determinate_truth']} of those "
        "have determinate query truth. The other reviewed records are in the M5.3.3 "
        "development partition, which was used to fit the stability profile and has no "
        "replay rows. Costs are token-priced replays of recorded actions."
    )
    add("")
    add(
        "| Policy | Matches / scored | Mean requests | Mean cost / trial (USD) | "
        "Batch errors corrected | New errors introduced | Net vs batch | Cost vs batch |"
    )
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for policy in M533_POLICIES:
        row = policies[(M533_SOURCE, policy)]
        pair = pairs.get((M533_SOURCE, policy))
        add(
            f"| {policy} | {row['correct_observations']}/"
            f"{row['scored_dependent_observations']} ({_pct(row['observation_match_rate'])}) | "
            f"{row['mean_physical_requests_scored']:.3f} | "
            f"{row['mean_token_priced_cost_usd_scored']:.9f} | "
            + (
                f"{pair['left_errors_corrected_by_right']} | "
                f"{pair['new_errors_introduced_by_right']} | "
                f"{pair['net_correct_observation_change']:+d} | {pair['cost_change_pct']:+.1f}% |"
                if pair
                else "(baseline) | | | |"
            )
        )
    findings = summary["findings"]
    add("")
    gain = findings["selective_policies_with_net_correctness_gain"]
    loss = findings["selective_policies_with_net_correctness_loss"]
    add(
        f"Observed: selective policies with a net correctness gain over always_batch: "
        f"{', '.join(gain) if gain else 'none'}. Policies with a net loss: "
        f"{', '.join(loss) if loss else 'none'}. **No policy shows a demonstrated "
        "semantic-correctness advantage in this scored subset.**"
    )
    add("")
    add("## C. Sensitivity to single-label adjudication")
    add("")
    max_batch = findings["max_single_label_change_in_m532_batch_correct"]
    max_net = findings["max_single_label_change_in_m533_net_vs_batch"]
    add(
        "`label_sensitivity.csv` changes one submitted label at a time and recomputes the "
        "headline counts. These scenarios are not label corrections. A single change moves "
        f"M5.3.2 batch matches by up to {max_batch} observations and the net M5.3.3 change "
        f"versus batch by up to {max_net}."
    )
    top = sorted(
        sensitivity,
        key=lambda row: (
            -abs(row["delta_m532_always_batch_correct"]),
            row["review_item_id"],
            row["scenario_judgment"],
        ),
    )[:5]
    add("")
    add(
        "| Record | Predicate | Submitted → scenario | Query truth | Δ batch matches "
        "(M5.3.2) | Δ separate matches (M5.3.2) |"
    )
    add("|---|---|---|---|---:|---:|")
    for row in top:
        add(
            f"| `{row['record_id']}` | {row['predicate_id']} | {row['submitted_judgment']} → "
            f"{row['scenario_judgment']} | {row['submitted_query_truth']} → "
            f"{row['scenario_query_truth']} | {row['delta_m532_always_batch_correct']:+d} | "
            f"{row['delta_m532_always_separate_correct']:+d} |"
        )
    add("")
    add("## D. Interpretation")
    add("")
    add(
        "- These are **unadjudicated human labels** (`HUMAN_REVIEWED_UNADJUDICATED`). They are "
        "not in the approved gold ledger."
    )
    add("- The sample was **diagnostically selected**, not drawn at random.")
    add(
        "- **Three repeated executions of one record are not three independent records.** "
        "Results are reported per record and per dependent observation."
    )
    add(
        "- **No policy shows a demonstrated semantic-correctness advantage** in the present "
        "scored subset."
    )
    add("- These findings **cannot establish population-level superiority or equivalence**.")
    add("- **Adjudication could materially change the observed results** (section C).")
    add("")
    add("## E. Limitations")
    add("")
    for item in limitations["limitations"]:
        add(f"- {item}")
    add("")
    add("## F. Remaining human-adjudication tasks")
    add("")
    add(
        f"1. Adjudicate the {coverage['non_binary_review_items']} non-binary items, which "
        f"currently leave {coverage['unresolved_query_truth_records']} records unresolved."
    )
    add(
        "2. Get an independent second blind review, starting with the high-leverage items in "
        "section C."
    )
    add(
        "3. Import submissions through the frozen v3 protocol, with real reviewer IDs, "
        "timestamps, and rationales, and freeze an approved ledger."
    )
    add(
        "4. Re-run the official trusted evaluator (`evaluate_trusted_research`) on the approved "
        "ledger, then compare it with this diagnostic."
    )
    add("")
    add(
        "All tables are restricted research-side material because they reveal model outputs. "
        "Do not share them with a reviewer who is still blinded."
    )
    add("")
    return "\n".join(lines)
