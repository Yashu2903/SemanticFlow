"""M5.4 reconstruction of historical exposure registries and record-level independence.

M5.3.4 left every prospective record ``INDEPENDENCE_UNKNOWN`` because its registries covered
only part of the project (M5.1 and M5.2.3 provider sessions, a few named manifests), and the
prompt-development and manual-inspection registries were absent. This module rebuilds what
the repository can actually show:

* **Reference registry**: every stable record ID that appears in any repository text file or
  archive member (results, docs, configs, experiments, source, tests, labels, root audit
  archives), classified by the documented role of the file that mentions it.
* **Snapshot registry**: membership and partition of every prepared dataset snapshot, with the
  documented role of each partition.
* **Quotation registry**: verbatim (normalized) record text quoted in documentation, prompts,
  configuration, code, or tests, which is how manual inspection and prompt-development examples
  leave traces even without IDs.

A record is called independent only on positive evidence: it is outside every snapshot, never
referenced, never quoted, and the scan completed without unreadable sources. Absence from an
incomplete registry is not treated as independence. Project-process independence is reported
separately from unknown exposure in the model's pretraining data (all three datasets are
public).
"""

from __future__ import annotations

import csv
import io
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from semanticflow.dataset.generalization import normalize_text
from semanticflow.optimizer.m531_protocol import canonical_hash, file_hash
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m534_protocol import RECORD_ID_PATTERN

SCHEMA_VERSION = "m5.4-independence-audit-v1"
SCAN_ROOTS = ("results", "docs", "configs", "experiments", "src", "tests", "data/labels")
TEXT_SUFFIXES = frozenset({".csv", ".json", ".jsonl", ".md", ".txt", ".py", ".yaml", ".yml"})
ARCHIVE_SUFFIXES = frozenset({".zip", ".xlsx"})
QUOTE_SUFFIXES = frozenset({".md", ".py", ".yaml", ".yml", ".txt"})
QUOTE_ROOTS = ("docs", "configs", "src", "tests", "experiments", "results")
QUOTE_WINDOW_WORDS = 12
MIN_QUOTE_CHARACTERS = 20  # equals the sampler's minimum text length
# M5.4's own outputs and code would otherwise "find" the holdout they define.
SELF_PATHS = (
    "results/milestone_5_4",
    "docs/milestone_5_4",
    "data/prospective_m5_4",
    "experiments/milestone_5_4",
    "src/semanticflow/optimizer/m54_",
    "tests/unit/test_m54_",
    "tests/integration/test_m54_",
    # M5.4.1 corrections (code, tests, runner); checked separately for holdout contamination.
    "src/semanticflow/optimizer/m541_",
    "tests/unit/test_m541_",
    "tests/integration/test_m541_",
)
PRETRAINING_EXPOSURE = "UNKNOWN_PUBLIC_DATASET_POSSIBLY_IN_MODEL_PRETRAINING"


class Exposure:
    CONFIRMED_DEVELOPMENT = "CONFIRMED_DEVELOPMENT_EXPOSURE"
    CONFIRMED_EVALUATION = "CONFIRMED_EVALUATION_EXPOSURE"
    VERIFIED_ABSENT = "VERIFIED_ABSENT_FROM_DOCUMENTED_EXPOSURE"
    UNKNOWN = "UNKNOWN_EXPOSURE"
    INVALID = "INVALID_OR_MISSING_SOURCE_PROVENANCE"


class Qualification:
    QUALIFIED = "QUALIFIED_FOR_INDEPENDENT_EVALUATION"
    DIAGNOSTIC_ONLY = "DIAGNOSTIC_ONLY"
    CONFIRMED_EXPOSED = "CONFIRMED_EXPOSED"
    UNQUALIFIED = "UNQUALIFIED_INCOMPLETE_EVIDENCE"
    INVALID = "INVALID"


# Ordered (path prefix, role, exposure kind). First match wins. Kinds:
# development / evaluation are exposure; planning is a reference without outcomes.
PATH_ROLES: tuple[tuple[str, str, str], ...] = (
    ("results/milestone_5_1/stage_d", "m5.1_stage_d_held_out_execution", "evaluation"),
    ("results/milestone_5_3_5", "human_label_retrospective_evaluation", "evaluation"),
    ("results/milestone_5_3_6", "human_label_retrospective_evaluation", "evaluation"),
    ("experiments/milestone_5_3_5", "human_label_retrospective_evaluation", "evaluation"),
    ("experiments/milestone_5_3_6", "human_label_retrospective_evaluation", "evaluation"),
    ("data/labels", "human_labels", "evaluation"),
    (
        "results/milestone_5_3_4/offline_preparation_v1/historical_human_review",
        "historical_human_review_sheet",
        "evaluation",
    ),
    (
        "results/milestone_5_3_4/offline_preparation_v2/historical_human_review",
        "historical_human_review_sheet",
        "evaluation",
    ),
    (
        "results/milestone_5_3_4/offline_preparation_v3/historical_human_review",
        "historical_human_review_sheet",
        "evaluation",
    ),
    ("results/milestone_5_3_4", "m5.3.4_prospective_planning_without_outcomes", "planning"),
    (
        "results/milestone_5_3_2/offline_analysis/independent_candidate_selection_manifest.csv",
        "m5.3.2_targeted_design_selection_without_outcomes",
        "planning",
    ),
    # Frozen but never executed: no targeted-validation session exists under milestone_5_3_2.
    (
        "results/milestone_5_3_2/offline_analysis/frozen_targeted_validation",
        "m5.3.2_unexecuted_targeted_validation_plan",
        "planning",
    ),
    ("m534_", "m5.3.4_audit_archive_without_outcomes", "planning"),
    ("docs", "documentation_or_manual_inspection", "development"),
    ("configs", "prompt_or_configuration_development", "development"),
    ("src", "code_development", "development"),
    ("tests", "test_fixture_development", "development"),
    ("experiments", "experiment_code_and_inputs", "development"),
    ("results", "historical_execution_or_offline_analysis", "development"),
)

# Documented roles of prepared snapshot partitions.
SNAPSHOT_PARTITION_ROLES: dict[tuple[str, str], tuple[str, str]] = {
    ("data/milestone_4_6", "*"): ("m4.6_generalization_study_snapshot", "development"),
    ("data/milestone_5", "development"): ("m5_stage_a_development", "development"),
    ("data/milestone_5", "pilot"): ("m5_stage_b_pilot_execution", "development"),
    ("data/milestone_5", "selection"): ("m5_stage_c_plan_selection", "development"),
    ("data/milestone_5", "evaluation"): (
        "m5_reserved_evaluation_later_m5.3_working_pool",
        "working_pool",
    ),
    ("data/milestone_5_1", "development"): ("m5.1_development", "development"),
    ("data/milestone_5_1", "pilot"): ("m5.1_pilot", "development"),
    ("data/milestone_5_1", "selection"): ("m5.1_selection_stage", "development"),
    ("data/milestone_5_1", "evaluation"): ("m5.1_stage_d_held_out", "evaluation"),
}
ROLE_EVIDENCE = {
    "data/milestone_5": (
        "docs/milestone_5_experimental_protocol.md: Stage A development, Stage B pilot "
        "execution, Stage C plan freeze from pilot and selection evidence; Stage D over the "
        "evaluation partition was never executed for this snapshot"
    ),
    "data/milestone_5_1": (
        "docs/milestone_5_1_selection_stage_protocol.md and stage_d_protocol.md: development "
        "and pilot for implementation, selection to freeze plans, evaluation for Stage D "
        "(executed: results/milestone_5_1/stage_d_live_v3)"
    ),
    "data/milestone_4_6": "docs/milestone_4_6_research_report.md: generalization study data",
}


def _is_self(relative: str) -> bool:
    return any(relative.startswith(prefix) for prefix in SELF_PATHS)


def _role(relative: str) -> tuple[str, str]:
    for prefix, role, kind in PATH_ROLES:
        if relative.startswith(prefix):
            return role, kind
    return "unclassified_repository_file", "development"


@dataclass
class ExposureRegistry:
    references: dict[str, set[tuple[str, str]]] = field(default_factory=lambda: defaultdict(set))
    file_reports: list[dict[str, Any]] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    quote_corpus: str = ""
    quote_sources: dict[str, str] = field(default_factory=dict)
    snapshot_membership: dict[str, tuple[str, str]] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return not self.unreadable

    def kinds(self, record_id: str) -> set[str]:
        return {kind for _, kind in self.references.get(record_id, set())}

    def roles(self, record_id: str) -> set[str]:
        return {role for role, _ in self.references.get(record_id, set())}

    def quoted(self, text: str) -> bool | None:
        """True if a distinctive window of the normalized text appears in the corpus."""

        normalized = normalize_text(text)
        if len(normalized) < MIN_QUOTE_CHARACTERS:
            return None
        words = normalized.split()
        window = " ".join(words[:QUOTE_WINDOW_WORDS])
        return f" {window} " in self.quote_corpus


def _scan_text(relative: str, data: str, registry: ExposureRegistry, *, container: str) -> int:
    role, kind = _role(relative)
    found = set(RECORD_ID_PATTERN.findall(data))
    for record_id in found:
        registry.references[record_id].add((role, kind))
    if found or container != "file":
        registry.file_reports.append(
            {
                "path": relative,
                "container": container,
                "role": role,
                "exposure_kind": kind,
                "record_ids": len(found),
            }
        )
    return len(found)


def _iter_candidate_files(roots: Iterable[str]) -> Iterable[Path]:
    for root in roots:
        base = ROOT / root
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                yield path
    for path in sorted(ROOT.glob("*.zip")):
        yield path


def build_exposure_registry(
    roots: Sequence[str] = SCAN_ROOTS,
    snapshot_rows: Mapping[str, tuple[str, str]] | None = None,
) -> ExposureRegistry:
    registry = ExposureRegistry()
    files = 0
    quote_parts: list[str] = []
    for path in _iter_candidate_files(roots):
        relative = path.relative_to(ROOT).as_posix()
        if _is_self(relative):
            continue
        suffix = path.suffix.lower()
        if suffix in TEXT_SUFFIXES:
            files += 1
            try:
                data = path.read_text("utf-8")
            except (OSError, UnicodeDecodeError):
                registry.unreadable.append(relative)
                continue
            _scan_text(relative, data, registry, container="file")
            if suffix in QUOTE_SUFFIXES and relative.split("/", 1)[0] in QUOTE_ROOTS:
                if relative.startswith("results") and suffix != ".md":
                    continue
                quote_parts.append(normalize_text(data))
                registry.quote_sources[relative] = file_hash(path)
        elif suffix in ARCHIVE_SUFFIXES:
            files += 1
            try:
                with zipfile.ZipFile(path) as archive:
                    for member in archive.namelist():
                        if member.endswith("/"):
                            continue
                        raw = archive.read(member)
                        text = raw.decode("utf-8", errors="ignore")
                        _scan_text(relative, text, registry, container=f"archive:{member}")
            except (zipfile.BadZipFile, OSError):
                registry.unreadable.append(relative)
    registry.quote_corpus = " " + " ".join(quote_parts) + " "
    registry.snapshot_membership = dict(snapshot_rows or {})
    registry.file_reports.append({"files_scanned": files})
    return registry


def registry_summary(registry: ExposureRegistry) -> dict[str, Any]:
    by_role: Counter[str] = Counter()
    by_kind: Counter[str] = Counter()
    for values in registry.references.values():
        for role, kind in values:
            by_role[role] += 1
            by_kind[kind] += 1
    scanned = next(
        (report["files_scanned"] for report in registry.file_reports if "files_scanned" in report),
        0,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "scan_roots": list(SCAN_ROOTS) + ["<repository root>/*.zip"],
        "excluded_self_paths": list(SELF_PATHS),
        "files_scanned": scanned,
        "files_with_record_references": sum(
            1 for report in registry.file_reports if report.get("record_ids")
        ),
        "unreadable_sources": registry.unreadable,
        "scan_complete": registry.complete,
        "distinct_referenced_record_ids": len(registry.references),
        "record_references_by_role": dict(sorted(by_role.items())),
        "record_references_by_exposure_kind": dict(sorted(by_kind.items())),
        "path_role_rules": [
            {"prefix": prefix, "role": role, "exposure_kind": kind}
            for prefix, role, kind in PATH_ROLES
        ],
        "snapshot_partition_roles": [
            {"snapshot": snapshot, "partition": partition, "role": role, "exposure_kind": kind}
            for (snapshot, partition), (role, kind) in sorted(SNAPSHOT_PARTITION_ROLES.items())
        ],
        "snapshot_role_evidence": ROLE_EVIDENCE,
        "quotation_corpus_files": len(registry.quote_sources),
        "quotation_corpus_fingerprint": canonical_hash(sorted(registry.quote_sources.items())),
        "quotation_rule": (
            f"first {QUOTE_WINDOW_WORDS} normalized words of the record (records shorter than "
            f"{MIN_QUOTE_CHARACTERS} normalized characters cannot be checked) appearing verbatim "
            "in documentation, prompts, configuration, code, tests, or result reports"
        ),
        "registries_reconstructed": {
            "historical_provider_execution": "results/** sessions and analyses (all milestones)",
            "offline_optimizer_development": "results/** analysis files and src/** code",
            "prompt_development_examples": "configs/**, src/**, docs/** IDs and verbatim quotes",
            "manual_inspection": "docs/** and results/**/*.md IDs and verbatim quotes",
            "human_review": "results/milestone_5_3_5-6, M5.3.4 historical review sheets, labels",
            "design_selection_without_outcomes": "M5.3.2 targeted design and M5.3.4 planning",
        },
        "remaining_unobservable_exposure": [
            "Undocumented manual browsing of raw source files or snapshots (no inspection log "
            "was ever kept); it leaves no repository trace.",
            "Exposure of these public datasets in the model's pretraining data.",
        ],
    }


@dataclass(frozen=True)
class RecordAssessment:
    record_id: str
    exposure: str
    qualification: str
    reasons: tuple[str, ...]
    reference_roles: tuple[str, ...]
    snapshot: str | None
    snapshot_partition: str | None
    quoted_in_repository: bool | None
    provenance_valid: bool

    def row(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "exposure_category": self.exposure,
            "qualification": self.qualification,
            "reasons": "|".join(self.reasons),
            "reference_roles": "|".join(self.reference_roles),
            "snapshot": self.snapshot or "",
            "snapshot_partition": self.snapshot_partition or "",
            "quoted_in_repository": ""
            if self.quoted_in_repository is None
            else (self.quoted_in_repository),
            "provenance_valid": self.provenance_valid,
            "project_process_independence": (
                "ESTABLISHED" if self.exposure == Exposure.VERIFIED_ABSENT else "NOT_ESTABLISHED"
            ),
            "pretraining_exposure": PRETRAINING_EXPOSURE,
        }


def assess_record(
    record_id: str,
    text: str | None,
    registry: ExposureRegistry,
    *,
    provenance_valid: bool,
    diagnostic_by_design: bool = False,
) -> RecordAssessment:
    reasons: list[str] = []
    snapshot = registry.snapshot_membership.get(record_id)
    kinds = registry.kinds(record_id)
    roles = registry.roles(record_id)
    quoted = registry.quoted(text) if text is not None else None
    snapshot_kind = None
    if snapshot is not None:
        key = (
            (snapshot[0], snapshot[1])
            if (snapshot[0], snapshot[1]) in (SNAPSHOT_PARTITION_ROLES)
            else (snapshot[0], "*")
        )
        role, snapshot_kind = SNAPSHOT_PARTITION_ROLES.get(key, ("unknown_snapshot", "unknown"))
        reasons.append(f"snapshot:{snapshot[0]}:{snapshot[1]}:{role}")
    for role in sorted(roles):
        reasons.append(f"referenced_by:{role}")
    if quoted:
        reasons.append("text_quoted_in_repository")
    if not provenance_valid:
        exposure, qualification = Exposure.INVALID, Qualification.INVALID
        reasons.append("source_provenance_not_verified")
    elif "development" in kinds or snapshot_kind == "development" or quoted:
        exposure, qualification = Exposure.CONFIRMED_DEVELOPMENT, Qualification.CONFIRMED_EXPOSED
    elif "evaluation" in kinds or snapshot_kind == "evaluation":
        exposure, qualification = Exposure.CONFIRMED_EVALUATION, Qualification.CONFIRMED_EXPOSED
    elif snapshot is not None:
        exposure, qualification = Exposure.UNKNOWN, Qualification.DIAGNOSTIC_ONLY
        reasons.append(
            "member of a project working snapshot without an inspection log; documented "
            "absence is not evidence of independence"
        )
    elif not registry.complete or quoted is None:
        exposure, qualification = Exposure.UNKNOWN, Qualification.UNQUALIFIED
        reasons.append(
            "exposure scan incomplete" if not registry.complete else "text too short to check"
        )
    else:
        exposure = Exposure.VERIFIED_ABSENT
        qualification = (
            Qualification.DIAGNOSTIC_ONLY if diagnostic_by_design else Qualification.QUALIFIED
        )
        if diagnostic_by_design:
            reasons.append("selected by lexical enrichment; diagnostic by design")
    return RecordAssessment(
        record_id=record_id,
        exposure=exposure,
        qualification=qualification,
        reasons=tuple(reasons),
        reference_roles=tuple(sorted(roles)),
        snapshot=snapshot[0] if snapshot else None,
        snapshot_partition=snapshot[1] if snapshot else None,
        quoted_in_repository=quoted,
        provenance_valid=provenance_valid,
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(path.read_text("utf-8"), newline="")))


def summarize_assessments(assessments: Sequence[RecordAssessment]) -> dict[str, Any]:
    return {
        "records": len(assessments),
        "exposure_counts": dict(sorted(Counter(a.exposure for a in assessments).items())),
        "qualification_counts": dict(sorted(Counter(a.qualification for a in assessments).items())),
        "independently_qualified": sum(
            a.qualification == Qualification.QUALIFIED for a in assessments
        ),
    }
