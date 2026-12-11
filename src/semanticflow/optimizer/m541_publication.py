"""Transaction-safe staged generation and publication of versioned research artifacts.

Protocol (``staged-verify-publish-v1``):

1. Orphaned staging directories left by an earlier crash are moved to ``.quarantine/`` and
   reported; they are never published or deleted silently.
2. Everything is prepared in memory, then written to a fresh staging directory next to the
   final location (same filesystem). Any external snapshot is written to its own staging
   file next to its final path. Nothing published is touched while staging.
3. Before publication: source hashes are recomputed and must be unchanged, implementation
   hashes must equal those recorded at the start, the staged external snapshot is read back
   and verified, every staged artifact hash is recomputed and checked against the integrity
   manifest, and the manifest fingerprint is verified.
4. The external snapshot is published first at its immutable path (no replacement: an
   existing identical file is kept, a different one is refused), then re-verified at its
   final path. Only then is the staged result directory renamed to its final, versioned
   name (an atomic rename on one filesystem; an existing different directory is refused).
5. On any failure, this run's staging artifacts are removed and the error names the stage.
   Previously published artifacts are never modified.

A crash between steps 4 and 5 leaves a published snapshot without a result directory: it is
immutable and complete, and a later run reuses it if identical. A result directory without a
valid manifest, or whose pinned external snapshot is missing, is reported ``INCOMPLETE`` by
``verify_published``, never accepted.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PUBLICATION_PROTOCOL = "staged-verify-publish-v1"
STAGING_DIRECTORY = ".staging"
QUARANTINE_DIRECTORY = ".quarantine"
MANIFEST_NAME = "artifact_integrity_manifest.json"
STAGES = (
    "source_loading",
    "sampling",
    "duplicate_validation",
    "statistical_analysis",
    "parquet_generation",
    "artifact_generation",
    "integrity_verification",
    "external_snapshot_publication",
    "results_publication",
)

# Test seam: a callable invoked with each stage name; it may raise to inject a failure.
FAULT_HOOK: Callable[[str], None] | None = None
_STATE: dict[str, str] = {"stage": "source_loading"}


class GenerationFailure(RuntimeError):
    """Generation failed at a named stage; published artifacts were left unchanged."""

    def __init__(self, stage: str, cause: BaseException) -> None:
        super().__init__(f"generation failed during {stage}: {type(cause).__name__}: {cause}")
        self.stage = stage
        self.cause = cause


def checkpoint(stage: str) -> None:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage}")
    _STATE["stage"] = stage
    if FAULT_HOOK is not None:
        FAULT_HOOK(stage)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_fingerprint(value: Any) -> str:
    """Identical to ``m531_protocol.canonical_hash`` for JSON-native values."""

    return sha256_bytes(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
        ).encode("utf-8")
    )


def json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n"
    ).encode("utf-8")


def csv_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    if not rows:
        raise ValueError("refusing to write an empty CSV")
    columns: list[str] = []
    for row in rows:
        columns.extend(key for key in row if key not in columns)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


# ---------------------------------------------------------------------------
# Staging, quarantine, publication primitives
# ---------------------------------------------------------------------------


def _staging_path(final: Path) -> Path:
    staging = final.parent / STAGING_DIRECTORY
    staging.mkdir(parents=True, exist_ok=True)
    return staging / f"{final.name}.{os.getpid()}-{uuid.uuid4().hex[:12]}"


def quarantine_orphans(final: Path) -> list[str]:
    """Move leftover staging entries for ``final`` into ``.quarantine`` (never publish)."""

    staging = final.parent / STAGING_DIRECTORY
    if not staging.is_dir():
        return []
    moved = []
    for entry in sorted(staging.iterdir()):
        if not entry.name.startswith(final.name + "."):
            continue
        target_root = final.parent / QUARANTINE_DIRECTORY
        target_root.mkdir(parents=True, exist_ok=True)
        target = target_root / entry.name
        suffix = 1
        while target.exists():
            target = target_root / f"{entry.name}.{suffix}"
            suffix += 1
        entry.rename(target)
        moved.append(entry.name)
    if not any(staging.iterdir()):
        staging.rmdir()
    return moved


def _remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()
    staging = path.parent
    if staging.name == STAGING_DIRECTORY and staging.is_dir() and not any(staging.iterdir()):
        staging.rmdir()


def publish_file(
    staged: Path,
    final: Path,
    *,
    equivalent: Callable[[Path, Path], bool] | None = None,
) -> str:
    """Publish an immutable file. Identical existing content is kept; different is refused."""

    if final.exists():
        same = sha256_file(final) == sha256_file(staged) or (
            equivalent is not None and equivalent(staged, final)
        )
        if not same:
            raise FileExistsError(f"refusing to replace published file {final.name}")
        _remove(staged)
        return "UNCHANGED_EXISTING_IDENTICAL"
    final.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(staged, final)  # never replaces an existing file
        staged.unlink()
    except FileExistsError:
        raise
    except OSError:
        if final.exists():
            raise FileExistsError(f"refusing to replace published file {final.name}") from None
        os.rename(staged, final)
    _remove_empty_staging(staged)
    return "PUBLISHED"


def publish_directory(staged: Path, final: Path) -> str:
    """Rename the staged directory to its versioned final name; never replace another."""

    if final.exists():
        if tree_hashes(final) == tree_hashes(staged):
            _remove(staged)
            return "UNCHANGED_EXISTING_IDENTICAL"
        raise FileExistsError(
            f"refusing to replace published directory {final.name}: published versions are "
            "immutable; generate a new version instead"
        )
    final.parent.mkdir(parents=True, exist_ok=True)
    os.rename(staged, final)
    _remove_empty_staging(staged)
    return "PUBLISHED"


def _remove_empty_staging(staged: Path) -> None:
    staging = staged.parent
    if staging.name == STAGING_DIRECTORY and staging.is_dir() and not any(staging.iterdir()):
        staging.rmdir()


# ---------------------------------------------------------------------------
# Manifest and verification
# ---------------------------------------------------------------------------


def build_manifest(
    files: Mapping[str, bytes],
    *,
    fields: Mapping[str, Any],
    external_new: Mapping[str, str],
    external_reused: Mapping[str, str],
) -> dict[str, Any]:
    manifest = {
        **fields,
        "publication_protocol": PUBLICATION_PROTOCOL,
        "generated_artifact_sha256": {
            relative: sha256_bytes(data) for relative, data in sorted(files.items())
        },
        "external_generated_artifact_sha256": dict(sorted(external_new.items())),
        "external_reused_artifact_sha256": dict(sorted(external_reused.items())),
    }
    manifest["manifest_fingerprint"] = canonical_fingerprint(manifest)
    return manifest


def verify_published(output: Path, repository_root: Path) -> dict[str, Any]:
    """Verify a published (or staged) result directory; incomplete output is never PASS."""

    staging = output.parent / STAGING_DIRECTORY
    orphans = (
        sorted(e.name for e in staging.iterdir() if e.name.startswith(output.name + "."))
        if staging.is_dir()
        else []
    )
    if not output.is_dir():
        return {"status": "MISSING", "orphaned_staging": orphans}
    manifest_path = output / MANIFEST_NAME
    if not manifest_path.is_file():
        return {
            "status": "INCOMPLETE",
            "reason": "integrity manifest missing; directory is not a complete publication",
            "orphaned_staging": orphans,
        }
    try:
        manifest = json.loads(manifest_path.read_text("utf-8"))
    except (OSError, ValueError) as error:
        return {"status": "INCOMPLETE", "reason": f"manifest unreadable: {error}"}
    payload = {key: value for key, value in manifest.items() if key != "manifest_fingerprint"}
    fingerprint_valid = canonical_fingerprint(payload) == manifest.get("manifest_fingerprint")
    generated = manifest.get("generated_artifact_sha256", {})
    missing = sorted(relative for relative in generated if not (output / relative).is_file())
    mismatched = sorted(
        relative
        for relative, digest in generated.items()
        if (output / relative).is_file() and sha256_file(output / relative) != digest
    )
    present = {
        path.relative_to(output).as_posix()
        for path in output.rglob("*")
        if path.is_file() and path.name != MANIFEST_NAME
    }
    unexpected = sorted(present - set(generated))
    external = {
        **manifest.get("external_generated_artifact_sha256", {}),
        **manifest.get("external_reused_artifact_sha256", {}),
    }
    external_missing = sorted(r for r in external if not (repository_root / r).is_file())
    external_mismatched = sorted(
        relative
        for relative, digest in external.items()
        if (repository_root / relative).is_file()
        and sha256_file(repository_root / relative) != digest
    )
    sources = manifest.get("source_artifact_sha256", {})
    source_mismatched = sorted(
        relative
        for relative, digest in sources.items()
        if not (repository_root / relative).is_file()
        or sha256_file(repository_root / relative) != digest
    )
    if missing or external_missing:
        status = "INCOMPLETE"
    elif (
        mismatched
        or unexpected
        or external_mismatched
        or source_mismatched
        or not fingerprint_valid
    ):
        status = "FAIL"
    else:
        status = "PASS"
    return {
        "status": status,
        "manifest_fingerprint_valid": fingerprint_valid,
        "missing_artifacts": missing,
        "generated_artifact_mismatches": mismatched,
        "unexpected_files": unexpected,
        "external_artifacts_missing": external_missing,
        "external_artifact_mismatches": external_mismatched,
        "source_artifact_mismatches": source_mismatched,
        "orphaned_staging": orphans,
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@dataclass
class ExternalSnapshot:
    """A file published outside the result directory at an immutable path."""

    final_path: Path
    write: Callable[[Path], None]
    verify: Callable[[Path], None]
    equivalent: Callable[[Path, Path], bool] | None = None


@dataclass
class PreparedOutput:
    files: dict[str, bytes]
    manifest_fields: dict[str, Any]
    external: list[ExternalSnapshot] = field(default_factory=list)
    external_reused: dict[str, str] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


def staged_generate(
    final: Path,
    prepare: Callable[[], PreparedOutput],
    *,
    repository_root: Path,
    source_hashes: Callable[[], Mapping[str, str]],
    implementation_hashes: Callable[[], Mapping[str, str]],
) -> dict[str, Any]:
    """Run the staged protocol; raises ``GenerationFailure`` naming the failed stage."""

    quarantined = quarantine_orphans(final)
    _STATE["stage"] = "source_loading"
    staged_dir: Path | None = None
    staged_files: list[Path] = []
    published_external: list[str] = []
    try:
        sources_before = dict(source_hashes())
        implementation_before = dict(implementation_hashes())
        prepared = prepare()
        for snapshot in prepared.external:
            quarantined += quarantine_orphans(snapshot.final_path)

        checkpoint("parquet_generation")
        external_new: dict[str, str] = {}
        staged_snapshots: list[tuple[ExternalSnapshot, Path]] = []
        for snapshot in prepared.external:
            path = _staging_path(snapshot.final_path)
            staged_files.append(path)
            snapshot.write(path)
            snapshot.verify(path)
            relative = snapshot.final_path.resolve().relative_to(repository_root).as_posix()
            external_new[relative] = sha256_file(path)
            staged_snapshots.append((snapshot, path))

        checkpoint("artifact_generation")
        staged_dir = _staging_path(final)
        staged_dir.mkdir(parents=True)
        for relative, data in sorted(prepared.files.items()):
            target = staged_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        checkpoint("integrity_verification")
        if dict(source_hashes()) != sources_before:
            raise RuntimeError("historical source artifacts changed during generation")
        if dict(implementation_hashes()) != implementation_before:
            raise RuntimeError("implementation changed during generation")
        if prepared.manifest_fields.get("implementation_sha256") != implementation_before:
            raise RuntimeError("manifest implementation fingerprints differ from the code")
        manifest = build_manifest(
            prepared.files,
            fields={**prepared.manifest_fields, "source_artifact_sha256": sources_before},
            external_new=external_new,
            external_reused=prepared.external_reused,
        )
        (staged_dir / MANIFEST_NAME).write_bytes(json_bytes(manifest))
        if tree_hashes(staged_dir) != {
            **manifest["generated_artifact_sha256"],
            MANIFEST_NAME: sha256_bytes(json_bytes(manifest)),
        }:
            raise RuntimeError("staged artifacts differ from the integrity manifest")
        for relative, digest in prepared.external_reused.items():
            if sha256_file(repository_root / relative) != digest:
                raise RuntimeError(f"reused external artifact {relative} differs from its pin")

        checkpoint("external_snapshot_publication")
        for snapshot, path in staged_snapshots:
            outcome = publish_file(path, snapshot.final_path, equivalent=snapshot.equivalent)
            relative = snapshot.final_path.resolve().relative_to(repository_root).as_posix()
            published_external.append(f"{relative}:{outcome}")
            if sha256_file(snapshot.final_path) != external_new[relative]:
                raise RuntimeError(
                    f"published snapshot {relative} differs from the staged bytes (an existing "
                    "logically identical file must be pinned as reused instead)"
                )
            snapshot.verify(snapshot.final_path)

        checkpoint("results_publication")
        outcome = publish_directory(staged_dir, final)
        staged_dir = None
        verification = verify_published(final, repository_root)
        if verification["status"] != "PASS":
            raise RuntimeError(f"published output failed verification: {verification}")
    except BaseException as error:
        if staged_dir is not None:
            _remove(staged_dir)
        for path in staged_files:
            if path.exists():
                _remove(path)
        raise GenerationFailure(_STATE["stage"], error) from error
    return {
        "status": "COMPLETE",
        "publication": outcome,
        "external_publication": published_external,
        "quarantined_orphans": quarantined,
        "manifest_fingerprint": manifest["manifest_fingerprint"],
        **prepared.summary,
    }


# ---------------------------------------------------------------------------
# Self-test (sandboxed, synthetic artifacts, deterministic outcome)
# ---------------------------------------------------------------------------


def publication_self_test(sandbox: Path) -> list[dict[str, Any]]:
    """Exercise every failure point against synthetic artifacts in ``sandbox``."""

    global FAULT_HOOK
    results = []
    source = sandbox / "source.txt"
    source.write_text("historical source\n", "utf-8")
    implementation = sandbox / "implementation.txt"
    implementation.write_text("implementation\n", "utf-8")

    def sources() -> dict[str, str]:
        return {"source.txt": sha256_file(source)}

    def implementation_hashes() -> dict[str, str]:
        return {"implementation.txt": sha256_file(implementation)}

    def prepare_factory(version: str, snapshot_name: str | None) -> Callable[[], PreparedOutput]:
        def prepare() -> PreparedOutput:
            for stage in ("source_loading", "sampling", "duplicate_validation"):
                checkpoint(stage)
            checkpoint("statistical_analysis")
            external = []
            if snapshot_name:
                content = f"snapshot {snapshot_name}\n".encode()

                def write(path: Path, content: bytes = content) -> None:
                    path.write_bytes(content)

                def verify(path: Path, content: bytes = content) -> None:
                    if path.read_bytes() != content:
                        raise ValueError("snapshot content differs")

                external.append(ExternalSnapshot(sandbox / "data" / snapshot_name, write, verify))
            return PreparedOutput(
                files={"a.json": json_bytes({"version": version}), "b/c.csv": b"x\n1\n"},
                manifest_fields={
                    "experiment_id": "self-test",
                    "implementation_sha256": implementation_hashes(),
                },
                external=external,
            )

        return prepare

    def run(final: Path, version: str, snapshot: str | None) -> dict[str, Any]:
        return staged_generate(
            final,
            prepare_factory(version, snapshot),
            repository_root=sandbox,
            source_hashes=sources,
            implementation_hashes=implementation_hashes,
        )

    published = sandbox / "results" / "v1"
    run(published, "v1", "snap_v1.bin")
    baseline = tree_hashes(sandbox)
    for stage in STAGES:
        final = sandbox / "results" / f"failed_{stage}"

        def hook(name: str, stage: str = stage) -> None:
            if name == stage:
                raise OSError(f"injected failure at {stage}")

        FAULT_HOOK = hook
        try:
            run(final, f"attempt_{stage}", f"snap_{stage}.bin")
            failed_stage = None
        except GenerationFailure as error:
            failed_stage = error.stage
        finally:
            FAULT_HOOK = None
        after = tree_hashes(sandbox)
        prior_unchanged = all(after.get(key) == value for key, value in baseline.items())
        new_files = sorted(set(after) - set(baseline))
        results.append(
            {
                "scenario": f"failure during {stage}",
                "failure_reported_with_stage": failed_stage == stage,
                "previously_published_unchanged": prior_unchanged,
                "prior_manifest_verifies": verify_published(published, sandbox)["status"] == "PASS",
                "no_result_directory_presented_as_complete": verify_published(final, sandbox)[
                    "status"
                ]
                != "PASS",
                "staging_cleaned": not (sandbox / "results" / STAGING_DIRECTORY).exists()
                and not (sandbox / "data" / STAGING_DIRECTORY).exists(),
                "new_files_after_failure": new_files,
                "passed": failed_stage == stage
                and prior_unchanged
                and verify_published(published, sandbox)["status"] == "PASS"
                and verify_published(final, sandbox)["status"] != "PASS"
                and all(
                    name.startswith("data/snap_external") or name.startswith("data/snap_")
                    for name in new_files
                )
                and (stage == "results_publication" or not new_files),
            }
        )
    try:
        run(published, "v1-different", "snap_v1.bin")
        overwrite_refused = False
    except GenerationFailure as error:
        overwrite_refused = isinstance(error.cause, FileExistsError)
    results.append(
        {
            "scenario": "attempted replacement of a published version",
            "passed": overwrite_refused
            and tree_hashes(published)
            == {
                key[len("results/v1/") :]: value
                for key, value in baseline.items()
                if key.startswith("results/v1/")
            },
        }
    )
    rerun = run(published, "v1", "snap_v1.bin")
    results.append(
        {
            "scenario": "identical deterministic rerun",
            "passed": rerun["publication"] == "UNCHANGED_EXISTING_IDENTICAL",
        }
    )
    partial = sandbox / "results" / "partial"
    partial.mkdir(parents=True)
    (partial / "a.json").write_text("{}", "utf-8")
    results.append(
        {
            "scenario": "partially written directory without manifest",
            "passed": verify_published(partial, sandbox)["status"] == "INCOMPLETE",
        }
    )
    orphan = sandbox / "results" / STAGING_DIRECTORY / "v2.crashed-run"
    orphan.mkdir(parents=True)
    (orphan / "a.json").write_text("{}", "utf-8")
    run(sandbox / "results" / "v2", "v2", None)
    results.append(
        {
            "scenario": "orphaned staging from an interrupted run is quarantined, not published",
            "passed": (sandbox / "results" / QUARANTINE_DIRECTORY / "v2.crashed-run").is_dir()
            and verify_published(sandbox / "results" / "v2", sandbox)["status"] == "PASS",
        }
    )
    (sandbox / "data" / "snap_v1.bin").unlink()
    results.append(
        {
            "scenario": "published results whose pinned external snapshot is missing",
            "passed": verify_published(published, sandbox)["status"] == "INCOMPLETE",
        }
    )
    return results
