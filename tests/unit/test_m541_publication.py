from __future__ import annotations

import json
from pathlib import Path

import pytest

from semanticflow.optimizer import m541_publication
from semanticflow.optimizer.m541_publication import (
    MANIFEST_NAME,
    QUARANTINE_DIRECTORY,
    STAGES,
    STAGING_DIRECTORY,
    ExternalSnapshot,
    GenerationFailure,
    PreparedOutput,
    checkpoint,
    json_bytes,
    publication_self_test,
    staged_generate,
    tree_hashes,
    verify_published,
)


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    (tmp_path / "source.txt").write_bytes(b"historical\n")
    (tmp_path / "code.py").write_bytes(b"code\n")
    return tmp_path


def _sources(root: Path):
    return lambda: {"source.txt": m541_publication.sha256_file(root / "source.txt")}


def _implementation(root: Path):
    return lambda: {"code.py": m541_publication.sha256_file(root / "code.py")}


def _prepare(root: Path, version: str, snapshot: str | None = None, *, fail_in_prepare=None):
    def prepare() -> PreparedOutput:
        for stage in ("source_loading", "sampling", "duplicate_validation", "statistical_analysis"):
            checkpoint(stage)
            if fail_in_prepare == stage:
                raise ValueError(f"real failure in {stage}")
        external = []
        if snapshot:
            content = f"snapshot {snapshot}\n".encode()

            def write(path: Path) -> None:
                path.write_bytes(content)

            def verify(path: Path) -> None:
                if path.read_bytes() != content:
                    raise ValueError("snapshot differs")

            external.append(ExternalSnapshot(root / "data" / snapshot, write, verify))
        return PreparedOutput(
            files={"a.json": json_bytes({"version": version}), "sub/b.csv": b"x\n1\n"},
            manifest_fields={
                "experiment_id": "test",
                "implementation_sha256": _implementation(root)(),
            },
            external=external,
        )

    return prepare


def _run(root: Path, name: str, version: str, snapshot: str | None = None, **kwargs):
    return staged_generate(
        root / "results" / name,
        _prepare(root, version, snapshot, **kwargs),
        repository_root=root,
        source_hashes=_sources(root),
        implementation_hashes=_implementation(root),
    )


def _published(root: Path) -> dict[str, str]:
    _run(root, "v1", "v1", "snap_v1.bin")
    return tree_hashes(root)


@pytest.mark.parametrize("stage", STAGES)
def test_failure_at_every_stage_leaves_published_artifacts_unchanged(
    sandbox: Path, stage: str, monkeypatch
) -> None:
    baseline = _published(sandbox)

    def hook(name: str) -> None:
        if name == stage:
            raise OSError(f"injected failure at {name}")

    monkeypatch.setattr(m541_publication, "FAULT_HOOK", hook)
    with pytest.raises(GenerationFailure) as error:
        _run(sandbox, "v2", "v2", "snap_v2.bin")
    assert error.value.stage == stage
    assert "injected failure" in str(error.value)
    after = tree_hashes(sandbox)
    assert {k: after[k] for k in baseline} == baseline
    assert verify_published(sandbox / "results" / "v1", sandbox)["status"] == "PASS"
    assert verify_published(sandbox / "results" / "v2", sandbox)["status"] == "MISSING"
    assert not (sandbox / "results" / STAGING_DIRECTORY).exists()
    assert not (sandbox / "data" / STAGING_DIRECTORY).exists()
    new = set(after) - set(baseline)
    # Only a failure after the immutable snapshot was published leaves it behind, complete.
    assert new == ({"data/snap_v2.bin"} if stage == "results_publication" else set())


@pytest.mark.parametrize("stage", ["source_loading", "sampling", "duplicate_validation"])
def test_real_errors_inside_preparation_are_reported_by_stage(sandbox: Path, stage: str) -> None:
    baseline = _published(sandbox)
    with pytest.raises(GenerationFailure) as error:
        _run(sandbox, "v2", "v2", "snap_v2.bin", fail_in_prepare=stage)
    assert error.value.stage == stage
    assert isinstance(error.value.cause, ValueError)
    assert tree_hashes(sandbox) == baseline


def test_attempted_overwrite_of_a_published_version_is_refused(sandbox: Path) -> None:
    baseline = _published(sandbox)
    with pytest.raises(GenerationFailure) as error:
        _run(sandbox, "v1", "different", "snap_v1.bin")
    assert isinstance(error.value.cause, FileExistsError)
    assert tree_hashes(sandbox) == baseline
    (sandbox / "data" / "conflict.bin").write_bytes(b"something else\n")
    with pytest.raises(GenerationFailure) as error:
        _run(sandbox, "v4", "v4", "conflict.bin")
    assert isinstance(error.value.cause, FileExistsError)
    assert (sandbox / "data" / "conflict.bin").read_bytes() == b"something else\n"


def test_identical_rerun_is_deterministic_and_unchanged(sandbox: Path) -> None:
    baseline = _published(sandbox)
    result = _run(sandbox, "v1", "v1", "snap_v1.bin")
    assert result["publication"] == "UNCHANGED_EXISTING_IDENTICAL"
    assert tree_hashes(sandbox) == baseline
    _run(sandbox, "copy", "v1", "snap_v1.bin")
    assert tree_hashes(sandbox / "results" / "copy") == tree_hashes(sandbox / "results" / "v1")


def test_interrupted_publication_and_orphans_are_quarantined(sandbox: Path) -> None:
    orphan = sandbox / "results" / STAGING_DIRECTORY / "v2.12345-deadbeef"
    orphan.mkdir(parents=True)
    (orphan / "a.json").write_bytes(b"{}")
    assert verify_published(sandbox / "results" / "v2", sandbox)["orphaned_staging"] == [
        orphan.name
    ]
    result = _run(sandbox, "v2", "v2")
    assert result["quarantined_orphans"] == [orphan.name]
    assert (sandbox / "results" / QUARANTINE_DIRECTORY / orphan.name / "a.json").is_file()
    assert verify_published(sandbox / "results" / "v2", sandbox)["status"] == "PASS"


def test_verify_only_reports_incomplete_output(sandbox: Path) -> None:
    _published(sandbox)
    partial = sandbox / "results" / "partial"
    partial.mkdir()
    (partial / "a.json").write_bytes(b"{}")
    assert verify_published(partial, sandbox)["status"] == "INCOMPLETE"
    published = sandbox / "results" / "v1"
    (published / "sub" / "b.csv").unlink()
    assert verify_published(published, sandbox)["status"] == "INCOMPLETE"


def test_verify_detects_manifest_mismatch_and_missing_external(sandbox: Path) -> None:
    _published(sandbox)
    published = sandbox / "results" / "v1"
    (published / "a.json").write_bytes(b'{"version": "tampered"}\n')
    assert verify_published(published, sandbox)["generated_artifact_mismatches"] == ["a.json"]
    assert verify_published(published, sandbox)["status"] == "FAIL"
    _run(sandbox, "v5", "v5", "snap_v5.bin")
    (sandbox / "data" / "snap_v5.bin").unlink()
    assert verify_published(sandbox / "results" / "v5", sandbox)["status"] == "INCOMPLETE"
    manifest = json.loads((sandbox / "results" / "v5" / MANIFEST_NAME).read_text("utf-8"))
    manifest["status"] = "FINAL"
    (sandbox / "results" / "v5" / MANIFEST_NAME).write_bytes(json_bytes(manifest))
    (sandbox / "data" / "snap_v5.bin").write_bytes(b"snapshot snap_v5.bin\n")
    result = verify_published(sandbox / "results" / "v5", sandbox)
    assert result["manifest_fingerprint_valid"] is False and result["status"] == "FAIL"


def test_historical_source_change_during_generation_is_refused(sandbox: Path) -> None:
    _published(sandbox)

    def prepare() -> PreparedOutput:
        (sandbox / "source.txt").write_bytes(b"modified during generation\n")
        return _prepare(sandbox, "v6")()

    with pytest.raises(GenerationFailure) as error:
        staged_generate(
            sandbox / "results" / "v6",
            prepare,
            repository_root=sandbox,
            source_hashes=_sources(sandbox),
            implementation_hashes=_implementation(sandbox),
        )
    assert error.value.stage == "integrity_verification"
    assert not (sandbox / "results" / "v6").exists()


def test_implementation_change_during_generation_is_refused(sandbox: Path) -> None:
    def prepare() -> PreparedOutput:
        prepared = _prepare(sandbox, "v7")()
        (sandbox / "code.py").write_bytes(b"changed\n")
        return prepared

    with pytest.raises(GenerationFailure, match="implementation changed"):
        staged_generate(
            sandbox / "results" / "v7",
            prepare,
            repository_root=sandbox,
            source_hashes=_sources(sandbox),
            implementation_hashes=_implementation(sandbox),
        )


def test_unknown_stage_names_are_rejected() -> None:
    with pytest.raises(ValueError):
        checkpoint("not_a_stage")


def test_self_test_passes_in_a_sandbox(tmp_path: Path) -> None:
    results = publication_self_test(tmp_path)
    assert results and all(row["passed"] for row in results), results
    assert m541_publication.FAULT_HOOK is None
