from __future__ import annotations

import hashlib
import io
import json
import socket
import zipfile
from collections.abc import Iterator
from pathlib import Path

import httpx
import pyarrow.parquet as pq
import pytest

from semanticflow.dataset.generalization import normalize_text
from semanticflow.optimizer import m54_calibration as calibration
from semanticflow.optimizer.m54_readiness import (
    DEFAULT_OUTPUT,
    EXPECTED_ARTIFACTS,
    REVISED_CANDIDATE_PARQUET,
    V2_MANIFEST_FINGERPRINT,
    V2_OUTPUT,
    VARIANT_DIRECTORIES,
    generate,
    implementation_hashes,
    source_hashes,
    verify,
)
from semanticflow.optimizer.m54_sampling import COHORT_CALIBRATION, read_holdout_snapshot
from semanticflow.optimizer.m532_protocol import ROOT
from semanticflow.optimizer.m541_protocol import V1_OUTPUT, V1_SNAPSHOT, verify_v2
from semanticflow.optimizer.m541_publication import GenerationFailure, PreparedOutput

COMMITTED = ROOT / DEFAULT_OUTPUT
PROVENANCE = "calibration_provenance_manifest.json"
MANIFEST = "artifact_integrity_manifest.json"
# The documented M5.4.1 contamination-scan migration
# (docs/milestone_5_4/POST_CALIBRATION_CONTAMINATION_SCAN_MIGRATION.md) changed this source after
# M5.4.2 was generated. A current-tree reproduction may differ only there, and the committed record
# must be exactly the pre-migration source (the blob at the migration commit's parent).
DOCUMENTED_IMPLEMENTATION_MIGRATIONS = {
    "src/semanticflow/optimizer/m541_protocol.py": (
        "391226f5a682546338c8cae66d37f81cb2a33168b28823b11c30875cedb6bbf8"
    ),
}


def _tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _refuse(*_: object, **__: object) -> None:
    raise AssertionError("M5.4.2 must not open network connections or provider requests")


@pytest.fixture(scope="module")
def offline() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("TYPESAFE_API_KEY", raising=False)
        patch.setattr(socket.socket, "connect", _refuse)
        patch.setattr(socket, "create_connection", _refuse)
        patch.setattr(httpx.Client, "send", _refuse)
        patch.setattr(httpx.AsyncClient, "send", _refuse)
        yield


@pytest.fixture(scope="module")
def generated(offline: None, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    sources = source_hashes()
    closed = {path: _tree(ROOT / path) for path in (V1_OUTPUT, V2_OUTPUT)}
    output = tmp_path_factory.mktemp("m542") / "prep"
    result = generate(output)
    assert source_hashes() == sources
    assert {path: _tree(ROOT / path) for path in closed} == closed
    return output, result


@pytest.fixture(scope="module")
def holdout():
    return read_holdout_snapshot(ROOT / V1_SNAPSHOT)


def _json(root: Path, name: str):
    return json.loads((root / name).read_text("utf-8"))


def _workbooks(root: Path) -> dict[tuple[str, str], bytes]:
    return {
        (variant, slot): (
            root / directory / f"reviewer_{slot[-1]}" / f"M5.4.2_calibration_workbook_{slot}.xlsx"
        ).read_bytes()
        for variant, directory in VARIANT_DIRECTORIES.items()
        for slot in calibration.REVIEWER_SLOTS
    }


@pytest.mark.controlled_evidence("complete_corpus")
def test_generation_reproduces_committed_output_byte_for_byte(generated) -> None:
    output, result = generated
    assert result["status"] == "COMPLETE"
    assert result["provider_requests_made"] == 0
    assert result["live_execution_enabled"] is False
    assert verify(COMMITTED)["status"] == "PASS"
    regenerated, published = _tree(output), _tree(COMMITTED)
    assert set(regenerated) == set(published)
    assert set(regenerated) == EXPECTED_ARTIFACTS | {MANIFEST}
    differing = {name for name in published if published[name] != regenerated[name]}
    # Only the point-in-time exposure-scan scope may differ (later milestones add files
    # outside the M5.4 self paths); candidate construction and references must not.
    assert differing <= {PROVENANCE, MANIFEST}
    if differing:
        old, new = _json(COMMITTED, PROVENANCE), _json(output, PROVENANCE)
        for document in (old, new):
            scope = document.pop("exposure_scope")
            document.pop("exposure_scope_identical_to_m541_v2")
            assert scope["distinct_referenced_record_ids"] is True
        assert old == new
        old_manifest, new_manifest = _json(COMMITTED, MANIFEST), _json(output, MANIFEST)
        for manifest in (old_manifest, new_manifest):
            manifest.pop("manifest_fingerprint")
            manifest["generated_artifact_sha256"].pop(PROVENANCE)
        old_sources = old_manifest["implementation_sha256"]
        new_sources = new_manifest["implementation_sha256"]
        assert set(old_sources) == set(new_sources)
        migrated = {path for path in old_sources if old_sources[path] != new_sources[path]}
        assert migrated <= set(DOCUMENTED_IMPLEMENTATION_MIGRATIONS)
        for path in migrated:
            assert old_sources.pop(path) == DOCUMENTED_IMPLEMENTATION_MIGRATIONS[path]
            new_sources.pop(path)
        assert old_manifest == new_manifest


@pytest.mark.controlled_evidence("complete_corpus")
def test_closed_outputs_and_history_are_verified_and_unchanged(generated) -> None:
    output, _ = generated
    assert verify_v2(V2_OUTPUT)["status"] == "PASS"
    integrity = _json(output, "source_integrity_hashes.json")["closed_outputs"]
    assert integrity["m541_v2"]["manifest_fingerprint"] == V2_MANIFEST_FINGERPRINT
    assert all(integrity["m541_v2"]["checks"].values())
    assert integrity["m54_v1"]["status"] == "PASS"
    assert integrity["incomplete_staging_directories"] == []
    assert {entry["status"] for entry in integrity["historical_m532_to_m536"].values()} == {"PASS"}
    manifest = _json(output, "artifact_integrity_manifest.json")
    assert manifest["human_approvals_recorded"] == 0
    assert manifest["rubric_frozen"] is False and manifest["option_selected"] is None


@pytest.mark.controlled_evidence("complete_corpus")
def test_workbooks_hold_only_calibration_records_and_are_blinded(generated, holdout) -> None:
    output, _ = generated
    provenance = _json(output, "calibration_provenance_manifest.json")["variants"]
    evaluated = {r.evaluation_id for r in holdout if r.cohort != COHORT_CALIBRATION}
    frozen_calibration = {r.evaluation_id for r in holdout if r.cohort == COHORT_CALIBRATION}
    for (variant, _slot), data in _workbooks(output).items():
        reference = calibration.read_package_reference(data)
        records = {values["evaluation_id"] for values in reference.items.values()}
        assert records == {row["evaluation_id"] for row in provenance[variant]["records"]}
        assert not records & evaluated
        assert len(reference.items) == 160 and len(records) == 60
        items = reference.calibration_items()
        assert calibration.blinding_check(data, items)["passed"]
        if variant == calibration.VARIANT_CURRENT:
            assert records == frozen_calibration
    for variant in VARIANT_DIRECTORIES:
        first = calibration.read_package_reference(_workbooks(output)[(variant, "REVIEWER_1")])
        second = calibration.read_package_reference(_workbooks(output)[(variant, "REVIEWER_2")])
        assert first.items == second.items
        assert first.fields["submission_identity"] != second.fields["submission_identity"]


def _windows(records) -> dict[str, str]:
    output = {}
    for record in records:
        normalized = normalize_text(record.text)
        if len(normalized) >= 20:
            output[record.evaluation_id] = " " + " ".join(normalized.split()[:12]) + " "
    return output


@pytest.mark.controlled_evidence("complete_corpus")
def test_no_representative_pilot_or_stress_text_is_disclosed(generated, holdout) -> None:
    output, _ = generated
    windows = _windows([r for r in holdout if r.cohort != COHORT_CALIBRATION])
    memo = _json(output, "sms_overlap_decision_memo.json")
    documented = set(memo["finding"]["evaluated_records_affected"])
    assert len(documented) == 2
    for path in sorted(output.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(output).as_posix()
        if path.suffix == ".xlsx":
            text = calibration.workbook_text_corpus(path.read_bytes())
        elif path.suffix == ".parquet":
            text = "\n".join(row["text"] for row in pq.read_table(path).to_pylist())
        else:
            text = path.read_text("utf-8")
        corpus = " " + normalize_text(text) + " "
        hits = {identifier for identifier, window in windows.items() if window in corpus}
        if relative.startswith(VARIANT_DIRECTORIES[calibration.VARIANT_CURRENT]) and (
            path.suffix == ".xlsx"
        ):
            assert hits <= documented, relative
        else:
            assert not hits, relative


@pytest.mark.controlled_evidence("complete_corpus")
def test_revised_candidate_replaces_only_overlapping_records(generated, holdout) -> None:
    output, _ = generated
    variant = _json(output, "calibration_provenance_manifest.json")["variants"][
        calibration.VARIANT_REVISED
    ]
    construction = variant["construction"]
    memo = _json(output, "sms_overlap_decision_memo.json")
    replaced = set(construction["calibration_records_replaced"])
    assert replaced == set(memo["finding"]["calibration_records_involved"])
    assert construction["remaining_cross_cohort_overlap_pairs"] == 0
    assert construction["holdout_snapshot_modified"] is False
    rows = pq.read_table(output / REVISED_CANDIDATE_PARQUET).to_pylist()
    assert len(rows) == 60 and {row["cohort"] for row in rows} == {COHORT_CALIBRATION}
    holdout_ids = {r.evaluation_id for r in holdout}
    new = {row["evaluation_id"] for row in rows} - holdout_ids
    assert len(new) == len(replaced)
    assert not replaced & {row["evaluation_id"] for row in rows}
    candidate = read_holdout_snapshot(output / REVISED_CANDIDATE_PARQUET)
    evaluated = [r for r in holdout if r.cohort != COHORT_CALIBRATION]
    assert calibration.cross_cohort_calibration_overlaps([*evaluated, *candidate]) == []
    for workload in construction["per_workload"].values():
        assert all(workload["sampler_reproduction_checks"].values())


@pytest.mark.controlled_evidence("complete_corpus")
def test_variant_a_reproduces_the_v1_calibration_items(generated) -> None:
    output, _ = generated
    import csv

    sheet = (
        ROOT
        / V1_OUTPUT
        / "reviewer_calibration_package/reviewer_distribution/blinded_calibration_sheet.csv"
    )
    rows = list(csv.DictReader(io.StringIO(sheet.read_text("utf-8"))))
    reference = calibration.read_package_reference(
        _workbooks(output)[(calibration.VARIANT_CURRENT, "REVIEWER_1")]
    )
    assert list(reference.order) == [row["calibration_item_id"] for row in rows]
    for row in rows:
        values = reference.items[row["calibration_item_id"]]
        assert values["item_fingerprint"] == row["item_fingerprint"]
        assert values["content_sha256"] == row["content_sha256"]


def _fill(blank: bytes, judgment: str, reviewer: str) -> bytes:
    editable = {
        "B10": reviewer,
        "B11": "2026-12-05T00:05:00Z",
        "B12": calibration.ATTESTATION_RESPONSE,
    }
    output = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(blank)) as source, zipfile.ZipFile(output, "w") as target:
        for info in source.infolist():
            data = source.read(info)
            if info.filename in {"xl/worksheets/sheet2.xml", "xl/worksheets/sheet3.xml"}:
                text = data.decode("utf-8")
                cells = editable if info.filename.endswith("sheet2.xml") else {}
                for row in range(2, 162):
                    cells = {**cells, f"H{row}": judgment, f"I{row}": "Synthetic rationale."}
                for reference, value in cells.items():
                    text = text.replace(
                        f'<c r="{reference}" s="3"/>',
                        f'<c r="{reference}" s="3" t="inlineStr"><is><t>{value}</t></is></c>',
                    )
                data = text.encode("utf-8")
            target.writestr(info, data)
    return output.getvalue()


@pytest.mark.controlled_evidence("complete_corpus")
def test_intake_runner_round_trip_on_published_blanks(tmp_path: Path, capsys) -> None:
    from experiments.milestone_5_4.run_m542_calibration_intake import main

    before = _tree(COMMITTED)
    blanks = _workbooks(COMMITTED)
    paths = []
    for slot, reviewer in zip(calibration.REVIEWER_SLOTS, ("test-ann", "test-bo"), strict=True):
        path = tmp_path / f"{slot}.xlsx"
        path.write_bytes(_fill(blanks[(calibration.VARIANT_REVISED, slot)], "FALSE", reviewer))
        paths.append(path)
    report = tmp_path / "agreement.json"
    code = main(
        [
            "--variant",
            "B",
            "--reviewer-1",
            str(paths[0]),
            "--reviewer-2",
            str(paths[1]),
            "--report",
            str(report),
        ]
    )
    capsys.readouterr()
    assert code == 0
    result = json.loads(report.read_text("utf-8"))
    assert {value["status"] for value in result["intake"].values()} == {"ACCEPTED"}
    assert result["agreement"]["overall"]["raw_agreement"] == 1.0
    assert result["agreement"]["rubric_frozen"] is False
    assert (
        main(
            [
                "--variant",
                "B",
                "--reviewer-1",
                str(paths[0]),
                "--reviewer-2",
                str(paths[1]),
                "--report",
                str(report),
            ]
        )
        == 2
    )
    capsys.readouterr()
    mismatched = main(
        ["--variant", "A", "--reviewer-1", str(paths[0]), "--reviewer-2", str(paths[1])]
    )
    capsys.readouterr()
    assert mismatched == 1
    assert _tree(COMMITTED) == before


@pytest.mark.controlled_evidence("complete_corpus")
def test_regeneration_keeps_identical_output_and_refuses_different_content(offline) -> None:
    before = _tree(COMMITTED)
    # Identical content is kept; content that differs (for example because the repository's
    # exposure-scan scope grew) is refused. Either way the published directory is unchanged.
    try:
        result = generate(DEFAULT_OUTPUT)
    except GenerationFailure as error:
        assert isinstance(error.cause, FileExistsError)
    else:
        assert result["publication"] == "UNCHANGED_EXISTING_IDENTICAL"
    assert _tree(COMMITTED) == before

    def different() -> PreparedOutput:
        return PreparedOutput(
            files={"README.md": b"different content"},
            manifest_fields={"implementation_sha256": implementation_hashes()},
        )

    with pytest.raises(GenerationFailure) as error:
        generate(DEFAULT_OUTPUT, prepare_function=different)
    assert error.value.stage == "results_publication"
    assert isinstance(error.value.cause, FileExistsError)
    assert _tree(COMMITTED) == before
    staging = COMMITTED.parent / ".staging"
    assert not staging.exists() or not any(staging.iterdir())


@pytest.mark.controlled_evidence("complete_corpus")
def test_runner_verify_only(capsys) -> None:
    from experiments.milestone_5_4.run_m542_preparation import main

    assert main(["--verify-only"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"
