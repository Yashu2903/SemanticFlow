"""Verification of the controlled evidence required by `controlled_evidence` tests.

Public tests run from a clean checkout. Tests that reproduce research results from historical
sessions, raw third-party downloads, or restricted adjudication inputs are marked
`controlled_evidence(...)` with input or group identifiers from `controlled_evidence_inputs.json`.

Outside the controlled workflow those tests are not run. With `--controlled-evidence` they run only
after every required input is present with its recorded SHA-256; any missing, altered, or (for
scanned trees) unexpected file is a test error, never a skip.

Check inputs without running tests:

    python -m tests.controlled_evidence            # every input
    python -m tests.controlled_evidence m532_replay
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Iterable
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = Path(__file__).with_name("controlled_evidence_inputs.json")
SCHEMA_VERSION = "semanticflow-controlled-evidence-inputs-v1"


class ControlledEvidenceError(RuntimeError):
    """Required controlled evidence is missing, altered, or unidentifiable."""


@cache
def load_registry() -> dict:
    registry = json.loads(REGISTRY_PATH.read_text("utf-8"))
    if registry.get("schema_version") != SCHEMA_VERSION:
        raise ControlledEvidenceError("controlled-evidence registry has an unexpected schema")
    return registry


def expand(identifiers: Iterable[str]) -> tuple[str, ...]:
    """Resolve input and group identifiers to a sorted tuple of input identifiers."""

    registry = load_registry()
    resolved: set[str] = set()
    for identifier in identifiers:
        if identifier in registry["inputs"]:
            resolved.add(identifier)
        elif identifier in registry["groups"]:
            resolved.update(registry["groups"][identifier])
        else:
            raise ControlledEvidenceError(f"unknown controlled-evidence input: {identifier}")
    return tuple(sorted(resolved))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _untracked_files(roots: Iterable[str]) -> set[str]:
    """Files under the roots that Git does not track (the scope a registry tree pins)."""

    roots = [root for root in roots if (ROOT / root).exists()]
    if not roots:
        return set()
    listed = subprocess.run(
        ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "--", *roots],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    return {path for path in listed.split("\0") if path and "__pycache__" not in path}


@cache
def problems(input_id: str) -> tuple[str, ...]:
    """Return every reason the input fails verification (empty when it is intact)."""

    entry = load_registry()["inputs"][input_id]
    found: list[str] = []
    for relative, expected in entry["files"].items():
        path = ROOT / relative
        if not path.is_file():
            found.append(f"missing: {relative}")
        elif _sha256(path) != expected:
            found.append(f"SHA-256 differs from the recorded value: {relative}")
    if entry.get("exact_file_set"):
        for relative in sorted(_untracked_files(entry["roots"]) - set(entry["files"])):
            found.append(f"unexpected file in a scanned evidence tree: {relative}")
    return tuple(found)


def require(identifiers: Iterable[str]) -> None:
    """Raise ControlledEvidenceError naming every failing input and file."""

    failures = []
    for input_id in expand(identifiers):
        issues = problems(input_id)
        if issues:
            shown = "\n    ".join(issues[:20])
            more = f"\n    ... and {len(issues) - 20} more" if len(issues) > 20 else ""
            failures.append(f"{input_id}: {len(issues)} problem(s)\n    {shown}{more}")
    if failures:
        raise ControlledEvidenceError(
            "controlled evidence is not available as recorded; retrieve it as described in "
            "docs/REPRODUCIBILITY.md:\n  " + "\n  ".join(failures)
        )


def main(argv: list[str]) -> int:
    registry = load_registry()
    identifiers = expand(argv or registry["inputs"])
    status = 0
    for input_id in identifiers:
        entry = registry["inputs"][input_id]
        issues = problems(input_id)
        state = "OK" if not issues else f"FAIL ({len(issues)} problem(s))"
        files = len(entry["files"])
        print(f"{input_id:32s} {entry['classification']:32s} {files:4d} files  {state}")
        for issue in issues[:20]:
            print(f"    {issue}")
        if len(issues) > 20:
            print(f"    ... and {len(issues) - 20} more")
        status |= bool(issues)
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
