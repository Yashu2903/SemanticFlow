# Frozen-source newline portability

The M5.3.1 and M5.3.2 frozen experiment configurations record SHA-256 hashes of nine distinct
source/configuration files as LF bytes. Earlier Git blobs contain the same text with CRLF line
endings, so a Windows checkout could fail a frozen-configuration guard before an M5.3.4 offline
regeneration.

The repository now declares `text eol=lf` for exactly those nine frozen inputs in
`.gitattributes`. This is a checkout migration only: it does not rewrite the M5.3.1 manifest,
M5.3.4 manifests, labels, or recorded evidence. The pre-migration provenance remains available in
the parent commit and the frozen M5.3.1 configuration continues to be the authority for the
expected SHA-256 values.

Verify the migration and reproduce M5.3.4 offline with:

```powershell
@'
import hashlib, json
from pathlib import Path

manifest = json.loads(Path(
    "results/milestone_5_3_1/live_validation_session_01/frozen_experiment_config.json"
).read_text(encoding="utf-8"))
expected = dict(manifest["source_code_sha256"])
expected["configs/milestone_5_1/workloads.yaml"] = manifest["workload_config_sha256"]
for name, digest in expected.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name

manifest = json.loads(Path(
    "results/milestone_5_3_2/repeatability_session_01/frozen_experiment_config.json"
).read_text(encoding="utf-8"))
for name, digest in manifest["source_code_sha256"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
'@ | .\.venv\Scripts\python.exe -

.\.venv\Scripts\python.exe experiments/milestone_5_3_4/run_offline.py `
  --output .tmp/m534_reproduction
.\.venv\Scripts\python.exe experiments/milestone_5_3_4/run_offline.py `
  --output .tmp/m534_reproduction --verify-only
```

The reproduction is offline and makes no provider requests.

## Byte-pinned evidence exception

The M5.3.3 generated CSV evidence and the submitted M5.3.5 human-review CSV use their recorded
raw-byte SHA-256 values as provenance anchors. They are therefore declared `-text` rather than
normalized. During integration, each affected file was restored only when its CRLF candidate
matched the already-recorded manifest hash exactly. No manifest, label value, or review content
was changed. The pre-restoration Git representation remains available in the parent commit.

M5.3.6 also records the M5.3.5 `artifact_integrity_manifest.json` as a raw-byte source anchor.
That downstream pin is the CRLF representation of the same JSON text. The manifest is retained in
that exact representation under the existing `results/milestone_5_3_5/** -text` rule; its parsed
content and self-fingerprint are unchanged, and both the M5.3.5 verifier and the M5.3.6 source
integrity check must pass.

The M5.3.3 v2 artifact manifest separately records LF-byte hashes for the three implementation
files used during execution. Exact `text eol=lf` rules cover those paths so the downstream
`replay_implementation_matches_v2_executed_source` check is stable on Windows. Their LF candidates
were required to match the recorded executed-source hashes before applying the migration.

## M5.4 dependency-source checkout contract

The frozen M5.4 v1/v2 manifests also pin LF-byte representations of one implementation file,
the M5.1 annotation template, nine M5.3.2 CSV inputs, and two M5.3.1 evidence inputs. Exact
`text eol=lf` rules cover only those paths. Each LF candidate was required to match its recorded
SHA-256 before the checkout rule was added; the historical manifests and evidence values were not
rewritten.

The M5.3.6 provisional manifest pins `m536_evaluation.py` in its executed CRLF representation,
and the later M5.4.2 preparation manifest pins the then-current `m536_adjudication.py` in CRLF.
Those two implementation paths are therefore retained as `-text`. The M5.3.6 provisional output
still reports `m536_adjudication.py` and `run_adjudication.py` as later approval-workflow drift;
their older historical hashes are not rewritten or presented as matching.

## M5.5.6 historical-source reconciliation

The consolidated M5.5.6 report verifies five M5.1 YAML inputs, eight M5.3.1 session/analysis
files, and three M5.1 implementation files against their historical SHA-256 values. Exact
`text eol=lf` rules cover those sixteen paths after each LF candidate was shown to equal its
already-recorded hash. This is a checkout contract only; the M5.1, M5.3.1, and M5.5.6 manifests
and evidence remain unchanged.

## Clean-checkout contract for frozen M5.1-M5.3.4 outputs

The frozen M5.1 selection results, M5.3.1 session, M5.3.2 offline analysis and preflight, M5.3.3
v1/v2 analyses, and M5.3.4 v1-v3 preparations were generated on Windows: JSON and Markdown were
written with CRLF, CSV and JSONL with LF. Downstream manifests pin those raw bytes, while the Git
blobs hold LF-normalized text. A Linux checkout therefore produced LF JSON that failed the 327
recorded CRLF pins covered below (including the pinned M5.3.4 v3 manifest and rubric and the
M5.3.3 v2 manifest), and a Windows `autocrlf` checkout produced CRLF CSVs that failed their LF pins. The
earlier `results/milestone_5_3_3/** -text` rule kept the M5.3.3 JSON manifests in their LF blob
form on every platform, so their CRLF pins failed everywhere.

Extension-scoped rules for exactly those directories now check out JSON/Markdown as CRLF and
CSV as LF; exact-path rules do the same for the CRLF-pinned
`docs/milestone_5_3_experimental_design.md` and eleven dataset sidecars pinned by the M5.4
manifests. Before the rules were added, every tracked file in those directories was checked
against every SHA-256 recorded for it in a tracked manifest: all JSON/Markdown pins matched only
the CRLF form and all CSV/JSONL pins matched the LF form, with no conflicting pin. After the
change, all 729 recorded CRLF pins in the repository hold on Windows, and on a fresh Linux checkout every
M5.x pin holds while no previously satisfied LF or raw-blob pin regressed.
`git add --renormalize .` stages no blob change; no manifest or hash was rewritten.

Milestone 1-4 artifacts are not covered: their run manifests pin CRLF bytes, while the later M4.6
`historical_integrity.json` files pin LF bytes for the same files, so no checkout satisfies both.
They are left unchanged and documented in [testing and reproducibility](../REPRODUCIBILITY.md).
