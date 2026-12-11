# Testing and reproducibility

SemanticFlow has two test tiers. The **public suite** runs from a clean checkout with no private
files, credentials, or provider requests. **Controlled-evidence reproduction** re-derives research
results from inputs that are not distributed with the repository. A passing public suite is not a
reproduction of the analyses in the second tier.

## Public suite

```bash
pip install -e ".[dev]"
pytest -q -m "not controlled_evidence"
ruff check .
```

This is exactly what CI runs on a fresh Ubuntu checkout (`.github/workflows/ci.yml`); Ruff runs as
an independent job so a test failure cannot hide lint results. The public suite validates:

- every implementation unit and integration test that does not need controlled inputs: planning,
  execution, cost and statistics, mock providers, authorization and paid-execution guards, ledger
  and provider-evidence tamper rejection, review-submission and gold-ledger validation;
- integrity of the committed frozen artifacts that those tests load through their pinned
  manifests (for example the M5.3.4 v3 plan, rubric, and review package, the M5.3.3 v2 manifest,
  and the M5.3.6 results summary) on a Linux checkout.

Running `pytest -q` without `-m` gives the same result, except that the controlled tests are
reported as skipped with a reason instead of deselected. Either way the run ends with a
`controlled evidence:` line naming every input whose analyses were not exercised.

A missing file in an ordinary (unmarked) test is still a failure. Only tests that genuinely
re-derive results from controlled inputs carry the marker.

## Controlled-evidence reproduction

Tests marked `controlled_evidence(...)` re-derive historical results. They name inputs (or groups
of inputs) registered in [`tests/controlled_evidence_inputs.json`](../tests/controlled_evidence_inputs.json),
which records the SHA-256 of every required file. Place the inputs at their recorded paths, then:

```bash
python -m tests.controlled_evidence          # verify every input; non-zero exit on any problem
pytest -q --controlled-evidence -m controlled_evidence
```

`SEMANTICFLOW_CONTROLLED_EVIDENCE=1` is equivalent to `--controlled-evidence`. In this mode each
marked test first verifies its inputs. A missing file, a file whose SHA-256 differs, or an
unexpected extra file inside a scanned evidence tree is a test **error** naming the input and path;
it is never a skip. Run the full `pytest -q --controlled-evidence` to execute both tiers together.

### Inputs

Only untracked files are registered; tracked files are verified by their own manifests.
"Corroborated" counts files whose recorded SHA-256 already appears in a tracked manifest, frozen
configuration, or retrieval document; the remainder are first recorded by the registry.

| Input | Classification | Files | Corroborated | How to obtain |
|---|---|---:|---:|---|
| `m51_historical_results` (`results/milestone_5_1/`) | unpublished historical session | 440 | 285 | evaluation owner |
| `m5_historical_results` (`results/milestone_5/`) | unpublished historical session | 68 | 52 | evaluation owner |
| `m52_historical_results` (untracked parts of `results/milestone_5_2*`) | unpublished historical session | 87 | 66 | evaluation owner |
| `m532_repeatability_session` (`results/milestone_5_3_2/repeatability_session_01/`) | unpublished historical session | 10 | 10 | evaluation owner |
| `m1_m4_historical_results` (untracked M1-M4.6 run files) | unpublished historical session | 74 | 55 | evaluation owner |
| `public_raw_datasets` (`data/raw/milestone_4_6/`, `data/raw/milestone_5/`) | public third-party dataset | 5 | 5 | original publishers; see `scripts/prepare_m46_datasets.py` and `scripts/prepare_m5_datasets.py` |
| `m534_distribution_containers` (repository-root `m534_*.zip`) | excluded local container | 4 | 4 | [container retrieval](ARTIFACT_CONTAINER_RETRIEVAL.md) |
| `m535_reference_package` | controlled external reference | 1 | 1 | [container retrieval](ARTIFACT_CONTAINER_RETRIEVAL.md) |
| `m536_coding_input_package` | restricted (named reviewer workbooks) | 1 | 1 | [container retrieval](ARTIFACT_CONTAINER_RETRIEVAL.md) |
| `m54_calibration_adjudication` | restricted (reviewer identifiers and rationales) | 1 | 1 | [adjudication retrieval](milestone_5_4/CALIBRATION_ADJUDICATION_RETRIEVAL.md) |

Groups used by the markers: `m531_reconstruction` (M5.1 and M5.2 trees), `m532_replay` (those plus
the M5.3.2 session), and `complete_corpus` (every input).

The historical sessions are classified as *unpublished*, not *restricted*: they are provider
outputs over public datasets and a scan found no credentials or email addresses, but they
have not been released. Publishing them is the evaluation owner's decision. The restricted
inputs (adjudication export, named reviewer workbooks inside the M5.3.6 container) must never be
committed; `.gitignore` excludes them and the ZIP containers.

Whole trees are registered for the M5.1, M5, M5.2, and M1-M4.6 results because the code scans
them in full: the M5.3.1 fresh-record exclusion reads every file under `results/milestone_5_1` and
`results/milestone_5_2_3`, and the M5.4 exposure scan reads every file under `results/`, `docs/`,
`configs/`, `experiments/`, `src/`, `tests/`, plus every repository-root ZIP. An extra local file
there changes those results, so it is reported.

### Reproduction platform

The frozen outputs were generated on Windows, and a few generators serialize platform-dependently.
Byte-for-byte regeneration therefore needs a Windows checkout made with `core.autocrlf=false`
(and a short clone path, because the M5.4 scan reads deep M4.6 paths that exceed the 260-character
Windows limit under long directories):

```powershell
git clone -c core.autocrlf=false -c core.longpaths=true https://github.com/Yashu2903/SemanticFlow.git C:\sf
```

On Linux every other controlled test passes; four byte-for-byte regeneration checks cannot match
the Windows-generated originals:

| Test | Platform-dependent bytes |
|---|---|
| `test_m536_offline::test_committed_results_verify` | M5.3.6 writes text with the platform newline; every regenerated file equals the CRLF original with LF line endings |
| `test_m541_offline::test_generation_reproduces_committed_v2_byte_for_byte` | last-digit floating-point differences (about 1e-16 relative) in power, decision-rule, and sample-size values; a reported numerical-integration error estimate differs (about 1.5e-9 versus 2.2e-9) |
| `test_m54_calibration_offline::test_generation_reproduces_committed_output_byte_for_byte` | the same floating-point differences, and workbook ZIP headers record the creating OS (`create_system`) |
| `test_m556_offline::test_generation_reproduces_committed_output_byte_for_byte` | last-digit floating-point differences in consolidated values and tables |

These generators are pinned implementations of published outputs, so they are not changed to
make Linux bytes match. On Windows with `core.autocrlf=true`, LF-pinned implementation sources
check out as CRLF and the M5.4.1, M5.4.2, and M5.5.6 regenerations report them as changed; use
`core.autocrlf=false` as above.

### Analyses that need controlled inputs

| Analysis | Inputs |
|---|---|
| M5.1 selection, stage C/D, and final audit; M5.2/M5.2.1 replay | `m51_historical_results`, `m5_historical_results` |
| M5.3.1 fresh-record selection and M5.3.2 disagreement/repeatability analysis | `m532_replay` |
| M5.3.3 stability replay, M5.3.4 draft-protocol regeneration and replay authority, M5.3.5 retrospective, M5.3.6 evaluation | `m532_replay`, `m535_reference_package`, `m536_coding_input_package` |
| M5.4 offline preparation, M5.4.1 validation (including its exact-path blinded-input boundary), M5.4.2 calibration preparation, M5.5.6 consolidated evaluation regeneration | `complete_corpus` |
| M5.4 post-calibration correctness diagnostic | `m54_calibration_adjudication`, `m532_replay` |

## Byte-exact checkout contract

Frozen outputs are pinned by raw-byte SHA-256 values, so line endings are part of the evidence.
`.gitattributes` makes a fresh checkout reproduce the pinned bytes on Linux and on Windows:
JSON and Markdown in the frozen M5.1-M5.3.4 output directories check out with CRLF, and their
CSV/JSONL with LF, as they were written when the manifests were recorded. Other frozen trees keep
their recorded bytes with `-text`, and individually pinned sources use exact-path rules. These
are checkout rules only: `git add --renormalize .` changes no blob, and no manifest or recorded
hash was rewritten. Every covered file was checked against all of its recorded hashes first (see
also [newline portability](milestone_5_3_4/NEWLINE_PORTABILITY.md)).

## Known limitations

- 211 of the 691 registered controlled files have no earlier independent hash record; their
  registry hashes are the first record and attest only to the copies held by the evaluation owner.
- Some implementation-behaviour tests remain controlled because their fixtures are built from
  historical sessions, for example the M5.1 stage-D preflight and launch-gate checks, the M5.3.2
  runner safety checks, M5.3.4 replay-authority tampering, and M5.3.5 evidence-join rejection.
  Their logic is exercised only in the controlled workflow.
- Milestone 1-4 artifacts carry contradictory pins: the original run manifests record CRLF bytes
  while the later M4.6 `historical_integrity.json` files record LF bytes for the same files. No
  checkout satisfies both, no public test verifies them, and they are left unchanged.
- On Windows with `core.autocrlf=true`, about forty source and documentation files whose LF bytes
  are pinned by later implementation-hash records check out as CRLF. This does not affect Linux
  CI; for a Windows controlled reproduction, clone as described under *Reproduction platform*.
- Byte-for-byte regeneration of M5.3.6, M5.4.1, M5.4.2, and M5.5.6 is platform-specific (see
  *Reproduction platform*); on Linux those four checks fail on line endings, ZIP host metadata,
  and floating-point values that differ only in their last digits.
