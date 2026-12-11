# M5.5–M5.6 Reproducibility

## Commands

```bash
python experiments/milestone_5_5_6/run_consolidated_evaluation.py               # generate (about 100 s)
python experiments/milestone_5_5_6/run_consolidated_evaluation.py --verify-only # verify
python experiments/milestone_5_5_6/run_consolidated_evaluation.py --output <new directory>
```

Run from the repository root with `PYTHONPATH=src`. Everything runs offline:

- no provider requests;
- no credentials;
- no live code path (the M5.3.4 live guard is checked first).

## What generation does

1. **Pins inputs.** It hashes every input file listed in `m556_report.WATCHED` and every
   implementation file in `m556_report.IMPLEMENTATION_PATHS`. The run fails if any of them
   changes before publication.
2. **Verifies history** read-only:
   - M5.4.1 v2 (manifest fingerprint `8cb936c8…`), M5.4 v1, and M5.4.2 calibration
     preparation;
   - M5.3.2–M5.3.6 outputs;
   - the M5.3.1 and M5.3.2 session manifests;
   - the M5.1 final audit.
3. **Reconstructs** everything with the trusted loaders:

   | Loader | Used for |
   |---|---|
   | `normalize_stage_d_session`, `replay_plan` | M5.1 Stage D plans |
   | `stage_d_trials`, `frozen_replay_inputs` | Stage D and M5.3.2 policy trials; the frozen profile is re-fit and must reproduce its pinned fingerprint |
   | `load_fresh_evidence` | M5.3.1 |
   | `replay_trial` | the frozen policies |
   | `run_analysis` | M5.3.6 human labels |

4. **Reconciles** with independently published artifacts, and stops on any mismatch:
   - M5.1 per-workload costs, requests, and tokens;
   - M5.4.1 v2 Stage D discordance;
   - all 240 M5.3.3 v2 trial rows;
   - the M5.3.1 request ledger;
   - the M5 session request count;
   - the M5.3.6 provisional policy comparisons.
5. **Publishes** through the staged-verify-publish protocol:
   - Identical regeneration keeps the published directory.
   - Different content is refused.
   - `--verify-only` reports `INCOMPLETE` for a partial directory.

## Outputs

`results/milestone_5_5_6/consolidated_evaluation_v1/`:

| Path | Content |
|---|---|
| `consolidated_results.json` | headline results by section |
| `statistical_summary.json` | methods and every paired comparison |
| `coverage_and_limitations.json` | evidence inventory, unsupported comparisons, limitations |
| `source_provenance_manifest.json` | historical verification, reconciliation, loaders, counts |
| `tables/*.csv` | 11 machine-readable comparison tables |
| `figures/*.svg`, `figure_data/*.csv` | 9 figures and their table views |
| `REPRODUCIBILITY.md` | short reproduction note |
| `artifact_integrity_manifest.json` | hashes of every artifact, source, and implementation file, plus configuration |

The output tables name no record. Record-level repeatability rows use an ordinal over the
sorted M5.3.2 record identifiers, so the analysis adds no new exposure reference to
historical records.

## Determinism

- Bootstrap streams are seeded per comparison label.
- SVGs are written deterministically, without a plotting library.
- CSV and JSON are written as explicit LF bytes.

Regeneration into a new directory reproduces every file byte for byte. This is tested by
`tests/integration/test_m556_offline.py`.

## Tests

```bash
pytest tests/unit/test_m556_evaluation.py tests/integration/test_m556_offline.py
```

**Scope note for the M5.4 tests.** The M5.4 exposure scan counts files outside the M5.4 self
paths, so adding this milestone's files changes the point-in-time scope that the M5.4
regeneration tests compare. Those tests declare exactly that difference. They still require:

- identical holdout membership and exposure classification;
- identical referenced record identifiers;
- every other byte unchanged.
