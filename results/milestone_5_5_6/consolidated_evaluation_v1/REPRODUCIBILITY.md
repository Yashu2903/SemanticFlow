# Reproducing the M5.5-M5.6 consolidated evaluation

```bash
python experiments/milestone_5_5_6/run_consolidated_evaluation.py               # generate
python experiments/milestone_5_5_6/run_consolidated_evaluation.py --verify-only # verify
```

- Offline only: no provider requests, no credentials, no new observations.
- Inputs are persisted evidence pinned in `source_provenance_manifest.json`; generation
  stops if any input changes during the run or if a reconstructed value disagrees with an
  independently published artifact (`reconciliation` in the same file).
- Deterministic: record-level bootstrap streams are seeded from the base seed and the
  comparison label (SHA-256); figures and tables are byte-stable. Regenerating into a new
  directory reproduces every file byte for byte.
- Published outputs are immutable: regenerating identical content keeps the published
  directory; different content is refused (staged-verify-publish-v1).
