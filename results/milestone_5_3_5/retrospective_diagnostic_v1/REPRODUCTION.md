# M5.3.5 retrospective diagnostic: reproduction

Offline only. No provider credentials, network access, or paid inference are used.

## Regenerate

```bash
uv run python experiments/milestone_5_3_5/run_retrospective.py
```

Every input and output path is repository-relative and can be overridden:

```bash
uv run python experiments/milestone_5_3_5/run_retrospective.py \
  --human-review experiments/milestone_5_3_5/inputs/human_reviewed_labels.csv \
  --v3-output results/milestone_5_3_4/offline_preparation_v3 \
  --m532-session results/milestone_5_3_2/repeatability_session_01 \
  --m533-output results/milestone_5_3_3/offline_analysis_v2 \
  --output results/milestone_5_3_5/retrospective_diagnostic_v1
```

## Verify without regenerating

```bash
uv run python experiments/milestone_5_3_5/run_retrospective.py --verify-only
```

## Required local inputs

- `experiments/milestone_5_3_5/inputs/human_reviewed_labels.csv`: the reviewer's sheet as submitted (SHA-256 `e0deb14d7b22589c84e3426c372db277f77f34190e3bdc1c8ad48c3b91a19876`). The runner refuses any other bytes unless `--human-review-sha256` is supplied explicitly.
- `results/milestone_5_3_4/offline_preparation_v3/`: the frozen v3 review items.
- `results/milestone_5_3_2/repeatability_session_01/`: the durable M5.3.2 session. It is excluded from git by `.gitignore`, so it must be present locally.
- `results/milestone_5_3_3/offline_analysis_v2/`: frozen M5.3.3 corrected-v2 results.
- Local dataset source text under `data/` (used to check reviewer-visible content).

Reruns with the same inputs and implementation produce byte-identical artifacts; `artifact_integrity_manifest.json` records every hash.
