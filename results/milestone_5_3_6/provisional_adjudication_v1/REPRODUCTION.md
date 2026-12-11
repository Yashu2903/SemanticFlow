# M5.3.6 provisional adjudication diagnostic: reproduction

Offline only. No provider credentials, network access, or paid inference.

```bash
python experiments/milestone_5_3_6/run_adjudication.py            # regenerate
python experiments/milestone_5_3_6/run_adjudication.py --verify-only
python experiments/milestone_5_3_6/run_adjudication.py --validate-sources-only
```

Required local inputs (all repository-relative):

- `experiments/milestone_5_3_6/source_package/`: unchanged M5.3.6 input package, verified against its manifest and independent pins.
- `experiments/milestone_5_3_6/evidence/SemanticFlow_M5.3.6_Coding_Input_Package.zip`: the original package ZIP (optional; verified when present).
- `experiments/milestone_5_3_6/approvals/approval_events.jsonl`: human approval events (absent until a human records one).
- `results/milestone_5_3_4/offline_preparation_v3/`: frozen M5.3.4 v3 review items.
- `results/milestone_5_3_2/repeatability_session_01/`: durable M5.3.2 session (gitignored; restore locally).
- `results/milestone_5_3_3/offline_analysis_v2/`: frozen M5.3.3 corrected-v2 results.
- `results/milestone_5_3_5/retrospective_diagnostic_v1/`: frozen M5.3.5 results (reconciliation only).
- Local dataset source text under `data/` (reviewer-visible content checks).

Reruns with the same inputs and implementation produce byte-identical artifacts; `artifact_integrity_manifest.json` records every hash.
