# Post-calibration contamination-scan migration

The post-calibration correctness diagnostic added
`results/milestone_5_4/post_calibration_correctness_diagnostic_v1/blinded_input_manifest.json`.
That manifest intentionally contains the 60 calibration records needed to reproduce blinded
inference. It contains no adjudication labels, reviewer rationales, or expected query answers.

The M5.4.1 contamination scanner originally recognized only the reviewer-distribution package as
an authorized calibration-text container. After the diagnostic was added, a current-tree offline
regeneration therefore stopped at the contamination check even though the new file is a documented
blinded input rather than holdout leakage.

The scanner now allowlists that exact manifest path in addition to the existing reviewer package.
The allowlist is not a directory wildcard. Evaluated-cohort text, record identifiers outside result
artifacts, and calibration text in every other path remain errors.

The committed M5.4.1 output and its integrity manifest are historical evidence and remain
byte-for-byte unchanged. A current-tree reproduction records an implementation-hash change only for
`src/semanticflow/optimizer/m541_protocol.py`, plus the already documented repository scan-scope
count and fingerprint changes caused by later files. The offline reproduction test permits only that
named source migration and continues to compare every other generated field and artifact.

The committed M5.4.2 calibration-preparation manifest also records the implementation hash of
`m541_protocol.py`. Its offline reproduction test applies the same single-file allowance and
additionally requires the committed value to equal the pre-migration source
(`391226f5a682546338c8cae66d37f81cb2a33168b28823b11c30875cedb6bbf8`, the blob at the migration
commit's parent). Without that allowance the M5.4.2 reproduction failed on every platform after
the migration. The committed M5.4.2 output and manifest are unchanged.

Run the focused offline reproduction with:

```powershell
.venv\Scripts\python.exe -m pytest -q tests/integration/test_m541_offline.py
```

Verify the preserved committed artifact separately with:

```powershell
.venv\Scripts\python.exe experiments/milestone_5_4/run_m541_validation.py --verify-only
```
