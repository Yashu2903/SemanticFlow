# Calibration adjudication retrieval contract

`SemanticFlow_Calibration_Adjudication.json` is intentionally not stored in Git. The original
package contains reviewer identifiers and free-text rationales, and neither the package nor the
repository records explicit publication permission for those fields or the embedded source text.
This is a distribution decision only: the local source is retained unchanged, and no label,
rationale, reviewer field, historical manifest, or scored artifact was rewritten.

To reproduce the post-calibration diagnostic, request the original adjudication export from the
SemanticFlow evaluation owner or the controlled calibration-artifact store. Identify it with all
of the following values:

- Filename: `SemanticFlow_Calibration_Adjudication.json`
- Schema: `semanticflow-calibration-adjudication-record-v1`
- Package ID: `m542cal_B_20353c7a21f69088`
- Rubric version: `m5.4-semantic-rubric-v4-draft`
- Size: `356230` bytes
- SHA-256: `f61dc00e4a30da3bb416eb02118e673355a62f29e99684414b549632801876b7`

The export records two source workbooks that can be used by the evaluation owner to locate the
underlying review package:

| Reviewer ID | Source filename | Library file ID | SHA-256 |
|---|---|---|---|
| `laya` | `M5.4.2_calibration_workbook_REVIEWER_1_laya.xlsx` | `libfile_e17adf2b50f88191abd8e19d359b1a09` | `f73a995422b51e8fcf3519ef2266f068f6584e30fd6d914147d246e627f37a29` |
| `Hemanesh` | `M5.4.2_calibration_workbook_hem.xlsx` | `libfile_e6c21c59af78819189c5c031136c0710` | `dad1f168a8ceef7ad7a37f900d4b42c49e8f5bf508d45b21eee7d899dbde12fc` |

After retrieval, place the JSON at the repository root under the exact filename above. Verify it
before running any preparation or scoring command:

```powershell
(Get-FileHash -Algorithm SHA256 .\SemanticFlow_Calibration_Adjudication.json).Hash.ToLower()
```

The result must equal the pinned SHA-256. Then run the diagnostic's offline validation/preparation
command before any explicitly authorized provider execution:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe experiments/milestone_5_4/run_post_calibration_correctness_diagnostic.py prepare
```

The committed scored artifacts retain the original input hash and prediction/evidence manifests.
They are an exploratory post-calibration diagnostic, not representative confirmatory evidence.
