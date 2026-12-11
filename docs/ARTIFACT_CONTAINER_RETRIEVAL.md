# Artifact container exclusions and retrieval

Generated ZIP containers are intentionally excluded from Git. Source files, documentation, frozen
results, and extracted evidence needed for ordinary verification remain tracked. Excluding a
container does not authorize rewriting any historical file or manifest.

## M5.3.4 convenience and audit containers

The following repository-root containers duplicate files retained under
`src/semanticflow/optimizer/`, `docs/milestone_5_3_4/`, and
`results/milestone_5_3_4/`:

| Filename | Size (bytes) | SHA-256 |
|---|---:|---|
| `m534_final_hardening_audit.zip` | 34457 | `f2b8e57126f01ac06150ebd028bb4ef3308dbb9779055a954e634d9e85641999` |
| `m534_review_package.zip` | 320868 | `5bfe3484cbe775e654314d1d3c0d441a10b073eb31c77812d83761185aa85a88` |
| `m534_v2_audit_package.zip` | 450321 | `00c0c65fc83c1d7dfd8a0555c2a597c08ae6d0fa81ebf9a89d9e764d89185d13` |
| `m534_v3_final_audit.zip` | 462093 | `53bc7bb473972541746b276e602498727716e36b47f924a588cbf875d7a177c0` |

These are distribution containers, not canonical evidence. Verify the tracked M5.3.4 artifact
manifests directly with:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe experiments/milestone_5_3_4/run_offline.py --verify-only
```

## M5.3.5 external reference package

Full reference reconciliation additionally uses this controlled external input:

- Path after retrieval:
  `experiments/milestone_5_3_5/reference/semanticflow_m534_human_retrospective_diagnostic.zip`
- Size: `20283` bytes
- SHA-256: `5d158e907a3deba3004325c75527993689e5cf2b6ea36bfb394c8048d3c81176`

Request the package by filename and hash from the SemanticFlow evaluation owner or controlled
artifact store, place it at the exact path above, and verify its SHA-256 before regeneration.
Existing committed results can be checked without the package:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe experiments/milestone_5_3_5/run_retrospective.py --verify-only
```

`--no-reference` is available for a new diagnostic run that deliberately omits external-reference
reconciliation; it is not a substitute for reproducing the reference-reconciled frozen result.

## M5.3.6 source package container

The original intake container is retained outside Git:

- Path after retrieval:
  `experiments/milestone_5_3_6/evidence/SemanticFlow_M5.3.6_Coding_Input_Package.zip`
- Size: `63331` bytes
- SHA-256: `eb63706b6160498db74000a2062b1caad6961ce2ae2faf7d201efeee160577f5`

Its extracted, hash-manifested contents are retained under
`experiments/milestone_5_3_6/source_package/`. A clean checkout can validate those extracted inputs
without the ZIP container:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe experiments/milestone_5_3_6/run_adjudication.py `
  --validate-sources-only --no-source-zip
```

For a container-level provenance audit, retrieve the ZIP from the evaluation owner or controlled
artifact store, place it at the exact path above, verify the hash, and rerun without
`--no-source-zip`.
