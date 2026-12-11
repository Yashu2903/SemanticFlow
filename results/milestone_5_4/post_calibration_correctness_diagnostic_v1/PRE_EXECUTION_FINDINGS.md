# SemanticFlow post-calibration correctness diagnostic: offline preparation

Status: **READY FOR EXPLICIT EXECUTION APPROVAL; NO PROVIDER REQUESTS MADE**

This is an exploratory diagnostic on the 60 calibration records and 160 predicate items in
`SemanticFlow_Calibration_Adjudication.json`. It is separate from the representative, pilot, and
stress cohorts. It cannot establish confirmatory correctness preservation or non-inferiority.

## Validated input

- Input SHA-256: `f61dc00e4a30da3bb416eb02118e673355a62f29e99684414b549632801876b7`
- 160 distinct `calibration_item_id` values and 60 distinct `evaluation_id` values.
- Predicate labels: 52 TRUE / 108 FALSE; query labels: 10 TRUE / 50 FALSE.
- Every query has its complete frozen predicate set; all original-content hashes verify.
- Rubric snapshot hash and its documented canonical-JSON contract verify.
- Uploaded freeze decision: `VALID_USER_SUPPLIED_METHODOLOGICAL_DECISION`.
- Project-native status:
  `NOT_A_PROJECT_NATIVE_EVENT`;
  no project-native approval was fabricated and no frozen artifact was modified.

## Frozen execution identity

- Provider/model: `jev` / `jev-1.14.0`; threshold `0.5`; question type `noul`.
- Prompt template: `m5-conjunction-v1` with unchanged frozen predicate instructions.
- Selective policy: `cost_risk_aware` / `trust_verified_separate`.
- Development profile: `904d4e1ee673af710019f4f9b2c9671e20b247ca41274f7487b3d26e22a57a9a`.
- Policy specification: `5b12ad879100ee895c97d059ccfe0e1ff83f1fa4436fba5604cf8bcb4eb46b6b`.

## Reuse and new collection

- Exact reusable observations: 0 — No exact reusable observations were found.
- Planned new physical requests: 220
  (60
  named-question batches plus 160 singleton observations).
- Maximum HTTP attempts: 660 (3 per action).
- Separate execution will be replayed with normal AND short-circuiting. Singleton calls after the
  first FALSE are diagnostic-only and will be reported and costed separately.
- The selective policy is replayed from shared observations; it is charged only for its batch plus
  the singleton verifications it selects.

## Cost plan

- Forecast: `$0.003226322`.
- Maximum reserved cost: `$0.005429886`.
- Proposed hard spending cap: `$0.005430`.
- Basis: $0.042 per million provider-reported input tokens; the existing project contract assigns no output-token tariff, but output tokens remain reported.
- Uncertainty: Forecasts use historical same-model/workload/operator mean input tokens; the cap uses 1.15 times historical maximum per action. Actual text length, retries, provider-side tokenization, and future pricing can differ.

No paid request is authorized by these files. Use the exact command printed by the preparation
runner only after explicit approval.
