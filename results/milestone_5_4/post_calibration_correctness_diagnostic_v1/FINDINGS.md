# SemanticFlow post-calibration correctness diagnostic

> Exploratory calibration-only diagnostic. These 60 records are not representative,
> confirmatory, pilot, or stress evidence. Equal observed accuracy is not proof of
> non-inferiority or correctness preservation.

## Query accuracy

| Strategy | Matched | Accuracy | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| cost_risk_aware | 60/60 | 0.950 | 10 | 47 | 3 | 0 |
| named_question_batch | 60/60 | 0.950 | 10 | 47 | 3 | 0 |
| separate_short_circuit | 60/60 | 0.950 | 10 | 47 | 3 | 0 |

## Paired differences versus separate short-circuit

- `named_question_batch`: difference 0.000; 95% Tango score interval [-0.060, 0.060]; 0 introduced and 0 corrected errors.
- `cost_risk_aware`: difference 0.000; 95% Tango score interval [-0.060, 0.060]; 0 introduced and 0 corrected errors.

## Coverage limitations

- `beauty_hard_to_use` and `banking_unauthorized_activity` have zero positive calibration labels; recall/sensitivity is reported as N/A.
- Banking and Beauty have zero positive full-query calibration examples; query-level recall/sensitivity is N/A for those workloads.
- Missing or failed model outputs remain missing. No record is replaced and no probability is invented.

## Cost accounting

The shared collection used 220 physical requests. Strategy ledgers charge only the observations each strategy would consume. Diagnostic singleton calls after normal separate short-circuiting are reported separately.
