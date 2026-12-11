<!-- m5.3.6-approved-output-placeholder -->
# M5.3.6 approved-label results (reserved; currently empty)

Status: **no human approvals recorded.** This directory is reserved so that approved-label
results never overwrite `../provisional_adjudication_v1/`.

It is populated only by:

```bash
python experiments/milestone_5_3_6/run_adjudication.py analyze-approved
```

That command refuses to run unless `experiments/milestone_5_3_6/approvals/approval_events.jsonl`
contains validated, hash-chained human approval events and the resulting gold ledger passes the
unchanged M5.3.4 contract (`freeze_gold_ledger`, `validate_frozen_gold_ledger`,
`trusted_gold_from_ledger`).
