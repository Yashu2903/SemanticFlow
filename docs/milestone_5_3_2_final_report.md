# Milestone 5.3.2 — Final Offline Research Report

## Status

Development and offline analysis are complete. Human adjudication and new provider repetitions remain pending. No paid provider call was made.

## Reconstructed M5.3.1 disagreements

All 8 records were reconstructed directly from the hash-linked M5.3.1 event log: 2 changed complete-query membership, both as batching false positives relative to separate Jev, and zero were batching false negatives. Counts match the committed M5.3.1 report.

- Workloads: {'m51_beauty_failure_usability': 2, 'm51_banking_card_unauthorized_refund': 5, 'm51_sms_prize_urgency_contact': 1}
- Disagreeing predicates: {'beauty_malfunction': 2, 'banking_card_related': 4, 'banking_refund_or_reversal': 1, 'sms_urgency_pressure': 1}
- Threshold mechanism: 8/8 cases had both conflicting probabilities within 0.10 of 0.50.
- Human reviews completed: 0. Semantic correctness, operator blame, and ambiguity remain pending.

Every observed change is a small threshold crossing, but that establishes a numerical mechanism rather than a semantic cause. The evidence suggests boundary sensitivity; it does not distinguish batching interference from separate-operator variability without repetition and human review.

## Historical false negatives

M5.1 contains 2 unique query-level batching false negatives: Banking77 record `banking77_queries:79b1defb8d3744eecffa7361` and Beauty record `amazon_all_beauty:7fa2c31390599947ed9fad27`. The causal predicates were `banking_unauthorized_activity` (0.50 separate versus 0.49 batch) and `beauty_hard_to_use` (0.54 versus 0.49). They use the same model, threshold, exact predicate groups, and prompt-template version as M5.3.1. They remain historical evaluation evidence and are not pooled with the fresh sample.

## Risk-focused prototype

The risk score combines a necessary positive screen, threshold vulnerability, and observed follow-up cost. At 100 selected records, its retrospective M5.1 mean false-negative discoveries by workload were `{'m51_banking_card_unauthorized_refund': 1, 'm51_beauty_failure_usability': 1, 'm51_sms_prize_urgency_contact': 0}`; random means were `{'m51_banking_card_unauthorized_refund': 0.18, 'm51_beauty_failure_usability': 0.26, 'm51_sms_prize_urgency_contact': 0}`. With only two events, the comparison is identifiable as ranking behavior but not sufficient to calibrate or establish superiority. The same historical data informed the hypothesis and evaluates it, so independent confirmation is required.

## Repeatability protocol and economics

The proposed experiment contains 32 unique targeted records and 357 physical requests (1071 maximum attempts), with three repetitions of every compatible separate and batch operator. Forecast usage is 124,125 input and 14,958 output tokens. Forecast token-priced cost is $0.005203016; the conservative hard cap is $0.008402607. Execution order is counterbalanced. The design characterizes these cases, not population prevalence.

## Rare-event feasibility

M5.3.1's 0/300 false-negative result has Wilson 95% interval (0.0, 0.012642971224546034) and exact one-sided upper bound 0.0099. Under the historical 2/1200 rate, approximately 1796 independent representative records are needed for a 95% chance of observing at least one event if that rate transfers. Targeted enrichment may improve discovery yield, but cannot certify population safety.

The independent targeted design freezes 300 unevaluated records split evenly between representative-random and risk-targeted strata. A fully paired design is forecast from the observed M5.3.1 per-record cost; larger 600- and 1,200-record options are documented rather than automatically authorized.

## Conclusions and limitations

- RQ1 remains pending human adjudication; disagreement is not error.
- RQ2 requires the frozen repeatability calls; one response per operator cannot estimate provider variability.
- RQ3 has a plausible false-negative-specific rule, but only two historical events make offline superiority inconclusive.
- RQ4 supports a bounded 357-call repeatability experiment as the smallest direct variability study. False-negative prevalence needs substantially more representative evidence than this targeted repeatability sample.
- Economic value cannot be resolved without a value model for avoided semantic errors and the optimizer decision that additional evidence could change. The artifacts provide sensitivity inputs without fabricating that value.

The implementation is ready for explicit, scope-matched M5.3.2 live authorization, but the scientific questions are not resolved.

`M532_DEVELOPMENT_COMPLETE_PENDING_ADJUDICATION_AND_LIVE_VALIDATION`
