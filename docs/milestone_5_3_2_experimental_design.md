# Milestone 5.3.2 — Experimental Design

## Scope and research questions

M5.3.2 separates semantic correctness from execution agreement. It asks whether the eight M5.3.1 operator disagreements are human-confirmed errors, whether identical Jev operations repeat, how rare batching false negatives might be found, and what bounded evidence increment is economically useful. No provider calls are part of this offline development run.

## Evidence separation

The analysis retains distinct provenance for M5.1 historical evaluation, M5.2.3 instrumentation, M5.3.1 representative-random evidence, M5.3.1 lexical enrichment, pending human adjudication, and any future M5.3.2 repetitions. Repetitions are dependent observations within a record. Targeted discovery yield is not population prevalence.

## Disagreement reconstruction and review

Persisted M5.3.1 receipts and raw responses are independently thresholded at 0.50. The process must reconstruct exactly eight predicate-disagreement records, two complete-query disagreements, and zero false negatives or fail. Blind review packages anonymize operator identities until a reviewer records TRUE, FALSE, or AMBIGUOUS judgments. Separate Jev is never treated as human truth.

## Repeatability design

The frozen sample contains 32 unique records: eight observed disagreements, eight near-threshold agreements, eight high-confidence agreements, and eight disjoint complete-query positives. All separate predicates and the exact batch operator are repeated 3 times. Execution order is counterbalanced by record and repetition. This yields 357 requests, at most 1071 attempts, with two retries per request.

The design estimates within-operator decision consistency, probability variation, threshold crossings, query-membership changes, and persistent versus intermittent between-operator disagreement. It is targeted and cannot estimate population prevalence.

## False-negative investigation

The transparent risk score requires a positive screen (necessary but not sufficient for a conjunctive positive), emphasizes threshold vulnerability, and divides by follow-up cost. It is compared retrospectively with random, uncertainty, positive-oriented, and the existing weighted hybrid on M5.1 evidence. This is exploratory development evidence, not untouched confirmation.

The prospective targeted manifest excludes stable IDs and content hashes from all M5.1, M5.2.3, and M5.3.1 provider evidence. It preserves 150 representative-random records and 150 risk-targeted records. Targeted and representative results must remain separate.

## Statistics and stopping

Record is the sampling unit. Wilson and exact one-sided bounds describe sparse events. Replay seeds measure ordering variability only. The future live experiment stops at the frozen request, attempt, retry, and token-priced cost limits and fails closed on ambiguous dispatch. Human correctness is reported only for completed reviews.

## Frozen repeatability fingerprints

- Configuration: `f58a91b89306cdbc707b67df992b482a2072aa6c85dce855b0bf7b18781250a4`
- Action universe: `b25707eed1a005f1450f38420c52140e5ef57f897e2af325e24e7bd53a888d6e`
- Model: `jev-1.14.0`
- Forecast cost: `$0.005203016`
- Hard token-priced cap: `$0.008402607`
