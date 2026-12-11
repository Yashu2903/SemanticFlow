# M5.5–M5.6 Consolidated Experimental Results

**Status: offline re-analysis of existing evidence.** No provider requests were made and no
observations were synthesized. Every number below was recomputed from persisted provider
evidence through the project's trusted loaders. It was then reconciled with independently
published artifacts before publication.

- Outputs: `results/milestone_5_5_6/consolidated_evaluation_v1/` (35 files).
- Manifest fingerprint: `f12cc130c7f507a55bfcaee8b383eca9c8871bf7a67f25a011c64ea1f6dbc307`.

Two cautions apply throughout:

- **Agreement with always-separate is consistency with a reference, not semantic
  correctness.** No approved human ground truth exists.
- **Costs are token-priced proxies**: $0.042 per million input tokens and $0 per output token.
  They are not invoices.

## 1. Evidence used

| Source | Design | Records | Supports |
|---|---|---:|---|
| M5 Stage B fusion pilot | pilot | 40 per dataset (10 for multi-decision) | conjunctive-binary and multi-decision fusion vs separate |
| M5.1 Stage D held-out matrix | representative, one execution | 9 workloads × 400 | reordering (every separate order), full multi-decision batching, selective-first hybrids (6 workloads), verification policies (3 workloads) |
| M5.3.1 fresh paired session | 150 representative-random + 150 lexically enriched; one execution | 300 | independent replication of the policy comparison |
| M5.3.2 repeatability session | diagnostic, 3 repetitions | 32 | variability, policies under repetition |
| M5.3.5/M5.3.6 human review | diagnostic | 16 records, 40 items | provisional correctness under five label interpretations |

Not reconstructed, with reasons, in `coverage_and_limitations.json`:

- M5.1 pilot and selection stages: superseded by Stage D, and their data chose the frozen
  plans.
- M5.2.x acquisition pilots: they evaluate a different objective.
- M5.4.x: preparation only, no executions.

## 2. Physical plans on Stage D (reordering, batching/fusion, hybrids)

Aggregate over the 9 workloads, 400 records each, versus the frozen existing-adaptive
separate plan. Existing adaptive costs $0.054139.

| Strategy | Cost | Requests | Input tokens | Output tokens |
|---|---:|---:|---:|---:|
| Full multi-decision batch | **+10.0%** | −9.3% | +10.0% | +74.8% |
| Frozen selected plans (M5.1 policy) | −1.0% | −3.6% | −1.0% | +6.1% |
| Best separate order per workload (post-hoc oracle) | −4.4% | −4.2% | −4.4% | −7.7% |
| Worst separate order per workload | +6.5% | +6.9% | +6.5% | +6.0% |

**Full batching.** It was cheaper in only 2 of 9 workloads:

| Workload | Cost change (95% CI) |
|---|---|
| Beauty failure/usability | −4.2% [−7.0, −1.3] |
| Banking card/unauthorized/refund | −7.9% [−11.3, −4.2] |

It was costlier in the other 7, by up to +28.2%. Batching always reduces requests, but it
raises input tokens whenever early rejection would have skipped most follow-up predicates.
It raises output tokens by 75% overall. That is free under the frozen price, so the cost
proxy understates batching's cost under any output-priced tariff.

**Reordering.** Separate orders share identical single-predicate observations, so reordering
changes cost but never decisions; this was verified on every order.

- The frozen order was the cheapest (or tied for cheapest) in 4 of 9 workloads.
- On the M5.1 primary workload (banking card/unauthorized/refund), the frozen order was the
  **most expensive of all 6 orders**. The best order is 20.3% cheaper, and the spread between
  orders is 25.5%.
- Ordering choice mattered more than batching on that workload. The best order is a post-hoc
  oracle selected on held-out data, so it is not a deployable result.

**Hybrids.** Selective-first hybrids were measured in 6 workloads. The best measured hybrid
changed cost by between −0.5% and +2.7% against existing adaptive.

**Query decisions differing from separate.** Full batching differed on 6 of 3,600 records
(9 workloads × 400). Predicate-level disagreement for batching ranged from 1 to 6
record-predicate pairs per workload.

## 3. M5 fusion pilot

- **Scope.** 1,230 requests, $0.018939564, reconstructed exactly from the session.
- **Conjunctive-binary fusion.** It was costlier than short-circuit separate execution for
  every one of the 12 operators (+0.9% to +52.1%). Query agreement was 37–40 of 40 per
  operator.
- **Multi-decision operators.** Results were mixed (−14.4%, +12.6%, −1.5% on 10 records
  each). Only 10 records each is too few to rank.

## 4. Verification policies (frozen M5.3.3 policies)

Change versus always-separate (short-circuit separate) uses paired record-level 95% bootstrap
intervals. Discordance counts records whose query decision differs from always-separate.

**Stage D, representative, n = 1,200**

| Policy | Cost | Requests | Discordance (exact 95%) | Verification rate |
|---|---|---|---|---:|
| always_batch | −1.9% [−4.0, +0.0] | −16.4% | 3 (0.05–0.73%) | 0 |
| fixed_margin_0_05 | +2.8% [+0.5, +5.0] | −11.6% | 0 | 5.7% |
| stability_aware | +6.3% [+4.0, +8.6] | −8.1% | 0 (1 outcome unavailable) | 9.4% |
| **cost_risk_aware** | **−1.5% [−3.5, +0.5]** | **−16.0%** | 2 (0.02–0.60%) | 0.5% |

**M5.3.1 representative-random, independent replication, n = 150**

| Policy | Cost | Requests | Discordance |
|---|---|---|---:|
| always_batch | −4.5% [−9.4, +1.0] | −18.5% | 0 |
| fixed_margin_0_05 | +0.0% [−5.0, +5.6] | −14.1% | 0 |
| stability_aware | +5.4% [−0.6, +11.6] | −9.2% | 0 |
| cost_risk_aware | −3.4% [−8.6, +2.2] | −17.4% | 0 |

**Diagnostic sources**

- **M5.3.1 lexically enriched (n = 150):** every policy is 14–23% cheaper than separate,
  because these records pass screens and separate execution pays for follow-ups. Batch had 2
  discordant records and cost-risk-aware had 1.
- **M5.3.2 targeted (n = 32, repetitions averaged):** batch −36%, cost-risk-aware −32%.

**Tail and latency (Stage D).** Batch-first policies cut tail cost:

| Metric | always_separate | cost_risk_aware |
|---|---:|---:|
| 90% CVaR of per-record cost | 30.8 µ$ | 19.8 µ$ |
| Sequential request latency per record | 0.136 s | 0.114 s |

**Threshold sensitivity** (non-frozen variants, Stage D):

- **Margin-only verification:** cost rises steadily with the margin, from −0.0% at 0.02 to
  +9.4% at 0.15, with no change in discordance.
- **Cost-risk gating:** it held the cost change between −1.7% and −1.5% across margins, with
  2 discordant records. Without verification (cap 0) it equals always-batch: −1.9%, 3
  discordant records.
- M5.3.1 shows the same pattern.

## 5. Repeatability (M5.3.2, 32 targeted records × 3 repetitions)

**Operator decisions.** Decisions changed across repetitions in:

| Operator | Record-predicate pairs changed | Record-cluster 95% CI |
|---|---:|---|
| Batch | 3 of 87 (3.4%) | [0, 8.3%] |
| Single-predicate | 7 of 87 (8.0%) | [3.1, 14.1%] |

Token counts, and so cost, were identical across repetitions for each request. Cost varies
only through decision-dependent execution paths.

**Policy query decisions** varied across repetitions on 0–2 of 32 records per policy:

- always_separate: 2;
- always_batch: 1;
- cost_risk_aware: 0.

These are targeted records near decision boundaries, not a population rate.

## 6. Human-reviewed diagnostics (provisional, not ground truth)

**Reviewer agreement.** The two reviewers agreed on 26 of 40 items (65%; five-category
κ = 0.41). There were 7 direct TRUE/FALSE conflicts.

Correct dependent observations on the M5.3.3 policy cohort:

| Labels | always_batch | always_separate | cost_risk_aware | Cohort |
|---|---:|---:|---:|---|
| Reviewer 1 | 15/18 | 15/18 | 15/18 | |
| Reviewer 2 | 16/30 | 20/30 | 18/30 | |
| Combined provisional | 13/27 | 17/27 | 15/27 | 9 diagnostically selected records |

**Robustness.**

- Every policy-versus-batch conclusion is `NOT_ROBUST_TO_LABEL_INTERPRETATION`. Reviewer 1
  shows no gain from verification; Reviewer 2 and the adjudicated labels show a gain.
- Reversing a single one of the 14 adjudicated decisions changes at least one count in 13
  cases.

**Approved ground-truth labels: 0.** These results cannot be read as accuracy.

## 7. Conclusions supported by the evidence

1. **Full named-question batching is not a general cost optimization.** On representative
   held-out records it cost 10% more overall and was cheaper in only 2 of 9 workloads. It did
   reduce requests by 9%.
2. **Predicate ordering is a first-order cost factor.** On the primary workload, the frozen
   order was the most expensive of six orders. Choosing the order from more reliable
   selectivity evidence is the most promising direction this evidence supports.
3. **Cost-risk-aware verification** reproduced its design behaviour on two representative
   sources:
   - about 16–17% fewer requests than always-separate;
   - a cost change whose interval includes zero (−1.5% on Stage D, −3.4% on M5.3.1);
   - 0–2 of 1,350 representative records differing from always-separate.

   Its cost advantage is not established. Its consistency with separate execution is high,
   but that is not correctness.
4. **Margin-only verification** (fixed_margin, stability_aware) costs more than
   always-separate on representative records.
5. **Correctness** of any strategy relative to human truth is unresolved. The provisional
   human evidence is small, diagnostically selected, and not robust to label interpretation.

## 8. Figures

The figures are in `figures/`. Each has a table view in `figure_data/`.

1. Cost by strategy.
2. Request, token, and cost change.
3. Cost versus disagreement.
4. Repeatability.
5. Workload-specific policy cost.
6. Paired policy cost by source.
7. Reordering and fusion ablation.
8. Human-label sensitivity.
9. Statistical uncertainty.
