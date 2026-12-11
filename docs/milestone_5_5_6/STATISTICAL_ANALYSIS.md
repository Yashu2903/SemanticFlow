# M5.5–M5.6 Statistical Analysis

## Units and dependence

- **The record is the independent unit.** In M5.3.2, the three repetitions of a record are
  averaged into one record-level value before any interval is computed. Repeated calls are
  never counted as records; `policy_comparison.csv` reports 32 records and 96 trials.
- **Shared observations.** Strategies on the same record share the same observed provider
  responses (counterfactual replay), so every strategy comparison is paired.
- **Dependence.** Comparisons within a source share records and operators. Nominal intervals
  are not adjusted for multiplicity.

## Methods

| Quantity | Method |
|---|---|
| Mean paired difference | percentile 95% bootstrap over records; 2,000 resamples |
| Relative change (cost, requests, tokens) | ratio of summed values minus 1; the same paired record resampling |
| Proportions (discordance, unavailability) | exact Clopper–Pearson 95% two-sided intervals |
| Repetition variability | record-cluster bootstrap of per-record flip shares (M5.3.2); exact intervals for record-level policy variation |
| Tail risk | empirical 90% CVaR of per-record cost (`m533_stability.empirical_cvar`) |
| Order ranks | competition ranking: ties share the lower rank |

**Seeds.** Every bootstrap stream is seeded from SHA-256 of the base seed (55601) and a
comparison label. Results are therefore deterministic and independent of evaluation order.

**Unavailable outcomes.** A policy outcome is unavailable when an exact recorded verification
is missing, or when it would exceed the frozen M5.3.2 reservation (amendment A6 semantics).
Such outcomes are reported with their reason and never imputed. Paired comparisons use
complete records only, and the number excluded is recorded.

## Coverage of each comparison

| Comparison | Records | Coverage notes |
|---|---:|---|
| Stage D plans | 400 per workload, 9 workloads | complete; hybrids measured in 6 workloads |
| Stage D policies | 1,200 | 1 stability-aware outcome unavailable (reservation) |
| M5.3.1 policies | 150 + 150 | complete |
| M5.3.2 policies | 32 (96 trials) | complete; development partition is in-sample for the frozen profile, so the 16 evaluation-partition records are also reported separately |
| Human labels | 16 records, 40 items | 1 query unresolved under combined labels; reviewer-specific coverage differs |
| M5 fusion pilot | 40 or 10 per operator | pilot records |

## Key uncertainty statements

**Full batching versus existing adaptive** (Stage D):

- Every workload's 95% interval excludes zero.
- It is cheaper in 2 workloads and costlier in 7.
- The SMS security workload has a near-degenerate interval because the paired difference is
  nearly constant across records.

**Cost-risk-aware versus always-separate:**

| Source | Cost change (95% CI) | Interval |
|---|---|---|
| Stage D | −1.5% [−3.5, +0.5] | includes zero |
| M5.3.1 representative | −3.4% [−8.6, +2.2] | includes zero |

The request reduction is unambiguous: −16.0% [−17.8, −14.2] on Stage D.

**Decision discordance with always-separate.** The exact upper bounds for cost-risk-aware are:

| Source | Discordance | Exact upper bound |
|---|---:|---:|
| Stage D | 2 of 1,200 | 0.60% |
| M5.3.1 representative | 0 of 150 | 2.43% |

**Repeatability.** Single-predicate operators changed decisions in 8.0% of targeted
record-predicate pairs [3.1, 14.1%], and the batch operator in 3.4% [0, 8.3%]. Separate
execution is itself not a stable reference near the threshold.

## Agreement versus correctness

`record_query_discordance_vs_separate` measures agreement with another model execution
strategy. A policy can agree perfectly with always-separate and still be wrong. Human-label
metrics (`human_label_*.csv`) are the only correctness-oriented evidence, and they are:

- provisional (0 approved labels);
- diagnostically selected (16 records);
- not robust to label interpretation.

## Threats to validity

- Stage D records were used to motivate later policies (exposed), so M5.3.1 is the only fresh
  replication.
- Provider drift between sessions (M5.1 → M5.3.1 → M5.3.2) cannot be excluded.
- Post-hoc oracles (best order, best hybrid) are selected on the evaluation data.
- Output tokens are free under the frozen price. Batching's +75% output tokens would raise its
  cost under an output-priced tariff.
- The designs are workload-stratified, not traffic-weighted.
