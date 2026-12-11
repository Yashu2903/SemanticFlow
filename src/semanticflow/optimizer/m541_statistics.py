"""M5.4.1 statistics: Tango score test, exact operating characteristics, and simulation.

The M5.4 draft sized the confirmatory cohort with the normal approximation
``n = (z_{1-alpha} + z_{power})^2 * p_discordant / margin^2``. That formula assumes the
variance under the alternative equals the observed discordance and ignores the inflated
variance at the non-inferiority boundary, so it is only an approximation. Here the frozen
inferential procedure (one-sided Tango score test for a paired difference of proportions) is
implemented directly and its operating characteristics are computed:

* **exactly**, by enumerating the paired-count distribution (record-level independent units,
  directional discordant-cell probabilities, binomial unresolved-label loss); and
* **by seeded Monte Carlo simulation** of individual records, reported with Monte Carlo
  standard errors and checked against the exact values.

Pure Python (no NumPy/SciPy in this environment). Nothing here reads data or labels.

Notation for one record compared under two methods (policy P, reference S = always-separate):

* ``b`` = records where P is correct and S is incorrect (cell probability ``p10``);
* ``c`` = records where P is incorrect and S is correct (cell probability ``p01``);
* ``n`` = records with determinate human truth; difference ``delta = (b - c) / n``.

Non-inferiority is declared when the lower limit of the two-sided 95% Tango score interval
(equivalently the one-sided 97.5% lower bound) exceeds ``-margin``, i.e. when the score
statistic at ``delta0 = -margin`` exceeds ``z_{0.975}``.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist
from typing import Any

ALPHA_ONE_SIDED = 0.025
NON_INFERIORITY_MARGIN = 0.02
TARGET_POWER = 0.80
Z_ONE_SIDED = NormalDist().inv_cdf(1 - ALPHA_ONE_SIDED)
EXACT_MASS_TOLERANCE = 1e-12
TAIL_STANDARD_DEVIATIONS = 12.0
REQUIRED_N_STABILITY_WINDOW = 25
REQUIRED_N_SEARCH_CAP = 20_000


# ---------------------------------------------------------------------------
# Tango score statistic and interval
# ---------------------------------------------------------------------------


def tango_restricted_mle(b: int, c: int, n: int, delta0: float) -> float:
    """Restricted MLE of ``p01`` under ``p10 - p01 = delta0`` (Tango 1998, closed form).

    It is the non-negative root of ``2n q^2 + W q - c * delta0 * (1 - delta0) = 0`` with
    ``W = -b - c + (2n - b + c) * delta0``.
    """

    _check_counts(b, c, n)
    if not -1.0 < delta0 < 1.0:
        raise ValueError("delta0 must lie strictly between -1 and 1")
    w = -b - c + (2 * n - b + c) * delta0
    radicand = w * w + 8.0 * n * c * delta0 * (1.0 - delta0)
    return (math.sqrt(max(radicand, 0.0)) - w) / (4.0 * n)


def tango_score(b: int, c: int, n: int, delta0: float) -> float:
    """Tango score statistic for H0: ``p10 - p01 = delta0`` (larger favours the policy)."""

    q01 = tango_restricted_mle(b, c, n, delta0)
    variance = n * (2.0 * q01 + delta0 * (1.0 - delta0))
    numerator = b - c - n * delta0
    if variance <= 0.0:
        # Only reachable at delta0 = 0 with b = c = 0: no discordance, no information.
        return 0.0 if numerator == 0 else math.copysign(math.inf, numerator)
    return numerator / math.sqrt(variance)


def tango_interval(
    b: int, c: int, n: int, confidence: float = 1 - 2 * ALPHA_ONE_SIDED
) -> tuple[float, float]:
    """Two-sided Tango score interval for ``delta = p10 - p01`` by bisection inversion."""

    _check_counts(b, c, n)
    if n == 0:
        return (-1.0, 1.0)
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    estimate = (b - c) / n

    def bound(lower: bool) -> float:
        # The score decreases in delta0; find delta0 where it crosses +z (lower) or -z (upper).
        target = z if lower else -z
        low, high = (-1.0 + 1e-12, estimate) if lower else (estimate, 1.0 - 1e-12)
        if lower and tango_score(b, c, n, low) <= target:
            return -1.0
        if not lower and tango_score(b, c, n, high) >= target:
            return 1.0
        for _ in range(200):
            middle = (low + high) / 2
            above = tango_score(b, c, n, middle) > target
            if lower:
                low, high = (middle, high) if above else (low, middle)
            else:
                low, high = (middle, high) if above else (low, middle)
            if high - low < 1e-13:
                break
        return (low + high) / 2

    return bound(lower=True), bound(lower=False)


def noninferiority_test(
    b: int,
    c: int,
    n: int,
    *,
    margin: float = NON_INFERIORITY_MARGIN,
    alpha: float = ALPHA_ONE_SIDED,
) -> dict[str, Any]:
    """One-sided Tango non-inferiority test; the decision uses the score at ``-margin``."""

    _check_counts(b, c, n)
    if n == 0:
        return {
            "records": 0,
            "declared_non_inferior": False,
            "reason": "no records with determinate truth",
        }
    z = NormalDist().inv_cdf(1 - alpha)
    statistic = tango_score(b, c, n, -margin)
    lower, upper = tango_interval(b, c, n, confidence=1 - 2 * alpha)
    return {
        "records": n,
        "policy_only_correct": b,
        "reference_only_correct": c,
        "difference": (b - c) / n,
        "score_at_margin": statistic,
        "critical_value": z,
        "lower_bound_one_sided": lower,
        "upper_bound_two_sided": upper,
        "declared_non_inferior": statistic > z,
    }


def _check_counts(b: int, c: int, n: int) -> None:
    if min(b, c, n) < 0 or b + c > n:
        raise ValueError(f"invalid paired counts b={b} c={c} n={n}")


# ---------------------------------------------------------------------------
# Exact binomial helpers and Clopper-Pearson bounds
# ---------------------------------------------------------------------------


def _log_choose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def binomial_pmf(k: int, n: int, p: float) -> float:
    if k < 0 or k > n:
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    return math.exp(_log_choose(n, k) + k * math.log(p) + (n - k) * math.log1p(-p))


def binomial_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(binomial_pmf(i, n, p) for i in range(k + 1)))


@lru_cache(maxsize=200_000)
def clopper_pearson_upper(successes: int, trials: int, confidence: float = 0.95) -> float:
    """Exact one-sided upper confidence bound for a binomial proportion."""

    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("invalid binomial counts")
    if successes == trials:
        return 1.0
    alpha = 1 - confidence
    low, high = successes / trials, 1.0
    for _ in range(200):
        middle = (low + high) / 2
        if binomial_cdf(successes, trials, middle) > alpha:
            low = middle
        else:
            high = middle
    return (low + high) / 2


@lru_cache(maxsize=200_000)
def clopper_pearson_lower(successes: int, trials: int, confidence: float = 0.95) -> float:
    """Exact one-sided lower confidence bound for a binomial proportion."""

    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("invalid binomial counts")
    if successes == 0:
        return 0.0
    return 1.0 - clopper_pearson_upper(trials - successes, trials, confidence)


# ---------------------------------------------------------------------------
# Exact operating characteristics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedScenario:
    """Directional per-record probabilities of the two discordant cells."""

    p10: float  # policy correct, reference incorrect
    p01: float  # policy incorrect, reference correct

    def __post_init__(self) -> None:
        if self.p10 < 0 or self.p01 < 0 or self.p10 + self.p01 > 1:
            raise ValueError("invalid discordant-cell probabilities")

    @property
    def discordance(self) -> float:
        return self.p10 + self.p01

    @property
    def difference(self) -> float:
        return self.p10 - self.p01

    @classmethod
    def from_discordance(cls, discordance: float, difference: float) -> PairedScenario:
        if abs(difference) > discordance + 1e-15:
            raise ValueError("|difference| cannot exceed the discordance")
        return cls(
            p10=max(0.0, (discordance + difference) / 2),
            p01=max(0.0, (discordance - difference) / 2),
        )


def _critical_c(b: int, n: int, previous: int, margin: float, z: float) -> int:
    """Largest c with a non-inferiority declaration for this b (score decreases in c)."""

    c = max(previous, -1)
    while c + 1 <= n - b and tango_score(b, c + 1, n, -margin) > z:
        c += 1
    while c >= 0 and not tango_score(b, c, n, -margin) > z:
        c -= 1
    return c


def _binomial_cdf_range(upper: int, n: int, p: float) -> float:
    """P(X <= upper) for X ~ Bin(n, p), summing only the non-negligible central range."""

    if upper < 0:
        return 0.0
    if upper >= n or p <= 0.0:
        return 1.0
    mean = n * p
    spread = TAIL_STANDARD_DEVIATIONS * math.sqrt(n * p * (1 - p)) + 10
    start = max(0, int(mean - spread))
    stop = min(upper, int(mean + spread) + 1)
    if stop < start:
        return 0.0 if upper < start else 1.0
    if upper > mean + spread:
        return 1.0
    log_p, log_q = math.log(p), math.log1p(-p)
    base = math.lgamma(n + 1)
    return min(
        1.0,
        sum(
            math.exp(
                base - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q
            )
            for k in range(start, stop + 1)
        ),
    )


def exact_power(
    n: int,
    scenario: PairedScenario,
    *,
    margin: float = NON_INFERIORITY_MARGIN,
    alpha: float = ALPHA_ONE_SIDED,
) -> float:
    """Exact probability of declaring non-inferiority with ``n`` determinate records."""

    if n <= 0:
        return 0.0
    z = NormalDist().inv_cdf(1 - alpha)
    p10, p01 = scenario.p10, scenario.p01
    conditional = p01 / (1 - p10) if p10 < 1 else 0.0
    total = 0.0
    mass = 0.0
    c_star = n
    b = 0
    while b <= n and mass < 1 - EXACT_MASS_TOLERANCE:
        weight = binomial_pmf(b, n, p10)
        mass += weight
        if weight > 0.0:
            c_star = _critical_c(b, n, min(c_star, n - b), margin, z)
            if c_star >= 0:
                total += weight * _binomial_cdf_range(c_star, n - b, conditional)
        elif p10 <= 0.0:
            break
        b += 1
    return min(1.0, total)


class PowerFunction:
    """Memoized exact power for one scenario across numbers of determinate records."""

    def __init__(
        self,
        scenario: PairedScenario,
        *,
        margin: float = NON_INFERIORITY_MARGIN,
        alpha: float = ALPHA_ONE_SIDED,
    ) -> None:
        self.scenario = scenario
        self.margin = margin
        self.alpha = alpha
        self._cache: dict[int, float] = {}

    def __call__(self, n: int) -> float:
        if n not in self._cache:
            self._cache[n] = exact_power(n, self.scenario, margin=self.margin, alpha=self.alpha)
        return self._cache[n]

    def recruited(self, recruited: int, unresolved_rate: float) -> float:
        """Power when each recruited record is independently unresolved (excluded)."""

        if not 0.0 <= unresolved_rate < 1.0:
            raise ValueError("unresolved rate must be in [0, 1)")
        if unresolved_rate == 0.0:
            return self(recruited)
        resolved = 1.0 - unresolved_rate
        mean = recruited * resolved
        spread = TAIL_STANDARD_DEVIATIONS * math.sqrt(recruited * resolved * unresolved_rate) + 5
        low, high = max(0, int(mean - spread)), min(recruited, int(mean + spread) + 1)
        return min(
            1.0,
            sum(binomial_pmf(n, recruited, resolved) * self(n) for n in range(low, high + 1)),
        )


def required_effective_records(
    power: PowerFunction,
    *,
    target: float = TARGET_POWER,
    cap: int = REQUIRED_N_SEARCH_CAP,
    window: int = REQUIRED_N_STABILITY_WINDOW,
) -> int | None:
    """Smallest n with power >= target at n and at every n' in [n, n + window).

    The window guards against the saw-tooth behaviour of discrete tests. ``None`` means the
    target is not reached by ``cap`` records.
    """

    if power(cap) < target:
        return None
    low, high = 0, 8
    while high < cap and power(high) < target:
        low, high = high, min(cap, high * 2)
    while high - low > 1:
        middle = (low + high) // 2
        if power(middle) >= target:
            high = middle
        else:
            low = middle
    candidate = high
    while candidate <= cap:
        failures = [m for m in range(candidate, candidate + window) if power(m) < target]
        if not failures:
            return candidate
        candidate = failures[-1] + 1
    return None


def required_recruited_records(
    power: PowerFunction,
    unresolved_rate: float,
    effective: int | None,
    *,
    target: float = TARGET_POWER,
    window: int = 10,
) -> int | None:
    if effective is None:
        return None
    candidate = max(1, math.floor(effective / (1 - unresolved_rate)) - 15)
    limit = math.ceil(REQUIRED_N_SEARCH_CAP / (1 - unresolved_rate))
    while candidate <= limit:
        failures = [
            m
            for m in range(candidate, candidate + window)
            if power.recruited(m, unresolved_rate) < target
        ]
        if not failures:
            return candidate
        candidate = failures[-1] + 1
    return None


def maximum_supported_discordance(
    effective: int,
    *,
    policy_share: float = 0.5,
    target: float = TARGET_POWER,
    recruited: int | None = None,
    unresolved_rate: float = 0.0,
) -> float:
    """Largest total discordance at which power stays >= target (bisection on D).

    ``policy_share`` is the fraction of discordant records on which the policy is the
    correct method (0.5 means no true difference; 0 means every discordance is adverse).
    """

    def power_at(discordance: float) -> float:
        scenario = PairedScenario(discordance * policy_share, discordance * (1 - policy_share))
        function = PowerFunction(scenario)
        if recruited is not None:
            return function.recruited(recruited, unresolved_rate)
        return function(effective)

    if power_at(1e-6) < target:
        return 0.0
    # Bracket from below (exact enumeration is cheap at small discordance), then bisect.
    low, high = 0.0, 0.005
    while high < 0.5 and power_at(high) >= target:
        low, high = high, min(0.5, high * 2)
    for _ in range(40):
        middle = (low + high) / 2
        if power_at(middle) >= target:
            low = middle
        else:
            high = middle
        if high - low < 2e-6:
            break
    return low


def normal_approximation_records(discordance: float, margin: float = NON_INFERIORITY_MARGIN) -> int:
    """APPROXIMATION ONLY (the M5.4 v1 formula), kept for comparison, never authoritative."""

    z_total = NormalDist().inv_cdf(1 - ALPHA_ONE_SIDED) + NormalDist().inv_cdf(TARGET_POWER)
    return math.ceil(z_total**2 * discordance / margin**2)


# ---------------------------------------------------------------------------
# Monte Carlo simulation of individual records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stratum:
    label: str
    recruited: int
    unresolved_rate: float
    scenario: PairedScenario


def scenario_seed(seed: int, scenario_id: str) -> int:
    """Independent, order-free stream per scenario derived from the frozen seed."""

    return int(hashlib.sha256(f"{seed}|{scenario_id}".encode()).hexdigest()[:16], 16)


def simulate_noninferiority(
    strata: Sequence[Stratum],
    *,
    replications: int,
    seed: int,
    scenario_id: str,
    margin: float = NON_INFERIORITY_MARGIN,
    alpha: float = ALPHA_ONE_SIDED,
) -> dict[str, Any]:
    """Simulate records independently and apply the pooled one-sided Tango test.

    Each record draws one uniform variate U from Python's Mersenne Twister: U < u means its
    human truth is unresolved (excluded, per protocol); otherwise the record falls in the
    policy-only-correct, reference-only-correct, or concordant cell with the stratum's
    probabilities. Strata are pooled for the primary test, as the protocol specifies.
    """

    if replications <= 0:
        raise ValueError("replications must be positive")
    z = NormalDist().inv_cdf(1 - alpha)
    rng = random.Random(scenario_seed(seed, scenario_id))
    draw = rng.random
    thresholds = []
    for stratum in strata:
        unresolved = stratum.unresolved_rate
        first = unresolved + (1 - unresolved) * stratum.scenario.p10
        second = first + (1 - unresolved) * stratum.scenario.p01
        thresholds.append((stratum.recruited, unresolved, first, second))
    declared = 0
    effective_total = 0
    for _ in range(replications):
        n = b = c = 0
        for recruited, unresolved, first, second in thresholds:
            for _record in range(recruited):
                value = draw()
                if value < unresolved:
                    continue
                n += 1
                if value < first:
                    b += 1
                elif value < second:
                    c += 1
        effective_total += n
        if n and tango_score(b, c, n, -margin) > z:
            declared += 1
    estimate = declared / replications
    standard_error = math.sqrt(max(estimate * (1 - estimate), 0.0) / replications)
    return {
        "scenario_id": scenario_id,
        "replications": replications,
        "declared_non_inferior": declared,
        "probability_declared": estimate,
        "monte_carlo_standard_error": standard_error,
        "monte_carlo_95_interval": [
            max(0.0, estimate - 1.96 * standard_error),
            min(1.0, estimate + 1.96 * standard_error),
        ],
        "mean_effective_records": effective_total / replications,
        "stream_seed": scenario_seed(seed, scenario_id),
    }


# ---------------------------------------------------------------------------
# Validation of the interval implementation
# ---------------------------------------------------------------------------


def brute_force_restricted_mle(b: int, c: int, n: int, delta0: float) -> float:
    """Independent check: maximize the constrained multinomial likelihood numerically."""

    concordant = n - b - c
    low = max(0.0, -delta0) + 1e-15
    high = (1 - delta0) / 2 - 1e-15

    def log_likelihood(q01: float) -> float:
        value = 0.0
        if b:
            value += b * math.log(q01 + delta0)
        if c:
            value += c * math.log(q01)
        if concordant:
            value += concordant * math.log(1 - 2 * q01 - delta0)
        return value

    for _ in range(400):
        left = low + (high - low) / 3
        right = high - (high - low) / 3
        if log_likelihood(left) < log_likelihood(right):
            low = left
        else:
            high = right
    return (low + high) / 2


def validate_tango_implementation(
    simulate: Callable[..., dict[str, Any]] = simulate_noninferiority,
    *,
    coverage_replications: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Check the implementation against independent references; returns a report."""

    checks: list[dict[str, Any]] = []
    cases = [
        (3, 7, 100, -0.02),
        (0, 4, 405, -0.02),
        (10, 2, 300, 0.01),
        (5, 5, 50, -0.1),
        (0, 0, 100, -0.05),
        (1, 12, 60, 0.03),
        (25, 40, 900, -0.02),
    ]
    worst = max(
        abs(tango_restricted_mle(*case) - brute_force_restricted_mle(*case)) for case in cases
    )
    checks.append(
        {
            "check": "closed-form restricted MLE equals numerical constrained maximization",
            "cases": len(cases),
            "maximum_absolute_difference": worst,
            "passed": worst < 1e-8,
        }
    )
    mcnemar = [(b, c, n) for b, c, n in ((3, 7, 100), (12, 2, 80), (0, 5, 400), (9, 9, 50))]
    mcnemar_error = max(
        abs(tango_score(b, c, n, 0.0) - (b - c) / math.sqrt(b + c)) for b, c, n in mcnemar
    )
    checks.append(
        {
            "check": "score at delta0 = 0 equals the McNemar statistic (b - c) / sqrt(b + c)",
            "maximum_absolute_difference": mcnemar_error,
            "passed": mcnemar_error < 1e-12,
        }
    )
    zero_cases = []
    for n in (60, 100, 405, 1000):
        z = Z_ONE_SIDED
        analytic = -(z**2) / (n + z**2)
        lower, upper = tango_interval(0, 0, n)
        zero_cases.append(
            {"n": n, "analytic_lower": analytic, "computed_lower": lower, "upper": upper}
        )
    zero_error = max(abs(row["analytic_lower"] - row["computed_lower"]) for row in zero_cases)
    checks.append(
        {
            "check": "zero discordant pairs: lower limit equals the analytic -z^2 / (n + z^2) and "
            "the upper limit its mirror",
            "cases": zero_cases,
            "maximum_absolute_difference": zero_error,
            "passed": zero_error < 1e-9
            and all(abs(row["upper"] + row["computed_lower"]) < 1e-9 for row in zero_cases),
        }
    )
    symmetric = max(
        abs(sum(tango_interval(b, c, n)) + sum(tango_interval(c, b, n)))
        for b, c, n in ((3, 7, 100), (0, 4, 405), (10, 2, 300))
    )
    checks.append(
        {
            "check": "swapping b and c mirrors the interval",
            "maximum_absolute_difference": symmetric,
            "passed": symmetric < 1e-9,
        }
    )
    monotone = True
    for b, c, n in ((3, 7, 100), (0, 4, 405), (1, 12, 60)):
        values = [tango_score(b, c, n, -0.9 + 0.01 * step) for step in range(180)]
        monotone &= all(left > right for left, right in zip(values, values[1:], strict=False))
    for n, b in ((405, 2), (100, 0)):
        values = [tango_score(b, c, n, -0.02) for c in range(0, 40)]
        monotone &= all(left > right for left, right in zip(values, values[1:], strict=False))
    checks.append(
        {
            "check": "score strictly decreases in delta0 and in c (required for test inversion "
            "and the exact enumeration)",
            "passed": monotone,
        }
    )
    consistency = True
    for b in range(0, 6):
        for c in range(0, 14):
            result = noninferiority_test(b, c, 405)
            consistency &= result["declared_non_inferior"] == (
                result["lower_bound_one_sided"] > -NON_INFERIORITY_MARGIN
            )
    checks.append(
        {
            "check": "test decision (score at -margin > z) agrees with interval lower bound "
            "> -margin",
            "passed": consistency,
        }
    )
    coverage = []
    for p10, p01, n in ((0.01, 0.03, 200), (0.05, 0.05, 150), (0.002, 0.004, 405)):
        rng = random.Random(scenario_seed(seed, f"coverage|{p10}|{p01}|{n}"))
        truth = p10 - p01
        covered = 0
        for _ in range(coverage_replications):
            b = c = 0
            for _record in range(n):
                value = rng.random()
                if value < p10:
                    b += 1
                elif value < p10 + p01:
                    c += 1
            lower, _ = tango_interval(b, c, n)
            covered += lower <= truth
        rate = covered / coverage_replications
        coverage.append(
            {
                "p10": p10,
                "p01": p01,
                "n": n,
                "one_sided_lower_coverage": rate,
                "nominal": 1 - ALPHA_ONE_SIDED,
                "replications": coverage_replications,
            }
        )
    checks.append(
        {
            "check": "simulated one-sided lower-bound coverage near the nominal 97.5%",
            "cases": coverage,
            "passed": all(row["one_sided_lower_coverage"] >= 0.955 for row in coverage),
        }
    )
    return {
        "method": "Tango (1998) asymptotic score interval for a paired difference of "
        "proportions; restricted MLE in closed form; limits by bisection inversion",
        "external_software_reference": (
            "none available offline (no R/SciPy/statsmodels); validated against analytic "
            "identities, an independent numerical likelihood maximization, and simulated "
            "coverage"
        ),
        "checks": checks,
        "all_passed": all(check["passed"] for check in checks),
    }


def operating_summary(
    rows: Sequence[Mapping[str, Any]], key: str = "exact_power_planned_recruited"
) -> dict[str, Any]:
    nulls = [row for row in rows if row["hypothesis"] == "NON_INFERIORITY_NULL"]
    return {
        "maximum_type_i_error_exact": max((float(row[key]) for row in nulls), default=None),
        "null_scenarios": len(nulls),
    }


# ---------------------------------------------------------------------------
# Exploratory pilot: operating characteristics and uncertainty-aware gate
# ---------------------------------------------------------------------------

PROCEED_TO_DESIGN_REVIEW = "PROCEED_TO_DESIGN_REVIEW"
MORE_PILOT_EVIDENCE_REQUIRED = "MORE_PILOT_EVIDENCE_REQUIRED"
REPRESENTATIVE_SAMPLE_EXPANSION_REQUIRED = "REPRESENTATIVE_SAMPLE_EXPANSION_REQUIRED"
STATISTICAL_DESIGN_NOT_SUPPORTED = "STATISTICAL_DESIGN_NOT_SUPPORTED"
GATE_OUTCOMES = (
    PROCEED_TO_DESIGN_REVIEW,
    MORE_PILOT_EVIDENCE_REQUIRED,
    REPRESENTATIVE_SAMPLE_EXPANSION_REQUIRED,
    STATISTICAL_DESIGN_NOT_SUPPORTED,
)
NEUTRAL_SHARE = 0.5
ADVERSE_SHARE = 0.25


def supported_discordance_table(
    effective_grid: Sequence[int],
    shares: Sequence[float] = (NEUTRAL_SHARE, ADVERSE_SHARE, 0.0),
    *,
    target: float = TARGET_POWER,
) -> dict[str, dict[str, float]]:
    """Largest total discordance with exact power >= target, per effective size and share."""

    return {
        f"{share:.2f}": {
            str(n): maximum_supported_discordance(n, policy_share=share, target=target)
            for n in effective_grid
        }
        for share in shares
    }


def lookup_supported(
    table: Mapping[str, Mapping[str, float]], effective: int, share: float
) -> float:
    """Conservative lookup: the tabulated size at or below ``effective`` (0 if none)."""

    column = table[f"{share:.2f}"]
    sizes = sorted(int(key) for key in column)
    eligible = [size for size in sizes if size <= effective]
    return column[str(eligible[-1])] if eligible else 0.0


@dataclass(frozen=True)
class PilotObservation:
    records_planned: int
    records_with_complete_counterfactuals: int
    discordant_records: int
    per_workload: Mapping[str, tuple[int, int]]
    labeled_records: int = 0
    unresolved_records: int = 0
    policy_only_correct: int | None = None
    reference_only_correct: int | None = None
    decision_recorded_before_confirmatory_outcomes: bool = True
    uses_confirmatory_labels_or_outcomes: bool = False


@dataclass(frozen=True)
class PilotGateConfig:
    supported_table: Mapping[str, Mapping[str, float]]
    planned_recruited: int = 450
    planning_unresolved_rate: float = 0.10
    feasible_maximum_recruited: int = 1500
    minimum_complete_fraction: float = 0.95
    confidence: float = 0.95
    maximum_unresolved_rate: float = 0.40
    expansion_step: int = 30


def evaluate_pilot_gate(observation: PilotObservation, config: PilotGateConfig) -> dict[str, Any]:
    """Pre-registered pilot gate; it never authorizes execution or declares adequate power.

    Uses the exact one-sided Clopper-Pearson bounds of the record-level decision discordance
    (primary policy versus always-separate on the same observed actions), the planning or
    observed-upper-bound unresolved rate (whichever is larger), workload-level lower bounds,
    directional correctness evidence only to make the assumption more conservative, and the
    exact Tango power table (largest supported discordance for an effective size).
    """

    if observation.uses_confirmatory_labels_or_outcomes:
        raise ValueError("the pilot gate must not use confirmatory labels or outcomes")
    if not observation.decision_recorded_before_confirmatory_outcomes:
        raise ValueError("pilot decisions must be recorded before confirmatory outcome analysis")
    reasons: list[str] = []
    complete = observation.records_with_complete_counterfactuals
    base = {
        "authorizes_live_execution": False,
        "declares_study_adequately_powered": False,
        "requires_recorded_human_decision": True,
        "pilot_records_pooled_into_confirmatory_analysis": False,
    }
    if complete <= 0 or complete < config.minimum_complete_fraction * observation.records_planned:
        return {
            **base,
            "outcome": MORE_PILOT_EVIDENCE_REQUIRED,
            "reasons": ["counterfactual evidence incomplete for the pilot"],
        }
    unresolved = config.planning_unresolved_rate
    if observation.labeled_records:
        unresolved_upper = clopper_pearson_upper(
            observation.unresolved_records, observation.labeled_records, config.confidence
        )
        unresolved = max(unresolved, unresolved_upper)
        reasons.append(f"unresolved rate used: {unresolved:.4f} (planning or observed upper)")
    share = NEUTRAL_SHARE
    if (
        observation.policy_only_correct is not None
        and observation.reference_only_correct is not None
        and observation.reference_only_correct > observation.policy_only_correct
    ):
        share = ADVERSE_SHARE
        reasons.append("directional evidence is adverse: conservative 1:3 split assumed")
    x = observation.discordant_records
    upper = clopper_pearson_upper(x, complete, config.confidence)
    lower = clopper_pearson_lower(x, complete, config.confidence)

    def supported(recruited: int) -> float:
        return lookup_supported(
            config.supported_table, math.floor(recruited * (1 - unresolved)), share
        )

    planned = supported(config.planned_recruited)
    feasible = supported(config.feasible_maximum_recruited)
    workload_lower = {
        workload: clopper_pearson_lower(d, n, config.confidence) if n else 0.0
        for workload, (n, d) in sorted(observation.per_workload.items())
    }
    flagged = sorted(w for w, value in workload_lower.items() if value > planned)
    detail = {
        **base,
        "observed_discordance": x / complete,
        "discordance_upper_bound": upper,
        "discordance_lower_bound": lower,
        "confidence_one_sided": config.confidence,
        "unresolved_rate_assumed": unresolved,
        "policy_share_of_discordance_assumed": share,
        "supported_discordance_planned_design": planned,
        "supported_discordance_feasible_maximum": feasible,
        "workload_lower_bounds": workload_lower,
        "workloads_exceeding_planned_support": flagged,
    }
    if unresolved > config.maximum_unresolved_rate:
        return {
            **detail,
            "outcome": STATISTICAL_DESIGN_NOT_SUPPORTED,
            "reasons": reasons + ["label resolution too low for the planned design"],
        }
    if lower > feasible or any(workload_lower[w] > feasible for w in flagged):
        return {
            **detail,
            "outcome": STATISTICAL_DESIGN_NOT_SUPPORTED,
            "reasons": reasons
            + ["discordance is credibly above what the feasible maximum cohort supports"],
        }
    if lower > planned or flagged:
        recommended = next(
            (
                size
                for size in range(
                    config.planned_recruited,
                    config.feasible_maximum_recruited + 1,
                    config.expansion_step,
                )
                if supported(size) >= upper
            ),
            config.feasible_maximum_recruited,
        )
        return {
            **detail,
            "outcome": REPRESENTATIVE_SAMPLE_EXPANSION_REQUIRED,
            "recommended_recruited_records_for_human_decision": recommended,
            "recommended_size_supports_upper_bound": supported(recommended) >= upper,
            "reasons": reasons
            + ["discordance is credibly above what the planned cohort supports"]
            + ([f"workload-level excess: {flagged}"] if flagged else []),
        }
    if upper <= planned:
        return {
            **detail,
            "outcome": PROCEED_TO_DESIGN_REVIEW,
            "reasons": reasons
            + ["the upper confidence bound is within what the planned cohort supports"],
        }
    needed = _pilot_total_for_bound(x / complete, complete, planned, config.confidence)
    return {
        **detail,
        "outcome": MORE_PILOT_EVIDENCE_REQUIRED,
        "additional_separately_sampled_pilot_records_if_rate_holds": (
            None if needed is None else needed - complete
        ),
        "reasons": reasons
        + [
            "uncertainty too large: the upper bound exceeds the planned support while the lower "
            "bound does not"
        ],
    }


def _pilot_total_for_bound(
    rate: float, start: int, bound: float, confidence: float, cap: int = 20_000
) -> int | None:
    """Smallest total pilot size whose exact upper bound at the observed rate is <= bound."""

    def ok(total: int) -> bool:
        return clopper_pearson_upper(math.floor(rate * total), total, confidence) <= bound

    if rate >= bound or not ok(cap):
        return None
    low, high = start, start
    while not ok(high):
        low, high = high, min(cap, high * 2)
    while high - low > 1:
        middle = (low + high) // 2
        if ok(middle):
            high = middle
        else:
            low = middle
    return high


def pilot_operating_characteristics(
    records: int,
    rates: Sequence[float],
    *,
    workloads: int,
    current_rule_threshold: float,
    planned_supported: float,
    gate: Callable[[int, Mapping[str, tuple[int, int]]], str] | None = None,
) -> dict[str, Any]:
    """Exact binomial behaviour of a pilot of ``records`` independent records."""

    current_trigger = math.floor(current_rule_threshold * records) + 1
    per_workload = records // workloads
    cache: dict[tuple[int, ...], str] = {}
    rows = []
    for rate in rates:
        zero = binomial_pmf(0, records, rate)
        one = binomial_pmf(1, records, rate)
        trigger = 1 - binomial_cdf(current_trigger - 1, records, rate)
        allow = 1 - trigger
        row = {
            "true_discordance": rate,
            "probability_zero_discordant": zero,
            "probability_one_discordant": one,
            "probability_two_or_more_discordant": 1 - zero - one,
            "probability_current_rule_triggers_expansion": trigger,
            "probability_current_rule_allows_current_size": allow,
            "current_size_adequate_at_this_rate": rate <= planned_supported,
            "probability_current_rule_incorrectly_allows": allow
            if rate > planned_supported
            else 0.0,
            "probability_current_rule_unnecessarily_expands": trigger
            if rate <= planned_supported
            else 0.0,
            "probability_every_workload_shows_zero": binomial_pmf(0, per_workload, rate)
            ** workloads,
        }
        if gate is not None:
            outcomes: Counter = Counter()
            pmf = [binomial_pmf(k, per_workload, rate) for k in range(per_workload + 1)]
            for counts in _workload_counts(per_workload, workloads):
                weight = 1.0
                for count in counts:
                    weight *= pmf[count]
                if weight < 1e-15:
                    continue
                key = tuple(sorted(counts))
                if key not in cache:
                    cache[key] = gate(
                        sum(counts),
                        {f"w{i}": (per_workload, count) for i, count in enumerate(counts)},
                    )
                outcomes[cache[key]] += weight
            row["revised_gate_outcome_probabilities"] = {
                name: outcomes.get(name, 0.0) for name in GATE_OUTCOMES
            }
        rows.append(row)
    bounds = [
        {
            "observed_discordant": x,
            "records": records,
            "one_sided_95_upper": clopper_pearson_upper(x, records, 0.95),
            "one_sided_97_5_upper": clopper_pearson_upper(x, records, 0.975),
            "one_sided_95_lower": clopper_pearson_lower(x, records, 0.95),
        }
        for x in range(0, 7)
    ]
    return {
        "records": records,
        "records_per_workload": per_workload,
        "current_rule": (
            f"expand if observed discordance > {current_rule_threshold:.4f}, i.e. at least "
            f"{current_trigger} discordant of {records}"
        ),
        "scenarios": rows,
        "exact_bounds_by_observed_count": bounds,
        "per_workload_zero_event_upper_95": clopper_pearson_upper(0, per_workload, 0.95),
    }


def _workload_counts(per_workload: int, workloads: int):
    if workloads == 1:
        for count in range(per_workload + 1):
            yield (count,)
        return
    for count in range(per_workload + 1):
        for rest in _workload_counts(per_workload, workloads - 1):
            yield (count, *rest)


def pilot_size_for_proceed(
    true_rate: float,
    planned_supported: float,
    *,
    target_probability: float = 0.80,
    confidence: float = 0.95,
    step: int = 15,
    cap: int = 6000,
) -> int | None:
    """Smallest pilot size whose exact upper bound is <= the supported discordance with
    probability >= target when the true rate is ``true_rate`` (pooled; homogeneous)."""

    for records in range(step, cap + 1, step):
        allowed = -1
        while (
            allowed + 1 <= records
            and clopper_pearson_upper(allowed + 1, records, confidence) <= planned_supported
        ):
            allowed += 1
        if allowed < 0:
            continue
        if binomial_cdf(allowed, records, true_rate) >= target_probability:
            return records
    return None
