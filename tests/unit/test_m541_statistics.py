from __future__ import annotations

import math
from statistics import NormalDist

import pytest

from semanticflow.optimizer.m541_statistics import (
    ADVERSE_SHARE,
    MORE_PILOT_EVIDENCE_REQUIRED,
    NEUTRAL_SHARE,
    PROCEED_TO_DESIGN_REVIEW,
    REPRESENTATIVE_SAMPLE_EXPANSION_REQUIRED,
    STATISTICAL_DESIGN_NOT_SUPPORTED,
    PairedScenario,
    PilotGateConfig,
    PilotObservation,
    PowerFunction,
    Stratum,
    binomial_cdf,
    brute_force_restricted_mle,
    clopper_pearson_lower,
    clopper_pearson_upper,
    evaluate_pilot_gate,
    exact_power,
    lookup_supported,
    maximum_supported_discordance,
    noninferiority_test,
    normal_approximation_records,
    pilot_operating_characteristics,
    pilot_size_for_proceed,
    required_effective_records,
    scenario_seed,
    simulate_noninferiority,
    supported_discordance_table,
    tango_interval,
    tango_restricted_mle,
    tango_score,
    validate_tango_implementation,
)

Z = NormalDist().inv_cdf(0.975)


@pytest.fixture(scope="module")
def table() -> dict:
    return supported_discordance_table([60, 135, 405, 900, 1350])


def _gate(table, x, per=None, records=60, **kwargs):
    per = per or {"a": (records // 3, x), "b": (records // 3, 0), "c": (records // 3, 0)}
    observation = PilotObservation(records, kwargs.pop("complete", records), x, per, **kwargs)
    return evaluate_pilot_gate(observation, PilotGateConfig(supported_table=table))


# ---------------------------------------------------------------------------
# Tango interval validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [(3, 7, 100, -0.02), (0, 4, 405, -0.02), (10, 2, 300, 0.01), (1, 12, 60, 0.03)],
)
def test_restricted_mle_matches_independent_numerical_maximization(case) -> None:
    assert tango_restricted_mle(*case) == pytest.approx(brute_force_restricted_mle(*case), abs=1e-8)


def test_score_at_zero_is_the_mcnemar_statistic() -> None:
    for b, c, n in ((3, 7, 100), (12, 2, 80), (0, 5, 400)):
        assert tango_score(b, c, n, 0.0) == pytest.approx((b - c) / math.sqrt(b + c))


def test_zero_discordance_interval_matches_the_analytic_limit() -> None:
    for n in (60, 405, 1000):
        lower, upper = tango_interval(0, 0, n)
        assert lower == pytest.approx(-(Z**2) / (n + Z**2), abs=1e-9)
        assert upper == pytest.approx(-lower, abs=1e-9)


def test_interval_boundary_behaviour() -> None:
    assert tango_interval(0, 0, 0) == (-1.0, 1.0)
    lower, upper = tango_interval(50, 0, 50)
    assert 0 < lower < upper <= 1.0
    lower, upper = tango_interval(0, 50, 50)
    assert -1.0 <= lower < upper < 0
    for b, c, n in ((3, 7, 100), (20, 1, 120)):
        lower, upper = tango_interval(b, c, n)
        assert lower <= (b - c) / n <= upper
    with pytest.raises(ValueError):
        tango_interval(5, 6, 10)


def test_decision_uses_one_sided_alpha_and_agrees_with_interval() -> None:
    result = noninferiority_test(0, 2, 405)
    assert result["critical_value"] == pytest.approx(Z)  # one-sided 0.025, not 0.05
    assert result["critical_value"] > NormalDist().inv_cdf(0.95)
    for c in range(0, 15):
        outcome = noninferiority_test(1, c, 405)
        assert outcome["declared_non_inferior"] == (outcome["lower_bound_one_sided"] > -0.02)
    assert noninferiority_test(0, 0, 0)["declared_non_inferior"] is False


def test_implementation_validation_report_passes() -> None:
    report = validate_tango_implementation(coverage_replications=500)
    assert report["all_passed"], report


# ---------------------------------------------------------------------------
# Exact operating characteristics
# ---------------------------------------------------------------------------


def test_directional_scenarios_are_validated() -> None:
    scenario = PairedScenario.from_discordance(0.02, -0.01)
    assert scenario.p10 == pytest.approx(0.005) and scenario.p01 == pytest.approx(0.015)
    with pytest.raises(ValueError):
        PairedScenario.from_discordance(0.01, -0.02)


def test_type_one_error_is_controlled_under_the_null() -> None:
    for discordance in (0.02, 0.04, 0.06):
        boundary = exact_power(405, PairedScenario.from_discordance(discordance, -0.02))
        assert boundary <= 0.03
        inferior = exact_power(405, PairedScenario.from_discordance(max(discordance, 0.03), -0.03))
        assert inferior < boundary + 1e-9


def test_power_under_alternatives_and_direction() -> None:
    low = exact_power(405, PairedScenario.from_discordance(0.0025, 0.0))
    assert low > 0.98
    neutral = exact_power(405, PairedScenario.from_discordance(0.02, 0.0))
    adverse = exact_power(405, PairedScenario.from_discordance(0.02, -0.01))
    favourable = exact_power(405, PairedScenario.from_discordance(0.02, 0.005))
    assert favourable > neutral > adverse
    assert neutral == pytest.approx(0.6895, abs=0.002)


def test_required_records_exceed_the_v1_normal_approximation() -> None:
    function = PowerFunction(PairedScenario.from_discordance(0.02, 0.0))
    required = required_effective_records(function)
    assert required is not None and required > normal_approximation_records(0.02) == 393
    assert function(required) >= 0.8
    assert all(function(n) >= 0.8 for n in range(required, required + 25))


def test_unresolved_labels_reduce_power() -> None:
    function = PowerFunction(PairedScenario.from_discordance(0.01, 0.0))
    values = [function.recruited(450, u) for u in (0.0, 0.1, 0.2, 0.3)]
    assert values == sorted(values, reverse=True)
    assert function.recruited(450, 0.0) == function(450)


def test_supported_discordance_is_monotone_in_direction_and_size() -> None:
    neutral = maximum_supported_discordance(405)
    adverse = maximum_supported_discordance(405, policy_share=ADVERSE_SHARE)
    worst = maximum_supported_discordance(405, policy_share=0.0)
    assert neutral > adverse > worst > 0
    assert maximum_supported_discordance(900) > neutral
    assert neutral == pytest.approx(0.0133, abs=5e-4)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def _simulate(scenario_id="s", replications=2000, seed=54101, unresolved=0.1, d=0.02):
    return simulate_noninferiority(
        [Stratum("pooled", 450, unresolved, PairedScenario.from_discordance(d, 0.0))],
        replications=replications,
        seed=seed,
        scenario_id=scenario_id,
    )


def test_simulation_is_reproducible_from_the_frozen_seed() -> None:
    first = _simulate()
    assert first == _simulate()
    assert _simulate(scenario_id="other")["stream_seed"] != first["stream_seed"]
    assert scenario_seed(54101, "s") == first["stream_seed"]


def test_monte_carlo_uncertainty_and_agreement_with_exact() -> None:
    result = _simulate(replications=4000)
    p = result["probability_declared"]
    assert result["monte_carlo_standard_error"] == pytest.approx(math.sqrt(p * (1 - p) / 4000))
    exact = PowerFunction(PairedScenario.from_discordance(0.02, 0.0)).recruited(450, 0.1)
    assert abs(p - exact) < 4 * math.sqrt(exact * (1 - exact) / 4000)
    assert result["mean_effective_records"] == pytest.approx(405, abs=2)


def test_workload_stratified_simulation_pools_strata() -> None:
    strata = [
        Stratum("w1", 150, 0.1, PairedScenario.from_discordance(0.03, 0.0)),
        Stratum("w2", 150, 0.1, PairedScenario(0.0, 0.0)),
        Stratum("w3", 150, 0.25, PairedScenario(0.0, 0.0)),
    ]
    result = simulate_noninferiority(strata, replications=1000, seed=1, scenario_id="strat")
    assert result["mean_effective_records"] == pytest.approx(135 + 135 + 112.5, abs=2)
    assert 0 < result["probability_declared"] <= 1
    with pytest.raises(ValueError):
        simulate_noninferiority(strata, replications=0, seed=1, scenario_id="x")


# ---------------------------------------------------------------------------
# Exact binomial bounds and the pilot
# ---------------------------------------------------------------------------


def test_clopper_pearson_bounds() -> None:
    assert clopper_pearson_upper(0, 60) == pytest.approx(1 - 0.05 ** (1 / 60))
    assert clopper_pearson_lower(0, 60) == 0.0
    assert clopper_pearson_upper(60, 60) == 1.0
    assert clopper_pearson_lower(3, 40) == pytest.approx(1 - clopper_pearson_upper(37, 40))
    upper = clopper_pearson_upper(2, 60)
    assert binomial_cdf(2, 60, upper) == pytest.approx(0.05, abs=1e-6)
    with pytest.raises(ValueError):
        clopper_pearson_upper(5, 3)


def test_pilot_zero_one_two_and_several_disagreements(table) -> None:
    zero = _gate(table, 0)
    assert zero["outcome"] == MORE_PILOT_EVIDENCE_REQUIRED
    assert zero["discordance_upper_bound"] == pytest.approx(clopper_pearson_upper(0, 60))
    assert zero["additional_separately_sampled_pilot_records_if_rate_holds"] > 0
    one = _gate(table, 1)
    assert one["outcome"] == MORE_PILOT_EVIDENCE_REQUIRED
    spread = _gate(table, 2, {"a": (20, 1), "b": (20, 1), "c": (20, 0)})
    assert spread["outcome"] == MORE_PILOT_EVIDENCE_REQUIRED
    concentrated = _gate(table, 2, {"a": (20, 2), "b": (20, 0), "c": (20, 0)})
    assert concentrated["outcome"] == REPRESENTATIVE_SAMPLE_EXPANSION_REQUIRED
    several = _gate(table, 12, {"a": (20, 4), "b": (20, 4), "c": (20, 4)})
    assert several["outcome"] == STATISTICAL_DESIGN_NOT_SUPPORTED


def test_large_clean_pilot_can_proceed_but_never_authorizes(table) -> None:
    result = _gate(table, 0, records=900, per={"a": (300, 0), "b": (300, 0), "c": (300, 0)})
    assert result["outcome"] == PROCEED_TO_DESIGN_REVIEW
    for outcome in (result, _gate(table, 0), _gate(table, 12)):
        assert outcome["authorizes_live_execution"] is False
        assert outcome["declares_study_adequately_powered"] is False
        assert outcome["pilot_records_pooled_into_confirmatory_analysis"] is False
        assert outcome["requires_recorded_human_decision"] is True


def test_pilot_gate_refuses_confirmatory_labels_and_unrecorded_decisions(table) -> None:
    with pytest.raises(ValueError, match="confirmatory"):
        _gate(table, 0, uses_confirmatory_labels_or_outcomes=True)
    with pytest.raises(ValueError, match="recorded before"):
        _gate(table, 0, decision_recorded_before_confirmatory_outcomes=False)


def test_pilot_gate_conservative_inputs(table) -> None:
    incomplete = _gate(table, 0, complete=50)
    assert incomplete["outcome"] == MORE_PILOT_EVIDENCE_REQUIRED
    adverse = _gate(table, 0, policy_only_correct=0, reference_only_correct=1)
    assert adverse["policy_share_of_discordance_assumed"] == ADVERSE_SHARE
    favourable = _gate(table, 0, policy_only_correct=3, reference_only_correct=0)
    assert favourable["policy_share_of_discordance_assumed"] == NEUTRAL_SHARE
    unresolved = _gate(table, 0, labeled_records=60, unresolved_records=40)
    assert unresolved["outcome"] == STATISTICAL_DESIGN_NOT_SUPPORTED
    assert lookup_supported(table, 404, NEUTRAL_SHARE) == table["0.50"]["135"]


def test_pilot_operating_characteristics_for_true_rates(table) -> None:
    planned = lookup_supported(table, 405, NEUTRAL_SHARE)

    def gate(x, per):
        return evaluate_pilot_gate(
            PilotObservation(60, 60, x, per), PilotGateConfig(supported_table=table)
        )["outcome"]

    result = pilot_operating_characteristics(
        60,
        (0.005, 0.01, 0.02, 0.03, 0.05, 0.10),
        workloads=3,
        current_rule_threshold=0.020639888172962917,
        planned_supported=planned,
        gate=gate,
    )
    assert result["current_rule"].endswith("at least 2 discordant of 60")
    for row in result["scenarios"]:
        total = (
            row["probability_zero_discordant"]
            + row["probability_one_discordant"]
            + row["probability_two_or_more_discordant"]
        )
        assert total == pytest.approx(1.0)
        assert row["probability_current_rule_triggers_expansion"] == pytest.approx(
            row["probability_two_or_more_discordant"]
        )
        assert sum(row["revised_gate_outcome_probabilities"].values()) == pytest.approx(1.0)
        assert row["revised_gate_outcome_probabilities"][PROCEED_TO_DESIGN_REVIEW] == 0.0
    by_rate = {row["true_discordance"]: row for row in result["scenarios"]}
    assert by_rate[0.02]["probability_current_rule_incorrectly_allows"] > 0.6
    assert result["exact_bounds_by_observed_count"][0]["one_sided_95_upper"] == pytest.approx(
        0.0487, abs=1e-4
    )


def test_pilot_size_needed_grows_with_true_rate(table) -> None:
    planned = lookup_supported(table, 405, NEUTRAL_SHARE)
    sizes = [pilot_size_for_proceed(rate, planned) for rate in (0.00167, 0.0025, 0.005)]
    assert all(size is not None for size in sizes)
    assert sizes == sorted(sizes)
    assert sizes[0] > 60
