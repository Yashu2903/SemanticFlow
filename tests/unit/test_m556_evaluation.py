from __future__ import annotations

import re

import pytest

from semanticflow.optimizer import m556_evaluation as evaluation
from semanticflow.optimizer import m556_figures as figures
from semanticflow.optimizer.m533_stability import (
    ActionObservation,
    ReplayTrial,
    frozen_policy_specs,
)


def _action(action_id: str, probabilities: dict[str, float], cost: float = 1e-5):
    return ActionObservation(
        action_id=action_id,
        predicate_ids=tuple(probabilities),
        probabilities=probabilities,
        decisions={k: v >= 0.5 for k, v in probabilities.items()},
        input_tokens=int(cost * 1e6 / 0.042),
        output_tokens=10,
        cost_usd=cost,
        reserved_cost_usd=cost,
    )


def _trial(record: str, repetition: int, batch: dict[str, float], separate: dict[str, float]):
    return ReplayTrial(
        record_id=record,
        workload_id="w",
        group="g",
        source_stratum="s",
        repetition=repetition,
        predicate_ids=tuple(batch),
        batch=_action(f"{record}-{repetition}-batch", batch, 2e-5),
        separate={p: _action(f"{record}-{repetition}-{p}", {p: v}) for p, v in separate.items()},
    )


def test_bootstrap_is_deterministic_and_brackets_the_mean() -> None:
    values = [float(i % 7) for i in range(200)]
    first = evaluation.bootstrap_mean(values, "label")
    assert first == evaluation.bootstrap_mean(values, "label")
    assert first != evaluation.bootstrap_mean(values, "other")
    assert first[0] <= sum(values) / len(values) <= first[1]
    assert evaluation.bootstrap_mean([1.0], "x") is None


def test_paired_difference_and_relative_change() -> None:
    left = [1.0, 2.0, 3.0, 4.0]
    right = [1.0, 1.0, 3.0, 3.0]
    result = evaluation.paired(left, right, "p")
    assert result["mean_difference"] == pytest.approx(-0.5)
    assert result["relative_change"] == pytest.approx(8 / 10 - 1)
    assert result["records_right_lower"] == 2 and result["records_tied"] == 2
    low, high = result["relative_change_95ci"]
    assert low <= result["relative_change"] <= high
    with pytest.raises(ValueError):
        evaluation.paired([1.0], [1.0, 2.0], "bad")


def test_proportion_uses_exact_interval() -> None:
    result = evaluation.proportion(0, 300)
    assert result["rate"] == 0 and result["exact_95ci"][0] == 0
    assert 0.0099 < result["exact_95ci"][1] < 0.0125
    assert evaluation.proportion(0, 0)["exact_95ci"] is None


def test_repetitions_are_averaged_within_records_not_counted_as_records() -> None:
    rows = []
    for cost in (1.0, 3.0):
        rows.append({"policy": "p", "record_id": "r1", "available": True, "cost_usd": cost})
    rows.append({"policy": "p", "record_id": "r2", "available": True, "cost_usd": 5.0})
    means = evaluation._record_means(rows, "p", "cost_usd")
    assert means == {"r1": 2.0, "r2": 5.0}
    rows.append({"policy": "p", "record_id": "r2", "available": False})
    assert evaluation._record_means(rows, "p", "cost_usd")["r2"] is None


class _Profile:
    estimates: dict = {}
    reserved_costs: dict = {}
    global_ordinal_risk = 0.0
    fingerprint = "synthetic"


def test_unavailable_outcomes_are_reported_not_imputed() -> None:
    trial = ReplayTrial(
        record_id="r",
        workload_id="w",
        group="g",
        source_stratum="s",
        repetition=1,
        predicate_ids=("a", "b"),
        batch=_action("b", {"a": 0.9, "b": 0.9}),
        separate={"a": _action("a", {"a": 0.9})},
    )
    specs = [s for s in frozen_policy_specs() if s.name == "always_separate"]
    rows = evaluation.replay_source([trial], _Profile(), "src", specs)
    assert rows[0]["available"] is False
    assert rows[0]["unavailable_reason"].startswith("UNAVAILABLE_")
    assert "cost_usd" not in rows[0]


def test_separate_and_batch_replay_on_synthetic_trials() -> None:
    trials = [_trial("r", 1, {"a": 0.9, "b": 0.4}, {"a": 0.9, "b": 0.6})]
    specs = [s for s in frozen_policy_specs() if s.name in {"always_separate", "always_batch"}]
    latency = {"r-1-batch": 0.5, "r-1-a": 0.2}
    rows = {
        r["policy"]: r
        for r in evaluation.replay_source(trials, _Profile(), "s", specs, latency=latency)
    }
    assert rows["always_batch"]["final_query"] is False
    assert rows["always_separate"]["final_query"] is True
    assert rows["always_batch"]["query_differs_from_separate"] is True
    assert rows["always_batch"]["physical_requests"] == 1
    assert rows["always_separate"]["physical_requests"] == 2
    assert rows["always_batch"]["latency_seconds_sequential"] == 0.5
    assert rows["always_separate"]["latency_seconds_sequential"] is None


def test_frozen_policies_are_not_modified_and_variants_are_labelled() -> None:
    frozen = {spec.name: spec for spec in frozen_policy_specs()}
    assert frozen["cost_risk_aware"].margin == 0.10
    assert frozen["cost_risk_aware"].minimum_ordinal_score == 0.60
    assert frozen["fixed_margin_0_05"].margin == 0.05
    variants = evaluation.sensitivity_specs()
    assert all(spec.name.startswith("sens_") for spec in variants)
    assert not {spec.name for spec in variants} & set(frozen)
    assert len(variants) == 2 * len(evaluation.MARGIN_GRID) + len(evaluation.VERIFICATION_CAP_GRID)


def test_repeatability_measures_flips_per_record_predicate() -> None:
    trials = [
        _trial("r1", 1, {"a": 0.9}, {"a": 0.9}),
        _trial("r1", 2, {"a": 0.4}, {"a": 0.9}),
        _trial("r1", 3, {"a": 0.9}, {"a": 0.9}),
    ]
    rows = [
        {"policy": p, "record_id": "r1", "available": True, "final_query": q, "cost_usd": 1.0}
        for p in evaluation.POLICIES
        for q in (True, True, True)
    ]
    result = evaluation.repeatability(trials, rows)
    assert result["operator_summary"]["batch"]["pairs_with_decision_change"] == 1
    assert result["operator_summary"]["separate"]["pairs_with_decision_change"] == 0
    assert all("record_id" not in row for row in result["operator_rows"])
    with pytest.raises(evaluation.EvaluationIntegrityError):
        evaluation.repeatability(trials[:2], rows)


@pytest.mark.controlled_evidence("m5_historical_results")
def test_m5_fusion_pilot_reconstructs_the_session_ledger() -> None:
    fusion = evaluation.m5_fusion_pilot()
    assert fusion["requests_reconstructed"] == fusion["http_attempts_recorded"] == 1230
    assert fusion["cost_usd"] == pytest.approx(0.018939564, abs=1e-12)
    modes = {row["fusion_mode"] for row in fusion["operators"]}
    assert modes == {"conjunctive_binary", "multi_decision"}
    for row in fusion["operators"]:
        assert row["matched_records"] in {10, 40}


# --- figures ---------------------------------------------------------------------


def test_ticks_cover_the_data_range() -> None:
    for low, high in ((-0.4, 28.2), (0.0, 0.73), (-60.0, 15.0), (3.0, 3.0)):
        ticks = figures._nice_ticks(low, high)
        assert ticks[0] <= low and ticks[-1] >= high


def test_figures_are_deterministic_and_every_mark_has_a_tooltip() -> None:
    args = ("T", "S", ["a", "b"], [("one", [1.0, -2.0]), ("two", [None, 3.0])])
    first = figures.grouped_bars(*args, axis_label="x", suffix="%")
    assert first == figures.grouped_bars(*args, axis_label="x", suffix="%")
    text = first.decode()
    assert text.count("<title>") == 3  # one tooltip per measured bar
    assert '<title id="t">T</title>' in text
    assert "not measured" in text
    assert re.search(r'<svg[^>]+role="img"', text)


def test_scatter_caps_categorical_groups() -> None:
    point = figures.Point("p", 1.0, 2.0)
    with pytest.raises(ValueError):
        figures.scatter("t", "s", [point], x_label="x", y_label="y", groups=["a", "b", "c", "d"])
    single = figures.scatter("t", "s", [point], x_label="x", y_label="y", groups=["a"]).decode()
    assert 'rx="2"' not in single  # no legend swatch for a single series


def test_interval_and_range_plots_render() -> None:
    forest = figures.interval_plot(
        "t", "s", [figures.Interval("x", 1.0, -1.0, 2.0)], axis_label="a"
    ).decode()
    assert "95% CI" in forest
    ranged = figures.range_plot(
        "t",
        "s",
        [figures.Range("w", -5.0, 10.0, (("frozen", 0.0), ("batch", None)))],
        axis_label="a",
        range_name="orders",
        marker_names=["frozen", "batch"],
    ).decode()
    assert ranged.count("<circle") == 1


def test_competition_rank_shares_ties() -> None:
    costs = {"a": 1.0, "b": 1.0, "c": 2.0}
    assert evaluation.competition_rank(costs, "a") == 1
    assert evaluation.competition_rank(costs, "b") == 1
    assert evaluation.competition_rank(costs, "c") == 3
