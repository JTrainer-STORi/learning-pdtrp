"""The Boston PPO continuation preserves the sampler and Adam update sequence."""

import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from utils import torch_load_cpu


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/boston-road-ppo/experiment.py"


@pytest.fixture
def experiment():
    spec = importlib.util.spec_from_file_location("boston_ppo_experiment", EXPERIMENT)
    experiment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(experiment)
    return experiment


@pytest.fixture
def pool():
    rng = np.random.default_rng(52)
    n_groups = 12
    districts = np.r_[-1, np.repeat(np.arange(n_groups), 42)]
    splits = np.r_[-1, np.tile(np.repeat(np.arange(3), 14), n_groups)]
    coords = rng.uniform(size=(len(districts), 2)).astype(np.float32)
    travel = 30 * np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    return dict(splits=splits, districts=districts, labels=np.arange(n_groups),
                coords=coords, travel_minutes=travel, road_distance_m=travel * 400)


def test_boston_variant_pairs_match_geometry_load_and_citywide_schedule(experiment, pool):
    cases = [experiment.BostonDays(pool, 2, arm, 7, 1, "pdctrptw")[0] for arm in experiment.TEST_ARMS]
    profiled, shuffled, _ = cases
    assert not torch.equal(profiled["arrival_times"], shuffled["arrival_times"])
    for case in cases:
        for key in ("all_nodes", "distance_matrix", "demand", "service_times"):
            torch.testing.assert_close(case[key], profiled[key], rtol=0, atol=0)
        torch.testing.assert_close(case["arrival_times"].sort().values,
                                   profiled["arrival_times"].sort().values, rtol=0, atol=0)
        advance = profiled["arrival_times"] == 0
        assert torch.equal(case["arrival_times"] == 0, advance)
        for key in ("window_starts", "window_ends"):
            torch.testing.assert_close(case[key][advance], profiled[key][advance], rtol=0, atol=0)
        dynamic = ~advance
        torch.testing.assert_close(case["window_starts"][dynamic],
                                   (case["arrival_times"] + case["distance_matrix"][0])[dynamic], atol=.001, rtol=0)
        widths = (case["window_ends"] - case["window_starts"])[1:]
        assert torch.all(widths >= experiment.WINDOW_WIDTHS[0] - .001)
        assert torch.all(widths <= experiment.WINDOW_WIDTHS[1] + .001)
        assert case["window_ends"].max().item() <= experiment.WINDOW_CLOSE
        assert 2 * case["vehicle_capacity"].item() < case["demand"].sum().item() < 3


def test_boston_conditional_prior_pairs_clocks_and_respects_observed_counts(monkeypatch, experiment, pool):
    monkeypatch.syspath_prepend(str(EXPERIMENT.parent))
    from prior_pilot import PRIORS, Pilot

    pilot = Pilot(SimpleNamespace(training_seed=228, train_days=128), pool)
    days = experiment.BostonDays(pool, 2, "profiled", 7, 1)
    order, calls = days.draw(0)
    for clock in (0., 120., float(np.sort(calls)[-2]), float(calls.max())):
        visible = calls <= clock
        common_time_slots = None
        for prior in PRIORS:
            future, slots = pilot.scenarios("profiled", prior, order[visible], calls[visible], clock, 16, [7, 123])
            assert future.shape == slots.shape == (16, (calls > clock).sum())
            assert np.all(slots > clock)
            assert np.all(pool["splits"][future] == 0)
            if common_time_slots is None:
                common_time_slots = slots
            np.testing.assert_array_equal(slots, common_time_slots)
            for nodes in future:
                assert len(np.unique(nodes)) == len(nodes)
                counts = np.bincount(pool["districts"][np.r_[order[visible][1:], nodes]])
                active = counts[counts > 0]
                assert len(active) == 5
                assert np.all((active >= 4) & (active <= 14))


def test_boston_wave_changes_timing_with_matched_geometry(monkeypatch, experiment, pool):
    monkeypatch.syspath_prepend(str(EXPERIMENT.parent))
    from conditional_prior import wave_profiles

    profiles, shifts = wave_profiles(pool)
    original = experiment.BostonDays(pool, 2, "profiled", 7, 4)
    wave = experiment.BostonDays(pool, 2, "profiled", 7, 4, district_profiles=profiles)
    shuffle = experiment.BostonDays(pool, 2, "shuffled", 7, 4)
    wave_shuffle = experiment.BostonDays(pool, 2, "shuffled", 7, 4, district_profiles=profiles)
    assert any(stronger for _, _, stronger in shifts)
    changed = False
    for day in range(len(original)):
        order, calls = original.draw(day)
        wave_order, wave_calls = wave.draw(day)
        np.testing.assert_array_equal(order, wave_order)
        np.testing.assert_array_equal(calls == 0, wave_calls == 0)
        np.testing.assert_array_equal(np.sort(calls), np.sort(wave_calls))
        for shuffled, wave_shuffled in zip(shuffle.draw(day), wave_shuffle.draw(day), strict=True):
            np.testing.assert_array_equal(shuffled, wave_shuffled)
        changed |= not np.array_equal(calls, wave_calls)
    assert changed


def test_boston_district_wave_only_calls_stay_in_their_waves(experiment, pool):
    pattern = experiment.DISTRICT_WAVES
    data = {arm: experiment.BostonDays(pool, 2, arm, 7, 16, arrival_pattern=pattern)
            for arm in experiment.TEST_ARMS}
    original = experiment.BostonDays(pool, 2, "profiled", 7, 16)
    wave_ids = experiment.district_wave_index(np.arange(len(pool["labels"])))
    np.testing.assert_array_equal(np.bincount(wave_ids), [4, 4, 4])
    for day in range(len(original)):
        order, calls = data["profiled"].draw(day)
        expected_order, expected_calls = original.draw(day)
        np.testing.assert_array_equal(order, expected_order)
        np.testing.assert_array_equal(calls == 0, expected_calls == 0)
        assert np.count_nonzero(calls[1:] == 0) == experiment.ADVANCE
        shuffled_order, shuffled_calls = data["shuffled"].draw(day)
        np.testing.assert_array_equal(shuffled_order, order)
        np.testing.assert_array_equal(shuffled_calls == 0, calls == 0)
        np.testing.assert_array_equal(np.sort(shuffled_calls), np.sort(calls))
        for arm, scale in (("profiled", experiment.WAVE_DISTRICT_SHIFT),
                           ("shifted", experiment.WAVE_SHIFTED_DISTRICT_SHIFT)):
            wave_order, wave_calls = data[arm].draw(day)
            np.testing.assert_array_equal(wave_order, order)
            np.testing.assert_array_equal(wave_calls == 0, calls == 0)
            positive = wave_calls > 0
            centres = experiment.WAVE_CENTRES[wave_ids[pool["districts"][wave_order[positive]]]]
            width = experiment.WAVE_HALF_WIDTH + experiment.WAVE_DAY_SHIFT + scale
            assert np.all(np.abs(wave_calls[positive] - centres) <= width)
            assert np.all(wave_calls[positive] < experiment.HORIZON)


def test_boston_wave_pilot_pairs_future_addresses_and_clock(monkeypatch, experiment, pool):
    monkeypatch.syspath_prepend(str(EXPERIMENT.parent))
    from district_wave_pilot import DistrictWavePilot, align_with_waves

    np.testing.assert_array_equal(
        align_with_waves(np.array([10, 11, 12, 13]), np.array([0, 1, 1, 2]), np.array([0, 0, 1, 1])),
        [10, 13, 11, 12],
    )
    pilot = DistrictWavePilot(SimpleNamespace(training_seed=52, train_days=128), pool)
    for arm in experiment.TRAIN_ARMS:
        days = experiment.BostonDays(pool, 2, arm, 7, 1, arrival_pattern=experiment.DISTRICT_WAVES)
        order, calls = days.draw(0)
        for clock in (0., 120., float(np.sort(calls)[-2]), float(calls.max())):
            known = calls <= clock
            profiled, wave_slots = pilot.scenarios(arm, "profiled", order[known], calls[known], clock, 8, [17])
            shuffled, control_slots = pilot.scenarios(arm, "shuffled", order[known], calls[known], clock, 8, [17])
            np.testing.assert_array_equal(wave_slots, control_slots)
            np.testing.assert_array_equal(np.sort(profiled, axis=1), np.sort(shuffled, axis=1))
            assert np.all(wave_slots > clock)
            assert np.all(pool["splits"][profiled] == 0)


@pytest.mark.parametrize("problem_name", ["pdctrp", "pdtrptw", "pdctrptw"])
def test_boston_variant_route_verification(experiment, pool, problem_name):
    data = experiment.BostonDays(pool, 2, "profiled", 7, 1, problem_name)
    stops, calls = data.draw(0)
    sample = data.sample(0, stops, calls)
    problem = experiment.load_problem(problem_name)
    inputs = experiment.dataset_to_input(sample, problem_name, torch.device("cpu"))
    heuristic = experiment.window_lookahead if problem_name.endswith("tw") else experiment.nearest_neighbour
    tour, times = heuristic(problem, inputs)
    objective = experiment.route_cost(problem, problem_name, inputs, tour, times).item()
    result = experiment.route_metrics(problem_name, pool, stops, sample, tour, times, objective)
    assert "tour" not in result and "visit_times" not in result
    saved = experiment.route_metrics(problem_name, pool, stops, sample, tour, times, objective, save_routes=True)
    assert json.loads(saved["tour"]) == tour[0].tolist()
    assert json.loads(saved["visit_times"]) == times.flatten().tolist()
    assert result["objective"] == pytest.approx(result["driving_minutes"] + result["lateness_minutes"])
    if "demand" in sample:
        assert result["depot_reloads"] >= 2
    else:
        assert result["depot_reloads"] == 0


@pytest.mark.parametrize("problem_name", ["pdtrp", "pdctrptw"])
@pytest.mark.parametrize("pattern", ["hourly-profiles", "district-waves"])
def test_boston_msa_pairs_use_only_revealed_data_and_directed_road_arcs(
        monkeypatch, experiment, pool, problem_name, pattern):
    from evaluate_ppo_msa import scenario_state

    monkeypatch.syspath_prepend(str(EXPERIMENT.parent))
    from road_scenarios import BostonRoadScenarios
    from wave_prior import DistrictWavePrior

    waves = DistrictWavePrior(pool, 52, 128) if pattern == experiment.DISTRICT_WAVES else None

    pool["travel_minutes"] += np.triu(np.ones_like(pool["travel_minutes"]), k=1)
    data = experiment.BostonDays(pool, 2, "profiled", 7, 1, problem_name, arrival_pattern=pattern)
    order, calls = data.draw(0)
    problem = experiment.load_problem(problem_name)
    actual = experiment.dataset_to_input(data.sample(0, order, calls), problem_name, torch.device("cpu"))
    live = problem.make_state(actual)
    known = torch.where(~live.not_arrived_[0, 0])[0]
    hidden = live.not_arrived_[0, 0].numpy()

    def make(arm, actual=actual, order=order):
        factory = BostonRoadScenarios(pool, order, problem_name, arm, 222, for_ortools=False, wave_prior=waves)
        return factory(actual, live, 3)

    profiled, shuffled = make("profiled"), make("shuffled")
    altered_actual = {field: value.clone() for field, value in actual.items()}
    for field in ("arrival_times", "demand", "window_starts", "window_ends"):
        if field in altered_actual:
            altered_actual[field][0, hidden] += 500
    altered_order = order.copy()
    altered_order[hidden] = np.roll(altered_order[hidden], 1)
    for left, right, hidden_changed in zip(profiled, shuffled, make("profiled", altered_actual, altered_order), strict=True):
        np.testing.assert_array_equal(left["road_matrix"], right["road_matrix"])
        np.testing.assert_array_equal(left["road_matrix"], hidden_changed["road_matrix"])
        np.testing.assert_array_equal(np.sort(left["arrival_times"]), np.sort(right["arrival_times"]))
        np.testing.assert_array_equal(left["arrival_times"], hidden_changed["arrival_times"])
        future = [i for i, index in enumerate(left["mapping"]) if i > 0 and index is None]
        assert len(future) == 51 - len(known)
        assert (left["arrival_times"][future] > 0).all()
        assert (left["service"][future] == 3.).all()
        if waves is not None:
            offsets = np.abs(left["arrival_times"][future, None] - experiment.WAVE_CENTRES)
            assert (offsets.min(axis=1) <= 36.).all()
            if "demand" in left:
                np.testing.assert_array_equal(left["demand"], right["demand"])
        if "demand" in left:
            np.testing.assert_array_equal(left["demand"], hidden_changed["demand"])
            np.testing.assert_array_equal(left["windows"], hidden_changed["windows"])
    assert any(not np.array_equal(a["arrival_times"], b["arrival_times"])
               for a, b in zip(profiled, shuffled, strict=True))

    candidate = int(torch.where(~live.get_mask()[0, 0])[0][0])
    batch, _, _, padding = scenario_state(problem, actual, live, profiled, [candidate], torch.device("cpu"))
    assert not padding.any()
    for i, scenario in enumerate(profiled):
        np.testing.assert_array_equal(batch["distance_matrix"][i].numpy(), scenario["road_matrix"])


def test_boston_ortools_replan_ends_at_the_real_depot():
    from evaluate_msa_ortools import solve_scenario
    from utils.ortools_baselines import scenario_from_nodes

    actual = dict(distance_matrix=torch.tensor([[[0., 8., 9.], [4., 0., 2.], [6., 7., 0.]]]),
                  service_times=torch.tensor([[0., 3., 3.]]), arrival_times=torch.zeros(1, 3),
                  speed=torch.ones(1))
    scenario = scenario_from_nodes("pdtrp", actual, 1, [2], 0., 0, finish_at_depot=True)
    assert scenario["end_node"] == 2 and scenario["mapping"] == [None, 2, None]
    solution = solve_scenario(scenario, "pdtrp", 20, return_details=True)
    assert solution["route"] == [1]
    assert solution["solver_objective"] == 8.


def test_online_budget_runs_only_online_ortools(tmp_path, monkeypatch, pool):
    monkeypatch.syspath_prepend(str(EXPERIMENT.parent))
    import benchmarks

    pool_file = tmp_path / "pool.npz"
    np.savez(pool_file, **pool)
    output = tmp_path / "offset-1.csv"

    def unexpected(*args, **kwargs):
        pytest.fail("An online-only sweep should not call the heuristics or oracle")

    monkeypatch.setattr(benchmarks, "timed_heuristic", unexpected)
    monkeypatch.setattr(benchmarks, "evaluate_static", unexpected)
    benchmarks.run(SimpleNamespace(method="online-ortools", problem="pdtrptw", test_arm="shifted",
                                    pool=pool_file, out=output, offset=1, num_samples=1, seed=819575,
                                    device="cpu", max_trips=9, online_time_ms=5, online_no_improvement_ms=5))
    with output.open() as stream:
        row, = csv.DictReader(stream)
    assert (row["method"], row["sample"], row["test_arm"]) == ("online_ortools", "1", "shifted")
    assert float(row["objective"]) == pytest.approx(float(row["driving_minutes"]) + float(row["lateness_minutes"]))


@pytest.mark.parametrize(("flags", "patience"), [([], 100), (["--solver-time-limit-only"], None)])
def test_msa_can_match_the_historical_time_cap(tmp_path, monkeypatch, flags, patience):
    monkeypatch.syspath_prepend(str(EXPERIMENT.parent))
    import benchmarks

    captured = []
    monkeypatch.setattr(sys, "argv", ["benchmarks.py", "ortools-msa", "--problem", "pdctrptw",
                                    "--test-arm", "profiled", "--out", str(tmp_path / "test.csv"),
                                    "--solver-time-ms", "1000", *flags])
    monkeypatch.setattr(benchmarks, "run", captured.append)
    monkeypatch.setattr(benchmarks.torch, "set_num_threads", lambda *_: None)
    monkeypatch.setattr(benchmarks.torch, "set_float32_matmul_precision", lambda *_: None)
    benchmarks.main()
    args, = captured
    assert args.solver_time_ms == 1000 and args.solver_no_improvement_ms == patience


def test_boston_resume_matches_uninterrupted_training(tmp_path, experiment, pool):
    pool_file = tmp_path / "pool.npz"
    np.savez(pool_file, **pool)

    def train(folder, epochs, resume=None, arm="profiled", arrival_pattern=experiment.DEFAULT_ARRIVAL_PATTERN):
        experiment.train(SimpleNamespace(
            device="cpu", seed=0, arm=arm, epochs=epochs, epoch_size=4, batch_size=2,
            updates=2, val_size=2, val_every=1, width=16, out=tmp_path / folder,
            pool=pool_file, resume=resume, arrival_pattern=arrival_pattern,
        ), pool)

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train("continuous", 3)
        train("first", 1)
        starting_point, = (tmp_path / "first").glob("*/*/epoch-0.pt")
        sidecar = starting_point.with_name("args.json")
        old_args = json.loads(sidecar.read_text())
        del old_args["boston_arrival_pattern"]
        sidecar.write_text(json.dumps(old_args))
        with pytest.raises(ValueError, match="boston_arm"):
            train("wrong-arm", 1, starting_point, arm="shuffled")
        with pytest.raises(ValueError, match="boston_arrival_pattern"):
            train("wrong-pattern", 1, starting_point, arrival_pattern=experiment.DISTRICT_WAVES)
        train("second", 1, starting_point)
        midpoint, = (tmp_path / "second").glob("*/*/epoch-1.pt")
        train("continued", 1, midpoint)
    finally:
        torch.set_num_threads(threads)

    continuous, = (tmp_path / "continuous").glob("*/*/epoch-2.pt")
    continued, = (tmp_path / "continued").glob("*/*/epoch-2.pt")
    expected = torch_load_cpu(str(continuous))
    actual = torch_load_cpu(str(continued))
    torch.testing.assert_close(actual["model"], expected["model"], atol=0, rtol=0)
    torch.testing.assert_close(actual["optimizer"], expected["optimizer"], atol=0, rtol=0)
    torch.testing.assert_close(actual["rng_state"], expected["rng_state"], atol=0, rtol=0)
    with continuous.with_name("history.csv").open() as stream:
        expected_epoch = list(csv.DictReader(stream))[-1]
    with continued.with_name("history.csv").open() as stream:
        actual_epoch, = csv.DictReader(stream)
    for key in ("epoch", "epoch_data_seed", "val1_objective", "val2_objective"):
        assert actual_epoch[key] == expected_epoch[key]

def test_wave_prior_can_finish_a_late_shifted_day(monkeypatch, pool):
    monkeypatch.syspath_prepend(str(EXPERIMENT.parent))
    from wave_prior import DistrictWavePrior

    prior = DistrictWavePrior(pool, 52, 16)
    slots = prior.future_clocks(np.random.default_rng(8), np.arange(35), 292., 10)
    assert slots.shape == (10, 1)
    assert ((slots > 292.) & (slots <= 299.)).all()


def test_boston_benchmarks_pair_ppo_with_solver_controls(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT.parent))
    from summarize_benchmarks import METRICS, summarize

    runs = {}
    for method, prior, value in (("greedy_ppo", "", 10), ("ppo_msa", "profiled", 9),
                                 ("online_ortools", "", 14), ("ortools_msa", "profiled", 11)):
        arm, seed = ("profiled", "1") if "ppo" in method else ("", "")
        runs["pdtrp", "profiled", method, prior, arm, seed] = {0: dict.fromkeys(METRICS, value)}
    _, effects = summarize(runs)
    gains = {row["contrast"]: row["mean_savings"] for row in effects}
    assert gains["greedy_ppo vs online_ortools"] == 4
    assert gains["ppo_msa profiled vs ortools_msa profiled"] == 2


def test_wave_online_budgets_share_days_and_compare_separately(tmp_path, monkeypatch, pool):
    monkeypatch.syspath_prepend(str(EXPERIMENT.parent))
    import benchmarks
    from summarize_benchmarks import read_shards, summarize

    pool_file = tmp_path / "pool.npz"
    np.savez(pool_file, **pool)
    solve = benchmarks.timed_online

    def short_solve(args, problem, actual):
        short = SimpleNamespace(**vars(args))
        short.online_time_ms = short.online_no_improvement_ms = 10
        return solve(short, problem, actual)

    monkeypatch.setattr(benchmarks, "timed_online", short_solve)
    for budget, method in [(1000, "online-ortools"), (5000, "classical")]:
        output = tmp_path / f"solve-{budget}ms" / "offset-0.csv"
        benchmarks.run(SimpleNamespace(
            method=method, problem="pdtrp", test_arm="profiled", arrival_pattern="district-waves",
            pool=pool_file, out=output, offset=0, num_samples=1, seed=819575, device="cpu", max_trips=9,
            online_time_ms=budget, online_no_improvement_ms=budget, static_time_ms=100,
            static_no_improvement_ms=20,
        ))
    runs = read_shards([tmp_path])
    _, effects = summarize(runs)
    assert any(row["contrast"] == "online_ortools_5s vs online_ortools_1s" for row in effects)


def test_wave_msa_budget_comparison_uses_matching_ppo_days(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT.parent))
    import summarize_msa_budgets as budgets

    monkeypatch.setattr(budgets, "VARIANTS", ("pdtrp",))
    monkeypatch.setattr(budgets, "TEST_ARMS", ("profiled",))
    monkeypatch.setattr(budgets, "DAYS", 2)

    def series(days, cost):
        return {i: dict(dict.fromkeys(budgets.METRICS, cost), fingerprint=str(i),
                        pool_sha256="pool", scenario_seed=str(i)) for i in range(days)}

    def load(root, config, pattern):
        assert pattern == "district-waves"
        days = 192 if config == budgets.ARCHIVED else 2
        return {("pdtrp", "profiled", "ortools_msa", prior, "", ""): series(days, 15)
                for prior in budgets.TRAIN_ARMS}

    ppo = {("pdtrp", "profiled", method, prior, train, seed): series(3, 12)
           for method, prior in (("greedy_ppo", ""), ("ppo_msa", "profiled"), ("ppo_msa", "shuffled"))
           for train in budgets.TRAIN_ARMS for seed in ("0", "1", "2")}
    monkeypatch.setattr(budgets, "load", load)
    monkeypatch.setattr(budgets, "read_shards", lambda roots: ppo)
    budgets.compare("reference", budgets.SWEEP, tmp_path, "district-waves", "ppo")
    with (tmp_path / "ppo-vs-msa-budgets.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 120
    assert all(float(r["mean_objective_saved"]) == 3 and r["days"] == "2" for r in rows)
    next(iter(ppo.values()))[0]["fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="Unmatched PPO input"):
        budgets.compare("reference", budgets.SWEEP, tmp_path, "district-waves", "ppo")
