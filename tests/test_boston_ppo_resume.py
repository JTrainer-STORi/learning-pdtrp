"""The Boston PPO continuation preserves the sampler and Adam update sequence."""

import csv
import importlib.util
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
    assert result["objective"] == pytest.approx(result["driving_minutes"] + result["lateness_minutes"])
    if "demand" in sample:
        assert result["depot_reloads"] >= 2
    else:
        assert result["depot_reloads"] == 0


@pytest.mark.parametrize("problem_name", ["pdtrp", "pdctrptw"])
def test_boston_msa_pairs_use_only_revealed_data_and_directed_road_arcs(monkeypatch, experiment, pool, problem_name):
    from evaluate_ppo_msa import scenario_state

    monkeypatch.syspath_prepend(str(EXPERIMENT.parent))
    from road_scenarios import BostonRoadScenarios

    pool["travel_minutes"] += np.triu(np.ones_like(pool["travel_minutes"]), k=1)
    data = experiment.BostonDays(pool, 2, "profiled", 7, 1, problem_name)
    order, calls = data.draw(0)
    problem = experiment.load_problem(problem_name)
    actual = experiment.dataset_to_input(data.sample(0, order, calls), problem_name, torch.device("cpu"))
    live = problem.make_state(actual)
    known = torch.where(~live.not_arrived_[0, 0])[0]
    hidden = live.not_arrived_[0, 0].numpy()

    def make(arm, actual=actual, order=order):
        factory = BostonRoadScenarios(pool, order, problem_name, arm, 222, for_ortools=False)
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

    def train(folder, epochs, resume=None, arm="profiled"):
        experiment.train(SimpleNamespace(
            device="cpu", seed=0, arm=arm, epochs=epochs, epoch_size=4, batch_size=2,
            updates=2, val_size=2, val_every=1, width=16, out=tmp_path / folder,
            pool=pool_file, resume=resume,
        ), pool)

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train("continuous", 3)
        train("first", 1)
        starting_point, = (tmp_path / "first").glob("*/*/epoch-0.pt")
        with pytest.raises(ValueError, match="boston_arm"):
            train("wrong-arm", 1, starting_point, arm="shuffled")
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
