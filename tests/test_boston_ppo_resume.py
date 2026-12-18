"""The Boston PPO continuation preserves the sampler and Adam update sequence."""

import csv
import importlib.util
from pathlib import Path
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
