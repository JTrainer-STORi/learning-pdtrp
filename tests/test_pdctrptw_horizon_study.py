"""Check the paired data and opportunity counts for the horizon study."""

import runpy
from pathlib import Path

import pytest
import torch

from generate_data import generate, parse_args
from problems import PDCTRPTW


STUDY = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                           "experiments/revealed-ppo/pdctrptw_horizon_study.py"))


def test_regenerated_horizons_preserve_the_paired_request_attributes(tmp_path):
    paths = []
    for hours in (5, 10):
        dataset = tmp_path / f"test-{hours}.txt"
        generate(parse_args([
            "--problem", "pdctrptw", "--num-customers", "50", "--num-samples", "2",
            "--time-horizon", str(hours), "--dod", ".8", "--seed", "26414",
            "--skew-spatio-temporal-v2", "--output", str(dataset),
        ]))
        paths.append(dataset)
    verify = STUDY["verify_horizon_pair"]
    verify(*paths, 2)
    verify(*(path.with_suffix(".shuffled-calls.txt") for path in paths), 2)
    with pytest.raises(AssertionError):
        verify(paths[0].with_suffix(".shuffled-calls.txt"), paths[1], 2)


def test_opportunities_count_only_feasible_customers_that_can_depart_now():
    coords = torch.tensor([[[.5, .5], [.1, .1], [.9, .9], [.9, .1]]])
    data = dict(
        all_nodes=coords, distance_matrix=torch.cdist(coords, coords), graph=torch.zeros(1, 4, 4),
        arrival_times=torch.tensor([[0., 0., 0., 45.]]), service_times=torch.zeros(1, 4),
        window_starts=torch.tensor([[0., 0., 30., 45.]]), window_ends=torch.tensor([[0., 60., 90., 105.]]),
        demand=torch.tensor([[0., .7, .2, .2]]), speed=torch.ones(1, 1),
        time_horizon=torch.tensor([[60.]]), latest_end=torch.tensor([[120.]]), vehicle_capacity=torch.ones(1, 1),
    )
    state = PDCTRPTW.make_state(data)
    forecast_choices = STUDY["forecast_choices"]
    assert forecast_choices(state) == (1, 1, 1, 0, 0)

    ready = state._replace(cur_times=torch.tensor([[30.]]))
    assert forecast_choices(ready) == (1, 1, 1, 1, 1)
    loaded = ready._replace(used_cap=torch.tensor([[.5]]))
    assert forecast_choices(loaded) == (1, 0, 0, 0, 0)
