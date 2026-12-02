import torch
import pytest

from experiments.district_wave import PROBLEMS, export, near_depot_request, route
from problems.district_wave import district_wave_batch
from utils.data_utils import dataset_to_input


def test_district_wave_control_keeps_routing_costs_and_hides_wave():
    paired = [district_wave_batch(1234, 64, independent=control) for control in (False, True)]
    for field in ("distance_matrix", "arrival_times", "window_starts", "window_ends", "demand", "service_times"):
        assert torch.equal(paired[0][field], paired[1][field]), field
    for batch in paired:
        hidden = batch["arrival_times"] > 0
        assert (hidden.sum(1) == 39).all()
        assert (batch["arrival_times"][hidden] >= 25).all()
        assert (batch["arrival_times"][hidden] <= 30).all()
        assert (batch["demand"].sum(1) > 2).all()
    cue = near_depot_request(paired[0])
    assert cue.unique().numel() > 1
    north = [batch["all_nodes"][torch.arange(64), cue, 1] > .5 for batch in paired]
    assert (north[0] != north[1]).any()


@pytest.mark.parametrize("problem", PROBLEMS)
def test_district_wave_export_loads_and_scores(tmp_path, problem):
    batch = district_wave_batch(42, 8)
    costs, _, tour, times = route(problem, batch, None)
    path = tmp_path / "district.txt"
    with path.open("w") as handle:
        export(handle, problem, batch, tour, times)
    dataset = problem.make_dataset(filename=str(path), num_samples=8, batch_size=1,
                                   time_horizon=5, latest_end=2, speed=4)
    for i, item in enumerate(dataset):
        actual = dataset_to_input(item, problem.NAME, 'cpu')
        trajectory = item["tour_nodes"][None]
        args = (item["visit_times"][None], actual["gamma"], actual["theta"]) if "gamma" in actual else ()
        value, _ = problem.get_costs(actual, trajectory, *args)
        assert value.item() == pytest.approx(costs[i], abs=1e-4)
