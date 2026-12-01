import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import generate_larsen_data
from evaluate_msa_ortools import sample_larsen_future
from evaluate_model_free import earliest_deadline
from options import get_options
from problems import PDCTRPTW, PDTRP, PDTRPTW
from problems.larsen_generation import (
    CHAPTER7_WEIGHTS, DYNAMISM_LEVELS, draw_batch_counts, dynamism_level,
    generate_balanced_instances, request_features, sample_instance,
)
from utils.data_utils import dataset_to_input
from utils.training_data import make_training_dataset, make_validation_datasets


@pytest.mark.parametrize(
    "advance,dynamic,expected",
    [(20, 0, 0), (0, 19, 100), (19, 1, 5), (10, 10, 50),
     (26, 11, None), (1, 3, 75), (0, 0, None)],
)
def test_dynamism_selection_uses_exact_ratios(advance, dynamic, expected):
    assert dynamism_level(advance, dynamic) == expected


def test_quota_selection_and_per_group_prefixes_are_reproducible():
    first, statistics = generate_balanced_instances(20, instances_per_dod=2, seed=20)
    longer, _ = generate_balanced_instances(20, instances_per_dod=3, seed=20)
    assert statistics["candidates"] == 42 + sum(statistics["rejected"].values())
    assert tuple(first) == DYNAMISM_LEVELS
    assert len({item["customers"] for group in first.values() for item in group}) > 1
    for level in first:
        assert len(first[level]) == 2
        for index, item in enumerate(first[level]):
            assert item["advance_customers"] + item["dynamic_customers"] == item["customers"]
            assert 100 * item["dynamic_customers"] == level * item["customers"]
            assert item["arrival_rate_per_hour"] == (20 - item["advance_customers"]) / 8
            other = longer[level][index]
            assert item["candidate_index"] == other["candidate_index"]
            for key, value in item["sample"].items():
                np.testing.assert_array_equal(value, other["sample"][key])
            calls = item["sample"]["arrival_times"]
            assert np.count_nonzero(calls) == item["dynamic_customers"]
            assert np.all(np.diff(calls) >= 0)
            assert np.all((calls[calls > 0] > 0) & (calls[calls > 0] <= 480))


def test_poisson_calls_can_arrive_before_one_minute():
    class FeatureRng:
        def uniform(self, low, high, size):
            return np.full(size, 0.25)

        def lognormal(self, mean, sigma, size):
            return np.full(size, 3.0)

        def random(self, size):
            assert size == 3
            return np.array([0.5, 0.999, 0.1])

    sample = sample_instance(2, 3, FeatureRng())
    np.testing.assert_allclose(sample["arrival_times"], [0, 0, 0, 0.48, 240, 432])
    assert sample["all_nodes"].shape == (6, 2)
    np.testing.assert_allclose(sample["all_nodes"][0], [0.5, 0.5])


def test_larsen_export_loads_variable_size_rows_and_valid_reference_routes(tmp_path):
    args = generate_larsen_data.parse_args([
        "--scenario", "A", "--instances-per-dod", "2", "--seed", "20",
        "--output-dir", str(tmp_path / "scenario-a"),
    ])
    result = generate_larsen_data.generate(args)
    output = Path(result["output_dir"])
    manifest = json.loads((output / "manifest.json").read_text())
    assert result["samples"] == manifest["num_samples"] == 42
    assert manifest["nominal_expected_customers"] == 20
    assert manifest["reference_is_optimal"] is False
    for name, digest in manifest["dataset_sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    dataset = PDTRP.make_dataset(
        filename=str(output / "instances.txt"), num_samples=42, batch_size=1,
        neighbors=-1, knn_strat="fixed", n_subregions=1,
    )
    assert len(dataset) == 42
    assert len({len(sample["all_nodes"]) for sample in dataset}) > 1
    for index, sample in enumerate(dataset):
        actual = dataset_to_input(sample, "pdtrp", "cpu")
        calls = sample["arrival_times"]
        assert 100 * calls.gt(0).sum() == DYNAMISM_LEVELS[index // 2] * (len(calls) - 1)
        tour = sample["tour_nodes"][None]
        cost, _ = PDTRP.get_costs(actual, tour)
        times, _ = PDTRP.get_times(actual, tour)
        assert torch.isfinite(cost).all()
        torch.testing.assert_close(times[0], sample["visit_times"])
    assert (output / "overview.png").stat().st_size > 0
    assert (output / "overview.pdf").stat().st_size > 0
    with pytest.raises(FileExistsError):
        generate_larsen_data.generate(args)


def test_candidate_budget_does_not_silently_return_incomplete_groups(tmp_path):
    args = generate_larsen_data.parse_args([
        "--instances-per-dod", "2", "--max-candidates", "1",
        "--output-dir", str(tmp_path / "incomplete"),
    ])
    with pytest.raises(RuntimeError, match="Candidate limit"):
        generate_larsen_data.generate(args)
    assert not args.output_dir.exists()


def test_batch_counts_have_poisson_marginal_and_vary_between_batches():
    rng = np.random.default_rng(901)
    batches = [draw_batch_counts(20, (0, 5, 10, 15, 20), 8, rng) for _ in range(3000)]
    advances = np.concatenate([advance for advance, _ in batches])
    totals = np.repeat([total for _, total in batches], 8)
    for advance in (0, 5, 10, 15, 20):
        mask = advances == advance
        dynamic = totals[mask] - advance
        assert mask.mean() == pytest.approx(0.2, abs=0.02)
        assert dynamic.mean() == pytest.approx(20 - advance, abs=0.4)
        assert dynamic.var() == pytest.approx(20 - advance, abs=1.7)
    assert totals.min() > 0
    assert totals.max() > 20


def test_chapter7_cells_and_widths_use_matched_calls():
    seed = 712
    scenarios = ("7-A-narrow", "7-A-wide", "7-B-narrow", "7-B-wide")
    # Request features can be measured without creating a large distance matrix.
    for weights in CHAPTER7_WEIGHTS.values():
        coords, _, _ = request_features(4000, 8000, np.random.default_rng(seed), weights=weights)
        xy = (coords[4000:] * 3).astype(int)
        regions = xy[:, 0] + 3 * xy[:, 1]
        shares = np.bincount(regions, minlength=9) / len(regions)
        np.testing.assert_allclose(shares, np.array(weights) / sum(weights), atol=0.015)
        np.testing.assert_allclose(coords[:4000].mean(axis=0), [0.5, 0.5], atol=0.02)
    a_narrow, a_wide, b_narrow, b_wide = [
        sample_instance(10, 30, np.random.default_rng(seed), scenario) for scenario in scenarios
    ]
    for sample in (a_wide, b_narrow, b_wide):
        np.testing.assert_array_equal(a_narrow["arrival_times"], sample["arrival_times"])
        np.testing.assert_array_equal(a_narrow["service_times"], sample["service_times"])
    for narrow, wide in ((a_narrow, a_wide), (b_narrow, b_wide)):
        np.testing.assert_array_equal(narrow["all_nodes"], wide["all_nodes"])
        for sample, minimum, maximum in ((narrow, 30, 90), (wide, 60, 180)):
            calls = sample["arrival_times"]
            dynamic = calls > 0
            opening = calls + sample["distance_matrix"][0] / sample["speed"][0]
            np.testing.assert_allclose(sample["window_starts"][dynamic], opening[dynamic], atol=0.0005)
            widths = (sample["window_ends"] - sample["window_starts"])[1:]
            assert (widths >= minimum - 0.001).all() and (widths <= maximum + 0.001).all()
            assert sample["window_ends"].max() <= 600


@pytest.mark.parametrize("problem_class, scenario", [
    (PDTRP, "5-A"), (PDTRPTW, "7-B-narrow"), (PDCTRPTW, "7-A-wide"),
])
def test_training_and_validation_use_poisson_dataset(problem_class, scenario):
    opts = get_options([
        "--problem", problem_class.NAME, "--larsen-scenario", scenario, "--encoder", "transformer",
        "--training-data-seed", "10", "--epoch_size", "96", "--batch_size", "4",
        "--rollout_batch_size", "4", "--val_size", "8",
    ])
    assert (opts.min_dod, opts.max_dod) == (0, 1)
    dataset = make_training_dataset(problem_class, opts, 0)
    matched = make_training_dataset(problem_class, opts, 0)
    shapes = [len(nodes) for nodes in dataset.all_nodes]
    assert len(set(shapes)) > 1
    assert all(len(set(shapes[i:i + 4])) == 1 for i in range(0, len(shapes), 4))
    for first, second in zip(dataset.arrival_times, matched.arrival_times):
        np.testing.assert_array_equal(first, second)
    validation, = make_validation_datasets(problem_class, opts)
    assert len({len(nodes) for nodes in validation.all_nodes}) > 1
    if scenario.startswith("7-"):
        assert dataset.min_time_window == (30 if scenario.endswith("narrow") else 60)
    if problem_class is PDCTRPTW:
        assert (dataset[0]["demand"][1:] > 0).all()


def test_chapter7_benchmark_exports_native_capacitated_dataset(tmp_path):
    args = generate_larsen_data.parse_args([
        "--chapter", "7", "--scenario", "B-narrow", "--problem", "pdctrptw",
        "--instances-per-dod", "1", "--output-dir", str(tmp_path / "chapter7"),
    ])
    result = generate_larsen_data.generate(args)
    assert result["samples"] == len(DYNAMISM_LEVELS)
    manifest = json.loads((args.output_dir / "manifest.json").read_text())
    assert manifest["dynamic_region_weights_south_to_north"] == [[5, 1, 1], [3, 6, 10], [1, 15, 12]]
    dataset = PDCTRPTW.make_dataset(
        filename=str(args.output_dir / "instances.txt"), num_samples=result["samples"], batch_size=1,
    )
    for level, sample in zip(DYNAMISM_LEVELS, dataset):
        calls = sample["arrival_times"][1:]
        assert 100 * calls.gt(0).sum() == level * len(calls)
        assert len(sample["tour_nodes"]) + 1 == len(sample["visit_times"])
        assert set(sample["tour_nodes"].tolist()) == set(range(len(calls) + 1))


def test_fixed_count_control_matches_validation_prior():
    argv = [
        "--problem", "pdtrptw", "--larsen-scenario", "7-B-narrow",
        "--training-data-seed", "10", "--epoch_size", "48", "--batch_size", "4",
        "--rollout_batch_size", "4", "--val_size", "8",
    ]
    poisson = get_options(argv)
    fixed = get_options([*argv, "--larsen-fixed-count"])
    fitted = make_training_dataset(PDTRPTW, fixed, 0)
    assert {len(nodes) for nodes in fitted.all_nodes} == {41}
    assert len({np.count_nonzero(calls) for calls in fitted.arrival_times}) > 1
    reference = make_validation_datasets(PDTRPTW, poisson)[0]
    control_validation = make_validation_datasets(PDTRPTW, fixed)[0]
    for left, right in zip(reference, control_validation, strict=True):
        for key in left:
            torch.testing.assert_close(left[key], right[key])


def test_poisson_msa_future_uses_only_revealed_count(monkeypatch):
    first = {"arrival_times": torch.tensor([[0.0, 0.0, 0.0, 120.0, 480.0]]),
             "time_horizon": torch.tensor([480.0])}
    second = dict(first, arrival_times=torch.tensor([[0.0, 0.0, 0.0, 400.0]]))
    observed_rates = []

    def draw_count(rate):
        observed_rates.append(rate)
        return 4

    monkeypatch.setattr(np.random, "poisson", draw_count)
    rng_state = np.random.get_state()
    try:
        windows = []
        for actual in (first, second):
            state = type("ObservedState", (), {
                "cur_times": torch.tensor([240.0]),
                "not_arrived_": actual["arrival_times"].gt(0).unsqueeze(1),
            })
            np.random.seed(8)
            windows.append(sample_larsen_future("5-A", actual, state, 3, 9))
    finally:
        np.random.set_state(rng_state)
    assert observed_rates == [9.0, 9.0]
    assert (windows[0]["arrival_times"] > 240).all()
    assert (windows[0]["arrival_times"] <= 480).all()
    for key in windows[0]:
        torch.testing.assert_close(windows[0][key], windows[1][key])


def test_earliest_deadline_reloads_for_urgent_customer():
    coords = torch.tensor([[[0., 0.], [.1, 0.], [.2, 0.], [.3, 0.]]])
    actual = {
        "all_nodes": coords, "distance_matrix": torch.cdist(coords, coords),
        "arrival_times": torch.zeros(1, 4), "service_times": torch.zeros(1, 4),
        "window_starts": torch.zeros(1, 4), "window_ends": torch.tensor([[0., 10., 20., 30.]]),
        "speed": torch.tensor([1.]), "time_horizon": torch.tensor([480.]),
        "latest_end": torch.tensor([120.]), "graph": torch.zeros(1, 4, 4, dtype=torch.bool),
        "vehicle_capacity": torch.tensor([1.]), "demand": torch.tensor([[0., .6, .6, .4]]),
    }
    tour, _ = earliest_deadline(PDCTRPTW, actual)
    assert tour.tolist() == [[0, 1, 0, 2, 3]]
