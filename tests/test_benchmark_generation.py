"""Synthetic benchmarks survive serialization and remain reproducible."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

import generate_data
from options import get_options
from evaluate_model_free import nearest_neighbour
from utils import load_problem
from utils.data_utils import dataset_to_input
from utils.training_data import make_training_dataset, make_validation_datasets


PROBLEMS = ("pdtrp", "pdctrp", "pdtrptw", "pdctrptw")


@pytest.mark.parametrize("problem_name", PROBLEMS)
@pytest.mark.parametrize("flag", ["--skew-spatio-temporal", "--skew-spatio-temporal-v2"])
def test_skew_preset_matches_training_validation_and_saved_test_rows(tmp_path, problem_name, flag):
    problem = load_problem(problem_name)
    opts = get_options([
        "--problem", problem_name, flag, "--min-customers", "20",
        "--max-customers", "20", "--min_dod", "0.5", "--max_dod", "0.5",
        "--validation-dods", "0.5", "--validation-seed", "20", "--val_size", "1",
        "--epoch_size", "1", "--batch_size", "1", "--neighbors", "-1",
    ])
    np.random.seed(20)
    train = make_training_dataset(problem, opts, epoch=0)
    validation, = make_validation_datasets(problem, opts)

    args = generate_data.parse_args([
        "--problem", problem_name, flag, "--num-customers", "20",
        "--num-samples", "1", "--dod", "0.5", "--seed", "20", "--output", str(tmp_path / "test.txt"),
    ])
    result = generate_data.generate(args)
    metadata = json.loads(Path(result["metadata"]).read_text())
    options = metadata["dataset_options"]
    assert metadata["distribution"] == flag[2:]
    assert options["n_subregions"] == 4
    assert options["arrival_weights"] == [5, 1, 5, 1]
    assert options["arrival_skews"] == ["early", "uniform", "late", "uniform"]
    loaded = problem.make_dataset(filename=result["dataset"], **options)
    assert (loaded[0]["arrival_times"] > 0).sum() == 10
    for key, value in train[0].items():
        torch.testing.assert_close(validation[0][key], value, rtol=0, atol=0)
        torch.testing.assert_close(loaded[0][key], value, rtol=0, atol=0)


def test_skew_preset_resume_and_explicit_generation_options(tmp_path):
    (tmp_path / "args.json").write_text(json.dumps({"skew_spatio_temporal": True}))
    resume = ["--resume", str(tmp_path / "epoch.pt")]
    assert get_options(resume).arrival_weights == [5, 1, 5, 1]
    uniform = get_options(resume + ["--n_subregions", "1"])
    assert not uniform.skew_spatio_temporal and uniform.arrival_weights is None
    with pytest.raises(SystemExit):
        get_options(["--skew-spatio-temporal", "--arrival_weights", "1"])
    with pytest.raises(SystemExit):
        generate_data.parse_args(["--output", "test.txt", "--skew-spatio-temporal",
                                  "--ortec-locations", "ortec.txt"])


def generate(tmp_path, problem, dod=0.5, count=2, seed=20, name="data.txt"):
    args = generate_data.parse_args([
        "--problem", problem, "--num-customers", "50", "--num-samples", str(count),
        "--dod", str(dod), "--seed", str(seed), "--output", str(tmp_path / name),
    ])
    result = generate_data.generate(args)
    return result, json.loads(Path(result["metadata"]).read_text())


@pytest.mark.parametrize("problem_name", PROBLEMS)
@pytest.mark.parametrize("dod,dynamic_count", [(0.2, 10), (0.5, 25), (0.8, 40)])
def test_uniform_benchmark_round_trip_preserves_instances_and_reference_routes(
    tmp_path, problem_name, dod, dynamic_count
):
    result, metadata = generate(tmp_path, problem_name, dod)
    problem = load_problem(problem_name)
    options = metadata["dataset_options"]
    loaded = problem.make_dataset(filename=result["dataset"], **options)
    np.random.seed(20)
    torch.manual_seed(20)
    expected = problem.make_dataset(**options)

    assert len(loaded) == len(expected) == 2
    assert metadata["distribution"] == "uniform-uniform"
    assert metadata["num_nodes_including_depot"] == 51
    assert metadata["num_customers"] == 50
    assert metadata["size_convention"] == "customers_excluding_depot"
    assert metadata["schema_version"] == 3
    assert metadata["customer_order"] == "sampling_order"
    assert metadata["dynamic_customers"] == dynamic_count
    assert metadata["realized_dod"] == dynamic_count / 50
    assert metadata["reference_method"] == "nearest_neighbour"
    assert metadata["reference_is_optimal"] is False
    payload = Path(result["dataset"]).read_bytes()
    assert len(payload.splitlines()) == 2
    assert hashlib.sha256(payload).hexdigest() == metadata["sha256"]
    assert len(metadata["source_sha256"]) >= 8

    for source, actual in zip(expected, loaded):
        for key, value in source.items():
            torch.testing.assert_close(actual[key], value, rtol=0, atol=0)
        nodes, calls = actual["all_nodes"], actual["arrival_times"]
        assert nodes.shape == (51, 2)
        torch.testing.assert_close(nodes[0], torch.tensor([0.5, 0.5]))
        assert torch.all((nodes >= 0) & (nodes <= 1))
        assert calls[0] == 0
        assert (calls[1:] > 0).sum() == dynamic_count
        assert torch.all((calls[calls > 0] >= 1) & (calls[calls > 0] <= 480))
        assert actual["service_times"][0] == 0
        assert actual["service_times"].ge(0).all()

        model_input = dataset_to_input(actual, problem_name, "cpu")
        tour, times = nearest_neighbour(problem, model_input)
        torch.testing.assert_close(tour[0], actual["tour_nodes"])
        torch.testing.assert_close(times[0], actual["visit_times"])
        if problem_name in ("pdtrptw", "pdctrptw"):
            cost, _ = problem.get_costs(model_input, tour, times, model_input["gamma"], model_input["theta"])
            dynamic = calls[1:] > 0
            expected_opening = calls[1:] + actual["distance_matrix"][0, 1:] / actual["speed"]
            torch.testing.assert_close(actual["window_starts"][1:][dynamic],
                                       expected_opening[dynamic], rtol=0, atol=0.0011)
            widths = actual["window_ends"][1:] - actual["window_starts"][1:]
            assert widths.ge(60 - 0.0011).all() and widths.le(180 + 0.0011).all()
        else:
            cost, _ = problem.get_costs(model_input, tour)
        assert torch.isfinite(cost).all()


@pytest.mark.parametrize("problem", PROBLEMS)
def test_seed_and_sample_count_produce_stable_benchmark_prefixes(tmp_path, problem):
    first, _ = generate(tmp_path, problem, count=2, name="first.txt")
    again, _ = generate(tmp_path, problem, count=2, name="again.txt")
    longer, _ = generate(tmp_path, problem, count=3, name="longer.txt")
    other, _ = generate(tmp_path, problem, count=2, seed=21, name="other.txt")
    rows = lambda result: Path(result["dataset"]).read_bytes().splitlines()
    assert rows(first) == rows(again) == rows(longer)[:2]
    assert rows(first) != rows(other)


@pytest.mark.parametrize("problem_name", ["pdtrptw", "pdctrptw"])
def test_saved_uniform_tw_benchmarks_keep_locations_services_and_demands_across_dods(tmp_path, problem_name):
    datasets = []
    for dod in (0.2, 0.5, 0.8):
        result, metadata = generate(tmp_path, problem_name, dod, count=3, name=f"dod-{dod}.txt")
        datasets.append(load_problem(problem_name).make_dataset(
            filename=result["dataset"], **metadata["dataset_options"]
        ))
    for index in range(3):
        reference = datasets[0][index]
        for dataset in datasets[1:]:
            sample = dataset[index]
            for key in ("all_nodes", "service_times", "distance_matrix", "demand"):
                if key in reference:
                    torch.testing.assert_close(sample[key], reference[key], rtol=0, atol=0)
            retained = reference["arrival_times"] > 0
            torch.testing.assert_close(sample["arrival_times"][retained],
                                       reference["arrival_times"][retained], rtol=0, atol=0)


def test_generator_refuses_to_overwrite_existing_benchmarks(tmp_path):
    result, _ = generate(tmp_path, "pdtrp")
    original = Path(result["dataset"]).read_bytes()
    with pytest.raises(FileExistsError):
        generate(tmp_path, "pdtrp")
    assert Path(result["dataset"]).read_bytes() == original


def test_generator_cli_writes_machine_readable_manifest(tmp_path):
    command = [sys.executable, str(Path(generate_data.__file__)), "--problem", "pdtrptw",
               "--num-samples", "1", "--output", str(tmp_path / "data.txt")]
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    result = json.loads(completed.stdout)
    assert result["samples"] == 1
    assert Path(result["dataset"]).is_file()
    assert Path(result["metadata"]).is_file()


@pytest.mark.parametrize("problem_name", PROBLEMS)
def test_v2_matched_calls_and_customer_ids_across_dynamism(tmp_path, problem_name):
    problem = load_problem(problem_name)
    previous = None
    for dod in (0, 0.05, 0.5, 1):
        args = generate_data.parse_args([
            "--skew-spatio-temporal-v2", "--problem", problem_name, "--num-customers", "20",
            "--num-samples", "3", "--dod", str(dod), "--time-horizon", "10", "--seed", "41",
            "--output", str(tmp_path / f"test-{dod}.txt"),
        ])
        result = generate_data.generate(args)
        members = (result, result["shuffled_calls"])
        datasets = []
        for member, companion in zip(members, reversed(members)):
            metadata = json.loads(Path(member["metadata"]).read_text())
            assert metadata["customer_order"] == "randomized"
            assert metadata["paired_dataset"]["sha256"] == companion["sha256"]
            assert metadata["paired_dataset"]["filename"] == Path(companion["dataset"]).name
            datasets.append(problem.make_dataset(filename=member["dataset"], **metadata["dataset_options"]))
        for i, (base, control) in enumerate(zip(*datasets)):
            fixed = {"all_nodes", "service_times", "distance_matrix", "graph", "demand"}
            for key in fixed.intersection(base):
                assert torch.equal(base[key], control[key])
                if previous is not None:
                    assert torch.equal(base[key], previous[i][key])
            calls, shuffled = base["arrival_times"], control["arrival_times"]
            assert torch.equal(calls.sort().values, shuffled.sort().values)
            dynamic = calls > 0
            assert dynamic.sum() == int(20 * dod)
            assert torch.equal(dynamic, shuffled > 0)
            if previous is not None:
                retained = previous[i]["arrival_times"] > 0
                assert torch.equal(calls[retained], previous[i]["arrival_times"][retained])
            if dynamic.sum() <= 1:
                assert torch.equal(calls, shuffled)
            else:
                assert not torch.equal(calls, shuffled)
            if "window_starts" in base:
                for key in ("window_starts", "window_ends"):
                    assert torch.equal(base[key][~dynamic], control[key][~dynamic])
                travel = base["distance_matrix"][0, dynamic] / base["speed"]
                # The same closing-time uniform variate is scaled to each new feasible interval.
                quantiles = []
                for item in (base, control):
                    opening = item["arrival_times"][dynamic] + travel
                    torch.testing.assert_close(item["window_starts"][dynamic], opening, rtol=0, atol=.001)
                    lower = opening + args.min_time_window
                    upper = (opening + args.max_time_window).clamp(max=720)
                    quantiles.append((item["window_ends"][dynamic] - lower) / (upper - lower))
                torch.testing.assert_close(*quantiles, rtol=0, atol=.0001)
            for item in (base, control):
                actual = dataset_to_input(item, problem_name, "cpu")
                tour, times = nearest_neighbour(problem, actual)
                assert torch.equal(item["tour_nodes"], tour[0])
                torch.testing.assert_close(item["visit_times"], times[0])
        previous = datasets[0]


def test_v2_preserves_an_existing_companion_and_replays_prefixes(tmp_path):
    args = generate_data.parse_args(["--skew-spatio-temporal-v2", "--num-samples", "1",
                                     "--output", str(tmp_path / "pair.txt")])
    companion = tmp_path / "pair.shuffled-calls.txt"
    companion.write_text("existing")
    with pytest.raises(FileExistsError):
        generate_data.generate(args)
    assert not args.output.exists()
    assert companion.read_text() == "existing"
    args.output = tmp_path / "first.txt"
    first = generate_data.generate(args)
    args.num_samples = 2
    args.output = tmp_path / "longer.txt"
    longer = generate_data.generate(args)
    for a, b in ((first, longer), (first["shuffled_calls"], longer["shuffled_calls"])):
        assert Path(a["dataset"]).read_bytes() == Path(b["dataset"]).read_bytes().splitlines(keepends=True)[0]


def test_v2_resume_and_explicit_legacy_override(tmp_path):
    (tmp_path / "args.json").write_text(json.dumps({"skew_version": 2, "skew_spatio_temporal": True}))
    resume = ["--resume", str(tmp_path / "epoch.pt")]
    assert get_options(resume).skew_version == 2
    assert get_options(resume + ["--skew-spatio-temporal"]).skew_version == 1
    assert get_options(resume + ["--n_subregions", "1"]).skew_version is None
