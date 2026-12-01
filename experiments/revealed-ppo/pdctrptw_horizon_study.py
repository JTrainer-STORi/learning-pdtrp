"""Prepare, measure and compare the matched five-hour PDCTRPTW study."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


PROBLEM = "pdctrptw"
CUSTOMERS = 50
UNIFORM = "uniform-uniform"
SKEW = "skew-spatio-temporal-v2"
SHUFFLED = SKEW + "-shuffled-calls"
DODS = ("0.2", "0.5", "0.8")
SEEDS = (0, 1, 2)
HORIZONS = (5, 10)
TRAIN_FAMILIES = (UNIFORM, SKEW)
TEST_FAMILIES = (UNIFORM, SKEW, SHUFFLED)
OPPORTUNITIES = (
    "pending", "multiple_customers", "both_quadrants",
    "multiple_depart_now", "both_quadrants_depart_now",
)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_path(root, role, family, dod, hours, *, archived=False):
    seed = 26415 if role == "validation" else 26414
    suffix = ".shuffled-calls" if family == SHUFFLED else ""
    directory = SKEW if family == SHUFFLED else family
    base = root / role
    if archived:
        base /= PROBLEM
    return base / directory / f"{PROBLEM}{CUSTOMERS}-dod{dod}-th{hours}-seed{seed}{suffix}.txt"


def attributes(path, samples):
    """Read the matching fields without the serialized reference-tour suffix."""
    rows = []
    for line in path.read_text().splitlines():
        tokens = line.split()
        arrivals = tokens.index("arrival_times")
        service = tokens.index("service_times")
        window = tokens.index("window_starts")
        demand = tokens.index("demands")
        tour = tokens.index("tour")
        parts = tokens[:arrivals] + tokens[arrivals+1:service] + tokens[service+1:window] + tokens[demand+1:tour]
        rows.append(np.array(parts, dtype=float))
    if len(rows) != samples:
        raise ValueError(f"Expected {samples} rows in {path}, found {len(rows)}")
    return np.stack(rows)


def verify_horizon_pair(short, long, samples):
    short_data, long_data = [attributes(path, samples) for path in (short, long)]
    # Each record has 51 nodes including the depot. Only the call-time block
    # should differ among these attributes.
    nodes = CUSTOMERS + 1
    call_block = slice(2 * nodes, 3 * nodes)
    np.testing.assert_array_equal(short_data[:, :call_block.start], long_data[:, :call_block.start])
    np.testing.assert_array_equal(short_data[:, call_block.stop:], long_data[:, call_block.stop:])
    calls5, calls10 = short_data[:, call_block], long_data[:, call_block]
    dynamic = calls10 > 0
    np.testing.assert_array_equal(calls5 > 0, dynamic)
    # The generator draws positive calls on [1, H] minutes and rounds each
    # horizon's calls independently to three decimals.
    np.testing.assert_allclose(calls5[dynamic], 1 + (calls10[dynamic] - 1) * 299 / 599,
                               rtol=0, atol=.001)


def prepare(output, reference):
    from generate_data import generate, parse_args

    for role, samples, seed in (("validation", 64, 26415), ("test", 100, 26414)):
        expected = {}
        checksums = reference / role / PROBLEM / "inputs.sha256"
        for line in checksums.read_text().splitlines():
            checksum, name = line.split()
            expected[name] = checksum
        for family in TRAIN_FAMILIES:
            for dod in DODS:
                short = dataset_path(output, role, family, dod, 5)
                args = [
                    "--problem", PROBLEM, "--num-customers", str(CUSTOMERS), "--num-samples", str(samples),
                    "--time-horizon", "5", "--speed", "4", "--latest-end", "2", "--time-window-scenario", "wide",
                    "--seed", str(seed), "--dod", dod, "--output", str(short),
                ]
                if family == SKEW:
                    args.append("--skew-spatio-temporal-v2")
                generate(parse_args(args))

        pairs = []
        for family in TEST_FAMILIES:
            for dod in DODS:
                short = dataset_path(output, role, family, dod, 5)
                long = dataset_path(reference, role, family, dod, 10, archived=True)
                key = f"{long.parent.name}/{long.name}"
                long_hash = digest(long)
                if long_hash != expected[key]:
                    raise ValueError(f"Archived input checksum mismatch for {long}")
                verify_horizon_pair(short, long, samples)
                pairs.append(dict(role=role, family=family, dod=dod, samples=samples,
                                  short_name=short.relative_to(output).as_posix(),
                                  long_name=long.relative_to(reference).as_posix(),
                                  short_sha256=digest(short), long_sha256=long_hash))
        write_csv(output / f"{role}-pairs.csv", pairs)


def forecast_choices(state):
    """Count revealed options at a real decision while a call remains hidden."""
    import torch

    from problems.request_events import travel_time

    if not state.not_arrived_.any():
        return (0,) * len(OPPORTUNITIES)
    feasible = ~state.get_mask()[0, 0]
    feasible[0] = False  # Count customer choices, independent of a legal reload.
    coords = state.coords[0]
    southwest = (coords < .5).all(dim=-1)
    northeast = (coords >= .5).all(dim=-1)
    distances = state.distance_matrix[0, state.prev_a.item()].unsqueeze(0)
    planned_departure = state.window_starts[0] - travel_time(state, distances)[0]
    depart_now = feasible & (planned_departure <= state.cur_times.item())

    def cross_quadrant(mask):
        return (mask & southwest).any() & (mask & northeast).any()

    values = torch.stack((
        feasible.sum() >= 2, cross_quadrant(feasible),
        depart_now.sum() >= 2, cross_quadrant(depart_now),
    )).tolist()
    return (1, *map(int, values))


def evaluate(argv):
    """Use the standard greedy evaluator with an extra per-decision observer."""
    from unittest.mock import patch

    import evaluate_trained_policy as evaluator
    from problems.pdctrp_tw.state_pdctrptw import StatePDCTRPTW

    args = evaluator.parse_args(argv)
    if args.problem != PROBLEM or args.rollout_candidates or not args.record_decision_times:
        raise ValueError("Use PDCTRPTW greedy evaluation with --record-decision-times")
    original_dataset = evaluator.evaluate_dataset
    original_update = StatePDCTRPTW.update

    def measure(model, problem, path, device, options, decision_records):
        counts = []

        def observe(state, selected):
            if state.i.item() == 0:
                counts.append(dict.fromkeys(OPPORTUNITIES, 0))
                counts[-1]["decisions"] = 0
            counts[-1]["decisions"] += 1
            for key, value in zip(OPPORTUNITIES, forecast_choices(state)):
                counts[-1][key] += value
            return original_update(state, selected)

        with patch.object(StatePDCTRPTW, "update", observe):
            routes = original_dataset(model, problem, path, device, options, decision_records)
        if len(routes) != args.num_samples or len(routes) != len(counts):
            raise ValueError(f"Incomplete route or opportunity output for {path}")
        for route, count in zip(routes, counts):
            if route["decisions"] != count["decisions"]:
                raise ValueError(f"Opportunity counts do not match decisions for {path}")
            route.update(count)
        return routes

    with patch.object(evaluator, "evaluate_dataset", measure):
        manifest = evaluator.main(argv)
    checksums = {
        "checkpoint": digest(Path(manifest["checkpoint"])),
        "datasets": {entry["dataset"]: digest(Path(entry["dataset"])) for entry in manifest["datasets"]},
    }
    (Path(args.output_dir) / "forecast-inputs.json").write_text(json.dumps(checksums, indent=2) + "\n")


def read_cell(case, seed, training, train_hours, test_hours, test, dod, pairs, checkpoint_hash):
    folder = case / f"train-{train_hours}h/test-{test_hours}h/{test}"
    manifest = json.loads((folder / "manifest.json").read_text())
    expected = dict(problem=PROBLEM, training_seed=seed, rollout_candidates=0, offset=0,
                    num_samples_requested=100, device="cpu", evaluation_seed=12346)
    if (any(manifest.get(key) != value for key, value in expected.items())
            or manifest["dataset_parameters"] != dict(speed=4, time_horizon=test_hours, latest_end=2)):
        raise ValueError(f"Unexpected evaluation settings in {folder}")
    pair = pairs[test, dod]
    size = "short" if test_hours == 5 else "long"
    relative = Path(pair[f"{size}_name"])
    name = relative.name
    entry, = [item for item in manifest["datasets"] if Path(item["dataset"]).parts[-2:] == relative.parts[-2:]]
    if (entry["samples"] != 100 or entry["checkpoint"] != manifest["checkpoint"]
            or entry["rollout_candidates"] != 0 or entry["offset"] != 0):
        raise ValueError(f"Unexpected sample set or checkpoint in {folder}")
    checksums = json.loads((folder / "forecast-inputs.json").read_text())
    if (checksums["checkpoint"] != checkpoint_hash
            or checksums["datasets"].get(entry["dataset"]) != pair[f"{size}_sha256"]):
        raise ValueError(f"Evaluation checksum mismatch in {folder}/{name}")
    with (folder / f"{Path(name).stem}.samples.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [int(r["sample"]) for r in rows] != list(range(100)):
        raise ValueError(f"Unexpected routes for {folder}/{name}")
    fields = ("objective", "distance_penalty", "lateness_penalty", "decisions", *OPPORTUNITIES)
    values = {key: np.array([float(r[key]) for r in rows]) for key in fields}
    counts = values["decisions"]
    if not (0 <= values["pending"]).all() or not (values["pending"] <= counts).all():
        raise ValueError(f"Invalid decision counts for {folder}/{name}")
    result = dict(seed=seed, training=training, train_hours=train_hours, test_hours=test_hours,
                  test=test, dod=dod, routes=len(rows), **{key: value.mean() for key, value in values.items()})
    result["p95_objective"] = np.quantile(values["objective"], .95)
    return result, values["objective"]


def summarize(root):
    metrics, contrasts, interactions = [], [], []
    common_pairs = None
    for seed in SEEDS:
        costs = {}
        for training in TRAIN_FAMILIES:
            case = root / training / f"seed-{seed}"
            with (case / "data-th5/test-pairs.csv").open(newline="") as handle:
                pairs = {(row["family"], row["dod"]): row for row in csv.DictReader(handle)}
            if set(pairs) != {(test, dod) for test in TEST_FAMILIES for dod in DODS}:
                raise ValueError(f"Missing paired test datasets for {case}")
            if common_pairs is not None and common_pairs != pairs:
                raise ValueError(f"Tasks evaluated different datasets at {case}")
            common_pairs = pairs
            hashes = (case / "checkpoints.sha256").read_text().splitlines()
            checkpoints = {hours: line.split()[0] for hours, line in zip(HORIZONS, hashes, strict=True)}
            for train_hours in HORIZONS:
                for test_hours in HORIZONS:
                    for test in TEST_FAMILIES:
                        for dod in DODS:
                            row, cost = read_cell(
                                case, seed, training, train_hours, test_hours, test, dod, pairs, checkpoints[train_hours],
                            )
                            metrics.append(row)
                            costs[training, train_hours, test_hours, test, dod] = cost

        for test_hours in HORIZONS:
            for test in TEST_FAMILIES:
                for dod in DODS:
                    for train_hours in HORIZONS:
                        uniform = costs[UNIFORM, train_hours, test_hours, test, dod]
                        skew = costs[SKEW, train_hours, test_hours, test, dod]
                        contrasts.append(pair_metrics(seed, test_hours, test, dod, "skew-minus-uniform",
                                                      f"train-{train_hours}h", uniform, skew))
                    for training in TRAIN_FAMILIES:
                        long = costs[training, 10, test_hours, test, dod]
                        short = costs[training, 5, test_hours, test, dod]
                        contrasts.append(pair_metrics(seed, test_hours, test, dod, "5h-minus-10h-training",
                                                      training, long, short))
            for train_hours in HORIZONS:
                for dod in DODS:
                    intact = costs[SKEW, train_hours, test_hours, SKEW, dod] - costs[UNIFORM, train_hours, test_hours, SKEW, dod]
                    shuffled = costs[SKEW, train_hours, test_hours, SHUFFLED, dod] - costs[UNIFORM, train_hours, test_hours, SHUFFLED, dod]
                    interactions.append(dict(seed=seed, train_hours=train_hours, test_hours=test_hours, dod=dod,
                                             skew_change_intact=intact.mean(), skew_change_shuffled=shuffled.mean(),
                                             additional_intact_advantage=(shuffled - intact).mean()))
    write_csv(root / "metrics.csv", metrics)
    write_csv(root / "paired.csv", contrasts)
    write_csv(root / "forecast-effect.csv", interactions)


def pair_metrics(seed, test_hours, test, dod, contrast, fixed, control, candidate):
    diff = candidate - control
    return dict(seed=seed, test_hours=test_hours, test=test, dod=dod, contrast=contrast, fixed=fixed,
                control_mean=control.mean(), candidate_mean=candidate.mean(),
                mean_change=diff.mean(), pct_change=100 * diff.mean() / control.mean(),
                wins=int((diff < -1e-5).sum()), ties=int((abs(diff) <= 1e-5).sum()),
                losses=int((diff > 1e-5).sum()))


def main(argv):
    if argv[:1] == ["evaluate"]:
        evaluate(argv[1:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare")
    data.add_argument("output", type=Path)
    data.add_argument("reference", type=Path)
    commands.add_parser("summarize").add_argument("array_directory", type=Path)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.output, args.reference)
    else:
        summarize(args.array_directory)


if __name__ == "__main__":
    main(sys.argv[1:])
