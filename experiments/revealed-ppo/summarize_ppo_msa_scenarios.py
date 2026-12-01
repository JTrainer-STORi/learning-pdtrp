"""Compare the complete, paired 10- and 20-scenario PPO-MSA GPU runs."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from summarize_ppo_msa_timing import MATCHED_FIELDS, read_samples


PROBLEMS = ("pdtrp", "pdctrp", "pdtrptw", "pdctrptw")
TRAINING_FAMILIES = ("uniform-uniform", "skew-spatio-temporal-v2")
TEST_FAMILIES = (*TRAINING_FAMILIES, "skew-spatio-temporal-v2-shuffled-calls", "ortec-locations")
DODS = ("0.2", "0.5", "0.8")
SCENARIO_COUNTS = (10, 20)
TIE_TOLERANCE = 1e-5
PAIR_FIELDS = tuple(key for key in MATCHED_FIELDS if key != "scenarios") + (
    "device", "gpu", "host", "torch_version", "slurm_job_id",
)


def study_cases():
    for problem, training, checkpoint, test, dod in product(
        PROBLEMS, TRAINING_FAMILIES, range(3), TEST_FAMILIES, DODS
    ):
        for seed in range(3 if problem == "pdctrptw" else 1):
            relative = Path(problem, training, f"seed-{checkpoint}", test, f"dod-{dod}", f"scenario-seed-{seed}")
            yield relative, (problem, training, checkpoint, test, dod, seed)


def read_pair(directory, problem, checkpoint, dod, seed):
    runs = [directory / f"scenarios-{count}" for count in SCENARIO_COUNTS]
    k10, k20 = (json.loads((run / "summary.json").read_text()) for run in runs)
    if any(k10[key] != k20[key] for key in PAIR_FIELDS):
        mismatched = [key for key in PAIR_FIELDS if k10[key] != k20[key]]
        raise ValueError(f"Run settings differ in {directory}: {', '.join(mismatched)}")
    expected = {
        "problem": problem, "dod": float(dod), "training_seed": checkpoint,
        "seed": seed, "num_samples": 100, "offset": 0, "device": "cuda",
        "scenario_decision_policy": "plurality_of_best_ppo_completions",
    }
    if (any(k10[key] != value for key, value in expected.items()) or not k10["gpu"]
            or (k10["scenarios"], k20["scenarios"]) != SCENARIO_COUNTS):
        raise ValueError(f"Unexpected run settings in {directory}")
    old, new = (read_samples(run / "samples.csv", meta) for run, meta in zip(runs, (k10, k20)))
    if [row["instance_seed"] for row in old] != [row["instance_seed"] for row in new]:
        raise ValueError(f"Sample scenario seeds differ in {directory}")
    metrics = np.array([
        [[float(row[key]) for key in ("objective", "distance", "lateness", "runtime_seconds")]
         for row in arm]
        for arm in (old, new)
    ])
    if (not np.isfinite(metrics).all() or (metrics[:, :, 3] <= 0).any()
            or not np.allclose(metrics[:, :, 0], metrics[:, :, 1] + metrics[:, :, 2],
                               rtol=1e-7, atol=TIE_TOLERANCE)):
        raise ValueError(f"Invalid route scores or times in {directory}")
    return k10, metrics


def collect(root):
    cases = list(study_cases())
    missing = [
        str(relative / f"scenarios-{count}")
        for relative, _ in cases for count in SCENARIO_COUNTS
        if not (root / relative / f"scenarios-{count}" / "summary.json").is_file()
    ]
    if missing:
        raise ValueError(f"{len(missing)} of {2 * len(cases)} runs are missing, starting with {', '.join(missing[:4])}")

    groups = defaultdict(list)
    checkpoints = {}
    datasets = {}
    source_hashes = set()
    for relative, (problem, training, checkpoint, test, dod, seed) in cases:
        directory = root / relative
        meta, metrics = read_pair(directory, problem, checkpoint, dod, seed)
        source_hashes.add((directory / "source.sha256").read_bytes())
        checkpoint_digest = meta["checkpoint_sha256"]
        dataset_digest = meta["dataset_sha256"]
        checkpoint_key = problem, training, checkpoint
        dataset_key = problem, test, dod
        if (checkpoints.setdefault(checkpoint_key, checkpoint_digest) != checkpoint_digest
                or datasets.setdefault(dataset_key, dataset_digest) != dataset_digest):
            raise ValueError(f"Checkpoint or dataset changed across runs in {directory}")
        # Only PDCTRPTW has a pooled multi-seed estimate. Other problems
        # contribute their seed-0 results to their own summaries.
        scope = (str(seed), "All") if problem == "pdctrptw" else (str(seed),)
        block = metrics, checkpoint_key, dataset_key
        for key in product((training, "All"), (test, "All"), (dod, "All"), scope, (meta["gpu"], "All")):
            groups[problem, *key].append(block)
    if len(source_hashes) != 1:
        raise ValueError("Recorded evaluator or model source hashes changed during the array")
    return groups


def summarize(key, blocks):
    problem, training, test, dod, seed, gpu = key
    scores = np.concatenate([block[0] for block in blocks], axis=1)
    delta = scores[1, :, 0] - scores[0, :, 0]
    row = {
        "problem": problem, "training_family": training, "test_family": test, "dod": dod,
        "scenario_seed": seed, "gpu": gpu, "paired_runs": len(blocks),
        "test_instances": 100 * len({block[2] for block in blocks}),
        "checkpoints": len({block[1] for block in blocks}), "paired_routes": len(delta),
        "k20_wins": int((delta < -TIE_TOLERANCE).sum()),
        "ties": int((abs(delta) <= TIE_TOLERANCE).sum()),
        "k20_losses": int((delta > TIE_TOLERANCE).sum()),
        "mean_objective_delta": float(delta.mean()),
    }
    tail_count = (len(delta) + 19) // 20
    for count, (cost, dist, late, seconds) in zip(SCENARIO_COUNTS, scores.transpose(0, 2, 1)):
        row.update({f"k{count}_{name}": float(value) for name, value in {
            "mean_objective": cost.mean(),
            "p95_objective": np.quantile(cost, 0.95),
            "p99_objective": np.quantile(cost, 0.99),
            "worst_5pct_mean_objective": np.partition(cost, -tail_count)[-tail_count:].mean(),
            "mean_distance": dist.mean(),
            "mean_lateness": late.mean(),
            "pct_late_routes": 100 * (late > TIE_TOLERANCE).mean(),
            "mean_route_seconds": seconds.mean(),
            "p95_route_seconds": np.quantile(seconds, 0.95),
        }.items()})
    row["objective_change_pct"] = 100 * row["mean_objective_delta"] / row["k10_mean_objective"]
    row["runtime_ratio"] = row["k20_mean_route_seconds"] / row["k10_mean_route_seconds"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="The array's cuda result directory")
    parser.add_argument("--output", type=Path, help="Defaults to k10-vs-k20.csv beside the cuda directory")
    args = parser.parse_args()
    try:
        groups = collect(args.root)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    rows = [summarize(key, blocks) for key, blocks in sorted(groups.items())]
    output = args.output or args.root.parent / "k10-vs-k20.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if all(row[key] == "All" for key in ("training_family", "test_family", "dod", "gpu")):
            print(f"{row['problem'].upper()} seed {row['scenario_seed']}: "
                  f"{row['objective_change_pct']:+.2f}% objective, {row['runtime_ratio']:.2f}x runtime")
    print(output)


if __name__ == "__main__":
    main()
