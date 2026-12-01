"""Pair the complete 100-instance CPU and GPU PPO-MSA runs by inputs and sample."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


MATCHED_FIELDS = (
    "problem", "dod", "checkpoint_sha256", "dataset_sha256", "dataset_parameters",
    "training_seed", "offset", "num_samples", "scenarios", "candidates", "seed",
    "min_trips", "max_trips", "ortec_locations_sha256", "skew_spatio_temporal_v2",
    "shuffle_dynamic_calls", "service_times_mean", "service_times_var",
    "min_time_window", "max_time_window", "scenario_decision_policy", "cpu_threads",
)


def read_samples(path, metadata):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    offset = metadata["offset"]
    if [int(r["sample"]) for r in rows] != list(range(offset, offset + metadata["num_samples"])):
        raise ValueError(f"Incomplete or misordered evaluation at {path}")
    return rows


def cpu_name(path):
    for line in path.read_text().splitlines():
        label, _, value = line.partition(":")
        if label == "Model name":
            return value.strip()
    return "unknown"


def read_greedy(job, metadata):
    directory = job / "greedy"
    manifest = json.loads((directory / "manifest.json").read_text())
    stem = Path(metadata["dataset"]).stem
    expected = dict(
        device=metadata["device"], problem=metadata["problem"], checkpoint=metadata["checkpoint"],
        dataset_parameters=metadata["dataset_parameters"], training_seed=metadata["training_seed"],
        offset=metadata["offset"], num_samples_requested=metadata["num_samples"], rollout_candidates=0,
    )
    if (any(manifest.get(key) != value for key, value in expected.items())
            or [row["dataset"] for row in manifest["datasets"]] != [metadata["dataset"]]):
        raise ValueError(f"Greedy and PPO-MSA settings differ in {job}")
    return read_samples(directory / f"{stem}.samples.csv", metadata)


def compare(cpu_root, gpu_root, *, transfer100=False):
    cpu_cases = {p.relative_to(cpu_root) for p in cpu_root.rglob("scenarios-*/summary.json")}
    gpu_cases = {p.relative_to(gpu_root) for p in gpu_root.rglob("scenarios-*/summary.json")}
    expected_cells = 576
    if len(cpu_cases) != expected_cells or cpu_cases != gpu_cases:
        raise ValueError(
            f"Expected {expected_cells} matching CPU/GPU cells, found {len(cpu_cases)} CPU and {len(gpu_cases)} GPU"
        )

    for relative in sorted(cpu_cases):
        cpu_path = cpu_root / relative
        gpu_path = gpu_root / relative
        cpu = json.loads(cpu_path.read_text())
        gpu = json.loads(gpu_path.read_text())
        if (cpu["device"], gpu["device"]) != ("cpu", "cuda"):
            raise ValueError(f"Unexpected devices for {relative}")
        if any(cpu[key] != gpu[key] for key in MATCHED_FIELDS):
            raise ValueError(f"CPU and GPU settings differ for {relative}")
        if transfer100:
            if (cpu["offset"] not in (0, 25, 50, 75) or cpu["num_samples"] != 25 or cpu["scenarios"] != 5
                    or relative.parent.parent.name != f"offset-{cpu['offset']}"):
                raise ValueError(f"Expected a 25-instance chunk with five scenarios for {relative}")
        elif (cpu["offset"], cpu["num_samples"]) != (0, 100):
            raise ValueError(f"Expected the full 100-instance test file for {relative}")
        cpu_job = cpu_path.parent.parent
        gpu_job = gpu_path.parent.parent
        for name in ("source.sha256", "git-revision.txt"):
            if (cpu_job / name).read_bytes() != (gpu_job / name).read_bytes():
                raise ValueError(f"CPU and GPU source revisions differ for {relative}")

        cpu_rows, gpu_rows = (
            read_samples(path.with_name("samples.csv"), meta)
            for path, meta in ((cpu_path, cpu), (gpu_path, gpu))
        )
        if [r["instance_seed"] for r in cpu_rows] != [r["instance_seed"] for r in gpu_rows]:
            raise ValueError(f"CPU and GPU scenario seeds differ for {relative}")
        costs = [float(g["objective"]) - float(c["objective"]) for c, g in zip(cpu_rows, gpu_rows)]
        cpu_time = mean(float(r["runtime_seconds"]) for r in cpu_rows)
        gpu_time = mean(float(r["runtime_seconds"]) for r in gpu_rows)
        problem, training_family, _, test_family, *_ = relative.parts
        row = dict(
            problem=problem, training_family=training_family, training_seed=cpu["training_seed"],
            test_family=test_family, dod=cpu["dod"], scenarios=cpu["scenarios"], samples=len(costs),
            cpu=cpu_name(cpu_job / "cpu.txt"), gpu_host_cpu=cpu_name(gpu_job / "cpu.txt"),
            gpu=gpu["gpu"], cpu_mean_seconds=cpu_time, gpu_mean_seconds=gpu_time,
            gpu_speedup=cpu_time / gpu_time, cpu_p95_seconds=cpu["runtime_p95_seconds"],
            gpu_p95_seconds=gpu["runtime_p95_seconds"],
            cpu_objective=cpu["objective_mean"], gpu_objective=gpu["objective_mean"],
            objective_delta_gpu_minus_cpu=mean(costs),
            different_objectives=sum(abs(delta) > 1e-5 for delta in costs),
            cpu_mean_branches=mean(int(r["branch_count"]) for r in cpu_rows),
            gpu_mean_branches=mean(int(r["branch_count"]) for r in gpu_rows),
        )
        if transfer100:
            row["offset"] = cpu["offset"]
            for label, job, meta in (("cpu", cpu_job, cpu), ("gpu", gpu_job, gpu)):
                greedy = read_greedy(job, meta)
                objective = mean(float(r["objective"]) for r in greedy)
                row[f"{label}_greedy_objective"] = objective
                row[f"{label}_greedy_mean_seconds"] = mean(float(r["runtime_seconds"]) for r in greedy)
                row[f"{label}_msa_vs_greedy_pct"] = 100 * (meta["objective_mean"] / objective - 1)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu_root", type=Path, help="CPU array's cpu directory")
    parser.add_argument("gpu_root", type=Path, help="GPU array's cuda directory")
    parser.add_argument("--transfer100", action="store_true", help="Compare the chunked 100-customer transfer runs")
    args = parser.parse_args()
    rows = list(compare(args.cpu_root, args.gpu_root, transfer100=args.transfer100))
    output = args.gpu_root.parent / "cpu-gpu-timing.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["scenarios"], row["gpu"]].append(row)
    for (scenarios, gpu), group in sorted(groups.items()):
        cpu_time = mean(row["cpu_mean_seconds"] for row in group)
        gpu_time = mean(row["gpu_mean_seconds"] for row in group)
        print(f"{scenarios} scenarios, {gpu}, {len(group)} cells: "
              f"CPU {cpu_time:.2f} s/route, GPU {gpu_time:.2f} s/route, {cpu_time / gpu_time:.2f}x")
    print(output)


if __name__ == "__main__":
    main()
