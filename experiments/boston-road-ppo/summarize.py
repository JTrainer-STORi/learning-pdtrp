"""Summarize matched Boston PPO evaluations and their timing interaction."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiment import DEFAULT_ARRIVAL_PATTERN, TEST_ARMS, TRAIN_ARMS, WITH_WINDOWS


BASE_FIELDS = ("driving_minutes", "road_km", "request_delay", "return_minutes", "district_crossings")
VARIANT_FIELDS = ("objective", "lateness_minutes", "late_customer_share", "depot_reloads", "waiting_minutes")


def read_evaluations(root, seeds):
    results = {}
    fingerprints = {}
    manifest_key = None
    for path in sorted(root.glob("*/test.csv")):
        manifest = json.loads(path.with_suffix(".json").read_text())
        key = (manifest["pool_sha256"], manifest["sample_seed"], manifest["test_size"],
               manifest.get("problem", "pdtrp"), manifest.get("arrival_pattern", DEFAULT_ARRIVAL_PATTERN))
        if manifest_key is not None and key != manifest_key:
            raise ValueError("Evaluation files use different problems, pools, sample seeds, test sizes or arrival patterns")
        manifest_key = key
        with path.open() as stream:
            for row in csv.DictReader(stream):
                sample = int(row["sample"])
                test_arm = row["test_arm"]
                mark = fingerprints.setdefault((test_arm, sample), row["fingerprint"])
                if row["fingerprint"] != mark:
                    raise ValueError(f"Mismatched test case in {path} at {test_arm}/{sample}")
                method = row["train_arm"] if row["method"] == "ppo" else row["method"]
                seed = int(row["seed"]) if row["method"] == "ppo" else None
                series = results.setdefault((method, seed, test_arm), {})
                if sample in series:
                    raise ValueError(f"Duplicate evaluation in {path} at {test_arm}/{sample}")
                series[sample] = row
    expected = {(method, seed, arm) for method in TRAIN_ARMS for seed in seeds for arm in TEST_ARMS}
    if manifest_key is None:
        raise ValueError(f"No evaluation files under {root}")
    problem = manifest_key[3]
    baselines = ("nearest_neighbour", "window_lookahead") if problem in WITH_WINDOWS else ("nearest_neighbour",)
    expected.update((method, None, arm) for method in baselines for arm in TEST_ARMS)
    if set(results) != expected:
        raise ValueError(f"Expected both training arms for every seed and one set of {', '.join(baselines)} results")
    samples = set(range(manifest_key[2]))
    if any(set(series) != samples for series in results.values()):
        raise ValueError("One or more methods lack matched sample IDs")
    return results, problem, baselines


def save_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def metrics(series, fields):
    return {field: np.asarray([float(series[i][field]) for i in sorted(series)])
            for field in fields}


def summarize(root, seeds):
    runs, problem, baselines = read_evaluations(root, seeds)
    fields = BASE_FIELDS if problem == "pdtrp" else BASE_FIELDS + VARIANT_FIELDS
    objective = "driving_minutes" if problem == "pdtrp" else "objective"
    summary = []
    for (method, seed, arm), series in sorted(runs.items()):
        values = metrics(series, fields)
        means = {field: float(np.mean(v)) for field, v in values.items()}
        tails = {"p95_driving_minutes": np.quantile(values["driving_minutes"], .95)}
        if problem != "pdtrp":
            tails.update(p95_objective=np.quantile(values["objective"], .95),
                         p95_lateness_minutes=np.quantile(values["lateness_minutes"], .95))
        summary.append(dict(method=method, seed=seed, test_arm=arm, n=len(series), **means, **tails))

    arm_gaps = {}
    paired = []

    def add_effect(label, values):
        draws = np.random.default_rng(819574).choice(values, (5000, len(values)), replace=True)
        low, high = np.quantile(draws.mean(axis=1), [.025, .975])
        paired.append(dict(effect=label, **{objective: float(np.mean(values))}, low95=low, high95=high))

    for arm in TEST_ARMS:
        groups = [(method, seeds) for method in TRAIN_ARMS] + [(method, (None,)) for method in baselines]
        cost = {method: np.stack([
            metrics(runs[method, seed, arm], (objective,))[objective] for seed in group
        ]) for method, group in groups}
        seed_gaps = cost["shuffled"] - cost["profiled"]
        arm_gaps[arm] = seed_gaps.mean(axis=0)
        add_effect(f"profiled-training savings vs shuffled-training on {arm}", arm_gaps[arm])
        for baseline in baselines:
            for method in TRAIN_ARMS:
                label = baseline.replace("_", " ")
                add_effect(f"{method}-training savings vs {label} on {arm}",
                           (cost[baseline] - cost[method]).mean(axis=0))
    add_effect("additional savings on profiled test calls relative to shuffled calls",
               arm_gaps["profiled"] - arm_gaps["shuffled"])
    save_rows(root / "test-summary.csv", summary)
    save_rows(root / "paired-effects.csv", paired)
    for row in paired:
        print(f"{row['effect']}: {row[objective]:+.2f} min "
              f"[{row['low95']:+.2f}, {row['high95']:+.2f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    summarize(args.root, args.seeds)


if __name__ == "__main__":
    main()
