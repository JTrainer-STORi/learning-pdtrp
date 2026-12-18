"""Summarize matched Boston PPO evaluations and their timing interaction."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiment import TEST_ARMS, TRAIN_ARMS


def read_evaluations(root, seeds):
    results = {}
    fingerprints = {}
    manifest_key = None
    for path in sorted(root.glob("*/test.csv")):
        manifest = json.loads(path.with_suffix(".json").read_text())
        key = (manifest["pool_sha256"], manifest["sample_seed"], manifest["test_size"])
        if manifest_key is not None and key != manifest_key:
            raise ValueError("Evaluation files use different pools, sample seeds or test sizes")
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
    expected.update(("nearest_neighbour", None, arm) for arm in TEST_ARMS)
    if manifest_key is None or set(results) != expected:
        raise ValueError("Expected both training arms for every seed and one nearest-neighbour baseline")
    samples = set(range(manifest_key[2]))
    if any(set(series) != samples for series in results.values()):
        raise ValueError("One or more methods lack matched sample IDs")
    return results


def save_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def metrics(series):
    return {field: np.asarray([float(series[i][field]) for i in sorted(series)])
            for field in ("driving_minutes", "road_km", "request_delay", "return_minutes", "district_crossings")}


def summarize(root, seeds):
    runs = read_evaluations(root, seeds)
    summary = []
    for (method, seed, arm), series in sorted(runs.items()):
        values = metrics(series)
        means = {field: float(np.mean(v)) for field, v in values.items()}
        summary.append(dict(method=method, seed=seed, test_arm=arm, n=len(series), **means,
                            p95_driving_minutes=np.quantile(values["driving_minutes"], .95)))

    arm_gaps = {}
    paired = []

    def add_effect(label, values):
        draws = np.random.default_rng(819574).choice(values, (5000, len(values)), replace=True)
        low, high = np.quantile(draws.mean(axis=1), [.025, .975])
        paired.append(dict(effect=label, driving_minutes=float(np.mean(values)), low95=low, high95=high))

    for arm in TEST_ARMS:
        cost = {method: np.stack([
            metrics(runs[method, seed, arm])["driving_minutes"] for seed in group
        ]) for method, group in (("profiled", seeds), ("shuffled", seeds), ("nearest_neighbour", (None,)))}
        seed_gaps = cost["shuffled"] - cost["profiled"]
        arm_gaps[arm] = seed_gaps.mean(axis=0)
        add_effect(f"profiled-training savings vs shuffled-training on {arm}", arm_gaps[arm])
        for method in TRAIN_ARMS:
            add_effect(f"{method}-training savings vs nearest neighbour on {arm}",
                       (cost["nearest_neighbour"] - cost[method]).mean(axis=0))
    add_effect("additional savings on profiled test calls relative to shuffled calls",
               arm_gaps["profiled"] - arm_gaps["shuffled"])
    save_rows(root / "test-summary.csv", summary)
    save_rows(root / "paired-effects.csv", paired)
    for row in paired:
        print(f"{row['effect']}: {row['driving_minutes']:+.2f} min "
              f"[{row['low95']:+.2f}, {row['high95']:+.2f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    summarize(args.root, args.seeds)


if __name__ == "__main__":
    main()
