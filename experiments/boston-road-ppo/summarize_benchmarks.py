"""Check matched Boston benchmark shards and report costs, tails and paired effects."""

import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path

import numpy as np

from experiment import TEST_ARMS, TRAIN_ARMS, VARIANTS, WITH_WINDOWS
from summarize import save_rows


KEYS = ("problem", "test_arm", "method", "prior", "train_arm", "seed")
METRICS = ("objective", "driving_minutes", "lateness_minutes", "late_customer_share", "depot_reloads",
           "return_minutes", "request_delay", "waiting_minutes", "runtime_seconds")
WAVE_ONLINE = ("online_ortools_1s", "online_ortools_5s")
CLASSICAL = ("nearest_neighbour", "first_come_first_served", "online_ortools", "clairvoyant_ortools")


def read_shards(roots):
    runs = defaultdict(dict)
    fingerprints = {}
    pool_hashes, checkpoint_hashes = set(), defaultdict(set)
    for root in roots:
        files = sorted(root.rglob("offset-*.csv"))
        if not files:
            raise ValueError(f"No benchmark shards in {root}")
        for file in files:
            with file.open() as handle:
                for row in csv.DictReader(handle):
                    key = tuple(row[field] for field in KEYS)
                    index = int(row["sample"])
                    case = key[:2] + (index,)
                    same = fingerprints.setdefault(case, row["fingerprint"])
                    if same != row["fingerprint"] or index in runs[key]:
                        raise ValueError(f"Mismatched or duplicated day {case} for {key[2:]} in {file}")
                    pool_hashes.add(row["pool_sha256"])
                    if row["checkpoint_sha256"]:
                        checkpoint_hashes[key[0], key[4], key[5]].add(row["checkpoint_sha256"])
                    runs[key][index] = row
    if len(pool_hashes) != 1 or any(len(hashes) != 1 for hashes in checkpoint_hashes.values()):
        raise ValueError("Benchmark shards use different road pools or checkpoints")
    return runs


def verify_coverage(runs, samples):
    expected = set()
    methods = {key[2] for key in runs}
    classical = CLASSICAL
    if methods.intersection(WAVE_ONLINE):
        classical = tuple(name for name in CLASSICAL if name != "online_ortools") + WAVE_ONLINE
    for problem, arm in product(VARIANTS, TEST_ARMS):
        if methods.intersection(classical):
            rules = (*classical, "earliest_deadline", "window_lookahead") if problem in WITH_WINDOWS else classical
            expected.update((problem, arm, rule, "", "", "") for rule in rules)
        if "ortools_msa" in methods:
            expected.update((problem, arm, "ortools_msa", prior, "", "") for prior in TRAIN_ARMS)
        if methods.intersection(("greedy_ppo", "ppo_msa")):
            for train_arm, seed in product(TRAIN_ARMS, ("0", "1", "2")):
                expected.add((problem, arm, "greedy_ppo", "", train_arm, seed))
                expected.update((problem, arm, "ppo_msa", prior, train_arm, seed) for prior in TRAIN_ARMS)
    missing = sorted(expected - runs.keys())
    if missing:
        raise ValueError(f"Missing {len(missing)} benchmark groups, first missing group is {missing[0]}")
    for key, rows in runs.items():
        if set(rows) != set(range(samples)):
            raise ValueError(f"Incomplete sample coverage for {key}")


def summarize(runs):
    summary = []
    cases = defaultdict(dict)
    for key, rows in sorted(runs.items()):
        summary_row = dict(zip(KEYS, key), days=len(rows))
        for field in METRICS:
            values = np.asarray([float(row[field]) for row in rows.values()])
            summary_row[f"mean_{field}"] = values.mean()
            summary_row[f"p95_{field}"] = np.quantile(values, .95)
        summary.append(summary_row)
        cases[key[:2]][key[2:]] = {i: float(row["objective"]) for i, row in rows.items()}

    effects = []
    def append(problem, test_arm, label, train_arm, seed, differences):
        values = np.asarray(list(differences.values()))
        bootstrap = np.random.default_rng(819576).choice(values, (2000, len(values)), replace=True)
        lo, hi = np.quantile(bootstrap.mean(axis=1), [.025, .975])
        effects.append(dict(problem=problem, test_arm=test_arm, contrast=label, train_arm=train_arm,
                            seed=seed, days=len(values), mean_savings=values.mean(), low95=lo, high95=hi))

    timing_effects = defaultdict(dict)
    for (problem, test_arm), methods in sorted(cases.items()):
        def compare(candidate, control):
            result, baseline = methods.get(candidate), methods.get(control)
            if not result or not baseline or result.keys() != baseline.keys():
                return
            differences = {i: baseline[i] - result[i] for i in sorted(result)}
            label = f"{' '.join(filter(None, candidate[:2]))} vs {' '.join(filter(None, control[:2]))}"
            train_arm, seed = candidate[2:]
            append(problem, test_arm, label, train_arm, seed, differences)
            if candidate[1] == "profiled" and control[1] == "shuffled":
                timing_effects[problem, label, train_arm, seed][test_arm] = differences

        nearest = ("nearest_neighbour", "", "", "")
        oracle = ("clairvoyant_ortools", "", "", "")
        compare(("ortools_msa", "profiled", "", ""), ("ortools_msa", "shuffled", "", ""))
        compare((WAVE_ONLINE[1], "", "", ""), (WAVE_ONLINE[0], "", "", ""))
        for name in ("online_ortools", *WAVE_ONLINE):
            online = (name, "", "", "")
            compare(online, nearest)
            compare(oracle, online)
            for prior in TRAIN_ARMS:
                compare(("ortools_msa", prior, "", ""), online)
        for method, prior, train_arm, seed in methods:
            if method in ("greedy_ppo", "ppo_msa"):
                candidate = method, prior, train_arm, seed
                for control in methods:
                    if control[0] in (*CLASSICAL, *WAVE_ONLINE, "earliest_deadline", "window_lookahead", "ortools_msa"):
                        compare(candidate, control)
            if method == "ppo_msa":
                compare((method, prior, train_arm, seed), ("greedy_ppo", "", train_arm, seed))
                if prior == "profiled":
                    compare((method, prior, train_arm, seed), (method, "shuffled", train_arm, seed))

    for (problem, label, train_arm, seed), tests in sorted(timing_effects.items()):
        profiled, shuffled = tests.get("profiled"), tests.get("shuffled")
        if profiled and shuffled and profiled.keys() == shuffled.keys():
            append(problem, "profiled minus shuffled", label, train_arm, seed,
                   {i: profiled[i] - shuffled[i] for i in sorted(profiled)})
    return summary, effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    runs = read_shards(args.roots)
    if not args.allow_partial:
        verify_coverage(runs, 192)
    summary, effects = summarize(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    save_rows(args.out / "benchmark-summary.csv", summary)
    if effects:
        save_rows(args.out / "benchmark-paired-effects.csv", effects)
    print(f"Summarized {len(summary)} benchmark groups and {len(effects)} matched contrasts.")


if __name__ == "__main__":
    main()
