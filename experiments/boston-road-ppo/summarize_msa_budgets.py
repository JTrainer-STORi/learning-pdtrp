"""Compare the Boston MSA budget sweep on paired held-out days."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from experiment import ARRIVAL_PATTERNS, DEFAULT_ARRIVAL_PATTERN, DISTRICT_WAVES, TEST_ARMS, TEST_SEED, TRAIN_ARMS, VARIANTS
from summarize import save_rows
from summarize_benchmarks import METRICS, read_shards


DAYS = 48
ARCHIVED = (20, 100, 4, 100)
SWEEP = {
    "k5-1s": (5, 1000, 5, None),
    "k10-1s": (10, 1000, 10, None),
    "k20-1s": (20, 1000, 20, None),
    "k10-5s": (10, 5000, 10, None),
}
SETTINGS = ("scenarios", "solver_time_ms", "workers", "solver_no_improvement_ms")


def load(root, config, pattern=DEFAULT_ARRIVAL_PATTERN):
    for path in root.rglob("offset-*.csv"):
        settings = json.loads(path.with_suffix(".json").read_text())
        if settings.get("arrival_pattern", DEFAULT_ARRIVAL_PATTERN) != pattern:
            raise ValueError(f"Unexpected arrival pattern in {path}")
        if pattern == DISTRICT_WAVES and (settings["wave_training_seed"], settings["wave_training_days"]) != (192533, 8192):
            raise ValueError(f"Unexpected wave prior in {path}")
        if (tuple(settings[field] for field in SETTINGS) != config or settings["method"] != "ortools-msa"
                or settings["test_seed"] != TEST_SEED or settings["seed"] != 819575
                or tuple(settings["priors"]) != TRAIN_ARMS or settings["device"] != "cpu"):
            raise ValueError(f"Unexpected MSA settings in {path}")
    runs = read_shards([root])
    expected = {(problem, test, "ortools_msa", prior, "", "")
                for problem, test, prior in product(VARIANTS, TEST_ARMS, TRAIN_ARMS)}
    if set(runs) != expected:
        raise ValueError(f"Missing or unexpected problem, test, or prior groups in {root}")
    return runs


def compare(archived, sweep_roots, output, pattern=DEFAULT_ARRIVAL_PATTERN, ppo_root=None):
    configs = {"k20-100ms": ARCHIVED, **SWEEP}
    sources = {"k20-100ms": load(archived, ARCHIVED, pattern)}
    sources.update({name: load(root, SWEEP[name], pattern) for name, root in sweep_roots.items()})
    ppo = read_shards([ppo_root]) if ppo_root else None
    ppo_effects = []
    draws = np.random.default_rng(819578).integers(DAYS, size=(10000, DAYS))
    comparisons = [("k20-100ms", name) for name in SWEEP]
    comparisons.extend((("k5-1s", "k10-1s"), ("k10-1s", "k20-1s"), ("k10-1s", "k10-5s")))
    summaries, effects = [], []
    for problem, test, prior in product(VARIANTS, TEST_ARMS, TRAIN_ARMS):
        by_config = {}
        original = None
        for name, runs in sources.items():
            rows = runs[problem, test, "ortools_msa", prior, "", ""]
            if set(rows) != set(range(192 if name == "k20-100ms" else DAYS)):
                raise ValueError(f"Incomplete day coverage for {name}/{problem}/{test}/{prior}")
            identity = [(rows[i]["fingerprint"], rows[i]["pool_sha256"], rows[i]["scenario_seed"]) for i in range(DAYS)]
            if original is None:
                original = identity
            elif original != identity:
                raise ValueError(f"Unmatched days or scenario seeds for {name}/{problem}/{test}/{prior}")

            values = {field: np.array([float(rows[i][field]) for i in range(DAYS)]) for field in METRICS}
            by_config[name] = values
            summaries.append(dict(problem=problem, test_arm=test, prior=prior, configuration=name, days=DAYS,
                                  **dict(zip(SETTINGS, configs[name], strict=True)),
                                  **{f"mean_{field}": value.mean() for field, value in values.items()},
                                  p95_objective=np.quantile(values["objective"], .95),
                                  p95_lateness_minutes=np.quantile(values["lateness_minutes"], .95),
                                  p95_runtime_seconds=np.quantile(values["runtime_seconds"], .95)))

        if ppo is not None:
            for train, seed, method in product(TRAIN_ARMS, ("0", "1", "2"), ("greedy_ppo", "ppo_msa")):
                key = (problem, test, method, prior if method == "ppo_msa" else "", train, seed)
                rows = ppo.get(key, {})
                for i, (fingerprint, pool, scenario_seed) in enumerate(original):
                    if (i not in rows or rows[i]["fingerprint"] != fingerprint or rows[i]["pool_sha256"] != pool
                            or (method == "ppo_msa" and rows[i]["scenario_seed"] != scenario_seed)):
                        raise ValueError(f"Unmatched PPO input for {key} day {i}")
                costs = np.array([float(rows[i]["objective"]) for i in range(DAYS)])
                for name, values in by_config.items():
                    delta = values["objective"] - costs
                    lo, hi = np.quantile(delta[draws].mean(axis=1), [.025, .975])
                    ppo_effects.append(dict(problem=problem, test_arm=test, prior=prior, configuration=name,
                                            method=method, train_arm=train, seed=seed, days=DAYS,
                                            mean_ppo_objective=costs.mean(), mean_objective_saved=delta.mean(),
                                            low95=lo, high95=hi))

        for before, after in comparisons:
            base, trial = by_config[before], by_config[after]
            delta = base["objective"] - trial["objective"]
            lo, hi = np.quantile(delta[draws].mean(axis=1), [.025, .975])
            effects.append(dict(problem=problem, test_arm=test, prior=prior, reference=before, configuration=after,
                                days=DAYS, mean_objective_saved=delta.mean(), low95=lo, high95=hi,
                                pct_objective_saved=100 * delta.mean() / base["objective"].mean(),
                                p95_objective_saved=np.quantile(base["objective"], .95) - np.quantile(trial["objective"], .95),
                                mean_lateness_saved=(base["lateness_minutes"] - trial["lateness_minutes"]).mean(),
                                mean_runtime_added=(trial["runtime_seconds"] - base["runtime_seconds"]).mean()))

    output.mkdir(parents=True, exist_ok=True)
    save_rows(output / "msa-budget-summary.csv", summaries)
    save_rows(output / "msa-budget-paired-effects.csv", effects)
    if ppo_effects:
        save_rows(output / "ppo-vs-msa-budgets.csv", ppo_effects)
    print(f"Verified {len(summaries)} matched budget groups and wrote {len(effects)} paired comparisons.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in SWEEP:
        parser.add_argument(f"--{name}", required=True, type=Path, help=f"Completed {name} array directory")
    parser.add_argument("--arrival-pattern", choices=ARRIVAL_PATTERNS, default=DEFAULT_ARRIVAL_PATTERN)
    parser.add_argument("--archived", type=Path, help="20 × 100 ms reference array")
    parser.add_argument("--ppo", type=Path, help="Greedy PPO and PPO + MSA array for matched comparisons")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.arrival_pattern == DISTRICT_WAVES and args.archived is None:
        parser.error("Supply the wave 20 × 100 ms array with --archived")
    compare(args.archived or Path.home() / "luna/hec/27046180",
            {name: getattr(args, name.replace("-", "_")) for name in SWEEP}, args.out,
            args.arrival_pattern, args.ppo)


if __name__ == "__main__":
    main()
