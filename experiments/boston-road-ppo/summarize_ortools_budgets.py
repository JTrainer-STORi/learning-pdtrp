"""Compare the online OR-Tools time-window replan sweep with the 100 ms archive."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from experiment import TEST_ARMS, TEST_SEED, WITH_WINDOWS
from summarize import save_rows
from summarize_benchmarks import METRICS, read_shards


BUDGETS = (100, 1000, 5000)
DAYS = 48


def load_budget(root, budget):
    method = "classical" if budget == 100 else "online-ortools"
    for path in root.rglob("offset-*.csv"):
        settings = json.loads(path.with_suffix(".json").read_text())
        if (settings["method"] != method or settings["test_seed"] != TEST_SEED
                or settings["online_time_ms"] != budget or settings["online_no_improvement_ms"] != budget):
            raise ValueError(f"Mismatched solver settings in {path}")
    return read_shards([root])


def compare(archived, online, out):
    sources = {100: load_budget(archived, 100)}
    sources.update({budget: load_budget(online / f"solve-{budget}ms", budget) for budget in BUDGETS[1:]})

    summaries, comparisons = [], []
    draws = np.random.default_rng(819577).integers(DAYS, size=(10000, DAYS))
    for problem, test in product(WITH_WINDOWS, TEST_ARMS):
        arrays = {}
        original = None
        for budget in BUDGETS:
            key = (problem, test, "online_ortools", "", "", "")
            rows = sources[budget].get(key, {})
            required = set(range(192 if budget == 100 else DAYS))
            if rows.keys() != required:
                raise ValueError(f"Incomplete day coverage for {key} at {budget} ms")
            key_fields = ("fingerprint", "pool_sha256")
            identity = [[rows[i][field] for field in key_fields] for i in range(DAYS)]
            if original is None:
                original = identity
            elif original != identity:
                raise ValueError(f"Mismatched days for {key} at {budget} ms")

            values = {field: np.array([float(rows[i][field]) for i in range(DAYS)]) for field in METRICS}
            arrays[budget] = values
            summaries.append(dict(problem=problem, test_arm=test, budget_ms=budget,
                                  days=DAYS, **{f"mean_{field}": value.mean() for field, value in values.items()},
                                  p95_objective=np.quantile(values["objective"], .95),
                                  p95_lateness_minutes=np.quantile(values["lateness_minutes"], .95),
                                  p95_runtime_seconds=np.quantile(values["runtime_seconds"], .95)))

        for earlier, later in ((100, 1000), (100, 5000), (1000, 5000)):
            base, trial = arrays[earlier], arrays[later]
            delta = base["objective"] - trial["objective"]
            lo, hi = np.quantile(delta[draws].mean(axis=1), [.025, .975])
            comparisons.append(dict(problem=problem, test_arm=test,
                                    reference_ms=earlier, budget_ms=later, days=DAYS,
                                    mean_objective_saved=delta.mean(), low95=lo, high95=hi,
                                    pct_objective_saved=100 * delta.mean() / base["objective"].mean(),
                                    p95_objective_saved=np.quantile(base["objective"], .95) - np.quantile(trial["objective"], .95),
                                    mean_lateness_saved=(base["lateness_minutes"] - trial["lateness_minutes"]).mean(),
                                    mean_runtime_added=(trial["runtime_seconds"] - base["runtime_seconds"]).mean()))

    out.mkdir(parents=True, exist_ok=True)
    save_rows(out / "budget-summary.csv", summaries)
    save_rows(out / "budget-paired-effects.csv", comparisons)
    print(f"Verified {len(summaries)} budget groups and wrote {len(comparisons)} paired comparisons.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("online", type=Path, help="Completed online budget array directory")
    parser.add_argument("--archived", type=Path, default=Path.home() / "luna/hec/27046179",
                        help="Completed 100 ms baseline array directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare(args.archived, args.online, args.out)


if __name__ == "__main__":
    main()
