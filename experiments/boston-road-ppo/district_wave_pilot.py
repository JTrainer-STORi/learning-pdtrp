"""Measure the routing gain from assigning wave-only calls to districts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiment import (
    BostonDays, CUSTOMERS, DISTRICT_WAVES, POOL, TEST_SEED, WAVE_CENTRES, WAVE_DAY_SHIFT,
    WAVE_DISTRICT_SHIFT, WAVE_HALF_WIDTH, district_wave_index, file_hash,
)
from follow_up_pilot import paired_interval, save_rows
from prior_pilot import Pilot, PROBLEMS
from road_scenarios import BostonRoadScenarios


OUTPUT = Path("results/customer-generation/city-districts/boston-district-waves/paired-prior")
REFERENCE = OUTPUT.parents[1] / "boston-road-prior-pilot" / "test-routes.csv"
CONDITIONS = ("profiled", "shuffled")
METHODS = (("greedy", None, None), ("profiled_mean", "profiled", "mean"), ("shuffled_mean", "shuffled", "mean"))
CLOCKS = (45, 60, 120, 150, 180, 255)
MIDPOINTS = (WAVE_CENTRES[:-1] + WAVE_CENTRES[1:]) / 2
LAST_CALL = WAVE_CENTRES[-1] + WAVE_DAY_SHIFT + WAVE_DISTRICT_SHIFT + WAVE_HALF_WIDTH
REFERENCE_ARMS = {
    "hourly-profiles": ("profiled", "shuffled"),
    "overlapping-waves": ("waves", "waves_shuffled"),
}
RUN = None


class DistrictWavePilot(Pilot):
    def __init__(self, args, pool):
        self.args = args
        self.pool = pool
        self.zones = pool["districts"]
        self.zone_count = len(pool["labels"])
        self.wave_index = district_wave_index(np.arange(self.zone_count))
        training = BostonDays(pool, 0, "profiled", args.training_seed, args.train_days, arrival_pattern=DISTRICT_WAVES)
        self.groups = training.groups
        clocks, totals = [], []
        for i in range(len(training)):
            nodes, calls = training.draw(i)
            clocks.append(np.sort(calls[calls > 0]))
            totals.append(np.bincount(self.zones[nodes[1:]], minlength=self.zone_count))
        self.clocks = np.asarray(clocks)
        self.totals = np.asarray(totals, dtype=np.int16)
        self.membership = np.eye(len(WAVE_CENTRES), dtype=np.int16)[self.wave_index]
        self.factory = BostonRoadScenarios(pool, None, "pdtrp", "shuffled", 0, for_ortools=False)
        self.fallback_clock_queries = 0
        self.fallback_count_queries = 0
        self.profiled_slots = 0
        self.matching_slots = 0

    def future_clocks(self, rng, observed_calls, now, count):
        """Resample a future city schedule using only the released citywide clock."""
        k = len(observed_calls)
        valid = np.flatnonzero(np.count_nonzero(self.clocks <= now, axis=1) == k)
        if not len(valid):
            self.fallback_clock_queries += 1
            eligible = self.clocks[self.clocks > now]
            shape = count, self.clocks.shape[1] - k
            if len(eligible):
                return np.sort(rng.choice(eligible, size=shape), axis=1)
            if now >= LAST_CALL:
                raise ValueError("Pending calls lie outside the wave schedule")
            floor = np.nextafter(np.float32(now), np.float32(np.inf))
            tail = LAST_CALL - (LAST_CALL - floor) * np.sqrt(rng.random(shape))
            return np.sort(tail.astype(np.float32), axis=1)
        if k and len(valid) > 256:
            distances = np.square(self.clocks[valid, :k] - observed_calls).mean(axis=1)
            valid = valid[np.argpartition(distances, 255)[:256]]
        return self.clocks[rng.choice(valid, size=count), k:]

    def scenarios(self, condition, prior, known, releases, now, count, seed):
        del condition  # The same public-information model is run in both test arms.
        pending = CUSTOMERS + 1 - len(known)
        if not pending:
            return np.empty((count, 0), dtype=int), np.empty((count, 0), dtype=np.float32)
        rng = np.random.default_rng(seed)
        observed = np.bincount(self.zones[known[1:]], minlength=self.zone_count)
        slots = self.future_clocks(rng, np.sort(releases[releases > 0]), now, count)
        layout = self.totals[np.all(self.totals >= observed, axis=1)] - observed
        if not len(layout):
            self.fallback_count_queries += 1
            layout = np.stack([np.bincount(self.zones[self.factory.future_locations(rng, observed)],
                                          minlength=self.zone_count) for _ in range(64)])
        available_by_wave = layout @ self.membership
        slot_waves = np.searchsorted(MIDPOINTS, slots)
        target = (slot_waves[..., None] == np.arange(len(WAVE_CENTRES))).sum(axis=1)
        distinct, reverse = np.unique(target, axis=0, return_inverse=True)
        choices = []
        for wave_counts in distinct:
            difference = np.abs(available_by_wave - wave_counts).sum(axis=1)
            choices.append(np.flatnonzero(difference == difference.min()))
        nodes = []
        for i, group in enumerate(reverse):
            totals = layout[rng.choice(choices[group])]
            future = np.concatenate([rng.choice(self.groups[d], totals[d], replace=False)
                                     for d in np.flatnonzero(totals)])
            future = rng.permutation(future)
            if prior == "profiled":
                future = align_with_waves(future, self.wave_index[self.zones[future]], slot_waves[i])
                self.profiled_slots += len(future)
                self.matching_slots += np.count_nonzero(self.wave_index[self.zones[future]] == slot_waves[i])
            nodes.append(future)
        return np.stack(nodes), slots

    @torch.inference_mode()
    def day(self, day):
        forecasts, routes, decisions = [], [], []
        previous = (self.fallback_clock_queries, self.fallback_count_queries, self.profiled_slots, self.matching_slots)
        draws = {}
        for condition in CONDITIONS:
            data = BostonDays(self.pool, 2, condition, TEST_SEED, self.args.test_days, arrival_pattern=DISTRICT_WAVES)
            order, calls = data.draw(day)
            draws[condition] = order, calls
            forecasts.extend(self.forecasts(day, condition, order, calls, priors=CONDITIONS, clocks=CLOCKS))
            if day < self.args.route_days:
                for name in self.args.problems:
                    data.problem = name
                    sample = data.sample(day, order, calls)
                    cache = {}
                    for method, prior, scoring in METHODS:
                        row, actions = self.route(day, condition, order, sample, PROBLEMS[name], method, prior, scoring, cache)
                        routes.append(row)
                        decisions.extend(actions)
        order, calls = draws["profiled"]
        other_order, other_calls = draws["shuffled"]
        np.testing.assert_array_equal(order, other_order)
        np.testing.assert_array_equal(calls == 0, other_calls == 0)
        np.testing.assert_array_equal(np.sort(calls), np.sort(other_calls))
        metrics = np.array([self.fallback_clock_queries, self.fallback_count_queries,
                            self.profiled_slots, self.matching_slots]) - previous
        return forecasts, routes, decisions, metrics


def align_with_waves(nodes, node_waves, slot_waves):
    """Maximise within-wave assignments, leaving shared slots and stops intact."""
    result = np.full_like(nodes, -1)
    used = np.zeros(len(nodes), dtype=bool)
    for wave in range(len(WAVE_CENTRES)):
        addresses = np.flatnonzero(node_waves == wave)
        slots = np.flatnonzero(slot_waves == wave)
        matched = min(len(addresses), len(slots))
        result[slots[:matched]] = nodes[addresses[:matched]]
        used[addresses[:matched]] = True
    remaining = np.flatnonzero(~used)
    result[result < 0] = nodes[remaining[np.argsort(node_waves[remaining], kind="stable")]]
    return result


def summarize_forecasts(rows):
    scores = {}
    for row in rows:
        key = row["condition"], row["clock"], row["day"], row["prior"]
        scores.setdefault(key, []).append((row["brier"], row["count_squared_error"]))
    means = {key: np.mean(values, axis=0) for key, values in scores.items()}
    days = sorted({r["day"] for r in rows})
    summary = []
    for condition, clock in product(CONDITIONS, (*CLOCKS, "all")):
        clocks = CLOCKS if clock == "all" else (clock,)
        by_prior = [np.array([[means[condition, t, day, prior] for t in clocks] for day in days]).mean(axis=1)
                    for prior in CONDITIONS]
        profiled, shuffled = by_prior
        estimate, low, high = paired_interval(shuffled[:, 0] - profiled[:, 0])
        summary.append(dict(condition=condition, clock=clock, days=len(days), profiled_brier=profiled[:, 0].mean(),
                            shuffled_brier=shuffled[:, 0].mean(), brier_saved=estimate, low95=low, high95=high,
                            profiled_count_rmse=np.sqrt(profiled[:, 1].mean()), shuffled_count_rmse=np.sqrt(shuffled[:, 1].mean())))
    return summary


def read_reference(reference):
    with reference.open() as stream:
        return {(r["problem"], r["condition"], int(r["day"]), r["method"]): r for r in csv.DictReader(stream)}


def summarize_routes(rows, decisions, reference):
    original = read_reference(reference)
    table = {(r["problem"], r["condition"], r["day"], r["method"]): r for r in rows}
    states = {(d["problem"], d["condition"], d["day"], d["state"], d["method"]): d for d in decisions}
    days = sorted({r["day"] for r in rows})
    summary, effects = [], []
    for problem in sorted({r["problem"] for r in rows}):
        gains = {dataset: {} for dataset in ("district-waves", *REFERENCE_ARMS)}
        for condition in CONDITIONS:
            for method, _, _ in METHODS:
                cases = [table[problem, condition, day, method] for day in days]
                fields = ("objective", "driving_minutes", "lateness_minutes", "return_minutes",
                          "district_crossings", "opportunities", "changed_district")
                summary.append(dict(problem=problem, condition=condition, method=method, days=len(days),
                                    **{f: np.mean([case[f] for case in cases]) for f in fields},
                                    p95_objective=np.quantile([case["objective"] for case in cases], .95)))
            for dataset, paths in (("district-waves", CONDITIONS), *REFERENCE_ARMS.items()):
                wave_arm = paths[CONDITIONS.index(condition)]
                lookup = table if dataset == "district-waves" else original
                values = np.array([float(lookup[problem, wave_arm, day, "shuffled_mean"]["objective"])
                                   - float(lookup[problem, wave_arm, day, "profiled_mean"]["objective"]) for day in days])
                gains[dataset][condition] = values
                estimate, low, high = paired_interval(values)
                matched = [(d, states[p, c, day, s, "shuffled_mean"]) for (p, c, day, s, m), d in states.items()
                           if (p, c, m) == (problem, condition, "profiled_mean")
                           and (p, c, day, s, "shuffled_mean") in states] if dataset == "district-waves" else []
                effects.append(dict(problem=problem, dataset=dataset, condition=condition, days=len(days),
                                    objective_saved=estimate, low95=low, high95=high,
                                    shared_decisions=len(matched) if matched else "",
                                    changed_district=sum(a["selected_district"] != b["selected_district"]
                                                         for a, b in matched) if matched else ""))
        interactions = {dataset: values["profiled"] - values["shuffled"] for dataset, values in gains.items()}
        contrasts = [(dataset, "profiled minus shuffled", values) for dataset, values in interactions.items()]
        for reference_family in REFERENCE_ARMS:
            comparison = f"district-waves minus {reference_family}"
            contrasts.extend((
                (comparison, "profiled days", gains["district-waves"]["profiled"] - gains[reference_family]["profiled"]),
                (comparison, "profiled minus shuffled", interactions["district-waves"] - interactions[reference_family]),
            ))
        for dataset, condition, values in contrasts:
            estimate, low, high = paired_interval(values)
            effects.append(dict(problem=problem, dataset=dataset, condition=condition, days=len(days),
                                objective_saved=estimate, low95=low, high95=high, shared_decisions="", changed_district=""))
    return summary, effects


def run_day(day):
    return RUN.day(day)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--train-days", type=int, default=8192)
    parser.add_argument("--test-days", type=int, default=192)
    parser.add_argument("--route-days", type=int, default=48)
    parser.add_argument("--train-seed", type=int, dest="training_seed", default=192533)
    parser.add_argument("--scenario-seed", type=int, default=7138)
    parser.add_argument("--forecast-scenarios", type=int, default=64)
    parser.add_argument("--route-scenarios", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--problems", nargs="+", choices=PROBLEMS, default=list(PROBLEMS))
    args = parser.parse_args()
    if not (0 < args.route_days <= args.test_days
            and min(args.train_days, args.forecast_scenarios, args.route_scenarios, args.workers) > 0):
        parser.error("Require positive counts and route days at most test days")
    if not args.reference.is_file():
        parser.error(f"Prior pilot comparison CSV is missing: {args.reference}")
    reference = read_reference(args.reference)
    required = product(args.problems, (arm for arms in REFERENCE_ARMS.values() for arm in arms),
                       range(args.route_days), ("profiled_mean", "shuffled_mean"))
    missing = next((key for key in required if key not in reference), None)
    if missing is not None:
        parser.error(f"Prior pilot comparison CSV lacks {missing}")
    global RUN
    start = perf_counter()
    torch.set_num_threads(1)
    with np.load(args.pool) as payload:
        RUN = DistrictWavePilot(args, dict(payload))
    args.output.mkdir(parents=True, exist_ok=True)
    print("Fitted the wave schedule. Evaluating paired days.", flush=True)
    forecasts, routes, decisions = [], [], []
    metrics = np.zeros(4, dtype=int)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as executor:
        for i, (f, r, d, m) in enumerate(executor.map(run_day, range(args.test_days)), 1):
            forecasts.extend(f)
            routes.extend(r)
            decisions.extend(d)
            metrics += m
            if i % 8 == 0 or i == args.test_days:
                print(f"{i}/{args.test_days} paired days complete after {perf_counter() - start:.1f} s", flush=True)
    route_summary, effects = summarize_routes(routes, decisions, args.reference)
    for filename, rows in (("forecasts.csv", forecasts), ("forecast-summary.csv", summarize_forecasts(forecasts)),
                           ("routes.csv", routes), ("route-summary.csv", route_summary),
                           ("route-effects.csv", effects), ("decisions.csv", decisions)):
        save_rows(args.output, filename, rows)
    with (args.output / "configuration.json").open("w") as stream:
        json.dump(dict(**vars(args), fallback_clock_queries=int(metrics[0]), fallback_count_queries=int(metrics[1]),
                       profiled_slots=int(metrics[2]), matching_slots=int(metrics[3]), pool_sha256=file_hash(args.pool),
                       test_seed=TEST_SEED, elapsed_seconds=perf_counter() - start), stream, indent=2, default=str)


if __name__ == "__main__":
    main()
