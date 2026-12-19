"""Paired forecast and dispatch evaluation of Boston road-network priors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from conditional_prior import ConditionalPrior, wave_profiles
from evaluate_ppo_msa import vote
from experiment import (
    BostonDays, CUSTOMERS, HORIZON, POOL, TEST_SEED, WINDOW_CLOSE, WINDOW_WIDTHS,
    case_fingerprint, file_hash, route_metrics,
)
from follow_up_pilot import paired_interval, save_rows
from problems import PDTRP, PDTRPTW
from problems.request_events import depot_return_times
from problems.time_windows import generate_time_windows
from road_scenarios import BostonRoadScenarios
from utils.time_window_features import action_lookahead_features


OUTPUT = Path("results/customer-generation/city-districts/boston-road-prior-pilot")
CONDITIONS = ("profiled", "shuffled", "waves", "waves_shuffled")
TIMING_PAIRS = (("profiled", "shuffled"), ("waves", "waves_shuffled"))
PRIORS = ("shuffled", "profiled", "conditioned")
METHODS = (
    ("greedy", None, None),
    ("shuffled_mean", "shuffled", "mean"),
    ("profiled_vote", "profiled", "vote"),
    ("profiled_mean", "profiled", "mean"),
    ("profiled_shortlist", "profiled", "shortlist"),
    ("conditioned_mean", "conditioned", "mean"),
)
FORECAST_TIMES = (60, 120, 180)
FORECAST_HORIZON = 45
DECISION_PERIOD = 60
PROBLEMS = {"pdtrp": PDTRP, "pdtrptw": PDTRPTW}
WORKER_RUN = None


def known_calls(order, calls, known):
    return order[known], calls[known]


class Pilot:
    def __init__(self, args, pool):
        self.args = args
        self.pool = pool
        self.zones = pool["districts"]
        self.zone_count = len(pool["labels"])
        profiles, self.wave_districts = wave_profiles(pool)
        self.profiles = {"profiled": None, "shuffled": None, "waves": profiles, "waves_shuffled": profiles}
        self.conditioned = {}
        for condition in ("profiled", "waves"):
            training = BostonDays(pool, 0, "profiled", args.training_seed, args.train_days,
                                  district_profiles=self.profiles[condition])
            self.conditioned[condition] = ConditionalPrior(training)

    def scenarios(self, condition, prior, known, releases, now, count, seed):
        rng = np.random.default_rng(seed)
        clock_rng = np.random.default_rng([*seed, 2])
        floor = max(.01, float(np.nextafter(np.float32(now), np.float32(np.inf))))
        slots = np.sort(clock_rng.uniform(floor, HORIZON, (count, CUSTOMERS + 1 - len(known)))
                       .astype(np.float32), axis=1)
        if prior == "conditioned":
            model = self.conditioned["waves" if self.profiles[condition] is not None else "profiled"]
            return model.draw(rng, known, releases, count), slots
        factory = BostonRoadScenarios(self.pool, None, "pdtrp", prior, 0, for_ortools=False,
                                      district_profiles=self.profiles[condition])
        previous = np.bincount(self.zones[known[1:]], minlength=self.zone_count)
        nodes = []
        for _ in range(count):
            future = factory.future_locations(rng, previous)
            latent_order = factory.future_calls(rng, future, now).argsort(kind="stable")
            nodes.append(future[latent_order])
        return np.stack(nodes), slots

    def forecasts(self, day, condition, order, calls, *, priors=PRIORS, clocks=FORECAST_TIMES):
        records = []
        for now in clocks:
            known, releases = known_calls(order, calls, calls <= now)
            actual = np.bincount(self.zones[order[(calls > now) & (calls <= now + FORECAST_HORIZON)]],
                                 minlength=self.zone_count)
            seed = [self.args.scenario_seed, day, now, 0]
            for prior in priors:
                nodes, future = self.scenarios(condition, prior, known, releases, now, self.args.forecast_scenarios, seed)
                # Preserve per-scenario counts for estimating the probability of any call.
                zones = self.zones[nodes]
                predicted = ((zones[..., None] == np.arange(self.zone_count))
                             & (future[..., None] <= now + FORECAST_HORIZON)).sum(axis=1)
                prediction = predicted.mean(axis=0)
                probability = (predicted > 0).mean(axis=0)
                for zone in range(self.zone_count):
                    records.append(dict(day=day, condition=condition, clock=now, prior=prior,
                                        district=self.pool["labels"][zone], actual=actual[zone],
                                        predicted=prediction[zone], probability=probability[zone],
                                        count_squared_error=(prediction[zone] - actual[zone]) ** 2,
                                        brier=(probability[zone] - (actual[zone] > 0)) ** 2))
        return records

    def scenario_state(self, problem, day_sample, state, visible, known, future, calls, candidates, seed):
        scenario_count, candidate_count = len(future), len(candidates)
        order = np.concatenate((np.broadcast_to(known, (scenario_count, len(known))), future), axis=1)
        travel = self.pool["travel_minutes"][order[:, :, None], order[:, None, :]]
        arrivals = np.column_stack((np.broadcast_to(day_sample["arrival_times"][visible], (scenario_count, len(known))),
                                   calls))
        coordinates = self.pool["coords"][order]
        rows = np.repeat(np.arange(scenario_count), candidate_count)
        total, width = len(rows), order.shape[1]
        service = torch.full((total, width), 3.)
        service[:, 0] = 0.
        batch = dict(all_nodes=torch.from_numpy(coordinates[rows]), service_times=service,
                     arrival_times=torch.from_numpy(arrivals[rows]), distance_matrix=torch.from_numpy(travel[rows]),
                     speed=torch.ones((total, 1)), time_horizon=torch.full((total, 1), HORIZON),
                     graph=torch.zeros((total, width, width), dtype=torch.bool))
        if problem is PDTRPTW:
            rng = np.random.default_rng([*seed, 1])
            windows = [generate_time_windows(times, dist, *WINDOW_WIDTHS, WINDOW_CLOSE, rng=rng)
                       for times, dist in zip(calls, travel[:, 0, len(known):], strict=True)]
            for i, field in enumerate(("window_starts", "window_ends")):
                observed = np.broadcast_to(day_sample[field][visible], (scenario_count, len(known)))
                data = np.column_stack((observed, np.array([window[i] for window in windows], dtype=np.float32)))
                batch[field] = torch.from_numpy(data[rows])
            batch["latest_end"] = day_sample["latest_end"].expand(total, 1)
            batch["service_times_mean"] = torch.full((total, 1), 3.)
        continuation = problem.make_state(batch)
        visited = continuation.visited_.clone()
        visited[:, 0, :len(known)] = state.visited_[0, 0, visible]
        previous = int(np.searchsorted(visible, state.prev_a.item()))
        pending = torch.zeros_like(visited)
        pending[:, :, len(known):] = True
        continuation = continuation._replace(prev_a=torch.full_like(continuation.prev_a, previous),
                                             cur_coords=continuation.coords[:, previous, None],
                                             cur_times=state.cur_times.expand(total, 1),
                                             visited_=visited, not_arrived_=pending)
        first = torch.from_numpy(np.tile(np.searchsorted(visible, candidates), scenario_count))
        return continuation, first

    def bank_costs(self, state, problem, sample, order, condition, prior, candidates, seed):
        visible = np.flatnonzero(~state.not_arrived_[0, 0].numpy())
        known, releases = known_calls(order, sample["arrival_times"].numpy(), visible)
        future, calls = self.scenarios(condition, prior, known, releases, state.cur_times.item(),
                                       self.args.route_scenarios, seed)
        continuation, first = self.scenario_state(problem, sample, state, visible, known, future, calls, candidates, seed)
        return rollout_costs(continuation, first, problem).reshape(len(future), -1)

    def route(self, day, condition, order, sample, problem, method, prior, scoring, cache):
        route_start = perf_counter()
        state = problem.make_state({key: value.unsqueeze(0) for key, value in sample.items()})
        tour = [0]
        touched = set()
        opportunities = changes = other_district = 0
        decisions = []
        for _ in range(2 * CUSTOMERS + 1):
            if state.all_finished():
                break
            scores = action_scores(state, problem)[0]
            available = torch.where(~state.get_mask()[0, 0])[0]
            ranked = available[scores[available].argsort(stable=True)].numpy()
            greedy = int(ranked[0])
            selected = greedy
            clock = state.cur_times.item()
            bucket = int(clock // DECISION_PERIOD)
            zones = self.zones[order[ranked]]
            if clock < HORIZON and bucket not in touched and np.unique(zones).size >= 2 and state.not_arrived_.any():
                touched.add(bucket)
                opportunities += 1
                if prior:
                    # Place the usual greedy choice first, then the best score in each district.
                    _, first = np.unique(zones, return_index=True)
                    diverse = ranked[np.sort(first)]
                    shortlist = ranked[:3]
                    joint = np.r_[diverse, shortlist[~np.isin(shortlist, diverse)]]
                    key = (clock, tuple(tour), prior)
                    if key not in cache:
                        seed = [self.args.scenario_seed, day, bucket, 1]
                        cache[key] = self.bank_costs(state, problem, sample, order, condition, prior, joint, seed)
                    costs = cache[key]
                    if scoring == "shortlist":
                        indices = np.array([np.flatnonzero(joint == node)[0] for node in shortlist])
                        candidate_scores = costs[:, indices]
                        selected = int(shortlist[candidate_scores.mean(dim=0).argmin()])
                    else:
                        candidate_scores = costs[:, :len(diverse)]
                        winner = vote(candidate_scores) if scoring == "vote" else candidate_scores.mean(dim=0).argmin()
                        selected = int(diverse[winner])
                    changes += selected != greedy
                    other_district += self.zones[order[selected]] != self.zones[order[greedy]]
                    decisions.append(dict(problem=problem.NAME, day=day, condition=condition, method=method,
                                          bucket=bucket, clock=clock, state=state_key(state, tour),
                                          prior=prior, candidate_count=candidate_scores.size(1),
                                          greedy=int(order[greedy]), selected=int(order[selected]),
                                          selected_district=int(self.zones[order[selected]])))
            state = state.update(torch.tensor([selected]))
            if problem is PDTRP or state.last_action_executed.item():
                tour.append(selected)
        if not state.all_finished():
            raise RuntimeError("Route did not serve all customers")
        tour = torch.tensor([tour])
        objective = (state.lengths + state.distance_matrix[0, state.prev_a, 0]).item()
        if problem is PDTRPTW:
            executed, visits = state.get_solution(None)
            if not torch.equal(tour[:, 1:], executed):
                raise RuntimeError("Recorded actions differ from executed time-window route")
            lateness = (visits[:, 1:-1] - state.window_ends[0, executed]).clamp_min(0)
            objective += lateness.sum().item()
        else:
            visits = torch.cat((state.service_start_times, depot_return_times(state)), dim=1)
        metrics = route_metrics(problem.NAME, self.pool, order, sample, tour, visits, objective)
        row = dict(day=day, condition=condition, problem=problem.NAME, method=method,
                   fingerprint=case_fingerprint(order, sample["arrival_times"].numpy(), sample),
                   opportunities=opportunities, changed_stop=changes, changed_district=other_district,
                   objective=objective, driving_minutes=metrics["driving_minutes"],
                   lateness_minutes=metrics.get("lateness_minutes", 0), return_minutes=metrics["return_minutes"],
                   request_delay=metrics["request_delay"], district_crossings=metrics["district_crossings"],
                   runtime=perf_counter() - route_start)
        return row, decisions

    @torch.inference_mode()
    def day(self, day):
        forecast_rows, route_rows, decisions = [], [], []
        draws = {}
        for condition in CONDITIONS:
            arm = "shuffled" if condition.endswith("shuffled") else "profiled"
            days = BostonDays(self.pool, 2, arm, TEST_SEED, self.args.test_days,
                              district_profiles=self.profiles[condition])
            order, calls = days.draw(day)
            draws[condition] = (order, calls)
            forecast_rows.extend(self.forecasts(day, condition, order, calls))
            if day >= self.args.route_days:
                continue
            for problem_name in self.args.problems:
                days.problem = problem_name
                sample = days.sample(day, order, calls)
                cache = {}
                for method, prior, scoring in METHODS:
                    row, actions = self.route(day, condition, order, sample, PROBLEMS[problem_name],
                                              method, prior, scoring, cache)
                    route_rows.append(row)
                    decisions.extend(actions)
        reference_order, reference_calls = draws["profiled"]
        for order, calls in draws.values():
            if (not np.array_equal(order, reference_order)
                    or not np.array_equal(calls == 0, reference_calls == 0)
                    or not np.array_equal(np.sort(calls), np.sort(reference_calls))):
                raise RuntimeError("Timing conditions failed matching")
        if not np.array_equal(draws["shuffled"][1], draws["waves_shuffled"][1]):
            raise RuntimeError("Shuffled controls failed matching")
        return forecast_rows, route_rows, decisions


def state_key(state, tour):
    return f"{state.cur_times.item():.8f}|" + "-".join(map(str, tour))


def action_scores(state, problem):
    if problem is PDTRPTW:
        travel, onward, waiting, late, added_late = action_lookahead_features(state).unbind(-1)
        return travel + onward + WINDOW_CLOSE * (waiting + late + added_late)
    return state.distance_matrix[state.ids[:, 0], state.prev_a[:, 0]]


def rollout_costs(state, actions, problem):
    finished = torch.zeros_like(actions, dtype=torch.bool)
    distance = state.lengths.new_zeros(len(actions))
    lateness = torch.zeros_like(distance)
    for _ in range(2 * CUSTOMERS + 1):
        if torch.any(~finished & state.get_mask()[state.ids[:, 0], 0, actions]):
            raise RuntimeError("A scenario proposed an unavailable first or continuation action")
        state = state.update(actions)
        if problem is PDTRPTW:
            starts = state.service_start_times.gather(1, state.visit_counts).squeeze(1)
            deadlines = state.window_ends[state.ids[:, 0], actions]
            lateness += (starts - deadlines).clamp_min(0).masked_fill(~state.last_action_executed, 0)
        complete = state.visited_.all(dim=-1)[:, 0]
        back = state.distance_matrix[state.ids[:, 0], state.prev_a[:, 0], 0]
        distance = torch.where(complete & ~finished, state.lengths[:, 0] + back, distance)
        if complete.all():
            return distance + lateness
        finished = complete
        actions = action_scores(state, problem).masked_fill(state.get_mask()[:, 0], torch.inf).argmin(dim=1)
    raise RuntimeError("Scenario continuation did not finish")


def run_day(day):
    return WORKER_RUN.day(day)


def forecast_summary(rows):
    day_values = {}
    for row in rows:
        key = (row["condition"], row["clock"], row["day"], row["prior"])
        day_values.setdefault(key, []).append((row["brier"], row["count_squared_error"]))
    means = {key: np.mean(values, axis=0) for key, values in day_values.items()}
    days = sorted({row["day"] for row in rows})
    records = []
    for condition, clock, prior in product(CONDITIONS, FORECAST_TIMES, PRIORS):
        scores = np.array([means[condition, clock, day, prior] for day in days])
        control = np.array([means[condition, clock, day, "profiled"] for day in days])
        estimate, low, high = paired_interval(control[:, 0] - scores[:, 0])
        records.append(dict(condition=condition, clock=clock, prior=prior, days=len(days),
                            brier=scores[:, 0].mean(), count_rmse=np.sqrt(scores[:, 1].mean()),
                            brier_saved_vs_profiled=estimate, low95=low, high95=high))
    return records


def route_summary(rows, decisions):
    by_run = {(r["problem"], r["condition"], r["day"], r["method"]): r for r in rows}
    actions = {(r["problem"], r["condition"], r["method"], r["day"], r["state"]): r for r in decisions}
    days = sorted({r["day"] for r in rows})
    summary, effects = [], []
    contrasts = (("greedy", "conditioned_mean"), ("shuffled_mean", "profiled_mean"),
                 ("shuffled_mean", "conditioned_mean"), ("profiled_vote", "profiled_mean"),
                 ("profiled_shortlist", "profiled_mean"), ("profiled_mean", "conditioned_mean"))
    for problem in sorted({row["problem"] for row in rows}):
        savings = {}
        for condition in CONDITIONS:
            for method, _, _ in METHODS:
                routes = [by_run[problem, condition, day, method] for day in days]
                fields = ("driving_minutes", "lateness_minutes", "return_minutes", "request_delay",
                          "district_crossings", "opportunities", "changed_stop", "changed_district")
                summary.append(dict(problem=problem, condition=condition, method=method, days=len(days),
                                    objective=np.mean([r["objective"] for r in routes]),
                                    p95_objective=np.quantile([r["objective"] for r in routes], .95),
                                    **{name: np.mean([r[name] for r in routes]) for name in fields}))
            for control, method in contrasts:
                diff = np.array([by_run[problem, condition, day, control]["objective"]
                                 - by_run[problem, condition, day, method]["objective"] for day in days])
                savings[condition, control, method] = diff
                matched = [(row, actions[problem, condition, control, day, state])
                           for (p, c, m, day, state), row in actions.items()
                           if (p, c, m) == (problem, condition, method)
                           and (problem, condition, control, day, state) in actions]
                changed = sum(a["selected_district"] != b["selected_district"] for a, b in matched)
                estimate, low, high = paired_interval(diff)
                effects.append(dict(problem=problem, condition=condition, method=method, control=control,
                                    objective_saved=estimate, low95=low, high95=high,
                                    shared_decisions=len(matched) if control != "greedy" else "",
                                    shared_decisions_changed_district=changed if control != "greedy" else ""))
        interactions = {}
        for condition, shuffled in TIMING_PAIRS:
            for control, method in contrasts:
                diff = savings[condition, control, method] - savings[shuffled, control, method]
                interactions[condition, control, method] = diff
                estimate, low, high = paired_interval(diff)
                effects.append(dict(problem=problem, condition=f"{condition} minus {shuffled}", method=method,
                                    control=control, objective_saved=estimate, low95=low, high95=high,
                                    shared_decisions="", shared_decisions_changed_district=""))
        for control, method in contrasts:
            diff = interactions["waves", control, method] - interactions["profiled", control, method]
            estimate, low, high = paired_interval(diff)
            effects.append(dict(problem=problem, condition="waves minus profiled interaction", method=method,
                                control=control, objective_saved=estimate, low95=low, high95=high,
                                shared_decisions="", shared_decisions_changed_district=""))
    return summary, effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--test-days", type=int, default=192)
    parser.add_argument("--route-days", type=int, default=48)
    parser.add_argument("--train-days", type=int, default=8192)
    parser.add_argument("--forecast-scenarios", type=int, default=64)
    parser.add_argument("--route-scenarios", type=int, default=20)
    parser.add_argument("--training-seed", type=int, default=192533)
    parser.add_argument("--scenario-seed", type=int, default=7138)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--problems", nargs="+", choices=PROBLEMS, default=list(PROBLEMS))
    args = parser.parse_args()
    if not (0 < args.route_days <= args.test_days
            and min(args.train_days, args.forecast_scenarios, args.route_scenarios, args.workers) > 0):
        parser.error("Require positive counts and route days at most test days")

    global WORKER_RUN
    start = perf_counter()
    torch.set_num_threads(1)
    with np.load(args.pool) as payload:
        WORKER_RUN = Pilot(args, dict(payload))
    args.output.mkdir(parents=True, exist_ok=True)
    forecasts, routes, decisions = [], [], []
    print("Fitted both priors. Evaluating paired test days.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as executor:
        for i, (f, r, d) in enumerate(executor.map(run_day, range(args.test_days)), 1):
            forecasts.extend(f)
            routes.extend(r)
            decisions.extend(d)
            if i % 8 == 0 or i == args.test_days:
                print(f"{i}/{args.test_days} test days complete after {perf_counter() - start:.1f} s", flush=True)
    summary, effects = route_summary(routes, decisions)
    for filename, rows in (("forecast-summary.csv", forecast_summary(forecasts)), ("route-summary.csv", summary),
                           ("route-effects.csv", effects), ("forecast-predictions.csv", forecasts),
                           ("test-routes.csv", routes), ("decisions.csv", decisions)):
        save_rows(args.output, filename, rows)
    with (args.output / "configuration.json").open("w") as stream:
        json.dump(dict(**vars(args), pool_sha256=file_hash(args.pool), test_seed=TEST_SEED,
                       forecast_times=FORECAST_TIMES, forecast_horizon=FORECAST_HORIZON,
                       decision_period=DECISION_PERIOD, wave_districts=WORKER_RUN.wave_districts,
                       elapsed_seconds=perf_counter() - start), stream, indent=2, default=str)


if __name__ == "__main__":
    main()
