"""Conditional Boston road scenarios for OR-Tools and PPO completions."""

import numpy as np
import torch

from evaluate_msa_ortools import DEMAND_SCALE
from experiment import CAPACITATED, CUSTOMERS, HORIZON, PROFILES, TOTAL_DEMAND, WINDOW_CLOSE, WINDOW_WIDTHS, WITH_WINDOWS
from problems.time_windows import generate_time_windows
from utils.ortools_baselines import scenario_from_nodes


class BostonRoadScenarios:
    def __init__(self, pool, actual_ids, problem, prior, seed, *, for_ortools, district_profiles=None,
                 wave_prior=None):
        self.wave_prior = wave_prior
        self.pool = pool
        self.actual_ids = actual_ids
        self.problem = problem
        self.prior = prior
        self.for_ortools = for_ortools
        self.seed = seed
        self.query = 0
        self.district_profiles = (PROFILES[np.arange(len(pool["labels"])) % len(PROFILES)]
                                  if district_profiles is None else district_profiles)
        self.groups = [np.flatnonzero((pool["splits"] == 0) & (pool["districts"] == zone))
                       for zone in range(len(pool["labels"]))]

    def __call__(self, actual, state, count):
        known = torch.where(~state.not_arrived_[0, 0])[0].numpy()
        sources = np.asarray(self.actual_ids)[known]
        now = float(state.cur_times.item())
        current = int(np.searchsorted(known, state.prev_a.item()))
        unserved = np.flatnonzero((known != 0) & ~state.visited_[0, 0, known].numpy())
        feasible = ~state.get_mask()[0, 0, known].numpy()
        observed = np.bincount(self.pool["districts"][sources[1:]], minlength=len(self.groups))
        clock_seed = np.random.SeedSequence([self.seed, self.query])
        self.query += 1
        rng = np.random.default_rng(clock_seed)
        scenarios = []
        if len(known) == CUSTOMERS + 1:
            count = 1  # Every scenario would contain the same revealed work.
        if self.wave_prior is not None:
            timing_seed, planning_seed = clock_seed.spawn(2)
            rng = np.random.default_rng(planning_seed)
            locations, slots = self.wave_prior.scenarios(
                None, self.prior, sources, actual["arrival_times"][0, known].numpy(), now, count, timing_seed,
            )
        for i in range(count):
            if self.wave_prior is None:
                future = self.future_locations(rng, observed)
                calls = self.future_calls(rng, future, now)
            else:
                # Keep node order and demand draws paired across timing priors.
                order = np.argsort(locations[i])
                future, calls = locations[i, order], slots[i, order]
            planning = self.planning_input(actual, known, sources, future, calls, rng)
            if self.for_ortools:
                scenarios.append(self.ortools_scenario(planning, known, unserved, feasible, current, state, now))
            else:
                scenarios.append(self.ppo_scenario(planning, known, unserved, now))
        return scenarios

    def future_locations(self, rng, observed):
        if observed.sum() == CUSTOMERS:
            return np.empty(0, dtype=np.int64)
        present = np.flatnonzero(observed)
        missing = rng.choice(np.flatnonzero(observed == 0), 5 - len(present), replace=False)
        active = np.sort(np.r_[present, missing])
        counts = np.maximum(4, observed[active])
        tickets = np.repeat(np.arange(5), 14 - counts)
        weights = rng.gamma(2.5 + observed[active], 1.)[tickets]
        extras = rng.choice(tickets, CUSTOMERS - counts.sum(), replace=False, p=weights / weights.sum())
        counts += np.bincount(extras, minlength=5)
        future = np.concatenate([
            rng.choice(self.groups[district], total - observed[district], replace=False)
            for district, total in zip(active, counts, strict=True)
        ])
        return rng.permutation(future)

    def future_calls(self, rng, future, now):
        size = len(future)
        if not size:
            return np.empty(0, dtype=np.float32)
        floor = max(.01, float(np.nextafter(np.float32(now), np.float32(np.inf))))
        slots = np.sort(rng.uniform(floor, HORIZON, size).astype(np.float32))
        districts = self.pool["districts"][future]
        edges = np.arange(5) * 60.
        starts = np.minimum(edges + 60, np.maximum(now, edges))
        rules = (.85 * self.district_profiles[districts] + .15 / 5) * (edges + 60 - starts)
        cdf = rules.cumsum(axis=1) / rules.sum(axis=1, keepdims=True)
        hours = (rng.random((size, 1)) > cdf[:, :-1]).sum(axis=1)
        latent = rng.uniform(starts[hours], edges[hours] + 60)
        latent += 9 * rng.normal(size=len(self.groups))[districts]
        profiled = np.argsort(latent, kind="stable")
        shuffled = rng.permutation(size)
        calls = np.empty_like(slots)
        calls[profiled if self.prior == "profiled" else shuffled] = slots
        return calls

    def planning_input(self, actual, known, sources, future, calls, rng):
        order = np.r_[sources, future]
        known_count = len(known)
        travel = self.pool["travel_minutes"][np.ix_(order, order)]
        service = torch.full((1, len(order)), 3.)
        service[0, 0] = 0.
        planning = dict(
            all_nodes=torch.from_numpy(self.pool["coords"][order])[None],
            distance_matrix=torch.from_numpy(travel)[None],
            arrival_times=torch.cat((actual["arrival_times"][0, known], torch.from_numpy(calls)))[None],
            service_times=service, speed=actual["speed"],
        )
        if self.problem in CAPACITATED:
            observed_demand = actual["demand"][0, known]
            future_demand = np.empty(0, dtype=np.float32)
            if len(future):
                load = observed_demand.sum(dtype=torch.float64).item()
                # Each normalized draw is bounded by the original raw weight range.
                minimum = max(TOTAL_DEMAND[0] - load, len(future) * TOTAL_DEMAND[0] / (3 * CUSTOMERS))
                maximum = min(TOTAL_DEMAND[1] - load, len(future) * TOTAL_DEMAND[1] * 3 / CUSTOMERS)
                weights = rng.uniform(.5, 1.5, len(future))
                future_demand = (weights / weights.sum() * rng.uniform(minimum, maximum)).astype(np.float32)
            planning["demand"] = torch.cat((observed_demand, torch.from_numpy(future_demand)))[None]
            planning["vehicle_capacity"] = actual["vehicle_capacity"]
        if self.problem in WITH_WINDOWS:
            starts, ends = generate_time_windows(calls, travel[0, known_count:], *WINDOW_WIDTHS, WINDOW_CLOSE, rng=rng)
            for field, values in (("window_starts", starts), ("window_ends", ends)):
                planning[field] = torch.cat((actual[field][0, known], torch.tensor(values, dtype=torch.float32)))[None]
            planning.update(gamma=actual["gamma"], theta=actual["theta"])
        return planning

    def ortools_scenario(self, planning, known, unserved, feasible, current, state, now):
        nodes = [*unserved.tolist(), *range(len(known), planning["all_nodes"].shape[1])]
        used = state.used_cap.item() if self.problem in CAPACITATED else 0.
        scenario = scenario_from_nodes(self.problem, planning, current, nodes, used, 0, finish_at_depot=True)
        scenario["arrival_times"][1:] -= now
        scenario["windows"] = [(opening - now, closing - now) for opening, closing in scenario["windows"]]
        mapping = scenario["mapping"]
        reload = min(scenario["reload_nodes"], default=None)
        scenario["first_nodes"] = [i for i, node in enumerate(mapping)
                                   if node is not None and node < len(known) and feasible[node]
                                   and (node != 0 or i == reload)]
        if self.problem not in WITH_WINDOWS:
            scenario["allow_start_reload"] = reload in scenario["first_nodes"]
            scenario["forced_wait_seeds"] = {"nearest_feasible_dispatch": dispatch_seed(scenario)}
        scenario["mapping"] = [int(known[node]) if node is not None and node < len(known) else None for node in mapping]
        return scenario

    def ppo_scenario(self, planning, known, unserved, now):
        nodes = np.r_[unserved, np.arange(len(known), planning["all_nodes"].shape[1])]
        mapping = [None, *known[unserved].tolist(), *([None] * (len(nodes) - len(unserved)))]
        nodes = np.r_[0, nodes]
        scenario = dict(mapping=mapping, coordinates=planning["all_nodes"][0, nodes],
                        service=planning["service_times"][0, nodes].numpy(),
                        arrival_times=planning["arrival_times"][0, nodes].numpy() - now,
                        road_matrix=planning["distance_matrix"][0].numpy())
        if self.problem in CAPACITATED:
            scenario["demand"] = planning["demand"][0, nodes].numpy()
        if self.problem in WITH_WINDOWS:
            scenario["windows"] = torch.stack((planning["window_starts"][0, nodes],
                                                planning["window_ends"][0, nodes]), dim=1).numpy() - now
        return scenario


def dispatch_seed(scenario):
    """Construct an incumbent under the same integer clock as the OR-Tools search."""
    scale = 10_000
    travel = np.rint(np.round(scenario["distance"] / scenario["speed"], 4) * scale).astype(np.int64)
    service = np.rint(scenario["service"] * scale).astype(np.int64)
    calls = np.rint(scenario["arrival_times"] * scale).astype(np.int64).clip(min=0)
    reloads = iter(sorted(scenario["reload_nodes"]))
    customers = [i for i in range(1, len(calls)) if i != scenario["end_node"] and i not in scenario["reload_nodes"]]
    load = np.rint(scenario["demand"] * DEMAND_SCALE).astype(np.int64)
    if not len(load):
        load = np.zeros(len(calls), dtype=np.int64)
    capacity = round(scenario["capacity"] * DEMAND_SCALE)
    used = load[0]
    route = []
    now, current = 0, 0
    while customers:
        now = max(now, min(calls[i] for i in customers))
        feasible = [i for i in customers if calls[i] <= now and used + load[i] <= capacity]
        if not route:
            feasible = [i for i in feasible if i in scenario["first_nodes"]]
        if feasible:
            selected = min(feasible, key=lambda i: travel[current, i])
            customers.remove(selected)
            used += load[selected]
        else:
            selected = next(reloads)
            used = 0
        now += travel[current, selected] + service[selected]
        current = selected
        route.append(selected)
    return route
