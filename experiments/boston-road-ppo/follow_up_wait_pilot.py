"""Compare immediate departure with one bounded wait on paired Boston days."""

import argparse
from dataclasses import dataclass
import hashlib
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from follow_up_pilot import (
    CONDITIONS, HORIZON, MAX_NODES, POOL, ROOT, choose_advance, future_draw, make_pairs,
    pack, paired_interval, routing_state, save_rows, score,
)
from problems.request_events import depot_return_times, next_arrival, reveal_and_wait_if_idle


OUTPUT = ROOT.with_name("boston-follow-up-wait")
WAIT_METHODS = ("immediate", "always_wait", "pooled_msa", "district_msa", "hindsight")
METRICS = ("driving_minutes", "finish_minutes", "request_delay")


@dataclass(frozen=True)
class Observation:
    clock: float
    nodes: np.ndarray
    releases: np.ndarray
    visited: np.ndarray
    current: int


def first_opportunity(pool, order, calls, path, departures, size):
    """Find the first post-service decision with remote work and no local work."""
    route = path[:size - 1]
    zones = pool["districts"][order]
    for j in range(1, len(route)):
        clock = float(departures[j])
        if clock >= HORIZON:
            break
        current = route[j - 1]
        available = route[j:][calls[route[j:]] <= clock]
        if len(available) and not np.any(zones[available] == zones[current]):
            known = np.flatnonzero(calls <= clock)
            visited = np.isin(known, np.r_[0, route[:j]])
            position, = np.flatnonzero(known == current)
            return Observation(clock, order[known], calls[known], visited, int(position))
    return None


def wait_until_call(state, cap, spend):
    """The simulator exposes the next call only when the clock reaches it."""
    start = state.cur_times
    deadline = (start + cap).clamp_max(HORIZON)
    arrival = next_arrival(state.arrival_times, state.not_arrived_[:, 0])
    end = torch.where(spend[:, None], torch.minimum(deadline, arrival), start)
    return reveal_and_wait_if_idle(state._replace(cur_times=end)), (end - start)[:, 0]


def departures_after_observation(pool, observed, orders, calls, wait_cap):
    """Replay the same remainder with immediate dispatch and with one wait."""
    if orders.shape != calls.shape or len(orders) < 1:
        raise ValueError("Expected at least one complete candidate remainder")
    known_count = len(observed.nodes)
    orders = np.repeat(orders, 2, axis=0)
    calls = np.repeat(calls, 2, axis=0)
    sizes = np.isfinite(calls).sum(axis=-1)
    state = routing_state(pool, orders, calls, sizes)
    clock = torch.full_like(state.cur_times, observed.clock)
    future = torch.from_numpy(np.isfinite(calls) & (calls > observed.clock))[:, None]
    visited = state.visited_.clone()
    visited[:, 0, :known_count] = torch.from_numpy(observed.visited)
    prev = torch.full_like(state.prev_a, observed.current)
    coords = state.coords[:, observed.current, None]
    state = state._replace(cur_times=clock, not_arrived_=future, visited_=visited, prev_a=prev, cur_coords=coords)
    batch = torch.arange(len(orders))
    state, waited = wait_until_call(state, wait_cap, batch % 2 == 1)
    drive = torch.zeros_like(waited)
    returned = torch.zeros_like(waited)
    delay = torch.zeros_like(waited)

    for _ in range(MAX_NODES - 1):
        active = ~state.visited_.all(dim=-1)[:, 0]
        mask = state.get_mask()[:, 0]
        if (active & mask.all(dim=-1)).any():
            raise RuntimeError("A live row has no legal dispatch after its wait")
        nearest = state.distance_matrix[batch, state.prev_a[:, 0]].masked_fill(mask, torch.inf).argmin(dim=-1)
        state = state.update(nearest)
        delay += (state.service_start_times[:, -1] - state.arrival_times[batch, nearest]).masked_fill(~active, 0.)
        now_finished = state.visited_.all(dim=-1)[:, 0]
        completed = active & now_finished
        drive = torch.where(completed, state.lengths[:, 0] + state.distance_matrix[batch, nearest, 0], drive)
        returned = torch.where(completed, depot_return_times(state)[:, 0], returned)
        if now_finished.all():
            break
    else:
        raise RuntimeError("A continuation failed to serve all customers")
    return np.stack([v.numpy().reshape(-1, 2) for v in (drive, returned, delay, waited)], axis=-1)


def prior_bank(rng, train, pair, phase, size):
    orders = np.zeros((size, MAX_NODES - 3), dtype=np.int64)
    calls = np.full((2, size, MAX_NODES - 3), np.inf, dtype=np.float32)
    for i in range(size):
        nodes, profiled, shuffled = future_draw(rng, train, pair, phase)
        orders[i, :len(nodes)] = nodes
        calls[0, i, :len(nodes)] = profiled
        calls[1, i, :len(nodes)] = shuffled
    return orders, calls


def scenario_remainders(pool, observed, bank, prior, rng, count):
    """Condition on the call counts actually observed in each district by this clock."""
    orders, calls = bank
    calls = calls[prior]
    heard = calls <= observed.clock
    zones = pool["districts"][orders]
    seen_zones = pool["districts"][observed.nodes[observed.releases > 0]]
    active_zones = np.unique(pool["districts"][observed.nodes[1:3]])
    matching = np.ones(len(orders), dtype=bool)
    for district in active_zones:
        matching &= ((zones == district) & heard).sum(axis=1) == (seen_zones == district).sum()
    eligible = np.flatnonzero(matching)
    if not len(eligible):
        return None, None, 0
    selected = rng.choice(eligible, count, replace=len(eligible) < count)
    sampled_orders = np.zeros((count, MAX_NODES), dtype=np.int64)
    sampled_calls = np.full((count, MAX_NODES), np.inf, dtype=np.float32)
    known_count = len(observed.nodes)
    sampled_orders[:, :known_count] = observed.nodes
    sampled_calls[:, :known_count] = observed.releases
    for j, index in enumerate(selected):
        pending = np.isfinite(calls[index]) & ~heard[index]
        end = known_count + pending.sum()
        sampled_orders[j, known_count:end] = orders[index, pending]
        sampled_calls[j, known_count:end] = calls[index, pending]
    return sampled_orders, sampled_calls, len(eligible)


def replay(pool, order, calls, path, departures, base, bank, args, plan_seed):
    observation = first_opportunity(pool, order, calls, path, departures, int(np.isfinite(calls).sum()))
    if observation is None:
        return {method: (*base, 0., False, 0) for method in WAIT_METHODS}
    # Keep the original node ordering when running the actual continuation.
    # The estimated decision below receives only the revealed observations.
    known = np.flatnonzero(calls <= observation.clock)
    rest = np.flatnonzero(calls > observation.clock)
    permutation = np.r_[known, rest]
    remainder = departures_after_observation(pool, observation, order[None, permutation],
                                              calls[None, permutation], args.wait)[0]
    if abs(remainder[0, 1] - base[1]) > .002:
        raise ValueError("Immediate resumption diverged from the original route")
    full = np.repeat(np.array(base, dtype=float)[None], 2, axis=0)
    full[:, 0] += remainder[:, 0] - remainder[0, 0]
    full[:, 1] = remainder[:, 1]
    customers = np.isfinite(calls).sum() - 1
    full[:, 2] += (remainder[:, 2] - remainder[0, 2]) / customers
    decisions = {"immediate": (0, 0), "always_wait": (1, 0),
                 "hindsight": (int(remainder[1, 1] < remainder[0, 1] - .001), 0)}
    for method, prior in (("pooled_msa", 1), ("district_msa", 0)):
        rng = np.random.default_rng(plan_seed)
        sampled, releases, support = scenario_remainders(pool, observation, bank, prior, rng, args.scenarios)
        wait = 0
        if support:
            predictions = departures_after_observation(pool, observation, sampled, releases, args.wait)
            wait = int((predictions[:, 0, 1] - predictions[:, 1, 1]).mean() > .001)
        decisions[method] = wait, support
    return {method: (*full[choice], remainder[choice, 3], True, support)
            for method, (choice, support) in decisions.items()}


def report(rows, pair_count, reps, output):
    summaries, effects = [], []
    for start, phase, condition in product(("nearest_first", "district_msa_first"),
                                           ("all", "near_late", "near_early"), CONDITIONS):
        subset = [r for r in rows if r["start"] == start and r["condition"] == condition
                  and (phase == "all" or r["phase"] == phase)]
        for method in WAIT_METHODS:
            group = [r for r in subset if r["method"] == method]
            expected = pair_count * reps * (2 if phase == "all" else 1)
            assert len(group) == expected
            eligible = [r for r in group if r["eligible"]]
            summaries.append(dict(start=start, phase=phase, condition=condition, method=method, days=len(group),
                                  eligible=len(eligible), holds=sum(r["wait_minutes"] > 0 for r in group),
                                  **{key: np.mean([r[key] for r in group]) for key in (*METRICS, "wait_minutes")},
                                  p95_finish_minutes=np.quantile([r["finish_minutes"] for r in group], .95),
                                  p95_request_delay=np.quantile([r["request_delay"] for r in group], .95),
                                  no_posterior_support=sum(r["support"] == 0 for r in eligible)
                                  if method.endswith("_msa") else ""))
            for baseline in ("immediate", "pooled_msa") if method == "district_msa" else ("immediate",):
                if baseline == method:
                    continue
                references = [r for r in subset if r["method"] == baseline]
                for key in METRICS:
                    delta = np.asarray([ref[key] - alt[key] for ref, alt in zip(references, group, strict=True)])
                    estimate, low, high = paired_interval(delta.reshape(pair_count, -1).mean(axis=1))
                    effects.append(dict(start=start, phase=phase, condition=condition, method=method,
                                        baseline=baseline, metric=key, saved_minutes=estimate, low95=low, high95=high))
    save_rows(output, "summary.csv", summaries)
    save_rows(output, "paired-effects.csv", effects)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    with np.load(args.pool) as payload:
        pool = dict(payload)
    train, test = [[np.flatnonzero((pool["splits"] == split) & (pool["districts"] == d))
                    for d in range(len(pool["labels"]))] for split in (0, 2)]
    pairs = make_pairs(pool, train)
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    rows = []
    for k, pair in enumerate(pairs):
        for phase_index, phase in enumerate(("near_late", "near_early")):
            bank = prior_bank(np.random.default_rng([args.seed, k, phase_index, 2917]),
                              train, pair, phase, args.bank)
            for i in range(args.reps):
                seed = [args.seed, k, phase_index, i]
                rng = np.random.default_rng(seed)
                known = choose_advance(rng, test, pair, pool["travel_minutes"])
                actual = pack(known, [future_draw(rng, test, pair, phase)])
                orders, calls, sizes = actual
                planner = np.random.default_rng([*seed, 781])
                simulated = pack(known, [future_draw(planner, train, pair, phase) for _ in range(args.scenarios)])
                first_cost = score(pool, simulated).mean(axis=0)[0]
                district_first = int(first_cost[1] < first_cost[0])
                starts = {"nearest_first": 0, "district_msa_first": district_first}
                drives, finishes, delays, paths, departures = score(pool, actual, details=True)
                for c, condition in enumerate(CONDITIONS):
                    cached = {}
                    for name, first in starts.items():
                        if first not in cached:
                            base = drives[c, first], finishes[c, first], delays[c, first]
                            cached[first] = replay(pool, orders[c], calls[c], paths[c, first],
                                                   departures[c, first], base, bank, args, [*seed, first, 1103])
                        for method, (drive, finish, delay, waited, eligible, support) in cached[first].items():
                            rows.append(dict(pair=k, phase=phase, rep=i, condition=condition, start=name,
                                             first_far=first, method=method, eligible=eligible, support=support,
                                             driving_minutes=drive, finish_minutes=finish,
                                             request_delay=delay, wait_minutes=waited))
        print(f"Completed road pair {k + 1}/{len(pairs)}", flush=True)
    save_rows(args.output, "test-routes.csv", rows)
    report(rows, len(pairs), args.reps, args.output)
    with args.pool.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    configuration = dict(seed=args.seed, road_pairs=len(pairs), days_per_pair_phase=args.reps,
                         max_voluntary_wait_minutes=args.wait, scenarios_per_prior=args.scenarios,
                         unconditional_draws_per_pair_phase=args.bank, runtime_seconds=perf_counter() - start,
                         road_pool_sha256=checksum)
    (args.output / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=82770)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--scenarios", type=int, default=96)
    parser.add_argument("--bank", type=int, default=4096)
    parser.add_argument("--wait", type=float, default=10.)
    args = parser.parse_args()
    if not 0 < args.wait <= HORIZON or min(args.scenarios, args.reps, args.bank) < 1:
        parser.error("The wait limit and the scenario, bank and replication counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
