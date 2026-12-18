"""Test first-dispatch MSA with overlapping request waves on Boston roads."""

import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from problems import PDTRP
from problems.request_events import depot_return_times


ROOT = Path(__file__).resolve().parents[2] / "results/customer-generation/city-districts/boston-follow-up-pilot"
POOL = Path("artifacts/road-networks/boston/ppo/boston-road-pool.npz")
HORIZON = 110.
SERVICE = 3.
COUNTS = [.17, .21, .28, .22, .12]
CONDITIONS = ("profiled", "shuffled")
METHODS = ("nearest", "farther_first", "phase_rule", "pooled_msa", "district_msa")
MAX_NODES = 3 + 2 * (len(COUNTS) - 1)


def make_pairs(pool, training):
    travel = pool["travel_minutes"]
    depot = [float(np.median(travel[0, nodes])) for nodes in training]
    eligible = []
    # The cuts use training geography and travel times only. The last cut
    # selects road layouts with a meaningful detour through the near district.
    for a, b in product(range(len(training)), repeat=2):
        crossing = float(np.median(travel[np.ix_(training[a], training[b])]))
        detour = depot[a] + crossing - depot[b]
        if 2 <= depot[a] <= 30 and 8 <= depot[b] - depot[a] <= 45 and 22 <= crossing <= 65 and detour >= 8:
            eligible.append(dict(near=a, far=b, early_peak=.48 * (depot[a] + SERVICE),
                                 late_peak=depot[a] + SERVICE + .45 * crossing,
                                 near_depot_minutes=depot[a], far_depot_minutes=depot[b],
                                 near_to_far_minutes=crossing, detour_minutes=detour))
    return eligible


def future_draw(rng, groups, pair, phase):
    counts = rng.choice(len(COUNTS), size=2, p=COUNTS)
    district_ids = (pair["near"], pair["far"])
    future = np.concatenate([rng.choice(groups[d], int(count), replace=False)
                             for d, count in zip(district_ids, counts, strict=True)])
    # The calendar phase is public. The daily shifts, background calls and
    # counts are drawn independently for each actual or hypothetical day.
    peak_names = ("late_peak", "early_peak") if phase == "near_late" else ("early_peak", "late_peak")
    day_shift = rng.normal(0, 5)
    peaks = [pair[peak] + day_shift + rng.normal(0, 3) for peak in peak_names]
    peak_minutes = rng.normal(np.repeat(peaks, counts), 6)
    background = rng.uniform(.5, HORIZON, len(future))
    call_minutes = np.where(rng.random(len(future)) < .20, background,
                            np.clip(peak_minutes, .5, HORIZON)).astype(np.float32)
    return future, call_minutes, rng.permutation(call_minutes)


def choose_advance(rng, groups, pair, travel):
    near, far = (groups[pair[key]] for key in ("near", "far"))
    eligible = np.argwhere(travel[0, near][:, None] + 4 <= travel[0, far])
    i, j = eligible[rng.integers(len(eligible))]
    return np.array([0, near[i], far[j]])


def pack(known, draws):
    orders = np.zeros((2 * len(draws), MAX_NODES), dtype=np.int64)
    calls = np.full_like(orders, np.inf, dtype=np.float32)
    sizes = np.empty(2 * len(draws), dtype=np.int64)
    for i, (future, profiled, shuffled) in enumerate(draws):
        size = 3 + len(future)
        base = 2 * i
        sizes[base:base + 2] = size
        orders[base:base + 2, :size] = np.r_[known, future]
        calls[base:base + 2, :3] = 0
        calls[base, 3:size] = profiled
        calls[base + 1, 3:size] = shuffled
    return orders, calls, sizes


def routing_state(pool, orders, calls, sizes):
    travel = pool["travel_minutes"][orders[:, :, None], orders[:, None, :]]
    graph = torch.zeros((len(orders), MAX_NODES, MAX_NODES), dtype=torch.bool)
    service = torch.full(calls.shape, SERVICE, dtype=torch.float32)
    service[:, 0] = 0.
    padding = torch.arange(MAX_NODES)[None, None, :] >= torch.from_numpy(sizes)[:, None, None]
    data = dict(
        all_nodes=torch.from_numpy(pool["coords"][orders]),
        arrival_times=torch.from_numpy(calls),
        service_times=service, graph=graph, distance_matrix=torch.from_numpy(travel),
        speed=torch.ones((len(orders), 1)), time_horizon=torch.full((len(orders), 1), HORIZON),
    )
    state = PDTRP.make_state(data)
    return state._replace(visited_=state.visited_ | padding, not_arrived_=state.not_arrived_ & ~padding)


def rollout(pool, orders, calls, sizes, details):
    """Use PDTRP state transitions for both initial choices, then nearest neighbour."""
    state = routing_state(pool, orders, calls, sizes)
    batch = torch.arange(len(orders))
    selected = torch.tensor([1, 2]).repeat(len(orders) // 2)
    active = ~state.visited_.all(dim=-1)[:, 0]
    drive = torch.zeros(len(orders))
    finish = torch.zeros_like(drive)
    response = torch.zeros_like(drive)
    history = []
    departure_history = []
    for _ in range(MAX_NODES - 1):
        mask = state.get_mask()[:, 0]
        if (active & mask[batch, selected]).any():
            raise RuntimeError("A rollout dispatched before the customer called")
        previous_active = active
        if details:
            history.append(selected.masked_fill(~previous_active, 0))
            departure_history.append(state.cur_times[:, 0].clone())
        state = state.update(selected)
        starts = state.service_start_times[:, -1]
        response += (starts - state.arrival_times[batch, selected]).masked_fill(~previous_active, 0)
        active = ~state.visited_.all(dim=-1)[:, 0]
        completed = previous_active & ~active
        back = state.distance_matrix[batch, selected, 0]
        drive = torch.where(completed, state.lengths[:, 0] + back, drive)
        finish = torch.where(completed, depot_return_times(state)[:, 0], finish)
        if not active.any():
            break
        distances = state.distance_matrix[batch, selected]
        selected = distances.masked_fill(state.get_mask()[:, 0], torch.inf).argmin(dim=-1)
    if active.any():
        raise RuntimeError("A rollout missed at least one customer")
    if not details:
        return drive.numpy()
    return (drive.numpy(), finish.numpy(), response.numpy() / (sizes - 1),
            torch.stack(history, 1).numpy(), torch.stack(departure_history, 1).numpy())


def score(pool, packed, details=False):
    copies = [np.repeat(field, 2, axis=0) for field in packed]
    results = rollout(pool, *copies, details)
    if not details:
        return results.reshape(-1, 2, 2)
    return (values.reshape(2, 2, *values.shape[1:]) for values in results)


def follows_departure(nodes, calls, route, departures, pool):
    destinations = nodes[route]
    zones = pool["districts"][destinations]
    crossing = np.flatnonzero(zones != zones[0])
    if not len(crossing):
        return False
    at = crossing[0]
    remaining_local = route[at:][zones[at:] == zones[0]]
    if not len(remaining_local):
        return False
    leave = departures[at]
    next_local = calls[remaining_local].min()
    leg = pool["travel_minutes"][destinations[at - 1], destinations[at]]
    return bool(leave + .001 < next_local <= leave + leg + .001)


def paired_interval(values):
    # Days share fixed geometry strata. Resample pair means for inference
    # across layouts, keeping both phases and all matched replications together.
    rng = np.random.default_rng(82771)
    means = rng.choice(values, (8000, len(values)), replace=True).mean(axis=1)
    return [float(v) for v in (values.mean(), *np.quantile(means, [.025, .975]))]


def save_rows(output, name, rows):
    with (output / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summaries(records, pairs, reps):
    grid = {(row["pair"], row["phase"], row["rep"], row["condition"], row["method"]): row
            for row in records}
    summary, changes = [], []
    metrics = ("driving_minutes", "finish_minutes", "request_delay")
    for phase_group in ("all", "near_late", "near_early"):
        phases = ("near_late", "near_early") if phase_group == "all" else (phase_group,)
        values = {}
        for condition, method in product(CONDITIONS, METHODS):
            rows = [grid[p, phase, i, condition, method]
                    for p, phase, i in product(range(len(pairs)), phases, range(reps))]
            values[condition, method] = np.array([row["driving_minutes"] for row in rows]).reshape(len(pairs), -1)
            drives = values[condition, method]
            summary.append(dict(phase=phase_group, condition=condition, method=method, days=len(rows),
                                **{m: np.mean([row[m] for row in rows]) for m in metrics},
                                p95_driving_minutes=np.quantile(drives, .95),
                                p95_finish_minutes=np.quantile([r["finish_minutes"] for r in rows], .95),
                                p95_route_mean_request_delay=np.quantile([r["request_delay"] for r in rows], .95),
                                chose_far=np.mean([row["first_far"] for row in rows]),
                                cross_district_moves=np.mean([row["crossings"] for row in rows])))
        gains = {}
        for condition in CONDITIONS:
            for baseline, policy in (("nearest", "district_msa"), ("nearest", "pooled_msa"),
                                     ("nearest", "farther_first"), ("nearest", "phase_rule"),
                                     ("phase_rule", "district_msa"), ("pooled_msa", "district_msa")):
                delta = values[condition, baseline] - values[condition, policy]
                gains[condition, baseline, policy] = delta
                estimate, low, high = paired_interval(delta.mean(axis=1))
                changes.append(dict(phase=phase_group, condition=condition, policy=policy, baseline=baseline,
                                    minutes_saved=estimate, low95=low, high95=high,
                                    wins=(delta > .001).sum(), ties=(abs(delta) <= .001).sum()))
        diff = gains["profiled", "pooled_msa", "district_msa"] - gains["shuffled", "pooled_msa", "district_msa"]
        estimate, low, high = paired_interval(diff.mean(axis=1))
        changes.append(dict(phase=phase_group, condition="profiled minus shuffled", policy="district_msa",
                            baseline="pooled_msa", minutes_saved=estimate, low95=low, high95=high,
                            wins="", ties=""))
    return summary, changes


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.pool) as payload:
        pool = dict(payload)
    labels = pool["labels"]
    train, test = [[np.flatnonzero((pool["splits"] == split) & (pool["districts"] == d))
                    for d in range(len(labels))] for split in (0, 2)]
    pairs = make_pairs(pool, train)
    travel = pool["travel_minutes"]
    records = []
    start = perf_counter()
    for k, pair in enumerate(pairs):
        for phase_index, phase in enumerate(("near_late", "near_early")):
            for i in range(args.reps):
                rng = np.random.default_rng([args.seed, k, phase_index, i])
                known = choose_advance(rng, test, pair, travel)
                actual = pack(known, [future_draw(rng, test, pair, phase)])
                orders, calls, sizes = actual
                assert np.array_equal(np.sort(calls[0]), np.sort(calls[1]))
                assert np.array_equal(orders[0], orders[1])
                assert np.all(pool["splits"][orders[0, 1:sizes[0]]] == 2)
                # A separate random stream draws prospective days. Use the same
                # addresses, counts and release multiset for the two priors.
                planner = np.random.default_rng([args.seed, k, phase_index, i, 781])
                simulated = pack(known, [future_draw(planner, train, pair, phase) for _ in range(args.scenarios)])
                sim_orders, sim_calls, _ = simulated
                assert np.all(pool["splits"][sim_orders[(sim_calls > 0) & np.isfinite(sim_calls)]] == 0)
                before_plan = perf_counter()
                predictions = score(pool, simulated).mean(axis=0)
                plan_seconds = perf_counter() - before_plan
                decisions = [0, 1, int(phase == "near_late"), int(predictions[1, 1] < predictions[1, 0]),
                             int(predictions[0, 1] < predictions[0, 0])]
                drives, finishes, responses, paths, departures = score(pool, actual, details=True)
                for selector, condition in enumerate(CONDITIONS):
                    near_path = paths[selector, 0, :sizes[selector] - 1]
                    missed_wave = follows_departure(orders[selector], calls[selector], near_path,
                                                    departures[selector, 0], pool)
                    for method, action in zip(METHODS, decisions, strict=True):
                        route = paths[selector, action, :sizes[selector] - 1]
                        assert sorted(route.tolist()) == list(range(1, sizes[selector]))
                        zones = pool["districts"][orders[selector, route]]
                        close_call = calls[selector, :sizes[selector]][
                            (pool["districts"][orders[selector, :sizes[selector]]] == pair["near"])
                            & (calls[selector, :sizes[selector]] > 0)]
                        records.append(dict(pair=k, near=labels[pair["near"]], far=labels[pair["far"]],
                                            rep=i, phase=phase, condition=condition, method=method,
                                            first_far=action, customers=sizes[selector] - 1,
                                            near_followup=round(float(min(close_call)), 4) if len(close_call) else "",
                                            driving_minutes=drives[selector, action],
                                            finish_minutes=finishes[selector, action],
                                            request_delay=responses[selector, action],
                                            crossings=int(np.count_nonzero(zones[1:] != zones[:-1])),
                                            near_first_followup_during_outbound=missed_wave,
                                            msa_two_priors_seconds=plan_seconds))
    save_rows(args.output, "road-layouts.csv",
              [dict(pair=k, near_label=labels[pair["near"]], far_label=labels[pair["far"]], **pair)
               for k, pair in enumerate(pairs)])
    save_rows(args.output, "test-routes.csv", records)
    summary, changes = summaries(records, pairs, args.reps)
    save_rows(args.output, "summary.csv", summary)
    save_rows(args.output, "paired-effects.csv", changes)
    with args.pool.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    config = dict(seed=args.seed, scenarios_per_prior=args.scenarios, days_per_pair_phase=args.reps,
                  road_pool_sha256=checksum, road_pairs=len(pairs), service_minutes=SERVICE,
                  call_horizon_minutes=HORIZON, followup_count_probabilities=COUNTS, runtime_seconds=perf_counter() - start)
    (args.output / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Scored {len(records)} policy routes on {len(pairs) * 2 * args.reps} paired days in {config['runtime_seconds']:.1f} s.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--scenarios", type=int, default=96)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=82770)
    args = parser.parse_args()
    if min(args.scenarios, args.reps) < 1:
        parser.error("Scenario and replication counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
