#!/usr/bin/env python
"""Evaluate the clairvoyant OR-Tools oracle with all requests known in advance."""

import math
import time

import torch

from evaluate_msa_ortools import solve_scenario
from utils.ortools_baselines import (
    parse_args as parse_baseline_args,
    run_evaluation,
    scenario_from_nodes,
    score,
)


def _nearest_dispatch_tour(problem, actual):
    state = problem.make_state(actual)
    tour = [0]
    while not state.all_finished():
        feasible = ~state.get_mask()[0, 0]
        available = torch.where(feasible[1:])[0] + 1
        if available.numel():
            distances = actual["distance_matrix"][0, state.prev_a.item(), available]
            selected = available[distances.argmin()].item()
        elif feasible[0]:
            selected = 0
        else:
            raise RuntimeError("Unfinished oracle instance has no feasible dispatch")
        tour.append(selected)
        state = state.update(torch.tensor([selected]))
    return tour


def _dispatch_is_feasible(problem, actual, tour):
    if not isinstance(tour, list) or not tour or tour[0] != 0:
        return False
    state = problem.make_state(actual)
    node_count = actual["all_nodes"].shape[1]
    for customer in tour[1:]:
        if (type(customer) is not int or not 0 <= customer < node_count
                or state.all_finished() or state.get_mask()[0, 0, customer]):
            return False
        state = state.update(torch.tensor([customer]))
    return bool(state.all_finished())


def _scenario_route(scenario, tour):
    customers = {customer: node for node, customer in enumerate(scenario["mapping"]) if customer}
    reloads = iter(sorted(scenario["reload_nodes"]))
    return [customers[customer] if customer else next(reloads) for customer in tour[1:]]


def evaluate_static(args, problem, actual, *, online_seeds=(), return_details=False):
    node_ids = list(range(1, actual["all_nodes"].shape[1]))
    scenario = scenario_from_nodes(
        args.problem, actual, 0, node_ids, 0.0, args.max_trips
    )
    started = time.perf_counter()
    mapping = scenario["mapping"]

    def route_score(tour):
        return score(problem, args.problem, actual, torch.tensor([tour], dtype=torch.long))

    forced_wait = args.problem in ("pdtrp", "pdctrp")
    best_online = None
    for source, reported, tour in online_seeds:
        if not forced_wait or not _dispatch_is_feasible(problem, actual, tour):
            raise ValueError(f"Online seed violates the oracle dispatch rules: {source}")
        value = route_score(tour)
        if not math.isclose(value, reported, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Online seed distance differs from replay in {source}: {reported} vs {value}")
        if best_online is None or value < best_online[0]:
            best_online = (value, source, tour)

    if forced_wait:
        nearest_route = _scenario_route(scenario, _nearest_dispatch_tour(problem, actual))
        seed_routes = {"nearest_feasible_dispatch": nearest_route}
        if best_online is not None:
            seed_routes = {"online_ortools": _scenario_route(scenario, best_online[2]), **seed_routes}
        scenario["forced_wait_seeds"] = seed_routes
    details = solve_scenario(
        scenario,
        args.problem,
        args.static_time_ms,
        no_improvement_ms=args.static_no_improvement_ms,
        return_details=True,
    )
    tour = [0, *[mapping[node] for node in details["route"]]]
    details["wait_policy"] = "forced_wait_only" if forced_wait else "release_and_window_waiting"
    details["route_source"] = "ortools_search"
    if forced_wait:
        # Integer scaling can reject a legal seed or admit an illegal result.
        # Keep the best route in simulator units across search and its seeds.
        feasible = _dispatch_is_feasible(problem, actual, tour)
        if not feasible:
            details["termination_reason"] = "simulator_seed_fallback"
            details["solver_objective"] = None
        value = route_score(tour) if feasible else math.inf
        for method, route in seed_routes.items():
            candidate = [0, *[mapping[node] for node in route]]
            candidate_value = route_score(candidate)
            if candidate_value < value:
                tour, value = candidate, candidate_value
                details["route"] = route
                details["route_source"] = method
        if best_online is not None:
            details["online_seed_objective"], details["online_seed_source"], _ = best_online
    visited_customers = sorted(node for node in tour if node != 0)
    if visited_customers != node_ids:
        raise RuntimeError("Static OR-Tools solve did not visit every customer")
    value = route_score(tour) if not forced_wait else value
    result = (value, time.perf_counter() - started, tour)
    return (*result, details) if return_details else result


def parse_args(argv=None):
    return parse_baseline_args(argv, method="oracle")


def main(argv=None):
    return run_evaluation(parse_args(argv), static_evaluator=evaluate_static)


if __name__ == "__main__":
    main()
