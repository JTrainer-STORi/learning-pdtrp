#!/usr/bin/env python3
"""Evaluate batched PPO scenario completions on fixed online routing instances."""

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from evaluate_msa_ortools import TW_PROBLEMS, instance_seed, make_scenario, map_ortec_nodes
from nets.encoders.transformer_encoder import TransformerEncoder
from problems.location_generation import skew_spatio_temporal_options
from problems.ortec_locations import load_ortec_locations
from problems.time_windows import add_time_window_arguments, validate_time_window_arguments
from utils import load_model, load_problem
from utils.data_utils import dataset_to_input
from utils.dataset_parameters import (
    add_dataset_time_arguments, dataset_time_options, validate_dataset_time_arguments,
)
from utils.service_times import add_service_time_arguments, validate_service_time_arguments


PROBLEMS = ("pdtrp", "pdctrp", "pdtrptw", "pdctrptw")
NODE_FIELDS = ("all_nodes", "arrival_times", "service_times", "window_starts", "window_ends", "demand")


def scenario_state(problem, actual, live, scenarios, candidates, device):
    """Batch scenarios and first actions from the same observed vehicle state."""
    known = (~live.not_arrived_[0, 0]).nonzero().flatten()
    known_count = len(known)
    known_index = {node: i for i, node in enumerate(known.tolist())}
    future_nodes = [
        [i for i, node in enumerate(scenario["mapping"][1:], 1) if node is None]
        for scenario in scenarios
    ]
    size = known_count + max(map(len, future_nodes))
    batch = len(scenarios)
    padded = torch.ones(batch, size, dtype=torch.bool)
    padded[:, :known_count] = False

    inputs = {}
    for field in NODE_FIELDS:
        if field in actual:
            value = actual[field]
            inputs[field] = value.new_zeros((batch, size, *value.shape[2:]))
            if field != "service_times":
                inputs[field][:, :known_count] = value[:, known]
    road_geometry = "road_matrix" in scenarios[0]
    if road_geometry:
        inputs["distance_matrix"] = actual["distance_matrix"].new_zeros((batch, size, size))
    for i, (scenario, future) in enumerate(zip(scenarios, future_nodes)):
        # Reload copies in the OR-Tools representation map to one policy depot.
        known_customers = [(known_index[node], scenario["service"][j])
                           for j, node in enumerate(scenario["mapping"]) if node]
        for index, service in known_customers:
            inputs["service_times"][i, index] = float(service)
        section = slice(known_count, known_count + len(future))
        padded[i, section] = False
        inputs["all_nodes"][i, section] = scenario["coordinates"][future]
        inputs["arrival_times"][i, section] = torch.as_tensor(
            scenario["arrival_times"][future] + live.cur_times.item()
        )
        inputs["service_times"][i, section] = torch.as_tensor(scenario["service"][future])
        if "demand" in inputs:
            inputs["demand"][i, section] = torch.as_tensor(scenario["demand"][future])
        if "window_starts" in inputs:
            windows = torch.as_tensor(np.asarray(scenario["windows"])[future] + live.cur_times.item())
            inputs["window_starts"][i, section] = windows[:, 0]
            inputs["window_ends"][i, section] = windows[:, 1]
        if road_geometry:
            count = known_count + len(future)
            matrix = torch.as_tensor(scenario["road_matrix"])
            inputs["distance_matrix"][i, :count, :count] = matrix

    if not road_geometry:
        inputs["distance_matrix"] = torch.cdist(
            inputs["all_nodes"], inputs["all_nodes"], compute_mode="donot_use_mm_for_euclid_dist"
        )
        inputs["distance_matrix"][:, :known_count, :known_count] = actual["distance_matrix"][0, known[:, None], known]
    inputs["graph"] = torch.zeros(batch, size, size, dtype=torch.bool)
    for field in ("speed", "time_horizon", "latest_end", "vehicle_capacity", "service_times_mean", "gamma", "theta"):
        if field in actual:
            inputs[field] = actual[field].reshape(1, 1).expand(batch, 1)

    width = len(candidates)
    inputs = {field: value.repeat_interleave(width, dim=0).to(device) for field, value in inputs.items()}
    padded = padded.repeat_interleave(width, dim=0).to(device)
    state = problem.make_state(inputs)
    visited = padded.clone()
    visited[:, :known_count] = live.visited_[0, 0, known].to(device)
    pending = torch.zeros_like(padded)
    pending[:, known_count:] = ~padded[:, known_count:]
    changes = dict(
        prev_a=state.prev_a.new_full((batch * width, 1), known_index[live.prev_a.item()]),
        cur_coords=live.cur_coords.to(device).expand(batch * width, 1, 2),
        cur_times=live.cur_times.to(device).expand(batch * width, 1),
        visited_=visited[:, None],
        not_arrived_=pending[:, None],
    )
    if hasattr(live, "used_cap"):
        changes["used_cap"] = live.used_cap.to(device).expand(batch * width, 1)
    first = state.prev_a.new_tensor([known_index[node] for node in candidates]).repeat(batch)
    return inputs, state._replace(**changes), first, padded


def update_revealed_embedding(model, tokens, visible, previously_visible, embeddings):
    if previously_visible is None:
        return model.embedder(tokens, node_mask=visible)
    changed = (visible != previously_visible).any(dim=1).nonzero().flatten()
    if changed.numel():
        refreshed = model.embedder(tokens[changed], node_mask=visible[changed])
        return embeddings.index_copy(0, changed, refreshed)
    return embeddings


def scenario_costs(model, inputs, state, first, padded):
    """Score complete continuations of the candidate actions using greedy PPO."""
    actions = first
    tokens = model._init_embed(inputs)
    previously_visible = embeddings = fixed = None
    finished = torch.zeros_like(first, dtype=torch.bool)
    distance = state.lengths.new_zeros(len(first))
    lateness = torch.zeros_like(distance)
    for _ in range(3 * state.coords.size(1)):
        state = state.update(actions)
        if "gamma" in inputs:
            executed = state.last_action_executed & (actions != 0)
            starts = state.service_start_times.gather(1, state.visit_counts).squeeze(1)
            deadlines = state.window_ends.gather(1, actions[:, None]).squeeze(1)
            lateness += (starts - deadlines).clamp_min(0).masked_fill(~executed, 0)

        now_finished = state.visited_.all(dim=-1)[:, 0]
        return_distance = state.distance_matrix[state.ids[:, 0], state.prev_a[:, 0], 0]
        distance = torch.where(now_finished & ~finished, state.lengths[:, 0] + return_distance, distance)
        finished = now_finished
        if finished.all():
            break

        visible = ~state.not_arrived_[:, 0] & ~padded
        updated = update_revealed_embedding(model, tokens, visible, previously_visible, embeddings)
        if updated is not embeddings:
            embeddings = updated
            fixed = model._precompute(embeddings, visible=visible)
        previously_visible = visible
        mask = state.get_mask()
        mask[:, 0, 0] &= ~finished
        log_probs, _ = model._get_log_p(fixed, state, mask)
        actions = log_probs[:, 0].masked_fill(mask[:, 0], -torch.inf).argmax(dim=1)
    else:
        raise RuntimeError("Scenario continuation did not finish within the decision bound")
    if "gamma" in inputs:
        return inputs["theta"][:, 0] * distance + inputs["gamma"][:, 0] * lateness
    return distance


def vote(scores):
    """Plurality over scenario winners, preferring the greedy candidate on ties."""
    return torch.bincount(scores.argmin(dim=1), minlength=scores.size(1)).argmax()


def evaluate_route(model, problem, actual_cpu, device, args, ortec=None, source_ids=None, *,
                   scenario_factory=None, return_route=False):
    actual = {field: value.to(device) for field, value in actual_cpu.items()}
    live = problem.make_state(actual)
    tokens = model._init_embed(actual)
    previously_visible = embeddings = fixed = None
    decisions = scenario_count = branch_count = overrides = 0
    executed = [0]
    geography = {}
    if args.skew_spatio_temporal_v2:
        geography = dict(**skew_spatio_temporal_options(), skew_v2=True, shuffled_calls=args.shuffle_dynamic_calls)

    while not live.all_finished():
        decisions += 1
        if decisions > 3 * actual["all_nodes"].size(1):
            raise RuntimeError("Live rollout did not finish within the decision bound")
        mask = live.get_mask()
        feasible = (~mask[0, 0]).nonzero().flatten()
        if len(feasible) == 1:
            action = feasible
        else:
            visible = ~live.not_arrived_[:, 0]
            updated = update_revealed_embedding(model, tokens, visible, previously_visible, embeddings)
            if updated is not embeddings:
                embeddings = updated
                fixed = model._precompute(embeddings, visible=visible)
            previously_visible = visible
            log_probs, _ = model._get_log_p(fixed, live, mask)
            scores = log_probs[0, 0, feasible]
            ranked = feasible[scores.argsort(descending=True, stable=True)].tolist()
            greedy = ranked[0]
            customers = [node for node in ranked if node][:args.candidates]
            candidates = [greedy] + [node for node in customers if node != greedy]
            if greedy != 0 and 0 in ranked:
                candidates.append(0)

            # Sampling and RNG run on the CPU in both timing arms. Transfer the
            # live fields the sampler needs once, before drawing the scenarios.
            fields = ("prev_a", "cur_times", "cur_coords", "visited_", "not_arrived_")
            snapshot = {key: getattr(live, key).cpu() for key in fields}
            if hasattr(live, "used_cap"):
                snapshot["used_cap"] = live.used_cap.cpu()
            cpu_mask = mask.cpu()
            snapshot = SimpleNamespace(**snapshot, get_mask=lambda: cpu_mask)
            if scenario_factory is not None:
                scenarios = scenario_factory(actual_cpu, snapshot, args.scenarios)
            else:
                scenarios = [
                    make_scenario(
                        problem, problem.NAME, actual_cpu, snapshot, actual_cpu["all_nodes"].size(1),
                        args.dod, args.min_trips, args.max_trips, ortec, source_ids,
                        include_coordinates=True, **geography,
                    )
                    for _ in range(args.scenarios)
                ]
            inputs, state, first, padded = scenario_state(problem, actual_cpu, snapshot, scenarios, candidates, device)
            costs = scenario_costs(model, inputs, state, first, padded).reshape(len(scenarios), -1)
            selected = candidates[vote(costs).item()]
            action = feasible.new_tensor([selected])
            scenario_count += len(scenarios)
            branch_count += costs.numel()
            overrides += selected != greedy
        live = live.update(action)
        if not hasattr(live, "last_action_executed") or live.last_action_executed.item():
            executed.append(action.item())

    tour = torch.tensor([executed], device=device)
    if problem.NAME in TW_PROBLEMS:
        _, times = live.get_solution(None)
        objective, components = problem.get_costs(actual, tour, times, actual["gamma"], actual["theta"])
        distance = components["distance_penalty"].item()
        lateness = components["lateness_penalty"].item()
    else:
        objective, _ = problem.get_costs(actual, tour)
        distance = objective.item()
        lateness = 0.0
    route = {}
    if return_route:
        route = dict(tour=executed, visit_times=live.get_solution(tour[:, 1:])[1].tolist())
    return dict(objective=objective.item(), distance=distance, lateness=lateness, decisions=decisions,
                scenario_count=scenario_count, branch_count=branch_count, overrides=overrides,
                reloads=executed.count(0) - 1, **route)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dod", type=float, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scenarios", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=2, help="Number of ranked customer actions per scenario")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0, help="Base scenario RNG seed")
    parser.add_argument("--min-trips", type=int, default=3)
    parser.add_argument("--max-trips", type=int, default=9)
    geography = parser.add_mutually_exclusive_group()
    geography.add_argument("--ortec-locations", type=Path, help="Source map for coordinate-only ORTEC files")
    geography.add_argument("--skew-spatio-temporal-v2", action="store_true")
    parser.add_argument("--shuffle-dynamic-calls", action="store_true")
    add_dataset_time_arguments(parser)
    add_service_time_arguments(parser)
    add_time_window_arguments(parser)
    args = parser.parse_args(argv)
    validate_dataset_time_arguments(parser, args)
    validate_service_time_arguments(parser, args)
    validate_time_window_arguments(parser, args)
    if not 0 <= args.dod <= 1 or min(args.scenarios, args.candidates, args.num_samples) < 1:
        parser.error("Use DoD in [0, 1] and positive scenario, candidate and sample counts")
    if min(args.seed, args.offset) < 0 or not 1 <= args.min_trips <= args.max_trips:
        parser.error("Use nonnegative seed and offset and ordered positive trip bounds")
    if args.shuffle_dynamic_calls and not args.skew_spatio_temporal_v2:
        parser.error("--shuffle-dynamic-calls requires --skew-spatio-temporal-v2")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requires a CUDA-enabled PyTorch build and an allocated GPU")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    problem = load_problem(args.problem)
    model, options = load_model(str(args.checkpoint))
    if (model.problem.NAME != args.problem or not isinstance(model.embedder, TransformerEncoder)
            or model.use_arrival_lstm or model.mask_graph or model.recursively_remove_visited_nodes):
        raise ValueError("PPO-MSA requires a matching Transformer checkpoint with cached revealed-node inference")
    model.to(device).eval()
    model.set_decode_type("greedy")

    ortec = load_ortec_locations(args.ortec_locations) if args.ortec_locations else None
    dataset = problem.make_dataset(
        filename=str(args.dataset), batch_size=1, num_samples=args.num_samples, offset=args.offset,
        service_times_mean=args.service_times_mean, service_times_var=args.service_times_var,
        min_time_window=args.min_time_window, max_time_window=args.max_time_window,
        **dataset_time_options(args),
    )
    if len(dataset) != args.num_samples:
        raise ValueError(f"Requested {args.num_samples} instances, found {len(dataset)} at offset {args.offset}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    summary_path.unlink(missing_ok=True)
    rows = []
    with torch.inference_mode(), (args.output_dir / "samples.csv").open("w", newline="") as handle:
        for index in range(len(dataset)):
            sample = index + args.offset
            seed = instance_seed(args.seed, sample)
            np.random.seed(seed)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            item = dataset[index]
            actual = dataset_to_input(item, args.problem, torch.device("cpu"))
            source_ids = map_ortec_nodes(item, ortec) if ortec is not None else None
            metrics = evaluate_route(model, problem, actual, device, args, ortec, source_ids)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            row = dict(sample=sample, instance_seed=seed, runtime_seconds=time.perf_counter() - started, **metrics)
            if not rows:
                writer = csv.DictWriter(handle, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            print(f"sample={sample} objective={row['objective']:.6f} seconds={row['runtime_seconds']:.3f}", flush=True)

    times = [row["runtime_seconds"] for row in rows]
    summary = {
        **{key: getattr(args, key) for key in (
            "problem", "offset", "num_samples", "dod", "device", "scenarios", "candidates", "seed",
            "min_trips", "max_trips", "skew_spatio_temporal_v2", "shuffle_dynamic_calls",
            "service_times_mean", "service_times_var", "min_time_window", "max_time_window")},
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "dataset_parameters": dataset_time_options(args),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "training_seed": options.get("seed"),
        "ortec_locations_sha256": ortec["sha256"] if ortec else None,
        "scenario_decision_policy": "plurality_of_best_ppo_completions",
        "host": platform.node(),
        "cpu_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "objective_mean": float(np.mean([row["objective"] for row in rows])),
        "runtime_mean_seconds": float(np.mean(times)),
        "runtime_p95_seconds": float(np.quantile(times, .95)),
    }
    temporary = summary_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(summary_path)
    return summary


if __name__ == "__main__":
    main()
