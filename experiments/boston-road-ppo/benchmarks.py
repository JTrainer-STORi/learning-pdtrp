"""Run matched online and clairvoyant baselines on the Boston test split."""

import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluate_clairvoyant_ortools import evaluate_static
from evaluate_model_free import cost as route_cost, earliest_deadline, first_come_first_served, nearest_neighbour
from evaluate_msa_ortools import create_scenario_executor, evaluate_instance, instance_seed
from evaluate_online_ortools import evaluate_online
from evaluate_ppo_msa import evaluate_route
from experiment import (ARRIVAL_PATTERNS, DEFAULT_ARRIVAL_PATTERN, DISTRICT_WAVES,
                        BostonDays, CUSTOMERS, POOL, TEST_ARMS, TEST_SEED, TRAIN_ARMS, VARIANTS, WITH_WINDOWS,
                        case_fingerprint, file_hash, route_metrics, window_lookahead)
from road_scenarios import BostonRoadScenarios
from wave_prior import DistrictWavePrior
from train import set_decode_type
from utils import load_model, load_problem
from utils.data_utils import dataset_to_input


def dispatch_times(problem, actual, tour):
    """Recover the forced waiting clock for a distance-only route."""
    state = problem.make_state(actual)
    for node in tour[0, 1:]:
        if state.get_mask()[0, 0, node]:
            raise ValueError("Route is infeasible under the live dispatch rules")
        state = state.update(node.view(1))
    return state.get_solution(tour[:, 1:])[1]


def timed_heuristic(method, problem, actual):
    start = perf_counter()
    tour, times = method(problem, actual)
    if problem.NAME not in WITH_WINDOWS:
        times = dispatch_times(problem, actual, tour)
    return route_cost(problem, problem.NAME, actual, tour, times).item(), tour, times, perf_counter() - start, {}


def timed_online(args, problem, actual):
    start = perf_counter()
    value, _, tour, details = evaluate_online(args, problem, actual, return_details=True,
                                               finish_at_depot=True, return_route=True)
    times = details.pop("visit_times")
    return value, tour, times, perf_counter() - start, details


def classical(args, problem, actual):
    rules = [nearest_neighbour, first_come_first_served]
    if problem.NAME in WITH_WINDOWS:
        rules.extend((earliest_deadline, window_lookahead))
    for rule in rules:
        yield rule.__name__, None, timed_heuristic(rule, problem, actual)

    online = timed_online(args, problem, actual)
    yield "online_ortools", None, online

    value, tour, _, _, _ = online
    seeds = (("matched_online_ortools", value, tour),) if problem.NAME not in WITH_WINDOWS else ()
    oracle, elapsed, oracle_tour, report = evaluate_static(args, problem, actual, online_seeds=seeds,
                                                            return_details=True)
    oracle_tour = torch.tensor([oracle_tour])
    if problem.NAME in WITH_WINDOWS:
        oracle_times, _ = problem.get_times(actual, oracle_tour)
    else:
        oracle_times = dispatch_times(problem, actual, oracle_tour)
    yield "clairvoyant_ortools", None, (oracle, oracle_tour, oracle_times, elapsed, report)


def msa_routes(args, problem, actual, sample, pool, stops, seed, executor, model, wave_prior):
    device = torch.device(args.device)
    if model is not None:
        start = perf_counter()
        actor_inputs = {key: value.to(device) for key, value in actual.items()}
        cost, _, _, tour, times = model(actor_inputs, mode="recursive", return_pi=True, return_times=True)
        yield "greedy_ppo", None, (cost.item(), tour, times, perf_counter() - start, {})

    for prior in args.priors:
        factory = BostonRoadScenarios(pool, stops, problem.NAME, prior, seed, for_ortools=model is None,
                                      wave_prior=wave_prior)
        if model is None:
            objective, elapsed, details = evaluate_instance(args, problem, sample, executor=executor,
                                                              return_details=True, scenario_factory=factory,
                                                              return_route=True)
            method = "ortools_msa"
        else:
            start = perf_counter()
            details = evaluate_route(model, problem, actual, device, args, scenario_factory=factory,
                                     return_route=True)
            objective, elapsed = details.pop("objective"), perf_counter() - start
            method = "ppo_msa"
        tour = details.pop("tour")
        times = details.pop("visit_times")
        yield method, prior, (objective, tour, times, elapsed, details)


@torch.inference_mode()
def run(args):
    with np.load(args.pool) as arrays:
        pool = dict(arrays)
    pool_hash = file_hash(args.pool)
    pattern = getattr(args, "arrival_pattern", DEFAULT_ARRIVAL_PATTERN)
    wave_prior = None
    if pattern == DISTRICT_WAVES and args.method in ("ppo-msa", "ortools-msa"):
        args.wave_training_seed, args.wave_training_days = 192533, 8192
        wave_prior = DistrictWavePrior(pool, args.wave_training_seed, args.wave_training_days)
    problem = load_problem(args.problem)
    device = torch.device(args.device)
    archive = None
    model, train_arm, training_seed, checkpoint_hash = None, None, None, None
    if args.method == "ppo-msa":
        model, config = load_model(str(args.checkpoint))
        if config["problem"] != problem.NAME or config["boston_pool_sha256"] != pool_hash:
            raise ValueError("Checkpoint problem or road pool differs from the evaluation")
        if config.get("boston_arrival_pattern", DEFAULT_ARRIVAL_PATTERN) != pattern:
            raise ValueError("Checkpoint and evaluation use different arrival patterns")
        model.to(device).eval()
        set_decode_type(model, "greedy")
        train_arm, training_seed = config["boston_arm"], config["seed"]
        checkpoint_hash = file_hash(args.checkpoint)
        if args.archive:
            manifest = json.loads(args.archive.with_suffix(".json").read_text())
            if manifest.get("arrival_pattern", DEFAULT_ARRIVAL_PATTERN) != pattern:
                raise ValueError("Archive and evaluation use different arrival patterns")
            if (manifest["checkpoint_sha256"], manifest["pool_sha256"], manifest["sample_seed"]) != (
                checkpoint_hash, pool_hash, TEST_SEED,
            ):
                raise ValueError("Archived greedy scores use different checkpoint or test inputs")
            with args.archive.open() as stream:
                archive = {int(row["sample"]): row for row in csv.DictReader(stream)
                           if row["test_arm"] == args.test_arm and row["method"] == "ppo"}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = BostonDays(pool, 2, args.test_arm, TEST_SEED, args.offset + args.num_samples, problem.NAME,
                      arrival_pattern=pattern)
    context = create_scenario_executor(args.workers) if args.method == "ortools-msa" and args.workers > 1 else nullcontext(None)
    rows = []
    with context as executor:
        for index in range(args.offset, args.offset + args.num_samples):
            stops, calls = data.draw(index)
            sample = data.sample(index, stops, calls)
            sample.update(service_times_mean=torch.tensor([3.]), service_times_std=torch.tensor([0.]))
            actual = dataset_to_input(sample, problem.NAME, torch.device("cpu"))
            fingerprint = case_fingerprint(stops, calls, sample)
            seed = instance_seed(args.seed, index)
            if args.method == "classical":
                routes = classical(args, problem, actual)
            elif args.method == "online-ortools":
                routes = (("online_ortools", None, timed_online(args, problem, actual)),)
            else:
                routes = msa_routes(args, problem, actual, sample, pool, stops, seed, executor, model, wave_prior)
            for method, prior, (objective, tour, times, runtime, details) in routes:
                tour = torch.as_tensor(tour).cpu().reshape(1, -1)
                times = torch.as_tensor(times).cpu()
                scores = route_metrics(problem.NAME, pool, stops, sample, tour, times, objective)
                if method == "greedy_ppo" and archive is not None:
                    saved = archive[index]
                    if saved["fingerprint"] != fingerprint:
                        raise ValueError(f"Sample {index} differs from the archived benchmark")
                    details["archived_greedy_objective"] = float(saved.get("objective") or saved["driving_minutes"])
                scores.setdefault("objective", objective)
                scores.setdefault("lateness_minutes", 0.)
                scores.setdefault("late_customer_share", 0.)
                scores.setdefault("depot_reloads", 0)
                scores.setdefault("waiting_minutes", max(0., scores["return_minutes"] - scores["driving_minutes"] - 3 * CUSTOMERS))
                if method == "online_ortools" and pattern == DISTRICT_WAVES and args.online_time_ms in (1000, 5000):
                    method = f"online_ortools_{args.online_time_ms // 1000}s"
                rows.append(dict(problem=problem.NAME, test_arm=args.test_arm, sample=index,
                                 fingerprint=fingerprint, method=method, prior=prior,
                                 train_arm=train_arm, seed=training_seed, scenario_seed=seed if prior else None,
                                 pool_sha256=pool_hash, checkpoint_sha256=checkpoint_hash, **scores,
                                 runtime_seconds=runtime, tour=json.dumps(tour.flatten().tolist()),
                                 visit_times=json.dumps(times.flatten().tolist()), diagnostics=json.dumps(details)))
            print(f"{problem.NAME} {args.test_arm} test case {index} complete", flush=True)

    temporary = args.out.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    record = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    record.update(pool_sha256=pool_hash, checkpoint_sha256=checkpoint_hash, test_seed=TEST_SEED)
    args.out.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("classical", "online-ortools", "ortools-msa", "ppo-msa"))
    parser.add_argument("--problem", choices=VARIANTS, required=True)
    parser.add_argument("--test-arm", choices=TEST_ARMS, required=True)
    parser.add_argument("--arrival-pattern", choices=ARRIVAL_PATTERNS, default=DEFAULT_ARRIVAL_PATTERN)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--archive", type=Path, help="Archived test.csv alongside its manifest")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=819575, help="Seed for independently sampled futures")
    parser.add_argument("--priors", choices=TRAIN_ARMS, nargs="+", default=TRAIN_ARMS)
    parser.add_argument("--scenarios", type=int, default=20)
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--online-time-ms", type=int, default=100)
    parser.add_argument("--online-no-improvement-ms", type=int, default=100)
    parser.add_argument("--static-time-ms", type=int, help="Optional total search cap per clairvoyant solve")
    parser.add_argument("--static-no-improvement-ms", type=int, default=60_000,
                        help="Stop a clairvoyant solve this many milliseconds after its last improvement")
    parser.add_argument("--solver-time-ms", type=int, default=100)
    stopping = parser.add_mutually_exclusive_group()
    stopping.add_argument("--solver-no-improvement-ms", type=int, default=100)
    stopping.add_argument("--solver-time-limit-only", dest="solver_no_improvement_ms", action="store_const", const=None,
                          help="Use only the per-scenario search time cap for OR-Tools MSA")
    args = parser.parse_args()
    if args.method == "ppo-msa" and args.checkpoint is None:
        parser.error("PPO + MSA requires --checkpoint")
    if args.method != "ppo-msa" and args.device != "cpu":
        parser.error("The classical and OR-Tools benchmarks run on CPU")
    if args.offset < 0 or args.offset + args.num_samples > 192 or min(
            args.num_samples, args.scenarios, args.candidates, args.workers, args.online_time_ms,
            args.online_no_improvement_ms, args.static_no_improvement_ms,
            args.solver_time_ms) < 1:
        parser.error("Evaluation bounds and budgets must be positive and fit within the 192 archived test days")
    if args.static_time_ms is not None and args.static_time_ms < 1:
        parser.error("Clairvoyant search time cap must be positive")
    if args.solver_no_improvement_ms is not None and args.solver_no_improvement_ms < 1:
        parser.error("Solver no-improvement patience must be positive")
    if len(set(args.priors)) != len(args.priors):
        parser.error("Each scenario prior must be specified once")
    args.max_trips = 9  # Legacy evaluator argument. It does not restrict optional reloads.
    args.skew_spatio_temporal_v2 = False
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(args)


if __name__ == "__main__":
    main()
