"""Train and evaluate matched revealed-PPO policies on the Boston road pool."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from evaluate_model_free import cost as route_cost, greedy_customer_route, nearest_neighbour
from options import get_options
from problems.time_windows import generate_time_windows
from run import run_rl
from train import set_decode_type
from utils import load_model, load_problem, torch_load_cpu
from utils.data_utils import dataset_to_input
from utils.time_window_features import action_lookahead_features
from utils.training_data import training_epoch_seed


POOL = Path("artifacts/road-networks/boston/ppo/boston-road-pool.npz")
TRAIN_ARMS = ("profiled", "shuffled")
TEST_ARMS = (*TRAIN_ARMS, "shifted")
VARIANTS = ("pdtrp", "pdctrp", "pdtrptw", "pdctrptw")
CAPACITATED = ("pdctrp", "pdctrptw")
WITH_WINDOWS = ("pdtrptw", "pdctrptw")
HORIZON = 300
WINDOW_CLOSE = 540
WINDOW_WIDTHS = (120, 240)
TOTAL_DEMAND = (2.2, 2.8)
CUSTOMERS = 50
ADVANCE = 14
DEFAULT_ARRIVAL_PATTERN = "hourly-profiles"
DISTRICT_WAVES = "district-waves"
ARRIVAL_PATTERNS = (DEFAULT_ARRIVAL_PATTERN, DISTRICT_WAVES)
WAVE_CENTRES = np.array([45., 150., 255.])
WAVE_HALF_WIDTH = 24.
WAVE_DAY_SHIFT = 7.
WAVE_DISTRICT_SHIFT = 5.
WAVE_SHIFTED_DISTRICT_SHIFT = 13.
PROFILE_LABELS = ("Early", "Midday", "Late", "Flat")
PROFILES = np.array([
    [.51, .29, .11, .06, .03],
    [.07, .19, .48, .19, .07],
    [.03, .06, .11, .29, .51],
    [.20, .20, .20, .20, .20],
])
VAL_SEED = 819572
TEST_SEED = 819573


def district_wave_index(districts):
    # Replace flat districts with alternating early, midday and late waves.
    profile = districts % len(PROFILES)
    return np.where(profile == len(PROFILES) - 1, (districts // len(PROFILES)) % len(WAVE_CENTRES), profile)


class BostonDays(Dataset):
    def __init__(self, pool, split, arm, seed, size, problem="pdtrp", *,
                 arrival_pattern=DEFAULT_ARRIVAL_PATTERN, district_profiles=None):
        if arrival_pattern not in ARRIVAL_PATTERNS:
            raise ValueError(f"Unknown Boston arrival pattern {arrival_pattern!r}")
        if arrival_pattern == DISTRICT_WAVES and district_profiles is not None:
            raise ValueError("Custom hourly profiles require the hourly-profiles arrival pattern")
        self.pool = pool
        self.split = split
        self.arm = arm
        self.seed = seed
        self.size = size
        self.problem = problem
        self.arrival_pattern = arrival_pattern
        self.district_profiles = (PROFILES[np.arange(len(pool["labels"])) % len(PROFILES)]
                                  if district_profiles is None else district_profiles)
        self.filename = f"Boston {('train', 'validation', 'test')[split]} {arm}"
        self.groups = [
            np.flatnonzero((pool["splits"] == split) & (pool["districts"] == district))
            for district in range(len(pool["labels"]))
        ]
        if min(map(len, self.groups)) < 14:
            raise ValueError("Boston pool needs at least 14 locations per district and split")

    def __len__(self):
        return self.size

    def draw(self, index):
        order, releases, _ = self.draw_with_timing(index)
        return order, releases

    def draw_with_timing(self, index):
        """Return a synthetic day and its latent district shifts for prior fitting."""
        rng = np.random.default_rng([self.seed, self.split, index])
        districts = rng.choice(len(self.groups), 5, replace=False)
        # Base count of four stops per district plus a variable, capped share
        # of thirty more. Use the same cap in all three address splits.
        extra_places = np.repeat(districts, 10)
        weights = np.repeat(rng.gamma(2.5, 1 / 2.5, 5), 10)
        extra = rng.choice(extra_places, 30, replace=False, p=weights / weights.sum())
        nodes = np.concatenate([
            rng.choice(self.groups[district], 4 + np.count_nonzero(extra == district), replace=False)
            for district in districts
        ])
        order = np.r_[0, rng.permutation(nodes)]
        dynamic = rng.permutation(np.arange(1, CUSTOMERS + 1))[ADVANCE:]
        zones = self.pool["districts"][order[dynamic]]
        if self.arrival_pattern == DISTRICT_WAVES:
            return self.draw_district_waves(rng, order, dynamic, zones)

        n = len(dynamic)
        slots = np.sort(rng.uniform(.01, HORIZON, n).astype(np.float32))
        rules = .85 * self.district_profiles[zones] + .15 / 5
        hours = (rng.random((n, 1)) > rules.cumsum(axis=1)[:, :-1]).sum(axis=1)
        jitter = rng.normal(size=len(self.groups))
        peak_noise = 38 if self.arm == "shifted" else 9
        latent = (hours + rng.random(n)) * 60 + peak_noise * jitter[zones]
        ranked = dynamic[np.argsort(latent)]
        if self.arm == "shuffled":
            ranked = rng.permutation(dynamic)
        releases = np.zeros(CUSTOMERS + 1, dtype=np.float32)
        releases[ranked] = slots
        return order, releases, jitter

    def draw_district_waves(self, rng, order, dynamic, zones):
        """Place each dynamic call directly inside its district's local wave."""
        jitter = rng.normal(size=len(self.groups))
        day_shift = rng.uniform(-WAVE_DAY_SHIFT, WAVE_DAY_SHIFT)
        scale = WAVE_SHIFTED_DISTRICT_SHIFT if self.arm == "shifted" else WAVE_DISTRICT_SHIFT
        centres = WAVE_CENTRES[district_wave_index(zones)] + day_shift + scale * np.tanh(jitter[zones])
        offsets = rng.triangular(-WAVE_HALF_WIDTH, 0., WAVE_HALF_WIDTH, len(dynamic))
        calls = (centres + offsets).astype(np.float32)
        if self.arm == "shuffled":
            calls = rng.permutation(calls)
        releases = np.zeros(CUSTOMERS + 1, dtype=np.float32)
        releases[dynamic] = calls
        return order, releases, jitter

    def __getitem__(self, index):
        order, releases = self.draw(index)
        return self.sample(index, order, releases)

    def sample(self, index, order, releases):
        service = torch.full((CUSTOMERS + 1,), 3.)
        service[0] = 0.
        travel = self.pool["travel_minutes"][np.ix_(order, order)]
        sample = dict(
            all_nodes=torch.from_numpy(self.pool["coords"][order]),
            arrival_times=torch.from_numpy(releases),
            service_times=service,
            distance_matrix=torch.from_numpy(travel),
            graph=torch.eye(CUSTOMERS + 1, dtype=torch.bool),
            speed=torch.tensor([1.]),
            time_horizon=torch.tensor([float(HORIZON)]),
            latest_end=torch.tensor([120.]),
        )
        if self.problem in CAPACITATED:
            demand_rng = np.random.default_rng([self.seed, self.split, index, 1])
            weights = demand_rng.uniform(.5, 1.5, CUSTOMERS)
            demand = demand_rng.uniform(*TOTAL_DEMAND) * weights / weights.sum()
            sample.update(demand=torch.tensor(np.r_[0, demand], dtype=torch.float32),
                          vehicle_capacity=torch.tensor([1.]))
        if self.problem in WITH_WINDOWS:
            window_rng = np.random.default_rng([self.seed, self.split, index, 2])
            openings, closings = generate_time_windows(
                releases[1:], travel[0, 1:], *WINDOW_WIDTHS, WINDOW_CLOSE, rng=window_rng,
            )
            sample.update(
                window_starts=torch.tensor(np.r_[0, openings], dtype=torch.float32),
                window_ends=torch.tensor(np.r_[0, closings], dtype=torch.float32),
                latest_end=torch.tensor([float(WINDOW_CLOSE - HORIZON)]),
                gamma=torch.tensor([1.]), theta=torch.tensor([1.]),
                service_times_mean=torch.tensor([3.]), service_times_std=torch.tensor([0.]),
            )
        return sample


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def case_fingerprint(stops, calls, sample):
    fingerprint = hashlib.sha256(stops.tobytes() + calls.tobytes())
    for field in ("demand", "window_starts", "window_ends"):
        if field in sample:
            fingerprint.update(sample[field].numpy().tobytes())
    return fingerprint.hexdigest()


def train(args, pool):
    problem_name = getattr(args, "problem", "pdtrp")
    arrival_pattern = getattr(args, "arrival_pattern", DEFAULT_ARRIVAL_PATTERN)
    options = [
        "--problem", problem_name, "--encoder", "transformer", "--normalization", "layer",
        "--min-customers", str(CUSTOMERS), "--max-customers", str(CUSTOMERS),
        "--min_dod", "0.72", "--max_dod", "0.72",
        "--speed", "60", "--time-horizon", str(HORIZON / 60), "--neighbors", "-1",
        "--use_time_feature", "--use_arrival_times", "--scale_times", "--use-action-lookahead",
        "--training-algorithm", "ppo", "--ppo-encoding", "revealed",
        "--baseline", "current-revealed", "--bl_warmup_epochs", "0", "--tanh_clipping", "0",
        "--ppo-update-epochs", str(args.updates), "--ppo-rollout-batches", "2",
        "--seed", str(args.seed), "--training-data-seed", str(819580 + args.seed),
        "--n_epochs", str(args.epochs), "--epoch_size", str(args.epoch_size), "--batch_size", str(args.batch_size),
        "--embedding_dim", str(args.width), "--transformer-resblock-hidden", str(args.width),
        "--transformer-resblocks-before", "1", "--transformer-resblocks-after", "1",
        "--val_size", str(args.val_size), "--val_every", str(args.val_every),
        "--lr_model", "0.0003", "--checkpoint_epochs", "0", "--save-best-validation",
        "--run_name", f"{args.arm}-seed{args.seed}", "--output_dir", str(args.out),
        "--no_tensorboard", "--no_wandb", "--no_videos", "--no_progress_bar",
    ]
    if problem_name in WITH_WINDOWS:
        options.extend(("--use-time-window-slack", "--latest_end", str((WINDOW_CLOSE - HORIZON) // 60),
                        "--min-time-window", str(WINDOW_WIDTHS[0]), "--max-time-window", str(WINDOW_WIDTHS[1])))
    if problem_name == "pdctrptw":
        options.append("--use-capacity-aware-lookahead")
    if args.device == "cpu":
        options.append("--no_cuda")
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if args.resume is not None:
        options.extend(("--resume", str(args.resume)))
    opts = get_options(options)
    opts.boston_arm = args.arm
    opts.boston_arrival_pattern = arrival_pattern
    opts.boston_pool_sha256 = file_hash(args.pool)
    opts.validation_seed = VAL_SEED
    if args.resume is not None:
        check_resume(args.resume, opts)

    def training_data(problem, opts, epoch):
        return BostonDays(pool, 0, args.arm, training_epoch_seed(opts, epoch), opts.epoch_size, problem_name,
                          arrival_pattern=arrival_pattern)

    def validation_data(problem, opts):
        return [BostonDays(pool, 1, arm, VAL_SEED, opts.val_size, problem_name, arrival_pattern=arrival_pattern)
                for arm in TRAIN_ARMS]

    run_rl(opts, training_dataset_factory=training_data, validation_dataset_factory=validation_data,
           replay_validation_on_resume=args.resume is not None)


def check_resume(checkpoint, opts):
    epoch = re.fullmatch(r"epoch-(\d+)\.pt", checkpoint.name)
    if epoch is None:
        raise ValueError("Resume from an epoch-N.pt checkpoint containing the optimizer and RNG state")
    previous = json.loads(checkpoint.with_name("args.json").read_text())
    previous.setdefault("boston_arrival_pattern", DEFAULT_ARRIVAL_PATTERN)
    variable = {"n_epochs", "epoch_start", "output_dir", "resume", "run_name", "save_dir"}
    current = json.loads(json.dumps(vars(opts)))
    mismatched = [key for key, value in current.items()
                  if key not in variable and previous.get(key) != value]
    if mismatched:
        raise ValueError(f"Resume settings differ from the original run: {', '.join(mismatched)}")
    if opts.lr_decay != 1.:
        raise ValueError("This continuation requires the original constant learning rate")
    state = torch_load_cpu(str(checkpoint))
    keys = {"model", "optimizer", "rng_state", "numpy_rng_state"}
    if opts.use_cuda:
        keys.add("cuda_rng_state")
    if not keys.issubset(state):
        raise ValueError("Resume checkpoint is missing model, optimizer or random-number state")
    opts.epoch_start = int(epoch[1]) + 1
    if opts.epoch_start != previous["epoch_start"] + previous["n_epochs"]:
        raise ValueError("Resume from the final epoch of the previous training segment")
    opts.boston_resume_sha256 = file_hash(checkpoint)


def window_lookahead(problem, inputs):
    """Score each revealed customer by a one-step estimate in minutes."""
    def score(state):
        features = action_lookahead_features(state, capacity_aware=problem.NAME in CAPACITATED)[0]
        travel, onward, waiting, late, added_late = features.unbind(-1)
        return travel + onward + WINDOW_CLOSE * (waiting + late + added_late)

    return greedy_customer_route(problem, inputs, score)


@torch.inference_mode()
def evaluate(args, pool):
    pool_hash = file_hash(args.pool)
    record = dict(pool_sha256=pool_hash, sample_seed=TEST_SEED, test_size=args.test_size)
    model = None
    arrival_pattern = args.arrival_pattern
    if args.command == "evaluate":
        model, config = load_model(str(args.checkpoint))
        if config["boston_pool_sha256"] != pool_hash:
            raise ValueError("Checkpoint was trained on a different road matrix")
        model.to(args.device)
        set_decode_type(model, "greedy")
        problem_name = config["problem"]
        identity = dict(train_arm=config["boston_arm"], seed=config["seed"])
        training_pattern = config.get("boston_arrival_pattern", DEFAULT_ARRIVAL_PATTERN)
        arrival_pattern = arrival_pattern or training_pattern
        record.update(checkpoint=str(args.checkpoint), checkpoint_sha256=file_hash(args.checkpoint),
                      training_arrival_pattern=training_pattern)
    else:
        problem_name = args.problem
        identity = dict(train_arm=None, seed=None)
    arrival_pattern = arrival_pattern or DEFAULT_ARRIVAL_PATTERN
    record["arrival_pattern"] = arrival_pattern
    if problem_name != "pdtrp":
        record["problem"] = problem_name
    problem = load_problem(problem_name)
    heuristics = []
    if model is None or args.with_nearest:
        heuristics.append(nearest_neighbour)
        if problem_name in WITH_WINDOWS:
            heuristics.append(window_lookahead)

    rows = []
    save_routes = getattr(args, "save_routes", False)
    for arm in TEST_ARMS:
        data = BostonDays(pool, 2, arm, TEST_SEED, args.test_size, problem_name, arrival_pattern=arrival_pattern)
        for index in range(len(data)):
            stops, calls = data.draw(index)
            sample = data.sample(index, stops, calls)
            case = dict(**identity, test_arm=arm, sample=index, fingerprint=case_fingerprint(stops, calls, sample))
            if model is not None:
                inputs = dataset_to_input(sample, problem_name, torch.device(args.device))
                cost, _, _, tour, times = model(inputs, mode="recursive", return_pi=True, return_times=True)
                scores = route_metrics(problem_name, pool, stops, sample, tour, times, cost.item(), save_routes=save_routes)
                rows.append(dict(**case, method="ppo", **scores))
            if heuristics:
                inputs = dataset_to_input(sample, problem_name, torch.device("cpu"))
                for heuristic in heuristics:
                    tour, times = heuristic(problem, inputs)
                    cost = route_cost(problem, problem_name, inputs, tour, times).item()
                    scores = route_metrics(problem_name, pool, stops, sample, tour, times, cost, save_routes=save_routes)
                    rows.append(dict(**case, method=heuristic.__name__, **scores))
        print(f"Scored {len(data)} {arm} cases for {problem_name}.", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    args.out.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")


def route_metrics(problem, pool, stops, sample, tour, visits, objective, *, save_routes=False):
    order = tour[0].cpu().numpy()
    times = torch.as_tensor(visits).flatten().cpu().numpy()
    customers = order != 0
    if (order[0] != 0 or not np.array_equal(np.sort(order[customers]), np.arange(1, CUSTOMERS + 1))
            or len(times) != len(order) + 1 or not np.isfinite(times).all()):
        raise ValueError("Route failed customer or visit-time verification")
    legs = sample["distance_matrix"].numpy()[order, np.r_[order[1:], 0]]
    drive = legs.sum(dtype=float)
    starts = times[:-1][customers]
    nodes = order[customers]
    releases = sample["arrival_times"].numpy()[nodes]
    if (starts - legs[:-1][customers[1:]] + .002 < releases).any():
        raise ValueError("Route departed for an unrevealed request")

    lateness = np.zeros_like(starts)
    if problem in WITH_WINDOWS:
        if (starts + .002 < sample["window_starts"].numpy()[nodes]).any():
            raise ValueError("Route served a customer before its window opened")
        lateness = np.maximum(starts - sample["window_ends"].numpy()[nodes], 0)
    if not np.isclose(drive + lateness.sum(dtype=float), objective, atol=.002, rtol=1e-6):
        raise ValueError("Route failed objective verification")

    restocks = np.count_nonzero(order[1:] == 0)
    if problem in CAPACITATED:
        demands = sample["demand"].numpy()[order]
        capacity = sample["vehicle_capacity"].item()
        loads = np.split(demands, np.flatnonzero(~customers)[1:])
        if any(load.sum(dtype=float) > capacity + 1e-5 for load in loads):
            raise ValueError("Route exceeded capacity between depot visits")
    sources = stops[order]
    road_km = pool["road_distance_m"][sources, np.r_[sources[1:], 0]].sum(dtype=float) / 1000
    zones = pool["districts"][sources]
    crossings = (zones[1:] != zones[:-1]) & customers[1:] & customers[:-1]
    scores = dict(driving_minutes=objective if problem == "pdtrp" else drive, road_km=road_km,
                  return_minutes=float(times[-1]), request_delay=float(np.mean(starts - releases)),
                  district_crossings=int(np.count_nonzero(crossings)))
    if problem != "pdtrp":
        scores.update(objective=objective, lateness_minutes=lateness.sum(dtype=float),
                      late_customer_share=np.mean(lateness > .002), depot_reloads=restocks,
                      waiting_minutes=max(0., float(times[-1]) - drive - 3 * CUSTOMERS))
    if save_routes:
        scores.update(tour=json.dumps(order.tolist()), visit_times=json.dumps(times.tolist()))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("--problem", choices=VARIANTS, default="pdtrp")
    trainer.add_argument("--arm", choices=TRAIN_ARMS, required=True)
    trainer.add_argument("--seed", type=int, default=0)
    trainer.add_argument("--epochs", type=int, default=40)
    trainer.add_argument("--epoch-size", type=int, default=3200)
    trainer.add_argument("--batch-size", type=int, default=64)
    trainer.add_argument("--val-size", type=int, default=48)
    trainer.add_argument("--val-every", type=int, default=5)
    trainer.add_argument("--updates", type=int, default=4)
    trainer.add_argument("--width", type=int, default=128)
    trainer.add_argument("--resume", type=Path, help="Continue the same run from its final epoch checkpoint")
    trainer.add_argument("--out", type=Path, required=True)
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("--checkpoint", type=Path, required=True)
    evaluator.add_argument("--test-size", type=int, default=192)
    evaluator.add_argument("--out", type=Path, required=True)
    evaluator.add_argument("--with-nearest", action="store_true")
    pilot = commands.add_parser("heuristics", help="Score online heuristic baselines without a checkpoint")
    pilot.add_argument("--problem", choices=VARIANTS, required=True)
    pilot.add_argument("--test-size", type=int, default=192)
    pilot.add_argument("--out", type=Path, required=True)
    for command in (evaluator, pilot):
        command.add_argument("--save-routes", action="store_true",
                             help="Include executed node indices and visit times as JSON arrays in the CSV")
    for command in (trainer, evaluator, pilot):
        command.add_argument("--arrival-pattern", choices=ARRIVAL_PATTERNS,
                             default=None if command is evaluator else DEFAULT_ARRIVAL_PATTERN,
                             help="Boston call generator (evaluation defaults to the checkpoint's generator)")
    args = parser.parse_args()
    if (args.command == "train" and args.epochs < 1) or (args.command != "train" and args.test_size < 1):
        parser.error("The number of epochs or test routes must be positive")
    with np.load(args.pool) as arrays:
        pool = dict(arrays)
    if args.command == "train":
        train(args, pool)
    else:
        evaluate(args, pool)


if __name__ == "__main__":
    main()
