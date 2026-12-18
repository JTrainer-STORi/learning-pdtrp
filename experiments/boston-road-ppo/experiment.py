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

from evaluate_model_free import nearest_neighbour
from options import get_options
from problems import PDTRP
from run import run_rl
from train import set_decode_type
from utils import load_model, torch_load_cpu
from utils.data_utils import dataset_to_input
from utils.training_data import training_epoch_seed


POOL = Path("artifacts/road-networks/boston/ppo/boston-road-pool.npz")
TRAIN_ARMS = ("profiled", "shuffled")
TEST_ARMS = (*TRAIN_ARMS, "shifted")
HORIZON = 300
CUSTOMERS = 50
ADVANCE = 14
PROFILES = np.array([
    [.51, .29, .11, .06, .03],
    [.07, .19, .48, .19, .07],
    [.03, .06, .11, .29, .51],
    [.20, .20, .20, .20, .20],
])
VAL_SEED = 819572
TEST_SEED = 819573


class BostonDays(Dataset):
    def __init__(self, pool, split, arm, seed, size):
        self.pool = pool
        self.split = split
        self.arm = arm
        self.seed = seed
        self.size = size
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
        n = len(dynamic)
        slots = np.sort(rng.uniform(.01, HORIZON, n).astype(np.float32))
        profiles = self.pool["districts"][order[dynamic]] % len(PROFILES)
        rules = .85 * PROFILES[profiles] + .15 / 5
        hours = (rng.random((n, 1)) > rules.cumsum(axis=1)[:, :-1]).sum(axis=1)
        jitter = rng.normal(size=len(self.groups))
        peak_noise = 38 if self.arm == "shifted" else 9
        latent = (hours + rng.random(n)) * 60 + peak_noise * jitter[self.pool["districts"][order[dynamic]]]
        ranked = dynamic[np.argsort(latent)]
        if self.arm == "shuffled":
            ranked = rng.permutation(dynamic)
        releases = np.zeros(CUSTOMERS + 1, dtype=np.float32)
        releases[ranked] = slots
        return order, releases

    def __getitem__(self, index):
        order, releases = self.draw(index)
        service = torch.full((CUSTOMERS + 1,), 3.)
        service[0] = 0.
        return dict(
            all_nodes=torch.from_numpy(self.pool["coords"][order]),
            arrival_times=torch.from_numpy(releases),
            service_times=service,
            distance_matrix=torch.from_numpy(self.pool["travel_minutes"][np.ix_(order, order)]),
            graph=torch.eye(CUSTOMERS + 1, dtype=torch.bool),
            speed=torch.tensor([1.]),
            time_horizon=torch.tensor([float(HORIZON)]),
            latest_end=torch.tensor([120.]),
        )


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train(args, pool):
    options = [
        "--problem", "pdtrp", "--encoder", "transformer", "--normalization", "layer",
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
    if args.device == "cpu":
        options.append("--no_cuda")
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if args.resume is not None:
        options.extend(("--resume", str(args.resume)))
    opts = get_options(options)
    opts.boston_arm = args.arm
    opts.boston_pool_sha256 = file_hash(args.pool)
    opts.validation_seed = VAL_SEED
    if args.resume is not None:
        check_resume(args.resume, opts)

    def training_data(problem, opts, epoch):
        return BostonDays(pool, 0, args.arm, training_epoch_seed(opts, epoch), opts.epoch_size)

    def validation_data(problem, opts):
        return [BostonDays(pool, 1, arm, VAL_SEED, opts.val_size) for arm in TRAIN_ARMS]

    run_rl(opts, training_dataset_factory=training_data, validation_dataset_factory=validation_data,
           replay_validation_on_resume=args.resume is not None)


def check_resume(checkpoint, opts):
    epoch = re.fullmatch(r"epoch-(\d+)\.pt", checkpoint.name)
    if epoch is None:
        raise ValueError("Resume from an epoch-N.pt checkpoint containing the optimizer and RNG state")
    previous = json.loads(checkpoint.with_name("args.json").read_text())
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


@torch.inference_mode()
def evaluate(args, pool):
    device = torch.device(args.device)
    model, config = load_model(str(args.checkpoint))
    if config["boston_pool_sha256"] != file_hash(args.pool):
        raise ValueError("Checkpoint was trained on a different road matrix")
    model.to(device)
    set_decode_type(model, "greedy")
    rows = []
    for arm in TEST_ARMS:
        data = BostonDays(pool, 2, arm, TEST_SEED, args.test_size)
        for index in range(len(data)):
            stops, calls = data.draw(index)
            fingerprint = hashlib.sha256(stops.tobytes() + calls.tobytes()).hexdigest()
            inputs = dataset_to_input(data[index], "pdtrp", device)
            cost, _, _, tour, times = model(inputs, mode="recursive", return_pi=True, return_times=True)
            routes = [("ppo", inputs, tour, times, cost.item())]
            if args.with_nearest:
                nn_inputs = dataset_to_input(data[index], "pdtrp", torch.device("cpu"))
                nn_tour, nn_times = nearest_neighbour(PDTRP, nn_inputs)
                nn_cost = PDTRP.get_costs(nn_inputs, nn_tour)[0].item()
                routes.append(("nearest_neighbour", nn_inputs, nn_tour, nn_times, nn_cost))
            for method, actual, route, visits, drive in routes:
                order = route[0].cpu().numpy()
                service_starts = torch.as_tensor(visits).flatten().cpu().numpy()[1:-1]
                releases = calls[order[1:]]
                legs = actual["distance_matrix"][0].cpu().numpy()[order, np.r_[order[1:], 0]]
                if (order[0] != 0 or sorted(order[1:]) != list(range(1, CUSTOMERS + 1))
                        or (service_starts - legs[:-1] + .002 < releases).any()
                        or abs(legs.sum(dtype=float) - drive) > .002):
                    raise ValueError("Route failed stop, request revelation or objective verification")
                sources = stops[order]
                road_km = pool["road_distance_m"][sources, np.r_[sources[1:], 0]].sum(dtype=float) / 1000
                zones = pool["districts"][sources[1:]]
                rows.append(dict(train_arm=config["boston_arm"], seed=config["seed"], test_arm=arm,
                                 sample=index, fingerprint=fingerprint, method=method,
                                 driving_minutes=drive, road_km=road_km,
                                 return_minutes=torch.as_tensor(visits).flatten()[-1].item(),
                                 request_delay=float(np.mean(service_starts - releases)),
                                 district_crossings=int(np.count_nonzero(np.diff(zones)))))
        print(f"Scored {len(data)} {arm} routes for {config['boston_arm']} seed {config['seed']}.", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    record = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=file_hash(args.checkpoint),
                  pool_sha256=file_hash(args.pool), sample_seed=TEST_SEED, test_size=args.test_size)
    args.out.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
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
    args = parser.parse_args()
    if (args.command == "train" and args.epochs < 1) or (args.command == "evaluate" and args.test_size < 1):
        parser.error("The number of epochs or test routes must be positive")
    with np.load(args.pool) as arrays:
        pool = dict(arrays)
    {"train": train, "evaluate": evaluate}[args.command](args, pool)


if __name__ == "__main__":
    main()
