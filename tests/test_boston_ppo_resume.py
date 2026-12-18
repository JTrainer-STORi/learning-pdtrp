"""The Boston PPO continuation preserves the sampler and Adam update sequence."""

import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from utils import torch_load_cpu


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/boston-road-ppo/experiment.py"


def test_boston_resume_matches_uninterrupted_training(tmp_path):
    spec = importlib.util.spec_from_file_location("boston_ppo_experiment", EXPERIMENT)
    experiment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(experiment)

    rng = np.random.default_rng(52)
    n_groups = 12
    districts = np.r_[-1, np.repeat(np.arange(n_groups), 42)]
    splits = np.r_[-1, np.tile(np.repeat(np.arange(3), 14), n_groups)]
    coords = rng.uniform(size=(len(districts), 2)).astype(np.float32)
    travel = 30 * np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    pool = dict(splits=splits, districts=districts, labels=np.arange(n_groups),
                coords=coords, travel_minutes=travel)
    pool_file = tmp_path / "pool.npz"
    np.savez(pool_file, **pool)

    def train(folder, epochs, resume=None, arm="profiled"):
        experiment.train(SimpleNamespace(
            device="cpu", seed=0, arm=arm, epochs=epochs, epoch_size=4, batch_size=2,
            updates=2, val_size=2, val_every=1, width=16, out=tmp_path / folder,
            pool=pool_file, resume=resume,
        ), pool)

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train("continuous", 3)
        train("first", 1)
        starting_point, = (tmp_path / "first").glob("*/*/epoch-0.pt")
        with pytest.raises(ValueError, match="boston_arm"):
            train("wrong-arm", 1, starting_point, arm="shuffled")
        train("second", 1, starting_point)
        midpoint, = (tmp_path / "second").glob("*/*/epoch-1.pt")
        train("continued", 1, midpoint)
    finally:
        torch.set_num_threads(threads)

    continuous, = (tmp_path / "continuous").glob("*/*/epoch-2.pt")
    continued, = (tmp_path / "continued").glob("*/*/epoch-2.pt")
    expected = torch_load_cpu(str(continuous))
    actual = torch_load_cpu(str(continued))
    torch.testing.assert_close(actual["model"], expected["model"], atol=0, rtol=0)
    torch.testing.assert_close(actual["optimizer"], expected["optimizer"], atol=0, rtol=0)
    torch.testing.assert_close(actual["rng_state"], expected["rng_state"], atol=0, rtol=0)
    with continuous.with_name("history.csv").open() as stream:
        expected_epoch = list(csv.DictReader(stream))[-1]
    with continued.with_name("history.csv").open() as stream:
        actual_epoch, = csv.DictReader(stream)
    for key in ("epoch", "epoch_data_seed", "val1_objective", "val2_objective"):
        assert actual_epoch[key] == expected_epoch[key]
