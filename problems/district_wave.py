"""Synthetic 50-customer benchmark with a learnable morning-to-later district pattern."""

import numpy as np
import torch


def district_wave_batch(seed, count, *, independent=False):
    """Return a batched simulator input shared by the four routing variants.

    A near-depot advance customer's north/south location predicts the east/west
    district of a later release. An independent reflection gives a paired null
    with the same distances, release times, demands and windows. Customer IDs
    are randomly permuted after generation. Times are in minutes.
    """
    rng = np.random.default_rng(seed)
    coords = np.empty((count, 51, 2))
    coords[:, 0] = .5
    north = rng.integers(2, size=count).astype(bool)
    east = north ^ (rng.random(count) < .1)
    coords[:, 1, 0] = .5
    coords[:, 1, 1] = .5 + np.where(north, .04, -.04)
    offsets = rng.uniform(-.018, .018, (count, 49, 2))
    centers = np.full((count, 49, 2), .5)
    centers[:, :5, 0] = .10
    centers[:, 5:10, 0] = .90
    centers[:, 10:, 0] = np.where(east, .90, .10)[:, None]
    coords[:, 2:] = centers + offsets
    # A binary grid makes reflected pairwise distances identical in float32,
    # including nearest-neighbour ties.
    coords = np.rint(coords * 1024) / 1024
    mirror = rng.integers(2, size=count).astype(bool)
    if independent:
        coords[mirror, :, 1] = 1 - coords[mirror, :, 1]

    calls = np.zeros((count, 51))
    calls[:, 12:] = rng.uniform(25, 30, (count, 39))
    service = rng.uniform(2.3, 2.7, (count, 51))
    service[:, 0] = 0
    demands = rng.uniform(.038, .052, (count, 51))
    demands[:, 0] = 0
    opens = calls + np.linalg.norm(coords - .5, axis=-1) / (4 / 60)
    closes = opens + rng.uniform(95, 145, (count, 51))
    closes[:, 0] = 420

    order = np.column_stack((np.zeros(count, dtype=int), 1 + rng.random((count, 50)).argsort(axis=1)))
    rows = np.arange(count)[:, None]
    fields = dict(arrival_times=calls, service_times=service, demand=demands,
                  window_starts=opens, window_ends=closes)
    batch = {k: torch.tensor(np.round(v[rows, order], 3), dtype=torch.float32) for k, v in fields.items()}
    batch["all_nodes"] = torch.tensor(coords[rows, order], dtype=torch.float32)
    for key, value in dict(speed=4/60, time_horizon=300, latest_end=120, vehicle_capacity=1,
                           gamma=1, theta=1, service_times_mean=2.5).items():
        batch[key] = torch.full((count, 1), value, dtype=torch.float32)
    batch["distance_matrix"] = torch.cdist(batch["all_nodes"], batch["all_nodes"],
                                           compute_mode="donot_use_mm_for_euclid_dist")
    batch["graph"] = torch.zeros(count, 51, 51, dtype=torch.bool)
    return batch
