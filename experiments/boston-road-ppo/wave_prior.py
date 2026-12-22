"""Empirical district-wave futures shared by the pilot and Boston MSA planners."""

import numpy as np

from experiment import (
    BostonDays, CUSTOMERS, DISTRICT_WAVES, WAVE_CENTRES, WAVE_DAY_SHIFT,
    WAVE_DISTRICT_SHIFT, WAVE_HALF_WIDTH, WAVE_SHIFTED_DISTRICT_SHIFT, district_wave_index,
)
from road_scenarios import BostonRoadScenarios


MIDPOINTS = (WAVE_CENTRES[:-1] + WAVE_CENTRES[1:]) / 2
LAST_CALL = WAVE_CENTRES[-1] + WAVE_DAY_SHIFT + WAVE_DISTRICT_SHIFT + WAVE_HALF_WIDTH
LAST_SHIFTED_CALL = LAST_CALL + WAVE_SHIFTED_DISTRICT_SHIFT - WAVE_DISTRICT_SHIFT


class DistrictWavePrior:
    def __init__(self, pool, training_seed, train_days):
        self.pool = pool
        self.zones = pool["districts"]
        self.zone_count = len(pool["labels"])
        self.wave_index = district_wave_index(np.arange(self.zone_count))
        training = BostonDays(pool, 0, "profiled", training_seed, train_days, arrival_pattern=DISTRICT_WAVES)
        self.groups = training.groups
        clocks, totals = [], []
        for i in range(len(training)):
            nodes, calls = training.draw(i)
            clocks.append(np.sort(calls[calls > 0]))
            totals.append(np.bincount(self.zones[nodes[1:]], minlength=self.zone_count))
        self.clocks = np.asarray(clocks)
        self.totals = np.asarray(totals, dtype=np.int16)
        self.membership = np.eye(len(WAVE_CENTRES), dtype=np.int16)[self.wave_index]
        self.factory = BostonRoadScenarios(pool, None, "pdtrp", "shuffled", 0, for_ortools=False)
        self.fallback_clock_queries = 0
        self.fallback_count_queries = 0
        self.profiled_slots = 0
        self.matching_slots = 0

    def future_clocks(self, rng, observed_calls, now, count):
        """Resample a future city schedule using only the released citywide clock."""
        k = len(observed_calls)
        valid = np.flatnonzero(np.count_nonzero(self.clocks <= now, axis=1) == k)
        if not len(valid):
            self.fallback_clock_queries += 1
            eligible = self.clocks[self.clocks > now]
            shape = count, self.clocks.shape[1] - k
            if len(eligible):
                return np.sort(rng.choice(eligible, size=shape), axis=1)
            if now >= LAST_CALL:
                # A shifted test day can outlast the ordinary training support.
                if now >= LAST_SHIFTED_CALL:
                    raise ValueError("Pending calls lie outside the wave schedule")
            floor = np.nextafter(np.float32(now), np.float32(np.inf))
            end = LAST_SHIFTED_CALL if now >= LAST_CALL else LAST_CALL
            tail = end - (end - floor) * np.sqrt(rng.random(shape))
            return np.sort(tail.astype(np.float32), axis=1)
        if k and len(valid) > 256:
            distances = np.square(self.clocks[valid, :k] - observed_calls).mean(axis=1)
            valid = valid[np.argpartition(distances, 255)[:256]]
        return self.clocks[rng.choice(valid, size=count), k:]

    def scenarios(self, condition, prior, known, releases, now, count, seed):
        del condition  # The same public-information model is run in both test arms.
        pending = CUSTOMERS + 1 - len(known)
        if not pending:
            return np.empty((count, 0), dtype=int), np.empty((count, 0), dtype=np.float32)
        rng = np.random.default_rng(seed)
        observed = np.bincount(self.zones[known[1:]], minlength=self.zone_count)
        slots = self.future_clocks(rng, np.sort(releases[releases > 0]), now, count)
        layout = self.totals[np.all(self.totals >= observed, axis=1)] - observed
        if not len(layout):
            self.fallback_count_queries += 1
            layout = np.stack([np.bincount(self.zones[self.factory.future_locations(rng, observed)],
                                          minlength=self.zone_count) for _ in range(64)])
        available_by_wave = layout @ self.membership
        slot_waves = np.searchsorted(MIDPOINTS, slots)
        target = (slot_waves[..., None] == np.arange(len(WAVE_CENTRES))).sum(axis=1)
        distinct, reverse = np.unique(target, axis=0, return_inverse=True)
        choices = []
        for wave_counts in distinct:
            difference = np.abs(available_by_wave - wave_counts).sum(axis=1)
            choices.append(np.flatnonzero(difference == difference.min()))
        nodes = []
        for i, group in enumerate(reverse):
            totals = layout[rng.choice(choices[group])]
            future = np.concatenate([rng.choice(self.groups[d], totals[d], replace=False)
                                     for d in np.flatnonzero(totals)])
            future = rng.permutation(future)
            if prior == "profiled":
                future = align_with_waves(future, self.wave_index[self.zones[future]], slot_waves[i])
                self.profiled_slots += len(future)
                self.matching_slots += np.count_nonzero(self.wave_index[self.zones[future]] == slot_waves[i])
            nodes.append(future)
        return np.stack(nodes), slots


def align_with_waves(nodes, node_waves, slot_waves):
    """Maximise within-wave assignments, leaving shared slots and stops intact."""
    result = np.full_like(nodes, -1)
    used = np.zeros(len(nodes), dtype=bool)
    for wave in range(len(WAVE_CENTRES)):
        addresses = np.flatnonzero(node_waves == wave)
        slots = np.flatnonzero(slot_waves == wave)
        matched = min(len(addresses), len(slots))
        result[slots[:matched]] = nodes[addresses[:matched]]
        used[addresses[:matched]] = True
    remaining = np.flatnonzero(~used)
    result[result < 0] = nodes[remaining[np.argsort(node_waves[remaining], kind="stable")]]
    return result
