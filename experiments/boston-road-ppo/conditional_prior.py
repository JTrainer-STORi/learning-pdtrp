"""Fit a conditional distribution of Boston district counts and call ranks."""

from math import comb

import numpy as np

from experiment import ADVANCE, CUSTOMERS, PROFILES


DYNAMIC = CUSTOMERS - ADVANCE
ACTIVE = 5
MIN_COUNT = 4
MAX_COUNT = 14
COUNT_VALUES = np.arange(MAX_COUNT + 1)
PHASE_CUTS = (-.4307273, .4307273)  # Tertiles of the generator's Gaussian day shift.
LOG_CHOOSE = np.full((MAX_COUNT + 1, MAX_COUNT + 1), -np.inf)
for n in COUNT_VALUES:
    for k in range(n + 1):
        LOG_CHOOSE[n, k] = np.log(comb(int(n), k))


def wave_profiles(pool):
    """Sharpen nonflat profiles in the half of districts with higher revisit costs."""
    travel = pool["travel_minutes"]
    groups = [np.flatnonzero((pool["districts"] == d) & (pool["splits"] == 0))
              for d in range(len(pool["labels"]))]
    gap = []
    for d, group in enumerate(groups):
        within = travel[np.ix_(group, group)]
        round_trips = []
        for other in groups[:d] + groups[d + 1:]:
            out = travel[np.ix_(group, other)]
            back = travel[np.ix_(other, group)].T
            round_trips.append(np.median(out + back))
        gap.append(np.median(round_trips) - 2 * np.median(within[~np.eye(len(group), dtype=bool)]))
    base_ranks = np.arange(len(groups)) % len(PROFILES)
    profiles = PROFILES[base_ranks].copy()
    stronger = (gap >= np.median(gap)) & (base_ranks != len(PROFILES) - 1)
    profiles[stronger] **= 2
    profiles /= profiles.sum(axis=1, keepdims=True)
    return profiles, [(str(label), float(g), bool(s)) for label, g, s in zip(pool["labels"], gap, stronger, strict=True)]


class ConditionalPrior:
    """Approximate the posterior given advance districts and the observed rank prefix."""

    def __init__(self, days):
        pool = days.pool
        self.districts = pool["districts"]
        self.groups = days.groups
        rank_counts = np.full((len(self.groups), 3, DYNAMIC), .5)
        totals = np.zeros(MAX_COUNT + 1)
        for i in range(len(days)):
            nodes, calls, jitter = days.draw_with_timing(i)
            zones = self.districts[nodes[1:]]
            counts = np.bincount(zones, minlength=len(self.groups))
            totals += np.bincount(counts[counts > 0], minlength=len(totals))
            ranked = zones[np.argsort(calls[1:], kind="stable")[ADVANCE:]]
            phases = np.searchsorted(PHASE_CUTS, jitter[ranked])
            np.add.at(rank_counts, (ranked, phases, np.arange(DYNAMIC)), 1)
        totals[MIN_COUNT:] += .5
        self.count_prior = totals / totals.sum() * (ACTIVE / len(self.groups))
        self.count_prior[0] = 1 - ACTIVE / len(self.groups)
        self.rank_cdf = np.pad((rank_counts / rank_counts.sum(axis=-1, keepdims=True)).cumsum(axis=-1),
                               ((0, 0), (0, 0), (1, 0)))
        self.rank_cdf[..., -1] = 1
        # Use six-call bins in the prefix likelihood to smooth phase inference.
        self.prefix_mass = np.diff(self.rank_cdf[..., ::6], axis=-1)
        with np.errstate(divide="ignore"):
            self.log_count_prior = np.log(self.count_prior)

    def posterior_weights(self, known, releases):
        advance = self.districts[known[releases == 0]]
        advance = advance[advance >= 0]  # The depot has district -1.
        dynamic = releases > 0
        ranked = self.districts[known[dynamic][np.argsort(releases[dynamic], kind="stable")]]
        rank = len(ranked)
        survival = 1 - self.rank_cdf[:, :, rank]
        log_phase = np.full((len(self.groups), len(COUNT_VALUES), 3), -np.inf)
        for district in range(len(self.groups)):
            a = np.count_nonzero(advance == district)
            positions = np.flatnonzero(ranked == district)
            seen = len(positions)
            possible = COUNT_VALUES >= a + seen
            totals = COUNT_VALUES[possible]
            prefix = np.log(self.prefix_mass[district][:, positions // 6]).sum(axis=1)
            log_phase[district, possible] = (
                (self.log_count_prior[totals] + LOG_CHOOSE[totals, a] + LOG_CHOOSE[totals - a, seen])[:, None]
                + prefix + (totals - a - seen)[:, None] * np.log(survival[district])
            )
        # A per-district rescale cancels in the conditional joint distribution.
        phase_weights = np.exp(log_phase - log_phase.max(axis=(1, 2), keepdims=True))
        observed = np.bincount(self.districts[known[1:]], minlength=len(self.groups))
        return phase_weights, observed, survival, rank

    def draw(self, rng, known, releases, scenarios):
        if len(known) == CUSTOMERS + 1:
            return np.empty((scenarios, 0), dtype=int)
        phase_weights, observed, survival, rank = self.posterior_weights(known, releases)
        weights = phase_weights.sum(axis=-1)
        district_count = len(self.groups)
        # Condition independent district count weights on five active districts and 50 stops.
        suffix = np.zeros((district_count + 1, ACTIVE + 1, CUSTOMERS + 1))
        suffix[-1, 0, 0] = 1
        for district in reversed(range(district_count)):
            suffix[district] = weights[district, 0] * suffix[district + 1]
            for total in range(MIN_COUNT, MAX_COUNT + 1):
                suffix[district, 1:, total:] += weights[district, total] * suffix[district + 1, :-1, :-total]
        counts = np.empty((scenarios, district_count), dtype=int)
        active = np.full(scenarios, ACTIVE)
        total = np.full(scenarios, CUSTOMERS)
        uniforms = rng.random((scenarios, district_count))
        active_cost = COUNT_VALUES > 0
        for district in range(district_count):
            remaining_active = active[:, None] - active_cost
            remaining_total = total[:, None] - COUNT_VALUES
            mass = weights[district] * suffix[district + 1, remaining_active, remaining_total]
            mass[(remaining_active < 0) | (remaining_total < 0)] = 0
            cdf = mass.cumsum(axis=1)
            selected = (cdf <= uniforms[:, district, None] * cdf[:, -1:]).sum(axis=1)
            counts[:, district] = selected
            active -= selected > 0
            total -= selected

        locations = np.empty((scenarios, DYNAMIC - rank), dtype=int)
        for i, totals in enumerate(counts):
            nodes, positions = [], []
            for district in np.flatnonzero(totals > observed):
                count = totals[district] - observed[district]
                phase = phase_weights[district, totals[district]]
                phase = rng.choice(len(phase), p=phase / phase.sum())
                query = 1 - survival[district, phase] * rng.random(count)
                latent_ranks = np.interp(query, self.rank_cdf[district, phase], np.arange(DYNAMIC + 1))
                nodes.extend(rng.choice(self.groups[district], count, replace=False))
                positions.extend(latent_ranks)
            locations[i] = np.asarray(nodes)[np.argsort(positions, kind="stable")]
        return locations
