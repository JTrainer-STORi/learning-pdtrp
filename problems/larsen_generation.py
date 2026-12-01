"""Poisson request generation for Larsen's Chapters 5 and 7."""

from functools import lru_cache
from math import lgamma

import numpy as np

from problems.time_windows import TIME_WINDOW_SCENARIOS, generate_time_windows
from problems.utils import generate_scaled_demands, nearest_neighbor_graph, sample_lognorm


SCENARIOS = {"A": 20, "B": 30, "C": 40}
DYNAMISM_LEVELS = tuple(range(0, 101, 5))
# With an expected count of 30, the exact 5% cell needs a realized total
# divisible by 20. A 20- or 40-customer day is rare at that nominal rate.
DEFAULT_CANDIDATE_LIMIT = 25_000_000
# Figure 7.2, indexed by y (south to north), then x (west to east).
CHAPTER7_WEIGHTS = {
    "A": (1, 2, 1, 2, 4, 2, 1, 2, 1),
    "B": (5, 1, 1, 3, 6, 10, 1, 15, 12),
}
CHAPTER7_SCENARIOS = tuple(
    f"{region}-{width}" for region in CHAPTER7_WEIGHTS for width in ("narrow", "wide")
)
TRAINING_SCENARIOS = tuple(f"5-{name}" for name in SCENARIOS) + tuple(
    f"7-{name}" for name in CHAPTER7_SCENARIOS
)


def scenario_parameters(scenario):
    chapter, name = scenario.split("-", 1)
    if chapter == "5":
        return SCENARIOS[name], None, None
    region, width = name.split("-")
    return 40, CHAPTER7_WEIGHTS[region], width


def draw_counts(expected, candidates, rng):
    advance = int(rng.choice(candidates))
    return advance, int(rng.poisson(expected - advance))


@lru_cache(maxsize=1024)
def advance_probabilities(expected, candidates, total):
    """Return the conditional advance-count law given a realized total."""
    log_weights = np.full(len(candidates), -np.inf)
    for index, advance in enumerate(candidates):
        dynamic, rate = total - advance, expected - advance
        if dynamic == 0 and rate == 0:
            log_weights[index] = 0.0
        elif dynamic >= 0 and rate > 0:
            log_weights[index] = dynamic * np.log(rate) - rate - lgamma(dynamic + 1)
    weights = np.exp(log_weights - log_weights.max())
    return weights / weights.sum()


def draw_batch_counts(expected, candidates, batch_size, rng):
    advance, dynamic = draw_counts(expected, candidates, rng)
    while advance + dynamic == 0:
        advance, dynamic = draw_counts(expected, candidates, rng)
    total = advance + dynamic
    if batch_size == 1:
        return np.array([advance]), total
    # Share only the total. Each route has the original nonempty Poisson
    # candidate marginal; its advance/dynamic split is sampled independently.
    probabilities = advance_probabilities(expected, candidates, total)
    return rng.choice(candidates, size=batch_size, p=probabilities), total


def request_features(advance, dynamic, rng, *, weights=None, horizon=480.0,
                     scale=1.0, service_mean=3.0, service_std=np.sqrt(5.0)):
    total = advance + dynamic
    coords = rng.uniform(0.0, 1.0, size=(total, 2))
    service = sample_lognorm(service_mean, service_std, total, rng=rng)
    calls = np.concatenate((np.zeros(advance), horizon * (1.0 - rng.random(dynamic))))
    if weights is not None:
        edges = np.cumsum(weights) / sum(weights)
        regions = np.searchsorted(edges, rng.random(dynamic), side="right")
        cells = np.column_stack((regions % 3, regions // 3))
        coords[advance:] = (coords[advance:] + cells) / 3.0
    return coords * scale, calls, service


def populate_training_dataset(dataset, scenario, batch_size, num_samples, fixed_count=False):
    """Populate dense Larsen batches, optionally fixing the daily total."""
    expected, weights, width = scenario_parameters(scenario)
    candidates = tuple(
        advance for advance in range(expected + 1)
        if dataset.min_dod - 1e-12 <= (expected - advance) / expected <= dataset.max_dod + 1e-12
    )
    if not candidates:
        raise ValueError("The nominal DoD range must include a multiple of 1 / expected_customers")
    depot = np.full(2, dataset.dimension_scale / 2)
    for _ in range(num_samples // batch_size):
        if fixed_count:
            advance_counts, total = np.random.choice(candidates, size=batch_size), expected
        else:
            advance_counts, total = draw_batch_counts(expected, candidates, batch_size, np.random)
        for advance in advance_counts:
            coords, calls, service = request_features(
                advance, total - advance, np.random, weights=weights,
                horizon=dataset.time_horizon, scale=dataset.dimension_scale,
                service_mean=dataset.service_times_mean, service_std=dataset.service_times_std,
            )
            order = np.random.permutation(total)
            coords, calls, service = coords[order], calls[order], service[order]
            if width is not None:
                depot_travel = np.linalg.norm(coords - depot, axis=1) / dataset.speed
                starts, ends = generate_time_windows(
                    calls, depot_travel, dataset.min_time_window, dataset.max_time_window,
                    dataset.time_horizon + dataset.latest_end,
                )
                dataset.window_starts.append(np.r_[0.0, starts])
                dataset.window_ends.append(np.r_[0.0, ends])
            dataset.all_nodes.append(np.vstack((depot, coords)))
            dataset.arrival_times.append(np.r_[0.0, calls])
            dataset.service_times.append(np.r_[0.0, service])
        if hasattr(dataset, "demands"):
            demands = generate_scaled_demands(
                batch_size, total, dataset.vehicle_capacity,
                dataset.min_trips_required_lb, dataset.min_trips_required_ub,
            )
            dataset.demands.extend(np.r_[0.0, demand] for demand in demands)


def dynamism_level(advance, dynamic):
    """Return an exact multiple of 5 percent, or None; exclude empty instances."""
    total = advance + dynamic
    if total == 0 or (20 * dynamic) % total:
        return None
    return 100 * dynamic // total


def sample_instance(advance, dynamic, rng, scenario=None):
    """Generate normalized PDTRP data; customer counts exclude the depot.

    The unit square represents the stated 10-km square, so speed 4 units/hour
    corresponds to 40 km/hour. Dynamic times are continuous uniform on (0,T],
    with no one-minute offset or rounding to zero.
    """
    _, weights, width = scenario_parameters(scenario) if scenario else (None, None, None)
    coords, calls, service = request_features(advance, dynamic, rng, weights=weights)
    order = np.argsort(calls, kind="stable")
    coords = np.concatenate(([[0.5, 0.5]], coords[order]))
    graph, distances = nearest_neighbor_graph(coords, -1, "fixed")
    sample = {
        "all_nodes": coords,
        "arrival_times": np.concatenate(([0.0], calls[order])),
        "service_times": np.concatenate(([0.0], service[order])),
        "graph": ~graph.astype(bool),
        "distance_matrix": distances,
        "speed": np.array([4.0 / 60.0]),
        "time_horizon": np.array([480.0]),
        "latest_end": np.array([120.0]),
        "service_times_mean": np.array([3.0]),
        "service_times_std": np.array([np.sqrt(5.0)]),
    }
    if width is not None:
        minimum, maximum = TIME_WINDOW_SCENARIOS[width]
        starts, ends = generate_time_windows(
            calls[order], distances[0, 1:] / sample["speed"][0],
            minimum, maximum, 600.0, rng=rng,
        )
        sample.update(window_starts=np.r_[0.0, starts], window_ends=np.r_[0.0, ends],
                      theta=np.array([1.0]), gamma=np.array([1.0]))
    return sample


def generate_balanced_instances(expected_customers, instances_per_dod=50, seed=20,
                               max_candidates=DEFAULT_CANDIDATE_LIMIT, scenario=None):
    """Draw candidates until each exact dynamism group reaches its quota.

    Given advance count a, dynamic count is Poisson(expected_customers - a).
    Uniform sorted call times conditional on that count implement a homogeneous
    Poisson process. Quota rejection conditions the resulting dataset.
    Independent per-candidate feature seeds keep counts independent of feature
    generation and preserve each group's prefix when quotas are increased.
    """
    if expected_customers < 1 or int(expected_customers) != expected_customers:
        raise ValueError("expected_customers must be a positive integer")
    if instances_per_dod < 1 or max_candidates < 1:
        raise ValueError("quota and candidate limit must be positive")
    counts_rng = np.random.default_rng(seed)
    groups = {level: [] for level in DYNAMISM_LEVELS}
    rejected = {"empty": 0, "off_grid": 0, "quota_full": 0}
    for attempt in range(1, max_candidates + 1):
        advance = int(counts_rng.integers(0, expected_customers + 1))
        dynamic = int(counts_rng.poisson(expected_customers - advance))
        level = dynamism_level(advance, dynamic)
        if advance + dynamic == 0:
            rejected["empty"] += 1
        elif level is None:
            rejected["off_grid"] += 1
        elif len(groups[level]) == instances_per_dod:
            rejected["quota_full"] += 1
        else:
            feature_rng = np.random.default_rng(np.random.SeedSequence([seed, attempt, 1]))
            groups[level].append({
                "candidate_index": attempt, "advance_customers": advance,
                "dynamic_customers": dynamic, "customers": advance + dynamic,
                "dod_percent": level,
                "arrival_rate_per_hour": (expected_customers - advance) / 8.0,
                "sample": sample_instance(advance, dynamic, feature_rng, scenario),
            })
            if all(len(group) == instances_per_dod for group in groups.values()):
                return groups, {"candidates": attempt, "rejected": rejected}
    missing = {level: instances_per_dod - len(group) for level, group in groups.items()
               if len(group) < instances_per_dod}
    raise RuntimeError(f"Candidate limit reached before quotas were filled: {missing}")
