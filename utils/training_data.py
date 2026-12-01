"""Generation settings shared by training, validation and rollout baselines."""

from functools import lru_cache

import numpy as np

from problems.ortec_locations import apply_ortec_training_locations, load_ortec_locations


def training_dataset_options(opts):
    options = {
        "min_total": opts.min_total, "max_total": opts.max_total,
        "min_dod": opts.min_dod, "max_dod": opts.max_dod,
        "speed": opts.speed, "time_horizon": opts.time_horizon,
        "time_horizon_per_customer": getattr(opts, "time_horizon_per_customer", None),
        "n_subregions": opts.n_subregions,
        "randomize_customer_ids": getattr(opts, "skew_version", None) == 2,
        "arrival_weights": opts.arrival_weights, "arrival_skews": opts.arrival_skews,
        "neighbors": opts.neighbors, "knn_strat": opts.knn_strat,
        "service_times_mean": opts.stmean, "service_times_var": opts.stvar,
        "min_time_window": opts.min_time_window, "max_time_window": opts.max_time_window,
        "gamma": opts.gamma, "theta": opts.theta, "latest_end": opts.latest_end,
        "reaction_time": opts.reaction_time, "vehicle_capacity": opts.vehicle_capacity,
        "min_trips_required_lb": opts.min_trips_required_lb,
        "min_trips_required_ub": opts.min_trips_required_ub,
        "use_ortec": opts.use_ortec, "dimension_scale": opts.dimension_scale,
    }
    if getattr(opts, "larsen_scenario", None):
        options["larsen_scenario"] = opts.larsen_scenario
        options["larsen_fixed_count"] = getattr(opts, "larsen_fixed_count", False)
    return options


def make_validation_datasets(problem, opts):
    """Use common held-out data without consuming the training RNG stream."""
    random_state = np.random.get_state()
    datasets = []
    try:
        np.random.seed(opts.validation_seed)
        larsen = getattr(opts, "larsen_scenario", None)
        sources = opts.val_datasets or getattr(opts, 'validation_dods', None)
        if not sources:
            sources = (None,) if larsen else (0.2, 0.5, 0.8)
        validation_weight = getattr(opts, 'validation_lateness_weight', None)
        for source in sources:
            generated = not isinstance(source, str)
            options = training_dataset_options(opts)
            if larsen:
                options["larsen_fixed_count"] = False
            if validation_weight is not None:
                options["gamma"] = validation_weight
            options.update(
                filename=None if generated else source,
                min_total=opts.max_total, max_total=opts.max_total,
                min_dod=source if generated and source is not None else opts.min_dod,
                max_dod=source if generated and source is not None else opts.max_dod,
                batch_size=opts.val_batch_size, num_samples=opts.val_size,
            )
            datasets.append(problem.make_dataset(**options))
    finally:
        np.random.set_state(random_state)
    return datasets


def training_epoch_seed(opts, epoch):
    """Keep epoch samples independent of model-dependent baseline updates."""
    seed = getattr(opts, "training_data_seed", None)
    if seed is None:
        return None
    return int(np.random.SeedSequence([seed, epoch]).generate_state(1)[0])


@lru_cache(maxsize=4)
def _ortec_training_pools(sources, dimension_scale):
    return tuple(load_ortec_locations(source, dimension_scale)["coords"] for source in sources)


def make_training_dataset(problem, opts, epoch):
    options = dict(batch_size=opts.batch_size, num_samples=opts.epoch_size,
                   **training_dataset_options(opts))
    seed = training_epoch_seed(opts, epoch)
    if seed is None:
        dataset = problem.make_dataset(**options)
    else:
        random_state = np.random.get_state()
        try:
            np.random.seed(seed)
            dataset = problem.make_dataset(**options)
        finally:
            np.random.set_state(random_state)
    sources = getattr(opts, 'ortec_training_locations', None)
    if sources:
        pools = _ortec_training_pools(tuple(sources), opts.dimension_scale)
        geography_seed = seed if seed is not None else np.random.randint(0, 2**32, dtype=np.uint32)
        apply_ortec_training_locations(dataset, pools, geography_seed)
    return dataset
