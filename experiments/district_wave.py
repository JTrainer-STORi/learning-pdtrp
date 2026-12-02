"""Fit first-district choices on historical routes and test them on independent days.

From the repository root run PYTHONPATH=. python experiments/district_wave.py OUTPUT.
Add --export to also write loader-compatible test sets for each problem and control.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from problems import PDTRP, PDCTRP, PDTRPTW, PDCTRPTW
from problems.district_wave import district_wave_batch
from utils.data_utils import format_dataset_row


PROBLEMS = (PDTRP, PDCTRP, PDTRPTW, PDCTRPTW)


def near_depot_request(batch):
    distance = batch["distance_matrix"][:, 0, 1:].masked_fill(batch["arrival_times"][:, 1:] != 0, torch.inf)
    return distance.argmin(1) + 1


def route(problem, batch, first_east):
    state = problem.make_state(batch)
    rows = state.ids[:, 0]
    actions = [torch.zeros_like(rows)]
    while not state.all_finished():
        feasible = ~state.get_mask()[:, 0]
        feasible[:, 0] = False
        if len(actions) == 2 and first_east is not None:
            # Only the first district choice differs between dispatchers.
            east = batch["all_nodes"][:, :, 0] > .5
            feasible &= east == first_east
            assert feasible.any(1).all()
        costs = batch["distance_matrix"][rows, state.prev_a[:, 0]].masked_fill(~feasible, torch.inf)
        action = torch.where(feasible.any(1), costs.argmin(1), 0)
        if len(actions) == 1:
            assert torch.equal(action, near_depot_request(batch))
        state = state.update(action)
        actions.append(action)
        if len(actions) > 180:
            raise RuntimeError("Unfinished route")
    tour = torch.stack(actions, 1)
    if hasattr(state, "last_action_executed"):
        executed, times = state.get_solution(None)
        tour = torch.cat((tour[:, :1], executed), 1)
        objective, parts = problem.get_costs(batch, tour, times, batch["gamma"], batch["theta"])
        return objective.numpy(), parts["lateness_penalty"].numpy(), tour, times
    objective, _ = problem.get_costs(batch, tour)
    _, times = state.get_solution(tour)
    return objective.numpy(), np.zeros(len(rows)), tour, times


def export(handle, problem, batch, tour, times):
    fields = ["all_nodes", "arrival_times", "service_times"]
    if problem in (PDTRPTW, PDCTRPTW):
        fields += ["window_starts", "window_ends"]
    if problem in (PDCTRP, PDCTRPTW):
        fields += ["demand"]
    for i, path in enumerate(tour):
        # Discard batch padding after the final customer.
        n = path.nonzero()[-1].item() + 1
        sample = {k: batch[k][i] for k in fields}
        t = times[i, :n+1].clone()
        t[-1] = times[i, -1]
        handle.write(format_dataset_row(sample, path[:n], t))


def outcomes(problem, seeds, independent, output=None):
    groups = []
    for seed in seeds:
        batch = district_wave_batch(seed, 32, independent=independent)
        cue = batch["all_nodes"][torch.arange(32), near_depot_request(batch), 1] > .5
        west, west_late, _, _ = route(problem, batch, False)
        east, east_late, _, _ = route(problem, batch, True)
        nearest, _, tour, times = route(problem, batch, None)
        if output is not None:
            export(output, problem, batch, tour, times)
        groups.append(np.column_stack((cue.numpy(), west, east, west_late, east_late, nearest)))
    return np.concatenate(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    summaries, pairs = [], []
    for problem in PROBLEMS:
        historical = outcomes(problem, range(6100, 6104), False)
        mapping = [historical[historical[:, 0] == cue, 1:3].mean(0).argmin() for cue in (0, 1)]
        blind = historical[:, 1:3].mean(0).argmin()
        for independent in (False, True):
            family = "independent" if independent else "predictive"
            path = args.output / f"{problem.NAME}-{family}.txt"
            if args.export:
                with path.open("x") as handle:
                    test = outcomes(problem, range(9200, 9216), independent, handle)
            else:
                test = outcomes(problem, range(9200, 9216), independent)
            choice = np.asarray(mapping)[test[:, 0].astype(int)]
            indices = np.arange(len(test))
            learned = test[indices, 1+choice]
            learned_late = test[indices, 3+choice]
            delta = test[:, 1+blind] - learned
            rng = np.random.default_rng(55072)
            boot = rng.choice(delta, (5000, len(delta))).mean(1)
            lo, hi = np.quantile(boot, [.025, .975])
            row = dict(problem=problem.NAME, family=family, test_days=len(test),
                       south_choice=int(mapping[0]), north_choice=int(mapping[1]), blind_east=int(blind),
                       blind=test[:, 1+blind].mean(), learned=learned.mean(), nearest=test[:, 5].mean(),
                       saving=delta.mean(), lower95=lo, upper95=hi, blind_lateness=test[:, 3+blind].mean(),
                       learned_lateness=learned_late.mean(), blind_p95=np.quantile(test[:, 1+blind], .95),
                       learned_p95=np.quantile(learned, .95))
            summaries.append(row)
            print(row, flush=True)
            for i, value in enumerate(learned):
                pairs.append(dict(problem=problem.NAME, family=family, batch_seed=9200+i//32, sample=i%32,
                                  cue_north=int(test[i, 0]), learned=value, blind=test[i, 1+blind],
                                  nearest=test[i, 5], learned_lateness=learned_late[i]))
    for name, rows in (("summary", summaries), ("paired-routes", pairs)):
        with (args.output / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
