"""Compare finished Larsen follow-up jobs on their shared route IDs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


SCENARIOS = {
    "pdtrp": ("5-A", "5-B", "5-C"),
    "pdtrptw": ("7-A-narrow", "7-A-wide", "7-B-narrow", "7-B-wide"),
    "pdctrptw": ("7-A-narrow", "7-A-wide", "7-B-narrow", "7-B-wide"),
}
MILESTONES = (10, 50, 100, 200)
SEEDS = (0, 1, 2)
SOLVER_SAMPLES = 25


def scores(path, field, count):
    if path.suffix == ".json":
        rows = json.loads(path.read_text())["samples"]
    else:
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    values = {int(row["sample"]): float(row[field]) for row in rows}
    if len(rows) != count or set(values) != set(range(count)):
        raise ValueError(f"Expected samples 0 to {count - 1} exactly once in {path}")
    return [values[index] for index in range(count)]


def policy_attempts(directory):
    completed = [flag.parent for flag in directory.glob("attempt-*/complete")]
    if len(completed) != 1:
        raise ValueError(f"Expected one completed training attempt in {directory}")
    return completed[0]


def reference_scores(cell, args, problem, count):
    online = cell / "online" / args.online
    references = {}
    methods = ["nearest_neighbour", "first_come_first_served"]
    if problem != "pdtrp":
        methods.append("earliest_deadline")
    for method in methods:
        references[method] = scores(online / method / "samples.csv", "objective", count)
    for budget in ("0.03", "0.1", "1", "5"):
        path = online / "ortools" / f"solve-{budget}s/samples.csv"
        references[f"online-{budget}s"] = scores(path, "online_objective", SOLVER_SAMPLES)
    references["oracle"] = scores(cell / "oracle" / args.oracle / "samples.csv",
                                  "static_objective", SOLVER_SAMPLES)
    references["msa-k10-1s"] = scores(cell / "msa" / args.msa / "results.solve-1s.json",
                                      "objective", SOLVER_SAMPLES)
    return references


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    for job in ("training", "online", "oracle", "msa"):
        parser.add_argument(f"--{job}", required=True, help=f"{job.capitalize()} array job ID")
    args = parser.parse_args(argv)
    comparisons = []
    paired = []
    for problem, scenarios in SCENARIOS.items():
        count = 50 if problem == "pdtrp" else 100
        for scenario in scenarios:
            model_root = args.results / "training" / args.training / problem / scenario
            checkpoints = {
                (seed, arm): policy_attempts(model_root / arm / f"seed-{seed}")
                for seed in SEEDS for arm in ("poisson", "fixed-count")
            }
            for dod in range(0, 101, 5):
                label = f"dod-{dod:03d}"
                cell = args.results / problem / scenario / label
                case = dict(problem=problem, scenario=scenario, dod_percent=dod)
                references = reference_scores(cell, args, problem, count)
                for method, values in references.items():
                    comparisons.append(dict(**case, method=method, seed="", epochs="",
                                            cohort="first-25", samples=SOLVER_SAMPLES,
                                            mean_objective=mean(values[:SOLVER_SAMPLES])))
                    if len(values) == count:
                        comparisons.append(dict(**case, method=method, seed="", epochs="",
                                                cohort="full", samples=count, mean_objective=mean(values)))
                for seed in SEEDS:
                    for epoch in MILESTONES:
                        arms = {}
                        for arm in ("poisson", "fixed-count"):
                            path = checkpoints[seed, arm] / f"epochs-{epoch}" / f"{label}.samples.csv"
                            arms[arm] = scores(path, "objective", count)
                        for cohort, size in (("first-25", SOLVER_SAMPLES), ("full", count)):
                            for arm, values in arms.items():
                                comparisons.append(dict(**case, method=arm, seed=seed, epochs=epoch,
                                                        cohort=cohort, samples=size,
                                                        mean_objective=mean(values[:size])))
                            differences = [poisson - fixed for poisson, fixed in zip(
                                arms["poisson"][:size], arms["fixed-count"][:size], strict=True,
                            )]
                            paired.append(dict(**case, seed=seed, epochs=epoch, cohort=cohort, samples=size,
                                               mean_poisson_minus_fixed=mean(differences),
                                               poisson_win_fraction=sum(value < -0.0001 for value in differences) / size))
    output = args.results / "summaries" / f"{args.training}-{args.online}-{args.oracle}-{args.msa}"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "by-dod.csv", comparisons)
    write_csv(output / "paired-training-controls.csv", paired)
    print(output)


if __name__ == "__main__":
    main()
