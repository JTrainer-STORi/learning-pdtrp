"""Compare direct large-instance training and 50-customer transfer on the same routes."""

import argparse
import json
from pathlib import Path

from compare_raw import comparison
from summarize import metrics, read_cell, write_csv


def compare(case, customers, samples):
    records = []
    for line in (case / "evaluation-inputs.sha256").read_text().splitlines():
        _, filename = line.split(maxsplit=1)
        dataset = Path(filename)
        family, stem = dataset.parent.name, dataset.stem
        route_metrics, objectives, settings = {}, {}, {}
        for size in (50, customers):
            folder = case / "greedy" / f"train-{size}" / family
            manifest = json.loads((folder / "manifest.json").read_text())
            settings[size] = {key: manifest[key] for key in (
                "problem", "training_seed", "evaluation_seed", "device", "dataset_parameters",
                "service_times_mean", "service_times_var", "rollout_wait_penalty",
            )}
            routes, timings = read_cell(folder, stem, 0, samples, manifest)
            route_metrics[size] = metrics(routes, timings)
            objectives[size] = routes["objective"]
        if settings[50] != settings[customers]:
            raise ValueError(f"Unmatched evaluation settings for {dataset}")

        delta = comparison(objectives[customers], objectives[50])
        record = dict(dataset=str(dataset), problem=settings[50]["problem"],
                      seed=settings[50]["training_seed"], customers=customers,
                      routes=delta["routes"], objective_change=delta["mean_change"],
                      objective_change_pct=delta["pct_change"],
                      wins=delta["wins"], ties=delta["ties"], losses=delta["losses"])
        for size, values in route_metrics.items():
            record.update({f"train{size}_{key}": value for key, value in values.items() if key != "routes"})
        records.append(record)
    write_csv(case / "paired.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("customers", type=int, choices=(100, 200))
    parser.add_argument("samples", type=int)
    args = parser.parse_args()
    compare(args.case, args.customers, args.samples)
