"""Compare training geographies at each budget on the matched greedy test cells."""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize import DODS, load_manifest, metrics, read_cell, write_csv


PROBLEMS = ("pdtrp", "pdctrp", "pdtrptw", "pdctrptw")
UNIFORM = "uniform-uniform"
SKEW = "skew-spatio-temporal-v2"
ORTEC = "ortec-locations"
TEST_FAMILIES = {
    UNIFORM: (UNIFORM, ""),
    SKEW: (SKEW, ""),
    f"{SKEW}-shuffled-calls": (SKEW, ".shuffled-calls"),
    ORTEC: (ORTEC, ""),
}
BUDGETS = (100, 140, 200)
SAMPLES = 100


def collect(case, problem, seed, budget):
    out = case / f"epochs-{budget}"
    selection = json.loads((out / "selection.json").read_text())
    if not 0 <= selection["epoch"] < budget:
        raise ValueError(f"Checkpoint outside the training budget in {out}")
    _, checkpoint = (out / "checkpoint.sha256").read_text().strip().split(maxsplit=1)
    costs, rows = {}, []
    for family, (directory, suffix) in TEST_FAMILIES.items():
        folder = out / directory
        manifest = load_manifest(folder, seed, 0, SAMPLES, checkpoint, problem=problem)
        if (manifest.get("training_baseline") != "current-revealed"
                or manifest.get("tanh_clipping") != 0 or manifest.get("device") != "cpu"):
            raise ValueError(f"Unexpected evaluation settings in {folder}")

        cells = {}
        for dod in DODS:
            stem = f"{problem}50-dod{dod}-th10-seed26414{suffix}"
            cells[dod] = read_cell(folder, stem, 0, SAMPLES, manifest)
        cells["all"] = tuple(np.concatenate(parts) for parts in zip(*cells.values()))
        for dod, (routes, timing) in cells.items():
            costs[family, dod] = routes["objective"]
            rows.append(dict(selected_epoch=selection["epoch"], test_family=family, dod=dod,
                             **metrics(routes, timing), p99_cost=np.quantile(routes["objective"], .99)))
    return costs, rows


def summarize(root, ortec_root=None):
    arrays = {UNIFORM: root, SKEW: root}
    contrasts = [(UNIFORM, SKEW)]
    if ortec_root is not None:
        arrays[ORTEC] = ortec_root
        contrasts.extend(((UNIFORM, ORTEC), (SKEW, ORTEC)))
    records, paired = [], []
    for problem in PROBLEMS:
        anchor = root / problem / UNIFORM / "seed-0"
        hashes = {name: (anchor / name).read_bytes()
                  for name in ("validation-inputs.sha256", "evaluation-inputs.sha256")}
        for seed in (0, 1, 2):
            cases = {family: array / problem / family / f"seed-{seed}" for family, array in arrays.items()}
            for case in cases.values():
                if any((case / name).read_bytes() != digest for name, digest in hashes.items()):
                    raise ValueError(f"Unmatched test or validation data in {case}")
            for budget in BUDGETS:
                group = dict(problem=problem, seed=seed, budget=budget)
                costs = {}
                for family, case in cases.items():
                    costs[family], rows = collect(case, problem, seed, budget)
                    records.extend(dict(**group, training_family=family, **row) for row in rows)
                for control, candidate in contrasts:
                    for (family, dod), ref in costs[control].items():
                        diff = costs[candidate][family, dod] - ref
                        pair = dict(**group, test_family=family, dod=dod, routes=len(diff),
                                    mean_change=diff.mean(), pct_change=100 * diff.mean() / ref.mean(),
                                    wins=int((diff < -1e-5).sum()), ties=int((abs(diff) <= 1e-5).sum()),
                                    losses=int((diff > 1e-5).sum()))
                        if ortec_root is not None:
                            pair.update(control_training_family=control, candidate_training_family=candidate)
                        paired.append(pair)
    output = root if ortec_root is None else ortec_root
    write_csv(output / "metrics.csv", records)
    write_csv(output / "paired.csv", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("array_directory", type=Path)
    parser.add_argument("--ortec-array", type=Path, help="Include the separate ORTEC-trained array")
    args = parser.parse_args()
    summarize(args.array_directory, args.ortec_array)
