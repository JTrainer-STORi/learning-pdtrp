import csv
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "experiments/revealed-ppo")
    return importlib.import_module("summarize_ppo_msa_scenarios")


def test_scenario_study_covers_all_benchmark_cases_and_repeats_pdctrptw(report):
    cases = dict(report.study_cases())
    assert len(cases) == 432
    assert sum(case[-1] == 0 for case in cases.values()) == 288
    assert sum(case[-1] == 1 for case in cases.values()) == 72
    assert sum(case[-1] == 2 for case in cases.values()) == 72
    assert all(case[0] == "pdctrptw" for case in cases.values() if case[-1])


def test_scenario_report_pairs_samples_and_measures_the_tail(report, tmp_path):
    meta = dict.fromkeys(report.PAIR_FIELDS)
    meta.update(
        problem="pdctrptw", dod=0.8, training_seed=0, seed=1, num_samples=100,
        offset=0, device="cuda", gpu="NVIDIA L40S",
        scenario_decision_policy="plurality_of_best_ppo_completions",
    )
    for count in (10, 20):
        run = tmp_path / f"scenarios-{count}"
        run.mkdir()
        (run / "summary.json").write_text(json.dumps(dict(meta, scenarios=count)))
        scores = []
        for index in range(100):
            distance = index + 1
            lateness = 10 if count == 10 and index >= 95 else 0
            scores.append(dict(sample=index, instance_seed=index + 9, objective=distance + lateness,
                               distance=distance, lateness=lateness, runtime_seconds=count / 10))
        with (run / "samples.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=scores[0])
            writer.writeheader()
            writer.writerows(scores)

    _, metrics = report.read_pair(tmp_path, "pdctrptw", 0, "0.8", 1)
    row = report.summarize(
        ("pdctrptw", "uniform-uniform", "uniform-uniform", "0.8", "1", "All"),
        [(metrics, "checkpoint-0", "dataset")],
    )
    assert row["mean_objective_delta"] == -0.5
    assert row["k10_worst_5pct_mean_objective"] == 108
    assert row["k20_worst_5pct_mean_objective"] == 98
    assert row["k10_pct_late_routes"] == 5
    assert row["k20_wins"] == 5 and row["ties"] == 95
    assert row["runtime_ratio"] == 2

    scores[-1]["instance_seed"] = 0
    with (tmp_path / "scenarios-20/samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=scores[0])
        writer.writeheader()
        writer.writerows(scores)
    with pytest.raises(ValueError, match="Sample scenario seeds differ"):
        report.read_pair(tmp_path, "pdctrptw", 0, "0.8", 1)
