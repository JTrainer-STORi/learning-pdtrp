"""Compare the two lateness-weight fine-tunes on the shared greedy test set."""

import argparse
from pathlib import Path

from summarize_continuation import summarize_greedy


def summarize(lateness):
    continuation = lateness.parent.parent / "continuation" / "26517908"
    methods = (
        ("gamma-1", lateness, 0, "current-revealed"),
        ("gamma-2", lateness, 0, "current-revealed"),
        ("raw-100", continuation, 0, "current-revealed"),
        ("reference", continuation, 10, "rollout"),
    )
    contrasts = (("gamma-1", "gamma-2"), ("raw-100", "gamma-1"), ("raw-100", "gamma-2"),
                 ("reference", "gamma-1"), ("reference", "gamma-2"))
    summarize_greedy(lateness, methods, contrasts, dataset_seed=26413, include_tail=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lateness_directory", type=Path)
    args = parser.parse_args()
    summarize(args.lateness_directory)
