"""Compare the completed 18-task PDTRPTW credit-assignment array."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np


ARMS = ('route', 'decision', 'rollout')
TRAINING = ('uniform-uniform', 'skew-spatio-temporal-v2')
# A suffix identifies the shuffled files within the skew test directory.
TESTS = {
    'uniform-uniform': ('uniform-uniform', ''),
    'skew-spatio-temporal-v2': ('skew-spatio-temporal-v2', ''),
    'skew-spatio-temporal-v2-shuffled-calls': ('skew-spatio-temporal-v2', '.shuffled-calls'),
    'ortec-locations': ('ortec-locations', ''),
}
DODS = ('0.2', '0.5', '0.8')
SEEDS = (0, 1, 2)
SAMPLES = 100
TIE = 1e-5


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checked_settings(path, expected):
    recorded = json.loads(path.read_text())
    if any(recorded[key] != value for key, value in expected.items()):
        raise ValueError(f'Unexpected settings in {path}')
    return recorded


def checkpoint_id(path):
    """Identify the checkpoint independently of its HEC storage mount."""
    parts = Path(path).parts
    return parts[parts.index('pdtrptw-credit'):]


def collect(root):
    reference = root / 'route' / TRAINING[0] / 'seed-0' / 'args.json'
    epochs = json.loads(reference.read_text())['n_epochs']
    if type(epochs) is not int or epochs < 1:
        raise ValueError(f'Invalid epoch budget in {reference}')
    manifests = set()
    training_seeds = {}
    estimates = {}
    runs = []
    for arm, family, seed in product(ARMS, TRAINING, SEEDS):
        case = root / arm / family / f'seed-{seed}'
        checked_settings(case / 'args.json', {
            'problem': 'pdtrptw', 'ppo_credit': arm, 'seed': seed, 'training_data_seed': 91230 + seed,
            'n_epochs': epochs, 'epoch_size': 12800, 'ppo_update_epochs': 4, 'training_algorithm': 'ppo',
            'min_customers': 50, 'max_customers': 50, 'skew_version': 2 if family == TRAINING[1] else None,
            'ppo_encoding': 'revealed', 'gamma': 1, 'theta': 1,
        })
        history = read_csv(case / 'history.csv')
        if ([int(row['epoch']) for row in history] != list(range(epochs))
                or any(int(row['training_instances']) != 12800 or int(row['optimizer_updates']) != 200
                       for row in history)):
            raise ValueError(f'Incomplete training history in {case}')
        data_seeds = tuple(int(row['epoch_data_seed']) for row in history)
        if training_seeds.setdefault((family, seed), data_seeds) != data_seeds:
            raise ValueError(f'Training instances differ between arms in {case}')
        labels = sum(int(row.get('ppo_rollout_pairs') or 0) for row in history)
        if arm == 'rollout' and not labels:
            raise ValueError(f'No rollout targets recorded in {case}')
        selection = checked_settings(case / 'selection.json', {
            'rule': 'minimum_unweighted_mean_validation_objective',
            'checkpoint': f'best-validation-through-{epochs}.pth',
        })
        if not 0 <= selection['epoch'] < epochs:
            raise ValueError(f'Selected checkpoint falls outside the training budget in {case}')
        runs.append({
            'credit': arm, 'training_family': family, 'seed': seed,
            'training_epochs': epochs,
            'training_instances': sum(int(row['training_instances']) for row in history),
            'epoch_seconds': sum(float(row['epoch_seconds']) for row in history),
            'auxiliary_pairs': labels,
            'selection_epoch': selection['epoch'],
            'gpu': (case / 'gpu.csv').read_text().splitlines()[1].strip(),
        })
        manifests.add(((case / 'test-inputs.sha256').read_bytes(), (case / 'validation-inputs.sha256').read_bytes()))
        checksum = {name: digest for digest, name in map(str.split, (case / 'test-inputs.sha256').read_text().splitlines())}
        selected_checkpoint = (case / 'checkpoint.sha256').read_text().split(maxsplit=1)[1].strip()
        evaluation = {}
        for location in sorted({location for location, _ in TESTS.values()}):
            path = case / 'greedy' / location / 'manifest.json'
            manifest = checked_settings(path, {
                'problem': 'pdtrptw', 'training_seed': seed,
                'rollout_candidates': 0, 'offset': 0, 'num_samples_requested': SAMPLES, 'device': 'cpu',
                'evaluation_seed': 12346,
                'dataset_parameters': {'speed': 4, 'time_horizon': 10, 'latest_end': 2},
            })
            if checkpoint_id(manifest['checkpoint']) != checkpoint_id(selected_checkpoint):
                raise ValueError(f'Unexpected checkpoint in {path}')
            for recorded in manifest['datasets']:
                rel = Path(recorded['dataset'])
                if rel.parent.name != location or recorded['samples'] != SAMPLES:
                    raise ValueError(f'Unexpected dataset in {path}: {rel}')
                evaluation[location, rel.name] = path.parent / f'{rel.stem}.samples.csv'
        for test, dod in product(TESTS, DODS):
            location, suffix = TESTS[test]
            filename = f'pdtrptw50-dod{dod}-th10-seed26414{suffix}.txt'
            if f'{location}/{filename}' not in checksum:
                raise ValueError(f'Missing archived digest for {filename} in {case}')
            path = evaluation.pop((location, filename))
            samples = read_csv(path)
            if [int(row['sample']) for row in samples] != list(range(SAMPLES)):
                raise ValueError(f'Unmatched sample IDs in {path}')
            values = np.array([[float(row[field]) for field in
                                ('objective', 'distance_penalty', 'lateness_penalty', 'runtime_seconds')]
                               for row in samples])
            if (not np.isfinite(values).all() or (values[:, 3] <= 0).any()
                    or not np.allclose(values[:, 0], values[:, 1] + values[:, 2], atol=TIE, rtol=1e-6)):
                raise ValueError(f'Invalid route scores or times in {path}')
            estimates[arm, family, seed, test, dod] = values
        if evaluation:
            raise ValueError(f'Unexpected extra evaluation files in {case}')
    if len(manifests) != 1:
        raise ValueError('Input manifests differ across the run cells')
    return estimates, runs


def summarize(estimates):
    for family, test, dod, training_seed in product((*TRAINING, 'All'), (*TESTS, 'All'), (*DODS, 'All'),
                                                    (*SEEDS, 'All')):
        cases = [(f, seed, t, d) for f, seed, t, d in product(TRAINING, SEEDS, TESTS, DODS)
                 if family in (f, 'All') and test in (t, 'All') and dod in (d, 'All')
                 and training_seed in (seed, 'All')]
        reference = np.concatenate([estimates['route', *case][:, 0] for case in cases])
        decision = np.concatenate([estimates['decision', *case][:, 0] for case in cases])
        for arm in ARMS:
            objective, distance, late, time = np.concatenate([estimates[arm, *case] for case in cases]).T
            delta = objective - reference
            tail = (len(objective) + 19) // 20
            yield {
                'training_family': family, 'test_family': test, 'dod': dod,
                'training_seed': training_seed, 'credit': arm,
                'paired_routes': len(objective), 'mean_objective': objective.mean(),
                'mean_distance': distance.mean(), 'mean_lateness': late.mean(),
                'late_routes_pct': 100 * (late > TIE).mean(),
                'p95_objective': np.quantile(objective, .95), 'p99_objective': np.quantile(objective, .99),
                'worst_5pct_mean_objective': np.sort(objective)[-tail:].mean(),
                'mean_greedy_route_seconds': time.mean(), 'mean_difference_vs_route': delta.mean(),
                'pct_difference_vs_route': 100 * delta.mean() / reference.mean(),
                'mean_difference_vs_decision': (objective - decision).mean(),
                'wins_vs_route': (delta < -TIE).sum(), 'ties_vs_route': (abs(delta) <= TIE).sum(),
                'losses_vs_route': (delta > TIE).sum(),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('array_directory', type=Path)
    args = parser.parse_args()
    try:
        estimates, run_rows = collect(args.array_directory)
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.exit(1, f'{error}\n')
    rows = list(summarize(estimates))
    write_csv(args.array_directory / 'credit-comparison.csv', rows)
    write_csv(args.array_directory / 'credit-runs.csv', run_rows)
    print(f"Checkpoint selection through {run_rows[0]['training_epochs']} epochs")
    for row in rows:
        if all(row[key] == 'All' for key in ('training_family', 'test_family', 'dod', 'training_seed')):
            print(f"{row['credit']}: {row['mean_objective']:.3f} mean objective "
                  f"({row['pct_difference_vs_route']:+.2f}% vs route), "
                  f"{row['mean_lateness']:.3f} mean lateness, "
                  f"{row['worst_5pct_mean_objective']:.3f} worst 5% mean")


if __name__ == '__main__':
    main()
