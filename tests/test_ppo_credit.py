import csv
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import torch

from nets.dynamic_attention_model import DynamicAttentionModel
from nets.encoders.transformer_encoder import TransformerEncoder
from options import get_options
from problems import PDTRPTW
from run import run_rl
from tests.test_time_window_slack import inputs
from utils import load_model
from utils.ppo_credit import DecisionCosts, paired_cost_gap


def test_credit_report_checks_checkpoint_across_hec_mount_aliases():
    repo = Path(__file__).resolve().parents[1]
    report = run_path(str(repo / 'experiments/revealed-ppo/summarize_pdtrptw_credit.py'))
    checkpoint_id = report['checkpoint_id']
    suffix = 'artifacts/revealed-ppo/pdtrptw-credit/42/route/uniform-uniform/seed-0/models/run/best.pth'
    manifest = '/mmfs1/storage/users/example/learning-pdtrp/' + suffix
    checksum = '/storage/hpc/02/example/learning-pdtrp/' + suffix
    assert checkpoint_id(manifest) == checkpoint_id(checksum)
    assert checkpoint_id(manifest) != checkpoint_id(checksum.replace('/seed-0/', '/seed-1/'))
    assert checkpoint_id(manifest) != checkpoint_id(checksum.replace('/42/', '/43/'))


def actor():
    model = DynamicAttentionModel(
        PDTRPTW, 16, TransformerEncoder, 1, n_heads=2, use_time_feature=True, scale_times=True,
        normalization='layer', use_time_window_slack=True, use_action_lookahead=True,
    )
    model.set_decode_type('greedy')
    return model


def test_decision_costs_equal_route_cost_with_wait_interruption_and_padding():
    data = inputs(PDTRPTW, batch_size=2)
    data['gamma'] = torch.tensor([[2.], [3.]])
    data['theta'] = torch.tensor([[.5], [1.5]])
    observer = DecisionCosts(data)
    with torch.no_grad():
        cost, _, trace = actor()(data, mode='revealed', record_decisions=True, decision_observer=observer)
    features, remaining = observer.targets()
    increments = torch.stack(observer.costs, dim=1)
    torch.testing.assert_close(remaining[:, 0], cost)
    assert torch.isfinite(features).all()
    assert not trace.active[0, -1] and trace.active[1, -1]
    assert trace.current_node[1, :2].tolist() == [0, 0]
    assert increments[1, 0] == 0 and increments[0, -1] == 0
    torch.testing.assert_close(remaining[1, 0], remaining[1, 1])
    assert (remaining[:, 1:] <= remaining[:, :-1]).all()


def test_paired_costs_hide_future_geometry_windows_and_service_draws():
    data = inputs(PDTRPTW)
    model = actor().eval()
    data['time_horizon'][:] = 240.
    data['latest_end'][:] = 120.
    data['arrival_times'][0, 2] = 200.
    data['window_starts'][0, 2] = 220.
    data['window_ends'][0, 2] = 290.
    data['arrival_times'][0, 3] = 0.
    state = PDTRPTW.make_state(data)
    visible = ~state.not_arrived_[0, 0]
    assert not visible[2]
    mask = state.get_mask()[0, 0]
    candidates = (~mask).nonzero().flatten()[:2]
    assert candidates.numel() == 2
    modified = {key: value.clone() for key, value in data.items()}
    modified['all_nodes'][:, 2] = 99.
    modified['distance_matrix'][:, 2] = 99.
    modified['distance_matrix'][:, :, 2] = 99.
    for key in ('arrival_times', 'window_starts', 'window_ends'):
        modified[key][:, 2] = 999.
    modified['service_times'][:] = 999.
    with torch.no_grad():
        results = []
        saved = np.random.get_state()
        try:
            for instance, first in ((data, candidates), (modified, candidates), (data, candidates.flip(0))):
                np.random.seed(412)
                results.append(paired_cost_gap(
                    model, instance, visible, mask, state.prev_a[0, 0], state.cur_times[0, 0], first, False,
                ))
        finally:
            np.random.set_state(saved)
    torch.testing.assert_close(results[0], results[1])
    torch.testing.assert_close(results[0], -results[2])


@pytest.mark.parametrize('credit', ['decision', 'rollout'])
def test_credit_arm_trains_and_saves_greedy_checkpoint(tmp_path, credit):
    arguments = [
        '--problem', 'pdtrptw', '--encoder', 'transformer', '--normalization', 'layer',
        '--use_time_feature', '--scale_times', '--use-time-window-slack', '--use-action-lookahead',
        '--training-algorithm', 'ppo', '--ppo-encoding', 'revealed', '--baseline', 'current-revealed',
        '--ppo-credit', credit, '--ppo-update-epochs', '2', '--ppo-rollout-batches', '2',
        '--min-customers', '5', '--max-customers', '5', '--time-horizon', '2',
        '--n_epochs', '1', '--epoch_size', '4', '--batch_size', '2',
        '--rollout_size', '2', '--rollout_batch_size', '2', '--val_size', '2', '--val_batch_size', '1',
        '--embedding_dim', '16', '--n_encode_layers', '1', '--n_heads', '2',
        '--no_cuda', '--no_wandb', '--no_tensorboard', '--no_progress_bar', '--save-best-validation',
        '--output_dir', str(tmp_path),
    ] + (['--skew-spatio-temporal-v2'] if credit == 'rollout' else [])
    opts = get_options(arguments)
    run_rl(opts)
    save_dir = Path(opts.save_dir)
    with (save_dir / 'history.csv').open() as handle:
        metrics, = list(csv.DictReader(handle))
    assert int(metrics['optimizer_updates']) == 4
    assert float(metrics['ppo_first_replay_max_abs_error']) < 2e-5
    assert float(metrics['ppo_remaining_cost_loss']) > 0
    if credit == 'rollout':
        assert int(metrics['ppo_rollout_pairs']) == 4
        assert float(metrics['ppo_rollout_pair_loss']) > 0
    model, saved = load_model(str(save_dir / 'best-validation.pth'))
    assert saved['ppo_credit'] == credit
    model.set_decode_type('greedy')
    with torch.no_grad():
        cost, _, _ = model(inputs(PDTRPTW), mode='recursive')
    assert torch.isfinite(cost).all()
    resumed = get_options(arguments + ['--run_name', 'resumed', '--resume', str(save_dir / 'epoch-0.pt')])
    assert resumed.ppo_credit == credit
    run_rl(resumed)
    assert (Path(resumed.save_dir) / 'epoch-1.pt').is_file()
