"""Check PPO-MSA's scenario information and online simulator integration."""

import numpy as np
import pytest
import torch

from evaluate_msa_ortools import make_scenario
from evaluate_ppo_msa import evaluate_route, parse_args, scenario_costs, scenario_state, vote
from nets.dynamic_attention_model import DynamicAttentionModel
from nets.encoders.transformer_encoder import TransformerEncoder
from problems import PDCTRP, PDCTRPTW, PDTRP, PDTRPTW
from utils.data_utils import dataset_to_input


def model_for(problem):
    model = DynamicAttentionModel(
        problem, embedding_dim=16, encoder_class=TransformerEncoder, n_encode_layers=1,
        n_heads=2, normalization="layer", neighbors=-1, knn_strat="fixed",
        use_time_feature=True, use_arrival_times=True, scale_times=True,
        use_time_window_slack=problem in (PDTRPTW, PDCTRPTW),
        use_capacity_aware_lookahead=problem is PDCTRPTW,
    ).eval()
    model.set_decode_type("greedy")
    return model


def instance(problem):
    np.random.seed(7185)
    dataset = problem.make_dataset(
        min_customers=8, max_customers=8, min_dod=.5, max_dod=.5, num_samples=1, batch_size=1,
        n_subregions=1, arrival_weights=[1], arrival_skews=["uniform"],
    )
    return dataset_to_input(dataset[0], problem.NAME, torch.device("cpu"))


@pytest.mark.parametrize("problem", [PDTRP, PDCTRP, PDTRPTW, PDCTRPTW])
@torch.inference_mode()
def test_ppo_msa_executes_legal_routes(problem):
    model = model_for(problem)
    args = parse_args([
        "--problem", problem.NAME, "--dataset", "test.txt", "--checkpoint", "test.pth",
        "--output-dir", "out", "--dod", "0.5", "--scenarios", "3",
    ])
    metrics = evaluate_route(model, problem, instance(problem), torch.device("cpu"), args)
    assert metrics["scenario_count"] > 0
    assert metrics["branch_count"] >= 2 * metrics["scenario_count"]
    assert metrics["objective"] == pytest.approx(metrics["distance"] + metrics["lateness"])


@torch.inference_mode()
def test_scenario_batch_hides_actual_future_and_preserves_vehicle_state():
    problem = PDCTRPTW
    model = model_for(problem)
    actual = instance(problem)
    live = problem.make_state(actual)
    live = live.update((~live.get_mask()[0, 0]).nonzero().flatten()[:1])
    candidates = (~live.get_mask()[0, 0]).nonzero().flatten().tolist()
    assert live.used_cap.item() > 0
    assert live.not_arrived_.any()

    def prepare(execution):
        np.random.seed(43)
        scenarios = [make_scenario(problem, problem.NAME, execution, live, 9, .5, 3, 9,
                                   include_coordinates=True) for _ in range(3)]
        return scenario_state(problem, execution, live, scenarios, candidates, torch.device("cpu"))

    hidden = live.not_arrived_[0, 0]
    perturbed = {key: value.clone() for key, value in actual.items()}
    for name in ("all_nodes", "arrival_times", "window_starts", "window_ends", "demand"):
        perturbed[name][:, hidden] += 100
    perturbed["service_times"][:, 1:] += 100

    inputs, state, first, padded = prepare(actual)
    alternative, _, _, _ = prepare(perturbed)
    for key in inputs:
        torch.testing.assert_close(inputs[key], alternative[key], atol=0, rtol=0)
    torch.testing.assert_close(state.used_cap, live.used_cap.expand_as(state.used_cap))
    torch.testing.assert_close(state.cur_times, live.cur_times.expand_as(state.cur_times))
    assert not state.get_mask()[:, 0].gather(1, first[:, None]).any()
    assert scenario_costs(model, inputs, state, first, padded).isfinite().all()


def test_plurality_preserves_greedy_on_a_vote_tie():
    assert vote(torch.tensor([[1., 2., 3.], [3., 1., 2.]])).item() == 0
    assert vote(torch.tensor([[1., 2., 3.], [3., 1., 2.], [3., 1., 2.]])).item() == 1
