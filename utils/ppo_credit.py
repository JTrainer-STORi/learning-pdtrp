"""Per-decision costs and sampled first-action comparisons for PDTRPTW."""

from types import SimpleNamespace

import numpy as np
import torch


class DecisionCosts:
    """Collect online features and realized costs without changing action selection."""

    def __init__(self, inputs, label_rollouts=False):
        self.theta = inputs['theta'].flatten()
        self.gamma = inputs['gamma'].flatten()
        self.features = []
        self.costs = []
        self.label_rollouts = label_rollouts
        self.clock = []
        self.alternatives = []

    def __call__(self, state, next_state, decision, embeddings, log_p):
        rows = state.ids[:, 0]
        action = decision.actions[:, 0]
        active = decision.active[:, 0]
        distance = state.distance_matrix[rows, state.prev_a[:, 0], action]
        finished = active & next_state.visited_[:, 0].all(dim=1)
        home = state.distance_matrix[rows, action, 0]
        start = next_state.service_start_times.gather(1, next_state.visit_counts)[:, 0]
        late = (start - state.window_ends[rows, action]).clamp_min(0)
        executed = next_state.last_action_executed
        self.costs.append(self.theta * (distance.masked_fill(~executed, 0) + home.masked_fill(~finished, 0))
                          + self.gamma * late.masked_fill(~executed, 0))

        unserved = ~state.visited_[:, 0]
        backlog = unserved & decision.visible[:, 0]
        count = backlog.sum(dim=1, keepdim=True)
        pool = embeddings.masked_fill(~backlog.unsqueeze(-1), 0).sum(dim=1) / count.clamp_min(1)
        minimum_slack = decision.slack[:, 0, :, 0].masked_fill(decision.mask[:, 0], torch.inf).amin(dim=1)
        minimum_slack = minimum_slack.masked_fill(~active, 0)[:, None]
        customers = embeddings.size(1) - 1
        self.features.append(torch.cat((embeddings[rows, state.prev_a[:, 0]], pool, decision.time,
                                       count / customers, unserved.sum(dim=1, keepdim=True) / customers,
                                       minimum_slack), dim=1).detach())
        if self.label_rollouts:
            # At most two rows per batch go to the teacher. Keep their exact
            # clocks and highest-ranked actions other than the sampled action.
            self.clock.append(state.cur_times[:2, 0])
            alternatives = log_p[:2, 0].scatter(1, decision.actions[:2], -torch.inf)
            self.alternatives.append(alternatives.argmax(dim=1))

    def targets(self):
        costs = torch.stack(self.costs, dim=1)
        return torch.stack(self.features, dim=1), costs.flip(1).cumsum(dim=1).flip(1)

    def rollout_pairs(self, model, inputs, trace, rng, skew):
        """Take one deadline-sensitive decision from each of the first two routes."""
        choices = (~trace.mask[:2]).sum(dim=-1) > 1
        urgency = trace.slack[:2, ..., 0].abs().masked_fill(trace.mask[:2], torch.inf).amin(dim=-1)
        rows = (trace.active[:2] & choices).any(dim=1).nonzero().flatten()
        if rows.numel() == 0:
            return None
        steps = urgency[rows].masked_fill(~(trace.active[rows] & choices[rows]), torch.inf).argmin(dim=1)
        clocks = torch.stack(self.clock, dim=1)[rows, steps]
        pairs = torch.stack((trace.actions[rows, steps], torch.stack(self.alternatives, dim=1)[rows, steps]), dim=1)
        # One small transfer for recorded states. One scenario set is reused
        # for both actions, including all sampled durations.
        host_inputs = {key: value[rows].cpu() for key, value in inputs.items()}
        expected_gaps = []
        previous_rng = np.random.get_state()
        training = model.training
        try:
            model.eval()
            with torch.random.fork_rng(devices=[]):
                for i, (visible, mask, start, clock, candidates) in enumerate(zip(
                    trace.visible[rows, steps].cpu(), trace.mask[rows, steps].cpu(),
                    trace.current_node[rows, steps].cpu(), clocks.cpu(), pairs.cpu(),
                )):
                    np.random.seed(rng.integers(2**32, dtype=np.uint32))
                    actual = {key: value[i:i + 1] for key, value in host_inputs.items()}
                    expected_gaps.append(paired_cost_gap(model, actual, visible, mask, start, clock, candidates, skew))
        finally:
            np.random.set_state(previous_rng)
            model.train(training)
        return rows, steps, pairs, torch.stack(expected_gaps).sigmoid()


def paired_cost_gap(model, actual, visible, mask, start, clock, candidates, skew):
    """Expected cost of the alternative minus that of the sampled action."""
    from evaluate_msa_ortools import make_scenario
    from evaluate_ppo_msa import scenario_costs, scenario_state
    from problems.location_generation import skew_spatio_temporal_options

    # Explicitly remove unrevealed fields and all realized service durations.
    observations = dict(actual)
    for key in ('arrival_times', 'window_starts', 'window_ends'):
        observations[key] = actual[key].masked_fill(~visible, 0)
    observations['all_nodes'] = actual['all_nodes'].masked_fill(~visible[:, None], 0)
    observations['distance_matrix'] = actual['distance_matrix'].masked_fill(~(visible[:, None] & visible), 0)
    observations['service_times'] = torch.zeros_like(actual['service_times'])
    clock = clock.reshape(1, 1)
    state = SimpleNamespace(
        not_arrived_=(~visible)[None, None], visited_=(visible & mask)[None, None],
        prev_a=start.reshape(1, 1), cur_times=clock, get_mask=lambda: mask[None, None],
        cur_coords=observations['all_nodes'][:, start.item():start.item() + 1],
    )
    # Fixed N is known in this study. Advance calls are observable from the
    # start of the day, so their count identifies the training instance's DoD.
    n_total = visible.numel()
    advance = ((observations['arrival_times'][0] == 0) & visible).sum().item()
    dod = np.nextafter((n_total - advance) / n_total, 1.0)
    geography = dict(skew_spatio_temporal_options(), skew_v2=True) if skew else {}
    scenarios = [
        make_scenario(model.problem, 'pdtrptw', observations, state, n_total, dod, 3, 9,
                      include_coordinates=True, **geography)
        for _ in range(5)
    ]
    inputs, branches, first, padded = scenario_state(
        model.problem, observations, state, scenarios, candidates.tolist(), next(model.parameters()).device,
    )
    costs = scenario_costs(model, inputs, branches, first, padded).reshape(len(scenarios), 2)
    return (costs[:, 1] - costs[:, 0]).mean()
