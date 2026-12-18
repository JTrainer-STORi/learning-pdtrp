"""Exercise the bounded wait at a live Boston pilot dispatch decision."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "experiments/boston-road-ppo"
    monkeypatch.syspath_prepend(str(directory))
    import follow_up_wait_pilot
    return follow_up_wait_pilot


def after_near_service(pilot, release):
    # The vehicle has driven five minutes west and completed three minutes
    # of service. A released customer is still waiting on the east side.
    x = np.array([0., -5., 20., -5.], dtype=np.float32)
    pool = dict(coords=np.c_[x, np.zeros_like(x)], travel_minutes=abs(x[:, None] - x[None, :]),
                districts=np.array([-1, 1, 2, 1]))
    observed = pilot.Observation(8., np.array([0, 1, 2]), np.zeros(3, dtype=np.float32),
                                 np.array([True, True, False]), 1)
    nodes = np.zeros((1, pilot.MAX_NODES), dtype=int)
    arrivals = np.full(nodes.shape, np.inf, dtype=np.float32)
    nodes[0, :3] = observed.nodes
    arrivals[0, :3] = observed.releases
    if release is not None:
        nodes[0, 3], arrivals[0, 3] = 3, release
    return pool, observed, nodes, arrivals


def test_wait_wakes_on_local_call_and_preserves_committed_travel(pilot):
    pool, observed, nodes, arrivals = after_near_service(pilot, 15.)
    immediate, waited = pilot.departures_after_observation(pool, observed, nodes, arrivals, 10.)[0]
    np.testing.assert_array_equal(immediate, [55., 69., 79., 0.])
    np.testing.assert_array_equal(waited, [45., 66., 43., 7.])


def test_wait_expires_when_no_request_releases(pilot):
    pool, observed, nodes, arrivals = after_near_service(pilot, None)
    immediate, waited = pilot.departures_after_observation(pool, observed, nodes, arrivals, 10.)[0]
    np.testing.assert_array_equal(immediate, [45., 56., 33., 0.])
    np.testing.assert_array_equal(waited, [45., 66., 43., 10.])


def test_short_cap_applies_before_an_unrevealed_call(pilot):
    pool, observed, nodes, arrivals = after_near_service(pilot, 15.)
    immediate, waited = pilot.departures_after_observation(pool, observed, nodes, arrivals, 5.)[0]
    np.testing.assert_array_equal(immediate[:2], [55., 69.])
    np.testing.assert_array_equal(waited[[0, 1, 3]], [55., 74., 5.])
