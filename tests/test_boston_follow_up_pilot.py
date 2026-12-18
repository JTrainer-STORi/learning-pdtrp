"""Regression checks for the Boston first-dispatch comparison."""

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "experiments/boston-road-ppo/follow_up_pilot.py"
SPEC = importlib.util.spec_from_file_location("boston_follow_up_pilot", SCRIPT)
PILOT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PILOT)


def test_near_followup_can_make_farther_first_cheaper_with_immediate_dispatch():
    positions = np.array([0, -5, 20, -5], dtype=np.float32)
    pool = dict(coords=np.column_stack((positions, np.zeros_like(positions))),
                travel_minutes=np.abs(positions[:, None] - positions[None, :]),
                districts=np.array([-1, 0, 1, 0]))
    releases = np.array([15.], dtype=np.float32)
    packed = PILOT.pack(np.array([0, 1, 2]), [(np.array([3]), releases, releases)])
    drives, finishes, delay, paths, departures = PILOT.score(pool, packed, details=True)
    np.testing.assert_array_equal(drives[0], [60, 50])
    np.testing.assert_array_equal(finishes[0], [69, 59])
    np.testing.assert_array_equal(paths[0, 0], [1, 2, 3])
    assert delay[0, 1] > delay[0, 0]
    assert PILOT.follows_departure(packed[0][0], packed[1][0], paths[0, 0], departures[0, 0], pool)
    assert departures[0, 0, 1] == 8


def test_rollout_handles_days_with_no_followup_requests():
    positions = np.array([0, -5, 20], dtype=np.float32)
    pool = dict(coords=np.column_stack((positions, np.zeros_like(positions))),
                travel_minutes=np.abs(positions[:, None] - positions[None, :]))
    slots = np.empty(0, dtype=np.float32)
    packed = PILOT.pack(np.array([0, 1, 2]), [(np.empty(0, dtype=int), slots, slots)])
    drives, finishes, *_ = PILOT.score(pool, packed, details=True)
    np.testing.assert_array_equal(drives, [[50, 50], [50, 50]])
    np.testing.assert_array_equal(finishes, [[56, 56], [56, 56]])
