import numpy as np
import pytest
from mppi_dataset_recorder.direction import classify_direction

A = np.array([0.40, -0.30])
B = np.array([0.40,  0.30])

def test_goal_near_A_is_A2B():
    # First PREGRASP is *over* the pickup location → direction is from-A
    goal_xy = np.array([0.40, -0.29])
    assert classify_direction(goal_xy, A_xy=A, B_xy=B) == "A2B"

def test_goal_near_B_is_B2A():
    goal_xy = np.array([0.41, 0.30])
    assert classify_direction(goal_xy, A_xy=A, B_xy=B) == "B2A"

def test_midway_raises():
    midway = (A + B) / 2.0
    with pytest.raises(ValueError, match="ambiguous"):
        classify_direction(midway, A_xy=A, B_xy=B, min_margin=0.05)

def test_explicit_margin_within_tolerance():
    # Closer to A by ~6 cm in y; with margin=0.05 it should still classify.
    goal_xy = np.array([0.40, -0.24])
    assert classify_direction(goal_xy, A_xy=A, B_xy=B, min_margin=0.05) == "A2B"
