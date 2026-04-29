"""A→B vs B→A direction classifier.

Classifies an episode by its first-PREGRASP goal_pose xy: the closer of
A_xy and B_xy is the *pickup*, hence the from-side of the direction label.
"""
from __future__ import annotations
import numpy as np


def classify_direction(
    first_pregrasp_goal_xy: np.ndarray,
    A_xy: np.ndarray,
    B_xy: np.ndarray,
    min_margin: float = 0.02,
) -> str:
    """Returns "A2B" or "B2A".

    Raises ValueError if the goal is closer than `min_margin` to the midpoint
    (i.e. roughly equidistant from A and B), since the direction would be
    ambiguous and almost certainly indicates an unexpected goal.
    """
    g = np.asarray(first_pregrasp_goal_xy, dtype=np.float64)
    a = np.asarray(A_xy, dtype=np.float64)
    b = np.asarray(B_xy, dtype=np.float64)

    d_a = float(np.linalg.norm(g - a))
    d_b = float(np.linalg.norm(g - b))
    if abs(d_a - d_b) < min_margin:
        raise ValueError(
            f"ambiguous direction: goal_xy={g.tolist()} d_A={d_a:.3f} d_B={d_b:.3f}"
        )
    return "A2B" if d_a < d_b else "B2A"
