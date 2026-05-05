"""Pure RRT planner (no rewiring) for diverse path generation.

RRT without local rewiring produces non-optimal but structurally diverse paths.
This is useful for generating diverse training data where path variety matters
more than path optimality.

Includes optional path smoothing via shortcutting to reduce jaggedness.
"""
import numpy as np
from pb_diff_envs.planner.rrt_star_planner import RRTStarPlanner


def shortcut_smooth(path, env, max_iterations=200):
    """Smooth path by removing unnecessary waypoints (shortcutting).

    Iteratively tries to connect non-adjacent points directly.
    If collision-free, removes intermediate points.

    Args:
        path: numpy array of shape (N, dim) - waypoints
        env: environment for collision checking
        max_iterations: max smoothing iterations

    Returns:
        Smoothed path with fewer waypoints
    """
    if len(path) <= 2:
        return path

    path = [p for p in path]  # Convert to list of arrays

    for _ in range(max_iterations):
        if len(path) <= 2:
            break

        # Pick two random non-adjacent indices
        i = np.random.randint(0, len(path) - 2)
        j = np.random.randint(i + 2, len(path))

        # Check if direct connection is collision-free
        if env.edge_fp(np.array(path[i]), np.array(path[j])):
            # Remove intermediate points
            path = path[:i+1] + path[j:]

    return np.array(path)


class RRTPlanner(RRTStarPlanner):
    """RRT without local rewiring - produces diverse (non-optimal) paths.

    Unlike RRT*, this planner does not perform local rewiring to optimize
    path costs. This results in paths that may be longer but are more
    structurally diverse, which is beneficial for training generative models.

    Includes optional path smoothing to reduce jaggedness while maintaining
    the overall path structure/homotopy class.
    """

    def __init__(self, stop_when_success=True, steer_eps=None,
                 prob_sample_goal=0.05, smooth_path=True, smooth_iterations=200):
        """Initialize RRT planner.

        Args:
            stop_when_success: Stop planning when first valid path found
            steer_eps: Step size for steering (default: use collision_eps)
            prob_sample_goal: Probability of goal-biased sampling
            smooth_path: Whether to apply shortcut smoothing
            smooth_iterations: Number of smoothing iterations
        """
        super().__init__(stop_when_success, steer_eps, prob_sample_goal)
        self.smooth_path = smooth_path
        self.smooth_iterations = smooth_iterations

    def rewire(self, env, neighbor_r=None):
        """Skip rewiring entirely for maximum path diversity."""
        pass

    def reset_np_rng(self, trial_idx=0):
        """Set random seed for reproducibility.

        RRT uses np.random internally, so we set the global seed here.
        Different trial_idx values produce different random sequences.
        """
        np.random.seed(trial_idx)

    def _plan(self, env, start, goal, timeout, **kwargs):
        """Plan path with optional smoothing.

        Args:
            env: Environment for planning
            start: Start configuration
            goal: Goal configuration
            timeout: Planning timeout
            **kwargs: Additional arguments

        Returns:
            Result object with solution path
        """
        # Call parent's _plan method
        result = super()._plan(env, start, goal, timeout, **kwargs)

        # Apply smoothing if enabled and path was found
        if result.solution is not None and self.smooth_path:
            result.solution = shortcut_smooth(
                np.array(result.solution), env, self.smooth_iterations
            )
            # Convert back to list format expected by downstream code
            result.solution = list(result.solution)

        return result
