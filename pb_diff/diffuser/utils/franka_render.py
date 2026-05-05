"""Per-joint trajectory plot renderer for Franka 7-DoF.

`composite(savepath, observations, **kwargs)` mirrors the signature
expected by `TrainerPBDiff` so the existing training loop can call it
without further branching. Inputs are in joint-radian space.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class FrankaJointRenderer:
    JOINT_LABELS = [f"q{i}" for i in range(7)]

    def __init__(self, env=None, is_sol_kp_mode=False):
        # Signature kept for parity with KukaRenderer / scripts/train.py.
        del env, is_sol_kp_mode

    def composite(self, savepath, paths, **kwargs):
        """Plot per-joint curves.

        paths: ndarray of shape (n_paths, horizon, 7) in radians.
        """
        if paths.ndim == 2:
            paths = paths[None]
        n_paths, horizon, dof = paths.shape
        assert dof == 7, f"expected 7 DoF, got {dof}"

        fig, axes = plt.subplots(7, 1, figsize=(8, 11), sharex=True)
        t = list(range(horizon))
        for d in range(7):
            ax = axes[d]
            for i in range(n_paths):
                ax.plot(t, paths[i, :, d], alpha=0.7, linewidth=1.0)
            ax.set_ylabel(self.JOINT_LABELS[d])
            ax.grid(True, alpha=0.3)
        axes[-1].set_xlabel("time step (resampled)")
        fig.suptitle(os.path.basename(savepath))
        fig.tight_layout()

        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        fig.savefig(savepath, dpi=110)
        plt.close(fig)
