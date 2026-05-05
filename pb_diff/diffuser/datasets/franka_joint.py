"""Franka 7-DoF joint trajectory dataset for DDPM-CFG training.

Reads the per-episode HDF5 files produced by `dataset/run_<ts>/ep_*.h5`,
takes the `q_cmd` (commanded joint positions) channel, resamples each
episode to a fixed horizon along time, and exposes batches in the same
shape as the existing `GoalDataset` so `TrainerPBDiff` and
`GaussianDiffusionPB` work unchanged.

Wall conditioning is unused (no obstacles); a zero placeholder is fed to
the ViT1D wall encoder. Start/end conditioning + CFG dropout is the
actual conditioning signal at training time.
"""

from collections import namedtuple
from pathlib import Path

import h5py
import numpy as np
import torch

from .normalization import LimitsNormalizer
from .sequence import Batch_ml

# Franka FER (Panda, fer_link*) joint position limits, radians.
FRANKA7D_MIN = np.array(
    [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
    dtype=np.float32,
)
FRANKA7D_MAX = np.array(
    [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
    dtype=np.float32,
)


class _FrankaNormalizer:
    """Drop-in for `DatasetNormalizer` exposing only what the trainer touches."""

    def __init__(self, mins, maxs):
        x_dummy = np.stack([mins, maxs], axis=0)
        self.normalizers = {
            "observations": LimitsNormalizer(x_dummy, min_max=(mins, maxs)),
        }

    def normalize(self, x, key="observations"):
        return self.normalizers[key].normalize(x)

    def unnormalize(self, x, key="observations"):
        return self.normalizers[key].unnormalize(x)

    def __call__(self, x, key="observations"):
        return self.normalize(x, key)


def _resample_linear(traj: np.ndarray, h_new: int) -> np.ndarray:
    """Linear-interpolate (T_orig, D) → (h_new, D) along time."""
    t_orig, d = traj.shape
    if t_orig == h_new:
        return traj.astype(np.float32, copy=True)
    src_t = np.linspace(0.0, 1.0, t_orig)
    tgt_t = np.linspace(0.0, 1.0, h_new)
    out = np.empty((h_new, d), dtype=np.float32)
    for i in range(d):
        out[:, i] = np.interp(tgt_t, src_t, traj[:, i].astype(np.float64))
    return out


class FrankaJointDataset(torch.utils.data.Dataset):
    """50-episode Franka 7-DoF q_cmd trajectory dataset, fixed horizon.

    `dataset_config` keys:
        dataset_root (str): folder with `ep_*.h5`.
        signal_key   (str): which dataset to read; default 'q_cmd'.
        num_dummy_walls (int): minimum dim fed to the ViT1D wall encoder
            (kept >=1 so the existing model code path runs unchanged).
        wall_input_dim (int): per-wall input dim (kept at 3 to match Kuka).
    """

    def __init__(
        self,
        env=None,
        horizon=64,
        normalizer="LimitsNormalizer",
        preprocess_fns=None,
        max_path_length=64,
        max_n_episodes=200,
        termination_penalty=0,
        use_padding=False,
        dataset_config=None,
    ):
        del env, normalizer, preprocess_fns  # unused
        del max_path_length, max_n_episodes, termination_penalty, use_padding

        cfg = dataset_config or {}
        root = Path(cfg["dataset_root"]).expanduser()
        signal_key = cfg.get("signal_key", "q_cmd")
        num_walls = int(cfg.get("num_dummy_walls", 1))
        wall_input_dim = int(cfg.get("wall_input_dim", 3))
        h = int(horizon)

        h5_files = sorted(root.glob("ep_*.h5"))
        if not h5_files:
            raise FileNotFoundError(f"no ep_*.h5 under {root}")

        raw = []
        for fp in h5_files:
            with h5py.File(fp, "r") as f:
                if signal_key not in f:
                    print(f"[FrankaJointDataset] skip {fp.name}: no '{signal_key}'")
                    continue
                q = np.asarray(f[signal_key], dtype=np.float32)
            if q.ndim != 2 or q.shape[1] != 7 or q.shape[0] < 2:
                print(f"[FrankaJointDataset] skip {fp.name}: bad shape {q.shape}")
                continue
            raw.append(q)
        if not raw:
            raise RuntimeError(f"no usable episodes in {root}")

        trajs = np.stack([_resample_linear(t, h) for t in raw], axis=0)  # (N, H, 7)

        self.horizon = h
        self.observation_dim = 7
        self.action_dim = 0
        self.transition_dim = self.observation_dim + self.action_dim
        self.n_episodes = trajs.shape[0]
        self.use_normed_wallLoc = False
        self.is_mazelist = False
        self.dataset_root = root  # exposed for viz scripts (peer-episode lookup)

        self.normalizer = _FrankaNormalizer(FRANKA7D_MIN, FRANKA7D_MAX)
        flat = trajs.reshape(-1, 7)
        normed = self.normalizer.normalize(flat).reshape(self.n_episodes, h, 7)
        self.trajectories = normed.astype(np.float32)
        self.trajectories_raw = trajs  # keep raw radians for visualisation

        wall_dim = num_walls * wall_input_dim
        self._wall_locations = np.zeros((self.n_episodes, h, wall_dim), dtype=np.float32)
        self._maze_idx = np.zeros((self.n_episodes, 1), dtype=np.int64)

        print(
            f"[FrankaJointDataset] {self.n_episodes} episodes, signal={signal_key}, "
            f"horizon={h}, dummy_wall_dim={wall_dim}, root={root}"
        )

    def get_conditions(self, observations):
        return {0: observations[0], self.horizon - 1: observations[-1]}

    def __len__(self):
        return self.n_episodes

    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        cond = self.get_conditions(traj)
        return Batch_ml(traj, cond, self._wall_locations[idx], self._maze_idx[idx])
