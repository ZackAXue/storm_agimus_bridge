"""HDF5 episode writer.

Per-episode file schema is spec §6.2. All numeric datasets are float64 except
`phase` which is uint8. Strings are stored as fixed-length attrs (h5py default).

Writes are atomic: we write to `<path>.tmp` then `os.replace` to `<path>`.
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping

import h5py
import numpy as np

RECORDER_VERSION = "0.1.0"


@dataclass
class EpisodeBuffer:
    """In-memory accumulator for one episode.

    All numeric per-tick fields are stored as Python lists of np.float64 arrays;
    `write_episode` stacks them at write time. This keeps `append` O(1) and
    avoids realloc thrash on growing 2D arrays.
    """
    start_t: float
    t_rel:        List[float]                = field(default_factory=list)
    q_meas:       List[np.ndarray]           = field(default_factory=list)
    dq_meas:      List[np.ndarray]           = field(default_factory=list)
    q_cmd:        List[np.ndarray]           = field(default_factory=list)
    dq_cmd:       List[np.ndarray]           = field(default_factory=list)
    tau_ff:       List[np.ndarray]           = field(default_factory=list)
    goal_pose:    List[np.ndarray]           = field(default_factory=list)
    phase:        List[int]                  = field(default_factory=list)

    def append(
        self, *, t_rel: float,
        q_meas: np.ndarray, dq_meas: np.ndarray,
        q_cmd: np.ndarray, dq_cmd: np.ndarray,
        tau_ff: np.ndarray, goal_pose: np.ndarray, phase: int,
    ) -> None:
        self.t_rel.append(float(t_rel))
        self.q_meas.append(np.asarray(q_meas, dtype=np.float64))
        self.dq_meas.append(np.asarray(dq_meas, dtype=np.float64))
        self.q_cmd.append(np.asarray(q_cmd, dtype=np.float64))
        self.dq_cmd.append(np.asarray(dq_cmd, dtype=np.float64))
        self.tau_ff.append(np.asarray(tau_ff, dtype=np.float64))
        self.goal_pose.append(np.asarray(goal_pose, dtype=np.float64))
        self.phase.append(int(phase))

    def n_ticks(self) -> int:
        return len(self.t_rel)


def write_episode(
    path: os.PathLike,
    buf: EpisodeBuffer,
    *,
    attrs: Mapping[str, Any],
) -> None:
    if buf.n_ticks() == 0:
        raise ValueError("cannot write empty episode buffer")

    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    t        = np.asarray(buf.t_rel, dtype=np.float64)
    q_meas   = np.stack(buf.q_meas,   axis=0)
    dq_meas  = np.stack(buf.dq_meas,  axis=0)
    q_cmd    = np.stack(buf.q_cmd,    axis=0)
    dq_cmd   = np.stack(buf.dq_cmd,   axis=0)
    tau_ff   = np.stack(buf.tau_ff,   axis=0)
    goal     = np.stack(buf.goal_pose, axis=0)
    phase    = np.asarray(buf.phase, dtype=np.uint8)

    try:
        with h5py.File(tmp_path, "w") as f:
            f.create_dataset("t",         data=t,       dtype=np.float64)
            f.create_dataset("q_meas",    data=q_meas,  dtype=np.float64)
            f.create_dataset("dq_meas",   data=dq_meas, dtype=np.float64)
            f.create_dataset("q_cmd",     data=q_cmd,   dtype=np.float64)
            f.create_dataset("dq_cmd",    data=dq_cmd,  dtype=np.float64)
            f.create_dataset("tau_ff",    data=tau_ff,  dtype=np.float64)
            f.create_dataset("goal_pose", data=goal,    dtype=np.float64)
            f.create_dataset("phase",     data=phase,   dtype=np.uint8)

            # Required attrs always present
            f.attrs["recorder_version"] = RECORDER_VERSION
            f.attrs["n_ticks"]          = int(buf.n_ticks())
            f.attrs["duration_sec"]     = float(t[-1] - t[0]) if len(t) > 1 else 0.0

            # User-supplied attrs
            for k, v in attrs.items():
                if isinstance(v, np.ndarray):
                    f.attrs[k] = np.asarray(v, dtype=np.float64)
                else:
                    f.attrs[k] = v
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
