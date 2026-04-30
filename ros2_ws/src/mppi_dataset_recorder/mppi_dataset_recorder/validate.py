"""CLI: open one ep_NNNN.h5 and check it conforms to spec §6.2."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

REQUIRED_DATASETS = {
    "t":         ((1,), np.float64),
    "q_meas":    ((2,), np.float64),
    "dq_meas":   ((2,), np.float64),
    "q_cmd":     ((2,), np.float64),
    "dq_cmd":    ((2,), np.float64),
    "tau_ff":    ((2,), np.float64),
    "goal_pose": ((2,), np.float64),
    "phase":     ((1,), np.uint8),
}

REQUIRED_ATTRS = [
    "success", "direction", "cycle_index", "world_yaml_sha",
    "n_ticks", "duration_sec", "control_dt",
    "recorder_version", "A_xy", "B_xy", "min_ticks",
]


def validate_file(path: Path) -> list[str]:
    issues: list[str] = []
    with h5py.File(path, "r") as f:
        for name, (rank_shape, dtype) in REQUIRED_DATASETS.items():
            if name not in f:
                issues.append(f"missing dataset: {name}")
                continue
            d = f[name]
            expected_ndim = rank_shape[0]
            if d.ndim != expected_ndim:
                issues.append(f"{name}: ndim={d.ndim}, expected {expected_ndim}")
            if d.dtype != dtype:
                issues.append(f"{name}: dtype={d.dtype}, expected {dtype}")
        # Per-tick datasets must agree on T
        if "t" in f:
            T = f["t"].shape[0]
            for name in ("q_meas", "dq_meas", "q_cmd", "dq_cmd",
                         "tau_ff", "goal_pose", "phase"):
                if name in f and f[name].shape[0] != T:
                    issues.append(f"{name}: T={f[name].shape[0]} disagrees with t.T={T}")
        for a in REQUIRED_ATTRS:
            if a not in f.attrs:
                issues.append(f"missing attr: {a}")
        # Sanity
        if "n_ticks" in f.attrs and "t" in f:
            if int(f.attrs["n_ticks"]) != f["t"].shape[0]:
                issues.append("n_ticks attr disagrees with t length")
    return issues


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    args = p.parse_args(argv)

    if not args.path.exists():
        print(f"file not found: {args.path}", file=sys.stderr)
        return 2

    try:
        issues = validate_file(args.path)
    except (OSError, RuntimeError) as e:
        print(f"INVALID: {args.path}", file=sys.stderr)
        print(f"  - cannot open as HDF5: {e}", file=sys.stderr)
        return 1
    if issues:
        print(f"INVALID: {args.path}", file=sys.stderr)
        for i in issues:
            print(f"  - {i}", file=sys.stderr)
        return 1
    print(f"OK: {args.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
