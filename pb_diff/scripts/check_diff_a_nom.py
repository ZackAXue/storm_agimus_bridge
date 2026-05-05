"""Tier-1 replay: sample a diffusion plan, build the spline, compute a_nom
along the full trajectory, and report whether the resulting accelerations
are physically reasonable.

Run with:
    PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/ros2_ws/src/storm_agimus_bridge \\
        python3 /workspace/pb_diff/scripts/check_diff_a_nom.py [--episode N] [--plot]

Mirrors the bridge's diff_warmstart pipeline exactly (imports the same utility
functions). Walks a cursor uniformly through [0, t_total] in control_dt steps
and at each cursor position computes the H-step a_nom warmstart that MPPI
would receive. Reports per-tick stats so we can answer:

    * Are bulk a_nom values within Franka's max_acc (5.0 rad/s^2)?
    * Does the t_now=0 boundary artifact (a_nom[0]) get absurdly large, and
      does it persist past the first tick?
    * If we forward-integrated a perfect robot starting at rest with the
      a_nom[1] each tick, does the resulting q-trajectory track the spline?

The third question is the decisive one. If a_nom is sound but the integrated
trajectory diverges from the spline, the warmstart is structurally
inadequate as a feedforward (no PD term to track position/velocity errors).
"""

import argparse
import sys

import numpy as np

# Make the bridge module importable. Avoid importing the full ROS package
# (which would pull rclpy etc.) -- only the diff_warmstart utility module
# is needed.
sys.path.insert(0, "/workspace/ros2_ws/src/storm_agimus_bridge")
from storm_agimus_bridge.diff_warmstart import (  # noqa: E402
    _build_spline,
    _compute_a_nom_from_spline,
    _compute_t_total,
    _load_dataset_endpoints,
    _load_diffusion,
    _normalize_q,
    _sample_diffusion,
)

CKPT = "/workspace/pb_diff/logs/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100/state_95000.pt"
LOGDIR = "/workspace/pb_diff/logs/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100"
DATASET_ROOT = "/workspace/arm-dp/dataset/run_handeye_20260503_data_001_035_trimmed"

CONTROL_DT = 0.02       # MPPI control_dt (matches franka_reacher.yml)
HORIZON_H = 50          # MPPI horizon
V_MAX_RAD_S = 1.0       # diff_warmstart.v_max_rad_s
MAX_ACC = 5.0           # Franka max_acc from franka_reacher.yml model.max_acc


def percentile(x, p):
    return float(np.percentile(np.asarray(x), p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=-1,
                    help="dataset episode index; -1 = random")
    ap.add_argument("--use-q-current", action="store_true",
                    help="condition diffusion on q_start_demo + small perturbation "
                         "(simulates Fix 1: q_current ~= q_start_demo). When omitted, "
                         "uses q_start_demo exactly (pre-Fix-1 baseline)")
    ap.add_argument("--perturbation", type=float, default=0.0,
                    help="if --use-q-current, perturb each joint by U(-x, +x) rad")
    ap.add_argument("--plot", action="store_true", help="save plots to /tmp/diff_a_nom.png")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    print("[replay] loading diffusion checkpoint...")
    diffusion = _load_diffusion(CKPT, LOGDIR, args.device)

    print("[replay] loading dataset endpoints...")
    endpoints = _load_dataset_endpoints(DATASET_ROOT)
    print(f"[replay] {len(endpoints)} episodes available")

    rng = np.random.default_rng(0)
    if args.episode < 0:
        idx = int(rng.integers(0, len(endpoints)))
    else:
        idx = args.episode
    q_start_demo, q_end_demo = endpoints[idx]
    print(f"[replay] episode {idx}: q_start_demo[0..2]={q_start_demo[:3]}  "
          f"q_end_demo[0..2]={q_end_demo[:3]}")

    if args.use_q_current and args.perturbation > 0.0:
        delta = rng.uniform(-args.perturbation, args.perturbation, size=7).astype(np.float32)
        q_film = (q_start_demo + delta).astype(np.float32)
        print(f"[replay] using perturbed q_current (max |delta|={np.max(np.abs(delta)):.3f} rad)")
    else:
        q_film = q_start_demo
    q_film_norm = _normalize_q(q_film)
    q_end_norm = _normalize_q(q_end_demo)

    print("[replay] sampling diffusion plan (DDPM)...")
    q_nom_64 = _sample_diffusion(diffusion, q_film_norm, q_end_norm, args.device)
    seg_disp = np.max(np.abs(np.diff(q_nom_64, axis=0)))
    print(f"[replay] q_nom_64.shape={q_nom_64.shape}, max segment displacement={seg_disp:.4f} rad")

    t_total = _compute_t_total(q_nom_64, V_MAX_RAD_S)
    spline = _build_spline(q_nom_64, t_total)
    n_ticks = max(int(np.floor(t_total / CONTROL_DT)) + 1, 2)
    print(f"[replay] t_total={t_total:.3f} s -> {n_ticks} ticks at dt={CONTROL_DT}")

    # ---- Walk cursor uniformly and collect a_nom[1] (the entry MPPI emits after _shift) ----
    a_nom_full = np.zeros((n_ticks, HORIZON_H, 7), dtype=np.float32)
    a_emit = np.zeros((n_ticks, 7), dtype=np.float32)            # a_nom[1] per tick
    a_first = np.zeros((n_ticks, 7), dtype=np.float32)           # a_nom[0] per tick (boundary)
    for t in range(n_ticks):
        s = t * CONTROL_DT
        a = _compute_a_nom_from_spline(spline, s, HORIZON_H, CONTROL_DT, t_total)
        a_nom_full[t] = a
        a_first[t] = a[0]
        a_emit[t] = a[1]

    print()
    print("=== a_nom[0] (boundary, dropped by MPPI _shift) ===")
    print(f"  max-abs across ticks/joints : {np.max(np.abs(a_first)):8.3f} rad/s^2")
    print(f"  median-abs                  : {np.median(np.abs(a_first)):8.3f}")
    print(f"  p99                         : {percentile(np.abs(a_first), 99):8.3f}")

    print()
    print("=== a_nom[1] (what MPPI emits when step_size_mean=0.01) ===")
    print(f"  max-abs across ticks/joints : {np.max(np.abs(a_emit)):8.3f} rad/s^2")
    print(f"  median-abs                  : {np.median(np.abs(a_emit)):8.3f}")
    print(f"  p99                         : {percentile(np.abs(a_emit), 99):8.3f}")
    over = np.sum(np.abs(a_emit) > MAX_ACC)
    print(f"  count exceeding max_acc={MAX_ACC}: {over} / {a_emit.size} entries")
    if over:
        idxs = np.argwhere(np.abs(a_emit) > MAX_ACC)
        print("  first 5 violations  (tick, joint, value):")
        for i, j in idxs[:5]:
            print(f"    t={i}, j={j}, a={a_emit[i, j]:.2f}")

    print()
    print("=== whole-warmstart a_nom (what gets sampled around) ===")
    print(f"  max-abs  : {np.max(np.abs(a_nom_full)):8.3f}")
    print(f"  median   : {np.median(np.abs(a_nom_full)):8.3f}")
    print(f"  p99      : {percentile(np.abs(a_nom_full), 99):8.3f}")

    # ---- Forward-integrate a_nom from rest, compare to spline ----
    # Mimics what would happen if MPPI emitted exactly a_nom[1] each tick and the
    # robot was a perfect double integrator starting at rest at q_nom_64[0].
    print()
    print("=== forward-integration check (perfect robot, rest start) ===")
    q_sim = np.zeros((n_ticks + 1, 7), dtype=np.float64)
    v_sim = np.zeros((n_ticks + 1, 7), dtype=np.float64)
    q_sim[0] = q_nom_64[0]
    for t in range(n_ticks):
        a = a_emit[t].astype(np.float64)
        v_sim[t + 1] = v_sim[t] + a * CONTROL_DT
        q_sim[t + 1] = q_sim[t] + v_sim[t + 1] * CONTROL_DT
    s_axis = np.arange(n_ticks + 1) * CONTROL_DT
    s_axis = np.clip(s_axis, 0.0, t_total)
    q_ref = spline(s_axis)
    err = q_sim - q_ref
    err_inf = float(np.max(np.abs(err)))
    err_terminal = float(np.linalg.norm(err[-1]))
    print(f"  max position error vs spline : {err_inf:.4f} rad  ({np.degrees(err_inf):.1f} deg)")
    print(f"  terminal position error      : {err_terminal:.4f} rad")
    print(f"  -> if max error << 0.05 rad, a_nom is sufficient feedforward")
    print(f"  -> if max error >> 0.1 rad,  a_nom alone cannot track the spline")

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[replay] matplotlib not installed; skipping plot")
            return

        fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        t_axis = np.arange(n_ticks) * CONTROL_DT
        for j in range(7):
            axes[0].plot(t_axis, a_emit[:, j], label=f"j{j}", linewidth=0.8)
        axes[0].axhline(MAX_ACC, color="k", linestyle="--", linewidth=0.5)
        axes[0].axhline(-MAX_ACC, color="k", linestyle="--", linewidth=0.5)
        axes[0].set_ylabel("a_nom[1] (rad/s^2)")
        axes[0].set_title("Per-tick emitted acceleration  (dashed = max_acc)")
        axes[0].legend(loc="upper right", ncol=7, fontsize=7)
        axes[0].grid(alpha=0.3)

        s_plot = np.arange(n_ticks + 1) * CONTROL_DT
        s_plot = np.clip(s_plot, 0.0, t_total)
        q_ref_plot = spline(s_plot)
        for j in range(7):
            axes[1].plot(s_plot, q_ref_plot[:, j], label=f"spline j{j}", linewidth=0.8)
            axes[1].plot(s_plot, q_sim[:, j], "--", label=f"sim j{j}", linewidth=0.6)
        axes[1].set_ylabel("q (rad)")
        axes[1].set_title("Spline (solid) vs forward-integrated (dashed)")
        axes[1].grid(alpha=0.3)

        for j in range(7):
            axes[2].plot(s_plot, q_sim[:, j] - q_ref_plot[:, j], label=f"j{j}", linewidth=0.8)
        axes[2].set_ylabel("error (rad)")
        axes[2].set_xlabel("time (s)")
        axes[2].set_title("Tracking error: sim - spline")
        axes[2].grid(alpha=0.3)

        out = "/tmp/diff_a_nom.png"
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        print(f"[replay] saved plot to {out}")


if __name__ == "__main__":
    main()
