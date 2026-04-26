#!/usr/bin/env python3
"""COSMIK-MPPI Demo: Move Franka arm to a target 3D position.

Runs MPPI (vanilla or CaT) open-loop and produces a visualization
showing the end-effector trajectory and the target.

Usage:
  python3 demo_cosmik_mppi.py --target 0.5 0.2 0.4
  python3 demo_cosmik_mppi.py --target 0.5 0.2 0.4 --cat   # enable CaT (COSMIK-MPPI)
  python3 demo_cosmik_mppi.py --target 0.5 0.2 0.4 --compare  # side-by-side comparison
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

torch.multiprocessing.set_start_method("spawn", force=True)

_STORM_ROOT = Path("/workspace/storm")
if str(_STORM_ROOT) not in sys.path:
    sys.path.insert(0, str(_STORM_ROOT))

from storm_kit.mpc.task.reacher_task import ReacherTask
from storm_kit.util_file import get_mpc_configs_path, join_path


def run_planner(goal_pos, cat_enabled=False, n_steps=150):
    """Run MPPI planner and return EE trajectory."""
    device = torch.device("cuda", 0)
    tensor_args = {"device": device, "dtype": torch.float32}

    # Patch config
    cfg_path = join_path(get_mpc_configs_path(), "franka_reacher.yml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    orig_cfg = copy.deepcopy(cfg)
    cfg["mppi"]["cat_primitive_collision"]["enabled"] = cat_enabled
    cfg["mppi"]["cat_state_bound"]["enabled"] = cat_enabled
    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    try:
        mpc = ReacherTask(
            task_file="franka_reacher.yml",
            robot_file="franka.yml",
            world_file="collision_primitives_3d.yml",
            tensor_args=tensor_args,
        )
        init_state = mpc.exp_params["model"]["init_state"]
        n_dofs = len(init_state)
        init_q = torch.tensor(init_state, **tensor_args).unsqueeze(0)
        init_qd = torch.zeros_like(init_q)
        ee_pos, ee_rot = mpc.controller.rollout_fn.dynamics_model.robot_model.compute_forward_kinematics(
            init_q, init_qd, link_name="ee_link"
        )
        goal_rot = ee_rot.squeeze(0).cpu().numpy()
        mpc.update_params(goal_ee_pos=goal_pos, goal_ee_rot=goal_rot)

        state = {
            "position": np.array(init_state, dtype=np.float32),
            "velocity": np.zeros(n_dofs, dtype=np.float32),
            "acceleration": np.zeros(n_dofs, dtype=np.float32),
        }
        control_dt = float(mpc.exp_params["control_dt"])

        trajectory = []
        errors = []
        for step in range(n_steps):
            t_step = step * control_dt
            cmd = mpc.get_command(t_step, state, control_dt=control_dt, WAIT=True)
            state["position"] = np.array(cmd["position"], dtype=np.float32)
            state["velocity"] = np.array(cmd["velocity"], dtype=np.float32)

            q_t = torch.tensor(cmd["position"], **tensor_args).unsqueeze(0)
            qd_t = torch.zeros_like(q_t)
            ee_now, _ = mpc.controller.rollout_fn.dynamics_model.robot_model.compute_forward_kinematics(
                q_t, qd_t, link_name="ee_link"
            )
            ee_np = ee_now.squeeze().cpu().numpy()
            err = float(np.linalg.norm(ee_np - goal_pos))
            trajectory.append(ee_np.copy())
            errors.append(err)

            if step % 25 == 0 or step == n_steps - 1:
                label = "COSMIK" if cat_enabled else "Vanilla"
                print(f"  [{label}] Step {step:3d}: EE={ee_np.round(4)}, error={err:.4f}m")

        mpc.close()
        return np.array(trajectory), np.array(errors)
    finally:
        with open(cfg_path, "w") as f:
            yaml.dump(orig_cfg, f, default_flow_style=False)


def plot_results(goal_pos, results, output_path):
    """Generate 3D trajectory plot + error curve, save to file."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 6))

    # --- 3D Trajectory ---
    ax1 = fig.add_subplot(121, projection="3d")
    colors = {"Vanilla MPPI": "tab:blue", "COSMIK-MPPI": "tab:red"}
    for label, (traj, _) in results.items():
        c = colors.get(label, "tab:gray")
        ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], "-", color=c, linewidth=2, label=label)
        ax1.scatter(*traj[0], color=c, marker="o", s=60)       # start
        ax1.scatter(*traj[-1], color=c, marker="s", s=60)       # end

    ax1.scatter(*goal_pos, color="green", marker="*", s=200, zorder=10, label="Target")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.set_title("End-Effector Trajectory")
    ax1.legend(loc="upper left", fontsize=9)

    # --- Error over time ---
    ax2 = fig.add_subplot(122)
    for label, (_, errs) in results.items():
        c = colors.get(label, "tab:gray")
        t = np.arange(len(errs)) * 0.02
        ax2.plot(t, errs * 100, "-", color=c, linewidth=2, label=label)  # cm

    ax2.axhline(y=2.0, color="green", linestyle="--", alpha=0.5, label="2cm threshold")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Position Error (cm)")
    ax2.set_title("Convergence")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="COSMIK-MPPI Demo")
    parser.add_argument("--target", type=float, nargs=3, default=[0.5, 0.2, 0.4],
                        help="Target EE position [x, y, z] in meters")
    parser.add_argument("--cat", action="store_true", help="Enable CaT (COSMIK-MPPI)")
    parser.add_argument("--compare", action="store_true", help="Run both Vanilla and COSMIK side by side")
    parser.add_argument("--steps", type=int, default=150, help="Number of control steps")
    parser.add_argument("--output", type=str, default="/workspace/ycheng/demo_result.png",
                        help="Output plot path")
    args = parser.parse_args()

    goal_pos = np.array(args.target, dtype=np.float32)
    print(f"Target: {goal_pos}")
    print("=" * 60)

    results = {}

    if args.compare:
        print("\n--- Vanilla MPPI (CaT OFF) ---")
        traj_v, err_v = run_planner(goal_pos, cat_enabled=False, n_steps=args.steps)
        results["Vanilla MPPI"] = (traj_v, err_v)

        print("\n--- COSMIK-MPPI (CaT ON) ---")
        traj_c, err_c = run_planner(goal_pos, cat_enabled=True, n_steps=args.steps)
        results["COSMIK-MPPI"] = (traj_c, err_c)

        print(f"\n{'=' * 60}")
        print(f"Final comparison:")
        print(f"  Vanilla MPPI:  error = {err_v[-1]:.4f}m ({err_v[-1]*100:.1f}cm)")
        print(f"  COSMIK-MPPI:   error = {err_c[-1]:.4f}m ({err_c[-1]*100:.1f}cm)")
    else:
        cat = args.cat
        label = "COSMIK-MPPI" if cat else "Vanilla MPPI"
        print(f"\n--- {label} ---")
        traj, err = run_planner(goal_pos, cat_enabled=cat, n_steps=args.steps)
        results[label] = (traj, err)
        print(f"\nFinal error: {err[-1]:.4f}m ({err[-1]*100:.1f}cm)")

    plot_results(goal_pos, results, args.output)


if __name__ == "__main__":
    main()
