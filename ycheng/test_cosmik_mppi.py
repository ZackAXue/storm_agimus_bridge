#!/usr/bin/env python3
"""Compare Vanilla MPPI vs COSMIK-MPPI (CaT enabled) side by side.

Both planners receive the same goal position and start from the same
initial configuration.  No physics sim — open-loop state integration.
"""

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
from storm_kit.util_file import get_mpc_configs_path, join_path, load_yaml


def run_mppi(label: str, cat_enabled: bool, goal_pos: np.ndarray, n_steps: int = 100):
    device = torch.device("cuda", 0)
    tensor_args = {"device": device, "dtype": torch.float32}

    # Temporarily patch the config file to enable/disable CaT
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
        final_err = None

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
            final_err = err

            if step % 20 == 0 or step == n_steps - 1:
                print(f"  [{label}] Step {step:3d}: EE={ee_np.round(4)}, error={err:.4f}m")

        mpc.close()
        return final_err

    finally:
        # Restore original config
        with open(cfg_path, "w") as f:
            yaml.dump(orig_cfg, f, default_flow_style=False)


def main():
    goal_pos = np.array([0.5, 0.2, 0.4], dtype=np.float32)
    n_steps = 100

    print(f"Target: {goal_pos}")
    print(f"=" * 60)

    print(f"\n--- Vanilla MPPI (CaT OFF) ---")
    vanilla_err = run_mppi("Vanilla", cat_enabled=False, goal_pos=goal_pos, n_steps=n_steps)

    print(f"\n--- COSMIK-MPPI (CaT ON) ---")
    cosmik_err = run_mppi("COSMIK", cat_enabled=True, goal_pos=goal_pos, n_steps=n_steps)

    print(f"\n{'=' * 60}")
    print(f"Final comparison:")
    print(f"  Vanilla MPPI:  error = {vanilla_err:.4f}m")
    print(f"  COSMIK-MPPI:   error = {cosmik_err:.4f}m")


if __name__ == "__main__":
    main()
