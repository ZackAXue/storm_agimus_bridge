#!/usr/bin/env python3
"""Standalone test: MPPI controller without Isaac Sim.

Demonstrates that given a 3D target position, STORM MPPI can compute
joint commands to move the Franka arm to that position.
No physics simulation — just the MPPI planning loop with open-loop
state integration.
"""

import sys
from pathlib import Path

import numpy as np
import torch

torch.multiprocessing.set_start_method("spawn", force=True)

# Ensure storm_kit is importable
_STORM_ROOT = Path("/workspace/storm")
if str(_STORM_ROOT) not in sys.path:
    sys.path.insert(0, str(_STORM_ROOT))

from storm_kit.mpc.task.reacher_task import ReacherTask


def main():
    device = torch.device("cuda", 0)
    tensor_args = {"device": device, "dtype": torch.float32}

    # 1. Create MPPI controller
    mpc = ReacherTask(
        task_file="franka_reacher.yml",
        robot_file="franka.yml",
        world_file="collision_primitives_3d.yml",
        tensor_args=tensor_args,
    )
    print("ReacherTask created OK")

    # 2. Get initial EE pose from robot's default config
    init_state = mpc.exp_params["model"]["init_state"]
    n_dofs = len(init_state)
    init_q = torch.tensor(init_state, **tensor_args).unsqueeze(0)
    init_qd = torch.zeros_like(init_q)
    ee_pos, ee_rot = mpc.controller.rollout_fn.dynamics_model.robot_model.compute_forward_kinematics(
        init_q, init_qd, link_name="ee_link"
    )
    print(f"Initial EE position: {ee_pos.squeeze().cpu().numpy().round(4)}")

    # 3. Set target: a 3D position (this is what the instructor would give)
    goal_pos = np.array([0.5, 0.2, 0.4], dtype=np.float32)
    goal_rot = ee_rot.squeeze(0).cpu().numpy()  # keep current orientation
    mpc.update_params(goal_ee_pos=goal_pos, goal_ee_rot=goal_rot)
    print(f"Target EE position:  {goal_pos}")
    print(f"---")

    # 4. Run MPPI loop (open-loop: feed back the commanded state)
    state = {
        "position": np.array(init_state, dtype=np.float32),
        "velocity": np.zeros(n_dofs, dtype=np.float32),
        "acceleration": np.zeros(n_dofs, dtype=np.float32),
    }

    n_steps = 100
    control_dt = float(mpc.exp_params["control_dt"])

    for step in range(n_steps):
        t_step = step * control_dt
        cmd = mpc.get_command(t_step, state, control_dt=control_dt, WAIT=True)

        # Update state with commanded values (open-loop integration)
        state["position"] = np.array(cmd["position"], dtype=np.float32)
        state["velocity"] = np.array(cmd["velocity"], dtype=np.float32)

        # Compute current EE position for monitoring
        q_t = torch.tensor(cmd["position"], **tensor_args).unsqueeze(0)
        qd_t = torch.zeros_like(q_t)
        ee_now, _ = mpc.controller.rollout_fn.dynamics_model.robot_model.compute_forward_kinematics(
            q_t, qd_t, link_name="ee_link"
        )
        ee_np = ee_now.squeeze().cpu().numpy()
        err = np.linalg.norm(ee_np - goal_pos)

        if step % 10 == 0 or step == n_steps - 1:
            print(f"Step {step:3d}: EE={ee_np.round(4)}, error={err:.4f}m")

    mpc.close()

    final_err = np.linalg.norm(ee_np - goal_pos)
    print(f"---")
    print(f"Final EE position: {ee_np.round(4)}")
    print(f"Final error:       {final_err:.4f}m")
    if final_err < 0.05:
        print("SUCCESS: Arm reached within 5cm of target!")
    else:
        print(f"NOTE: Arm has not fully converged (open-loop, no physics sim)")


if __name__ == "__main__":
    main()
