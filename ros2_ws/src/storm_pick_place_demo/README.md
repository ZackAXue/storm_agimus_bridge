# `storm_pick_place_demo`

Pick-and-place demo for Franka Panda using:

- High-level planner: STORM MPPI via `storm_agimus_bridge`
- Low-level controller: `linear_feedback_controller` (ros2_control torque LFC)
- Visualization: RViz2 + TF + markers

## Prerequisites

- ROS 2 Humble
- System Python can import Isaac Sim + Isaac Lab:
  - `python -c "import isaacsim, isaaclab; print('ok')"`
- STORM repo available at `/workspace/storm` (launch files set `STORM_ROOT` + `PYTHONPATH` automatically)

## Build

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_agimus_bridge storm_pick_place_demo
source install/setup.bash
```

## Run (Simulation)

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
source install/setup.bash

# If controller activation fails (common when the ROS 2 daemon is misbehaving in this environment):
ros2 daemon stop

ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true
```

Notes:

- `storm_agimus_bridge` publishes `control` (`linear_feedback_controller_msgs/Control`) which drives the torque LFC.
- Tune MPPI + LFC parameters in `storm_agimus_bridge/config/storm_mppi_planner_params.yaml`.
- Useful launch arguments:
  - `task:=floor|shelf|shelf_mustard_retreat|shelf_mustard_direct`
  - `diff:=true` enables diffusion warm-start and publishes `/storm_pick_place/diff_warmstart_path`, `/storm_pick_place/diff_warmstart_path_spline`, and `/storm_pick_place/diff_warmstart_cursor`.
  - `pth:=true` enables PTH-MPPI; it requires `diff:=true`. Use `pth_scale_mode:=scalar|per_joint` and `pth_apply_to:=dense|knot` to select the mode.
  - `viz_rollouts:=true` publishes top-K MPPI rollout paths to `/storm_pick_place/mppi_rollouts` for RViz debugging.
  - `n_cycles:=N` stops after `N` cycles; `-1` preserves the configured loop behavior.

Example with Diff-MPPI, PTH-MPPI, and rollout visualization:

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true \
  task:=shelf_mustard_direct diff:=true pth:=true \
  pth_scale_mode:=per_joint pth_apply_to:=dense viz_rollouts:=true
```

## Run (Real Robot)

Safety gate is disabled by default. The robot only moves when `enable_motion:=true`.

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
source install/setup.bash

ros2 launch storm_pick_place_demo pick_place_real.launch.py \
  enable_motion:=true with_rviz:=true
```

## Run (Real Robot — Reach Back Demo)

A simplified demo that extends the arm forward and retracts it back in a loop. No gripper, no object tracking.

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
source install/setup.bash

ros2 launch storm_pick_place_demo reach_back_real.launch.py \
  robot_ip:=<ROBOT_IP> arm_id:=fer enable_motion:=true with_rviz:=true
```

Tune the extend/retract poses and dwell time in `config/reach_back_task_manager_params.yaml`.

## Key Topics

- Input state: `sensor` (`linear_feedback_controller_msgs/Sensor`)
- Planner output: `control` (`linear_feedback_controller_msgs/Control`)
- Task goals: `/goal_pose` (`geometry_msgs/PoseStamped`) (published by the task manager)
- Objects: `/storm_pick_place/objects_markers` (`visualization_msgs/MarkerArray`)

## Troubleshooting

- Controller never activates / no `sensor`:
  - Run `ros2 daemon stop` and relaunch.
- STORM fails to import under `ros2 launch`:
  - Ensure `/workspace/storm` exists and `storm_kit/` is present.
  - Launch files set `STORM_ROOT=/workspace/storm` and prepend it to `PYTHONPATH`.
