# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This workspace integrates three projects for GPU-accelerated Franka Panda robot motion planning and control:

- **IsaacLab** (`/workspace/IsaacLab`) — NVIDIA Isaac Sim-based robotics simulation framework (v2.0.2, Python 3.10). Pre-installed and importable as `isaaclab`.
- **STORM** (`/workspace/storm`) — Stochastic Tensor Optimization for Robot Motion. GPU-accelerated MPPI (Model Predictive Path Integral) planner using PyTorch. Installed as `storm_kit` package.
- **ros2_ws** (`/workspace/ros2_ws`) — ROS 2 Humble workspace with 19 packages bridging STORM planning to real/simulated Franka hardware via ros2_control.

## Architecture

```
Isaac Sim / Real Robot
    ↕ [joint states / commands]
franka_hardware (ros2_control plugin) ← libfranka (C++ v0.9.3)
    ↕
linear_feedback_controller (C++, torque-level control with gain matrices)
    ↕ [linear_feedback_controller_msgs/Control]
storm_agimus_bridge (Python, ROS 2 node wrapping STORM MPPI)
    ↕ [goal_pose, object markers]
storm_pick_place_demo (Python, task orchestration + gripper control)
```

STORM computes high-level motion plans (feedforward torques + gain matrices) at ~50 Hz on GPU. The linear feedback controller executes these at hardware rate as a ros2_control chainable controller.

## Build Commands

### STORM
```bash
cd /workspace/storm
pip install -e .
```

### ROS 2 Workspace
```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws

# Build all packages
colcon build --symlink-install

# Build specific package(s)
colcon build --symlink-install --packages-select storm_agimus_bridge storm_pick_place_demo

# Source after building
source install/setup.bash
```

### Run Tests
```bash
# ROS 2 tests
cd /workspace/ros2_ws && colcon test

# Test single package
colcon test --packages-select storm_agimus_bridge

# STORM smoketest
python /workspace/storm/scripts/isaacsim_smoketest_panda.py --headless

# STORM MPPI example
python /workspace/storm/examples/franka_reacher.py --headless --steps 200
```

## Running the Demo

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

# Simulation (Isaac Sim)
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py armed:=true with_rviz:=true gz_headless:=true

# Simulation with diffusion warm-start (shelf_mustard tasks)
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
    task:=shelf_mustard_retreat diff:=true \
    armed:=true with_rviz:=true gz_headless:=true

# Real robot
ros2 launch storm_pick_place_demo pick_place_real.launch.py enable_motion:=true with_rviz:=true
```

## Key ROS 2 Packages

| Package | Language | Role |
|---------|----------|------|
| `storm_agimus_bridge` | Python | Wraps STORM MPPI as a ROS 2 node, publishes Control messages |
| `storm_pick_place_demo` | Python | Pick-and-place task manager, object tracking, gripper client |
| `linear_feedback_controller` | C++ | ros2_control chainable controller (Pinocchio, Eigen) |
| `linear_feedback_controller_msgs` | C++/Python | Control/Sensor message types with Eigen/numpy bindings |
| `agimus_demos_common` | Python | Shared launch utilities, Franka hardware launch helpers |
| `franka_ros2` (multi-pkg) | C++/Python | Hardware interface, descriptions, gripper, MoveIt2 config |
| `libfranka` | C++ | Low-level Franka robot communication (v0.9.3, agimus fork) |

## Key Configuration Files

- `ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml` — MPPI planner config (rate, device, robot/world/task configs, LFC gains)
- `ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params_diff.yaml` — sibling config with `diff_warmstart.enabled: true`; selected when launching with `diff:=true`
- `ros2_ws/src/storm_pick_place_demo/config/` — LFC params, object manager, task manager configs
- `storm/content/configs/` — STORM robot and world configuration YAMLs

## Environment

- `STORM_ROOT=/workspace/storm` (set automatically in launch files)
- Always source `/opt/ros/humble/setup.bash` then `/workspace/ros2_ws/install/setup.bash` before using ROS 2 commands
- STORM requires CUDA-capable GPU and PyTorch with CUDA support
