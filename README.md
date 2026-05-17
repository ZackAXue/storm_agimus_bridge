# Cosmik MPPI Docker Setup

Docker container for Cosmik MPPI with Isaac Sim, Isaac Lab, STORM, and ROS 2 Humble.

## Prerequisites

- Ubuntu 22.04 host
- NVIDIA RTX-generation GPU (Isaac Sim prerequisite)
- Docker + Docker Compose plugin (`docker compose`)
- NVIDIA driver + NVIDIA Container Toolkit (for `--gpus all`)
- X11 available on host (`/tmp/.X11-unix`, `DISPLAY`)

## Installation / Build

From repository root:

```bash
chmod +x scripts/*.sh
bash scripts/build_all.sh
```

What this does:
1. Populates `./workspace` with pinned source repositories (`populate_workspace.sh`).
2. Builds the Docker image `cosmik-mppi:latest` using `docker/Dockerfile`.
3. Starts container `cosmik-mppi` through `docker/docker-compose.yml` with `./workspace` bind-mounted to `/workspace` inside the container.
4. The container is not removed on exit by default.

## Open / Reconnect Container Shell

From repository root:

```bash
bash scripts/run.sh
```

`scripts/run.sh` behavior:
1. If a matching container is already running, it opens `bash` in it.
2. If a matching container exists but is stopped, it starts it and opens `bash`.
3. If no matching container exists but image `cosmik-mppi` exists, it runs `docker compose -f docker/docker-compose.yml up -d cosmik-mppi` and then opens `bash`.
4. If multiple containers exist from image `cosmik-mppi`, it warns and uses the newest one.

## Manual Commands (Optional)

If you want to run steps separately:

```bash
# 1) Populate workspace
bash scripts/populate_workspace.sh ./workspace

# 2) Build image
docker build -t cosmik-mppi -f docker/Dockerfile .

# 3) Run container
docker compose -f docker/docker-compose.yml run cosmik-mppi
```

## Notes

- Preferred way to enter/re-enter container shell:
  - `bash scripts/run.sh`
- You can also use VS Code: **Dev Containers: Attach to Running Container...** and select `cosmik-mppi`.
- `run_inside_docker.sh` is executed during image build to install dependencies and run `colcon build`.
- Runtime environment variables are set in the image:
  - `STORM_ROOT=/workspace/storm`
  - `PYTHONPATH=/workspace/storm`

## After Entering the Container

Before running ROS 2 commands:

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
```

## Run Pick-and-Place Demo (Simulation)

Floor task (default):

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py armed:=true with_rviz:=true gz_headless:=true
```

Shelf task (place onto the middle slab of the EKENABBEN shelf):

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py armed:=true with_rviz:=true gz_headless:=true task:=shelf
```

Mustard-on-shelf tasks — pick the YCB mustard bottle from the middle layer with a horizontal grasp and place it on the upper layer. Two variants, sharing the same world (`pick_place_world_shelf.yml`) and `object_manager_params_shelf_mustard.yaml`:

```bash
# Variant A — explicit post-grasp retreat. After grasp, the EE backs out of the
# shelf in -x, slides toward the shelf y-center, then approaches the upper layer.
# Phases: grasp -> close_gripper -> postgrasp_retreat -> place -> open_gripper -> retreat
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py armed:=true with_rviz:=true gz_headless:=true task:=shelf_mustard_retreat

# Variant B — no intermediate waypoints. MPPI plans the full grasp -> place
# trajectory in one segment.
# Phases: grasp -> close_gripper -> place -> open_gripper -> retreat
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py armed:=true with_rviz:=true gz_headless:=true task:=shelf_mustard_direct
```

Diff-MPPI, PTH-MPPI, and MPPI rollout visualization are opt-in for the same mustard tasks:

```bash
# Diff-MPPI warm start only. RViz shows the raw/spline warm-start path and cursor.
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py armed:=true with_rviz:=true gz_headless:=true task:=shelf_mustard_retreat diff:=true

# PTH-MPPI: diffusion warm start plus precision-head exploration scaling.
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py armed:=true with_rviz:=true gz_headless:=true task:=shelf_mustard_retreat diff:=true pth:=true pth_scale_mode:=per_joint pth_apply_to:=dense

# Debug MPPI top-K rollout paths in RViz.
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py armed:=true with_rviz:=true gz_headless:=true task:=shelf_mustard_direct diff:=true viz_rollouts:=true

# Pure diffusion-spline execution (no MPPI). Samples one diffusion trajectory at
# arming and tracks the cubic spline directly through the LFC. Used for the
# shelf_tomato task and any future "play the diffusion plan as-is" workflow.
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py armed:=true with_rviz:=true gz_headless:=true task:=shelf_tomato diff:=true controller:=diff_spline
```

Common `pick_place_sim_isaacsim.launch.py` arguments:

| Argument | Default | Choices / notes |
| --- | --- | --- |
| `armed` | `true` | `true` / `false`; when false, planner and gripper commands are disarmed. |
| `with_rviz` | `true` | `true` / `false`; launches the bundled `pick_place.rviz`. |
| `task` | `floor` | `floor`, `shelf`, `shelf_mustard_retreat`, `shelf_mustard_direct`, `shelf_tomato`. |
| `n_cycles` | `-1` | Positive values stop after that many cycles; `-1` preserves YAML loop behavior. |
| `diff` | `false` | Enables diffusion warm-start and uses `storm_mppi_planner_params_diff.yaml`. |
| `controller` | `mppi` | `mppi` runs STORM MPPI; `diff_spline` executes the diffusion-sampled joint spline directly through LFC (no MPPI). Requires `diff:=true`. |
| `pth` | `false` | Enables PTH-MPPI; requires `diff:=true`. |
| `pth_scale_mode` | `per_joint` | `scalar` or `per_joint`. |
| `pth_apply_to` | `dense` | `dense` or `knot`. |
| `viz_rollouts` | `false` | Publishes top-K MPPI rollouts to `/storm_pick_place/mppi_rollouts` for RViz. |

When `diff:=true`, the planner also publishes `/storm_pick_place/diff_warmstart_path`, `/storm_pick_place/diff_warmstart_path_spline`, and `/storm_pick_place/diff_warmstart_cursor`.

Both variants run a single cycle (`loop_forever: false`) and use the YAML-driven `phase_sequence` parameter (see `pick_place_task_manager_params_shelf_mustard_*.yaml`). The phase order can be edited in those files without touching code.

### Cycle behavior

The task manager supports three cycle modes (`cycle_mode` parameter):

- `swap` — pingpong: pick A → place B → pick B → place A → … (floor task default).
- `home` — pick → place → MPPI-driven move to a home pose → repeat, never swapping pick/place targets.
- `reset` — pick → place → call sim reset service → repeat. Intended for dataset collection: every trial starts from an identical initial state (joints + cube). Sim-only. **Shelf task default.**

For `cycle_mode: home`, the home pose is configured via `home_xyzquat: [x, y, z, qx, qy, qz, qw]` in `home_frame`. A safe default is `(0.30, 0.0, 0.50)` top-down — forward of the base, centered, 0.50 m up.

For `cycle_mode: reset`, the task manager calls the gz-sim `WorldControl` service via `ign service` (in a background thread) with `reset.all = true`, immediately after the OPEN phase (RETREAT is skipped). Optionally, RViz is also killed and relaunched so its TF buffer / marker cache aren't left in a stale state by the sim-time rollback that `reset.all` causes.

```yaml
reset_service: /world/empty/control     # gz-sim world control service path
reset_settle_sec: 5.0                   # wall-clock wait after reset before next pregrasp
restart_rviz_on_reset: true             # pkill rviz2 and relaunch it during reset (sim only)
rviz_config_path: ""                    # optional override; empty => storm_pick_place_demo/rviz/pick_place.rviz
```

Notes:
- The world name is part of the service path. If you change the gz world (currently `empty` from `franka_description/worlds/empty.sdf`), update `reset_service`.
- `reset.all` rolls sim time back to 0, which is why we relaunch RViz — its sim-time-stamped buffers would otherwise be future-dated until sim time catches up.
- The relaunched RViz is a detached process not managed by `ros2 launch`. If you Ctrl+C the launch and an `rviz2` lingers, `pkill -x rviz2`.
- The mechanism uses the `ign` CLI directly because `ros_gz_bridge` in Humble can only bridge topics, not services.

Tweak in `ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml`.

## Run Pick-and-Place Demo (Real Robot)

Safety gate is controlled by `enable_motion` (default is `false`). `task:=` selects the same scenario set as the sim launch (`floor`, `shelf`, `shelf_mustard_retreat`, `shelf_mustard_direct`); default is `floor`.

```bash
# Dry run (no motion) — floor task
ros2 launch storm_pick_place_demo pick_place_real.launch.py \
  robot_ip:=172.16.0.2 arm_id:=fer enable_motion:=false with_rviz:=true

# Enable motion — floor task
ros2 launch storm_pick_place_demo pick_place_real.launch.py \
  robot_ip:=172.16.0.2 arm_id:=fer enable_motion:=true with_rviz:=true

# Enable motion (Disable Gripper)
ros2 launch storm_pick_place_demo pick_place_real.launch.py \
  robot_ip:=172.16.0.2 arm_id:=fer enable_motion:=true with_rviz:=true load_gripper:=false

# Mustard-on-shelf, real robot (dry run first; the shelf must be physically
# placed to match pick_place_world_shelf.yml within ~1 cm).
ros2 launch storm_pick_place_demo pick_place_real.launch.py \
  robot_ip:=172.16.0.2 arm_id:=fer enable_motion:=false with_rviz:=true \
  task:=shelf_mustard_retreat
```

## Run Reach-Back Demo (Real Robot)

A simplified demo that extends the arm forward and retracts it back in a loop. No gripper, no object tracking.

```bash
ros2 launch storm_pick_place_demo reach_back_real.launch.py \
robot_ip:=172.16.0.2 arm_id:=fer enable_motion:=true with_rviz:=true
```

Tune the extend/retract poses and dwell time in:
- `/workspace/ros2_ws/src/storm_pick_place_demo/config/reach_back_task_manager_params.yaml`

## Parameter Files

- Planner bridge + MPPI runtime settings:
  - `/workspace/ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml`
- STORM MPPI task file selected by planner (`storm_task_file`):
  - `/workspace/storm/content/configs/mpc/franka_reacher.yml`
- Pick/place phase logic, tolerances, gripper open/close targets:
  - `/workspace/ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params.yaml`
- Pick/place objects poses/sizes, marker topic, barrier object:
  - `/workspace/ros2_ws/src/storm_pick_place_demo/config/object_manager_params.yaml`
- Linear feedback controller gains and controller-side parameters:
  - `/workspace/ros2_ws/src/storm_pick_place_demo/config/linear_feedback_controller_params.yaml`
- Demo launch-level controller and interface parameters:
  - `/workspace/ros2_ws/src/storm_pick_place_demo/config/agimus_controller_params.yaml`
