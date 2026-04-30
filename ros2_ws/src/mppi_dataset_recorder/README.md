# mppi_dataset_recorder

Passive ROS 2 node that records successful A→B pick-and-place trajectories
from `storm_pick_place_demo` into per-episode HDF5 files for diffuser
behavioral-cloning training.

See `docs/superpowers/specs/2026-04-27-mppi-diffuser-dataset-collection-design.md`
for the full design spec, and `docs/mppi_diffuser_dataset_status.md` for the
current implementation status and operator notes.

## Run a collection

The launch wrapper composes the existing pick-and-place demo (Gazebo backend,
launched by `pick_place_sim_isaacsim.launch.py`) with a passive recorder node.

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

OUTDIR=/workspace/data/cosmik_diffuser/run_$(date +%Y%m%d_%H%M%S)
ros2 launch mppi_dataset_recorder collect.launch.py \
    n_cycles:=100 \
    output_dir:=$OUTDIR
```

Note: `/workspace/` is the bind mount in this Docker setup, so files there are
host-accessible. Avoid `/root/` and `$HOME` — those live in the container's
writable layer and are awkward to reach from the host / VSCode.

For unattended long runs, wrap the launch in tmux so SSH disconnects don't
kill it:

```bash
tmux new -s collect
# inside tmux:
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
OUTDIR=/workspace/data/cosmik_diffuser/run_$(date +%Y%m%d_%H%M%S)
ros2 launch mppi_dataset_recorder collect.launch.py n_cycles:=1000 output_dir:=$OUTDIR
# Detach: Ctrl-B then D. Reattach: tmux attach -t collect
```

### What to expect

- ~22 s per cycle. `n_cycles=100` ≈ 37 min, `n_cycles=1000` ≈ 6 hours.
- **Exactly half of all cycles are kept**: the task manager runs in `cycle_mode=swap`,
  pingponging A↔B. The recorder filters every other cycle as `drop_wrong_direction`
  because v1 trains only on A→B trips. So `n_cycles=100` → ~50 kept files.
- Filenames preserve the original cycle index, so kept files are
  `ep_0000.h5`, `ep_0002.h5`, `ep_0004.h5`, … (gaps for the dropped odd indices).
- The recorder logs every episode as it finalizes (`kept` or `dropped: <reason>`)
  plus a rolling per-50-cycle summary.

### Cleanup if a run gets stuck

`ros2 launch` sometimes ignores SIGINT under Gazebo. If Ctrl-C doesn't return
the prompt:

```bash
pkill -f "ros2 launch mppi_dataset_recorder"
pkill -f "ign gazebo"
```

(The smoke-test script handles this automatically — see below.)

## Inspect a recorded episode

The `inspect` CLI plots the trajectory for visual sanity-checking:

```bash
RUN_DIR=/workspace/data/cosmik_diffuser/run_20260430_124342

# Multi-panel PNG (3D + summary + phase strip + 7 joint plots)
ros2 run mppi_dataset_recorder inspect $RUN_DIR/ep_0002.h5 \
    --save $RUN_DIR/ep_0002.png --no-show

# Interactive 3D HTML (orbit/zoom in any browser; embeds plotly.js)
ros2 run mppi_dataset_recorder inspect $RUN_DIR/ep_0002.h5 \
    --html $RUN_DIR/ep_0002.html --no-show

# Both at once
ros2 run mppi_dataset_recorder inspect $RUN_DIR/ep_0002.h5 \
    --save $RUN_DIR/ep_0002.png \
    --html $RUN_DIR/ep_0002.html \
    --no-show

# Interactive matplotlib window (requires DISPLAY + working X11)
ros2 run mppi_dataset_recorder inspect $RUN_DIR/ep_0002.h5
```

`inspect` always prints a summary to stdout (direction, ticks, duration,
phases seen, max `|q_cmd - q_meas|` per joint) regardless of `--save` / `--html`.

### Reading the figure

- **3D top-left panel** — currently shows `goal_pose[:, :3]` (the *commanded*
  waypoint sequence from the task manager, ≈5 unique points). It is *not* the
  end-effector path; that requires forward kinematics and is a planned upgrade.
  Phase-colored line segments connect the waypoints. Green/red squares mark
  A/B; black ●/✕ mark t=0/t=end.
- **Summary panel (top-right)** — file metadata + the worst-tracking-error
  diagnostic. Healthy episodes show `max |q_cmd - q_meas|` of ~0.04 rad per
  joint. Episodes with one joint above ~0.5 rad are likely cold-start or
  abort artifacts (see "Quality caveats" below).
- **Phase timeline (full-width strip)** — colored blocks showing which phase
  was active at each moment. Same colors used in the 3D panel and as faint
  backgrounds on the joint panels.
- **Seven joint panels** — one per franka joint, x = time [s], y = angle [rad].
  - 🔵 solid blue = `q_meas` (measured, from `/joint_states`).
  - 🔴 dashed red = `q_cmd` (commanded by STORM, from `/control`). **This
    `q_cmd` signal is the diffuser's training target** (sliding window
    `q_cmd[t : t+50]`).
  - The gap between the two lines = tracking error.

### Spot-check several episodes at once

```bash
for i in 0 2 20 40 80 98; do
    EP=$(printf "$RUN_DIR/ep_%04d.h5" $i)
    [ -f $EP ] && ros2 run mppi_dataset_recorder inspect $EP \
        --save ${EP%.h5}.png \
        --html ${EP%.h5}.html \
        --no-show
done
```

## Validate the HDF5 schema

For schema-only checks (no plot, exit code 0/1/2 for scripting):

```bash
ros2 run mppi_dataset_recorder validate $RUN_DIR/ep_0042.h5
```

## Quality caveats

- **`ep_0000.h5` (the first kept episode of any run) is a cold-start artifact**
  with very large tracking errors (max `|q_cmd - q_meas|` ~0.8–1.1 rad vs ~0.04
  for steady-state episodes). The MPPI planner ramps quickly while the
  controller is still settling. Exclude it from training data, or filter
  programmatically (e.g., drop episodes whose first 50 ticks have RMS tracking
  error above some threshold).
- The `control_dt` HDF5 attribute is hardcoded to 0.02 (50 Hz nominal). The
  storm bridge actually publishes `/control` at ~80–100 Hz in practice — use
  the per-tick `t` dataset for real timing rather than `control_dt`.

## Run the unit test suite

```bash
cd /workspace/ros2_ws
colcon test --packages-select mppi_dataset_recorder --event-handlers console_direct+
colcon test-result --verbose --test-result-base build/mppi_dataset_recorder
```

## Run the smoke test (requires Gazebo + CUDA-capable GPU)

```bash
bash /workspace/ros2_ws/src/mppi_dataset_recorder/test/integration/test_collect_smoke.sh
```

The script launches the full demo for 4 cycles, streams the launch log to
your terminal (and saves it to `/tmp/mppi_recorder_smoke/launch.log`), waits
up to 240 s for the first `ep_*.h5` to appear, runs the validator on it, then
escalates to SIGTERM if `ros2 launch` doesn't respond to SIGINT cleanly.
