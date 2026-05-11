# Diff-MPPI 8D Gripper Event Progress

Date: 2026-05-07

This note records the current implementation state for the 8D diffusion model
that predicts arm joints plus gripper width, and how it is connected to
Diff-MPPI and the pick-place task manager.

## Launch Under Debug

```bash
cd /workspace/ros2_ws
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true \
  task:=shelf_mustard_retreat diff:=true pth:=false viz_rollouts:=true
```

The branch under active development is:

```text
diff-mppi-8d-gripper-events
```

## Current Model And Dataset

The diffusion config now points at the 8D checkpoint:

```text
/workspace/pb_diff/logs/franka8d-real-handeye-q-cmd-g-pad10-v0/diffusion/franka_ddpm_cfg_real_handeye_8d_pad10_H76_T100/state_95000.pt
```

The dataset root is:

```text
/workspace/arm-dp/dataset/run_handeye_20260506_data_001_035_with_gripper
```

The dataset episodes provide:

- `q_cmd`: arm command trajectory, shape `(T, 7)`.
- `gripper_q`: two Franka finger values, shape `(T, 2)`.

For the 8D model input/output, the loader appends one gripper-width channel:

```python
g = mean(gripper_q, axis=1)
x = [q_cmd, g]
```

The dataset endpoints are not trimmed. Only the diffusion model output is
trimmed by `sample_head_trim`.

## Important Fixes Already Made

### 1. 8D Endpoint Loading

The previous loader returned only 7D dataset endpoints even when the model
expected 8D observations. That caused endpoint/model dimension mismatch and
could prevent a valid diffusion warm-start sample.

Now `_load_dataset_endpoints(...)` returns either:

- `(7,)` for arm-only datasets.
- `(8,)` for datasets with `gripper_q`.

### 2. 8D Normalization

The normalizer now supports both 7D and 8D observations:

```text
7D: Franka joint limits
8D: Franka joint limits + gripper width [0.0, 0.04]
```

### 3. Trim Only Diffusion Output

The 8D checkpoint was trained with padding at the beginning. The current config
uses:

```yaml
diff_warmstart.sample_head_trim: 10
```

This removes the first 10 samples from the sampled diffusion trajectory after
sampling. It does not trim the dataset.

### 4. Extract Gripper Events From Diffusion Output

The sampled diffusion trajectory is stored as:

```text
x_nom: (H, 8) = [q_arm_7, gripper_width]
```

Event extraction uses the gripper-width channel:

- `close_idx`: first sustained sample where `gripper_width <= close_threshold`
  after an open segment and after the configured approach fraction.
- `open_idx`: first sustained sample where `gripper_width >= open_threshold`
  after close.

Current thresholds:

```yaml
diff_warmstart.gripper_close_threshold: 0.023
diff_warmstart.gripper_open_threshold: 0.037
diff_warmstart.gripper_event_hold_samples: 2
diff_warmstart.gripper_close_min_fraction: 0.45
diff_warmstart.gripper_event_search_ahead: 8
```

The close threshold was lowered from `0.032` to avoid selecting the first
partial-close sample, but kept above the recorded mustard-grasp minimum range
(`~0.018-0.023`). The minimum fraction keeps close selection near the deep
reach at the end of the approach half of the trajectory.

### 5. Diffusion Visualization

The bridge publishes diffusion path/cursor diagnostics:

```text
/storm_pick_place/diff_warmstart_path
/storm_pick_place/diff_warmstart_path_spline
/storm_pick_place/diff_warmstart_cursor
```

The `/storm_pick_place/diff_gripper_event_markers` visualization was removed.
Gripper close/open events remain index-triggered, but there is no separate
RViz marker for those events.

### 6. Event Timing Diagnostic

On successful diffusion arming, the bridge logs:

```text
diff gripper event indices: close_idx=... open_idx=... n_waypoints=...
```

Interpretation:

- `close_idx` and `open_idx` come from the 8D diffusion gripper-width channel.
- `/storm_pick_place/diff_warmstart_cursor_idx` reports actual robot progress
  through the diffusion waypoints and is used to trigger close/open.

## Current Gripper Control Design

The key decision is that the close/open command should come from the diffusion
prediction itself, not from reaching the visualized grasp/place pose.

The task manager previously waited for `GRASP` convergence before entering
`close_gripper`. In the observed failure, `GRASP` never converged, so the
gripper never closed.

Now the bridge publishes event indices and a live cursor index:

```text
/storm_pick_place/diff_gripper_event_indices
/storm_pick_place/diff_warmstart_cursor_idx
```

`/storm_pick_place/diff_gripper_event_indices` is a `Float32MultiArray`:

```text
[close_idx, open_idx, n_waypoints]
```

`/storm_pick_place/diff_warmstart_cursor_idx` is a `Float32`:

```text
current actual-progress diffusion waypoint index
```

This cursor is projected from the measured robot joint state onto the sampled
diffusion waypoints. The MPPI reference cursor still advances by control time,
but the gripper trigger no longer fires just because the reference advanced
while the robot was lagging.

The task manager logic is:

- During `GRASP`, if `cursor_idx >= close_idx`, enter `close_gripper`.
- During `PLACE`, if `cursor_idx >= open_idx`, enter `open_gripper`.
- `/goal_pose` remains the task semantic goal: pick during `GRASP`, then
  place/open during `PLACE` after the close phase. Diffusion event poses are
  diagnostics; they no longer override the task-manager goal.
- Pose convergence is still a fallback, but diffusion gripper events are no
  longer blocked by pose convergence.

This is intentionally index-based, not wall-clock-time based.

## Current Runtime Observation

From the latest `bug.log` inspection:

- Diffusion warm-start arms and publishes diagnostics.
- Task manager reaches `pregrasp`.
- Task manager enters `grasp`.
- `GRASP` does not converge:

```text
Waiting for GRASP convergence: pos_err ~= 0.36-0.37 m
```

- Before the cursor-index trigger was added, this prevented entering
  `close_gripper`.
- The sample in that run had no place/open event:

```text
diff gripper event pose unavailable for place/open (idx=None)
```

After the cursor-index trigger, the expected log when close fires is:

```text
Diffusion close event reached: cursor_idx=..., close_idx=.... Entering close_gripper.
```

## Files Touched In This Work

Bridge package:

```text
/workspace/ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py
/workspace/ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py
/workspace/ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params_diff.yaml
/workspace/ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py
```

Pick-place demo:

```text
/workspace/ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py
/workspace/ros2_ws/src/storm_pick_place_demo/rviz/pick_place.rviz
```

## Verification So Far

Syntax checks passed:

```bash
python3 -m py_compile \
  /workspace/ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py \
  /workspace/ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py

python3 -m py_compile \
  /workspace/ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py
```

Focused diffusion warm-start tests passed:

```bash
cd /workspace/ros2_ws/src/storm_agimus_bridge
python3 -m pytest test/test_diff_warmstart.py -q -m 'not slow'
```

Result:

```text
5 passed, 3 deselected
```

The full test file without `-m 'not slow'` can fail if `PYTHONPATH` does not
include `/workspace/pb_diff`, because slow tests load mounted diffusion
checkpoints.

## Next Debug Steps

1. Rebuild/source the ROS workspace.

```bash
cd /workspace/ros2_ws
colcon build --symlink-install
source /workspace/ros2_ws/install/setup.bash
```

2. Run the shelf mustard launch again with `diff:=true pth:=false`.

3. Check the log for:

```text
diff gripper event indices: close_idx=... open_idx=... n_waypoints=...
Diffusion close event reached: cursor_idx=..., close_idx=...
Commanding gripper close: ...
```

4. If close/open fires at the wrong physical location, inspect
   `diff_warmstart_cursor_idx` versus `close_idx`/`open_idx` and the robot's
   tracking lag relative to `/storm_pick_place/diff_warmstart_cursor`.

5. If RViz appears inconsistent, compare `/goal_pose`,
   `/storm_pick_place/diff_warmstart_path_spline`, and the live robot TF.

6. If `GRASP` remains far from the pick goal, debug MPPI tracking and collision
   constraints. The gripper should now still close at the diffusion-predicted
   cursor index, but grasp quality may still be poor if the arm is not actually
   near the object when the event fires.
