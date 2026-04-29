# Joint-space reset between pick-place cycles (`cycle_mode: joint_home`)

**Date:** 2026-04-29
**Status:** Draft

## Goal

Between pick-and-place cycles, drive the Franka arm joints back to a settable
initial joint configuration so each trajectory begins from the same `q0`. This
is needed for trajectory-collection consistency: the dataset recorder can then
slice episodes that all share an identical start state.

The current shelf task uses `cycle_mode: reset`, which calls
`ign service /world/empty/control reset:{all:true}` and optionally restarts
RViz. That path does not actually reset the arm — Gazebo's world reset doesn't
unwind the LFC controller's last commanded setpoint, so the arm holds wherever
it ended the previous cycle. The "restart rviz" knob masked the symptom
visually but didn't change physics.

This spec replaces the `reset` cycle mode with a new `joint_home` cycle mode
that bypasses STORM/LFC for the homing leg, drives joints via a temporarily
activated `joint_trajectory_controller`, then hands control back to LFC for
the next cycle. **Sim only.** No collision-aware retreat — straight from
`OPEN` into the joint-space ramp.

## Constraints

- **Real-robot launch (`pick_place_real.launch.py`) is not modified.** Sim
  only. Real-robot configs continue to use their existing cycle modes.
- **Floor task is unchanged.** It uses `cycle_mode: swap`; no behavior change.
- **Existing demo entry points are unchanged at default args.** Running
  `ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py
  armed:=true with_rviz:=true` (no `task:=` arg) still loads the floor task
  and behaves identically to today.
- **Exact joint reproducibility.** Each cycle starts at the same
  `home_joint_position` to numerical precision (within JTC's stopped-velocity
  tolerance, i.e. mrad-level).

## Cycle phase sequence

New sequence, triggered by `cycle_mode: joint_home`:

```
PREGRASP → GRASP → CLOSE → LIFT → PREPLACE → PLACE → OPEN → JOINT_HOME → PREGRASP …
```

The `JOINT_HOME` phase replaces the previous `RESET` step. There is no
`RETREAT` phase between `OPEN` and `JOINT_HOME` — the JTC ramps joints through
free space, and since the demo runs only in sim, ignoring shelf collision
during homing is acceptable.

The existing `swap` and `home` cycle modes are unchanged. The `reset` cycle
mode is removed (see "Cleanup" below).

## File map

| File | Action | Purpose |
|---|---|---|
| `ros2_ws/src/agimus_demos_common/agimus_demos_common/config/franka/controllers.yaml` | **Modify** | Add `home_joint_trajectory_controller` entry (`joint_trajectory_controller/JointTrajectoryController`) listing the 7 fer joints + position command/state interfaces. Loaded *inactive* — does not affect real-robot startup behavior. |
| `ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py` | **Modify** | Add a `controller_manager spawner --inactive` for the new controller, gated on the same `OnProcessExit` handler that launches planner/task nodes. Sim launch only. |
| `ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py` | **Modify** | Add `JOINT_HOME` phase + sub-state machine, new params, controller-switch service client, JTC action client. Delete the old `RESET` phase, `_do_gz_reset`, `_restart_rviz`, and associated state. |
| `ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml` | **Modify** | `cycle_mode: reset → joint_home`; drop `reset_service` / `restart_rviz_on_reset` / `reset_settle_sec`; add `home_joint_position`, `joint_home_duration_sec`, `joint_home_settle_sec`. |
| `ros2_ws/src/storm_pick_place_demo/package.xml` | **Modify** | Add `<exec_depend>controller_manager_msgs</exec_depend>` and `<exec_depend>control_msgs</exec_depend>` (new IDL imports for switch service + FollowJointTrajectory action). |

## Controller config

Add to `agimus_demos_common/config/franka/controllers.yaml` under the
`controller_manager.ros__parameters:` block, alongside the existing
`joint_state_broadcaster`, `gripper_action_controller`, etc.:

```yaml
controller_manager:
  ros__parameters:
    home_joint_trajectory_controller:
      type: joint_trajectory_controller/JointTrajectoryController
```

And as a top-level entry:

```yaml
home_joint_trajectory_controller:
  ros__parameters:
    joints:
      - fer_joint1
      - fer_joint2
      - fer_joint3
      - fer_joint4
      - fer_joint5
      - fer_joint6
      - fer_joint7
    command_interfaces: [position]
    state_interfaces:   [position, velocity]
    allow_partial_joints_goal: false
    constraints:
      stopped_velocity_tolerance: 0.05
      goal_time: 1.0
```

Hardcoded `fer_*` joint names match the existing pattern in
`linear_feedback_controller_params.yaml` (which also hardcodes `fer_joint1..7`)
and `controllers.yaml` (`fer_finger_joint1` for the gripper). Multi-arm
support is out of scope.

## Launch wiring (sim only)

In `pick_place_sim_isaacsim.launch.py`, add a spawner Node that loads the new
controller in `--inactive` state:

```python
home_jtc_spawner = Node(
    package="controller_manager",
    executable="spawner",
    arguments=[
        "home_joint_trajectory_controller",
        "--controller-manager", "/controller_manager",
        "--inactive",
    ],
    parameters=[{"use_sim_time": True}],
    output="screen",
)
```

Append `home_jtc_spawner` to the `on_exit=[…]` list of the existing
`OnProcessExit(target_action=wait_for_non_zero_joints_node, …)` handler so it
spawns alongside `object_manager_node`, `storm_planner_node`, `task_node` once
joint_states are flowing.

`--inactive` ensures the JTC is loaded + configured but does not claim
command interfaces from the LFC chain at startup. The task manager's
`switch_controller` call activates it on demand and deactivates it after the
ramp completes.

The real-robot launch (`pick_place_real.launch.py`) is unchanged. Even though
the controller entry is in shared `controllers.yaml`, no spawner activates it
in the real-robot launch, so it is never loaded into the controller_manager
on the real robot.

## Task manager changes

### New parameters

Added to `_declare_parameters` and `_get_params`:

| Param | Type | Default | Purpose |
|---|---|---|---|
| `home_joint_position` | `double[7]` | `[0.0, -0.78, 0.0, -2.35, 0.0, 1.57, 0.78]` | Target joints for `JOINT_HOME` (matches URDF `initial_joint_position` arg in `franka_description/robots/fer/fer.urdf.xacro`). |
| `joint_home_duration_sec` | `double` | `4.0` | JTC trajectory ramp time. |
| `joint_home_settle_sec` | `double` | `0.5` | Dwell after action result before switching back to LFC, lets the JTC's last setpoint settle. |
| `joint_home_trajectory_controller_name` | `string` | `"home_joint_trajectory_controller"` | Action / switch_controller name. Matches the controllers.yaml entry. |
| `lfc_controller_names` | `string[]` | `["linear_feedback_controller", "joint_state_estimator"]` | Deactivate-order = list-order; activate-order = reversed. Matches the chained-controller dependency in `linear_feedback_controller_params.yaml`. |
| `joint_names` | `string[7]` | `["fer_joint1", "fer_joint2", "fer_joint3", "fer_joint4", "fer_joint5", "fer_joint6", "fer_joint7"]` | Joints sent in the FollowJointTrajectory goal. Order must match `home_joint_position`. |

### `Phase` enum

- Add `JOINT_HOME = "joint_home"`.
- Remove `RESET = "reset"`.

### `cycle_mode` parameter

- Update the parameter description: drop `'reset' = call gz-sim WorldControl…`,
  add `'joint_home' = drive arm to home_joint_position via JTC between cycles`.
- The shelf yaml sets `cycle_mode: joint_home`; the floor yaml continues to
  use `swap`; the `home` mode (Cartesian home pose) is untouched.

### `_advance_from`

After `OPEN`, the existing branch reads:

```python
if self._phase == Phase.CLOSE:
    next_phase = Phase.LIFT
elif self._params.cycle_mode == "reset":
    next_phase = Phase.RESET
else:
    next_phase = Phase.RETREAT
```

Replace with:

```python
if self._phase == Phase.CLOSE:
    next_phase = Phase.LIFT
elif self._params.cycle_mode == "joint_home":
    next_phase = Phase.JOINT_HOME
else:
    next_phase = Phase.RETREAT
```

And replace the existing `_advance_from(RESET)` branch with
`_advance_from(JOINT_HOME)`: same semantics — increment `_completed_cycles`,
either `_enter_phase(PREGRASP)` if `loop_forever`, otherwise `Phase.DONE`.

### `JOINT_HOME` sub-state machine

The phase runs inside the existing `_tick` 0.05 s timer (same single-threaded
event loop as the previous `RESET` phase) so we don't introduce an executor.
Sub-state is tracked with rclpy futures + an internal enum `_JointHomeStep`.

```
JOINT_HOME entered (in _enter_phase)
  - cancel any leftover futures
  - call /controller_manager/switch_controller (async):
      deactivate=[linear_feedback_controller, joint_state_estimator]
      activate=[]
      strictness=BEST_EFFORT
      activate_asap=False
  - step = AWAIT_DEACTIVATE_LFC

In _tick (JOINT_HOME branch, dispatched on step):

  AWAIT_DEACTIVATE_LFC:
    - if !future.done: return
    - on success: call switch_controller again:
        activate=[home_joint_trajectory_controller]
        deactivate=[]
      step = AWAIT_ACTIVATE_JTC

  AWAIT_ACTIVATE_JTC:
    - if !future.done: return
    - on success: send FollowJointTrajectory goal via action client:
        joint_names = self._params.joint_names
        points = [JointTrajectoryPoint(
                    positions=self._params.home_joint_position,
                    velocities=[0.0]*7,
                    time_from_start=Duration(sec=int(d), nanosec=...))]
      step = AWAIT_SEND_GOAL
    - on failure: log error, _enter_phase(DONE), return

  AWAIT_SEND_GOAL:
    - if !goal_handle_future.done: return
    - on accepted: store result_future, step = AWAIT_TRAJ_RESULT
    - on rejected: log error, _enter_phase(DONE), return

  AWAIT_TRAJ_RESULT:
    - if !result_future.done: return
    - on success: record settle_started_wall = time.time(), step = AWAIT_SETTLE
    - on failure: log error, _enter_phase(DONE), return

  AWAIT_SETTLE:
    - if (time.time() - settle_started_wall) < joint_home_settle_sec: return
    - call switch_controller:
        deactivate=[home_joint_trajectory_controller]
        activate=[joint_state_estimator, linear_feedback_controller]
      step = AWAIT_SWITCH_BACK

  AWAIT_SWITCH_BACK:
    - if !future.done: return
    - on success: _advance_from(JOINT_HOME)   # → PREGRASP if loop_forever
    - on failure: log error, _enter_phase(DONE), return
```

**Why two switch calls per direction (deactivate-then-activate, not combined):**
ros2_control's `switch_controller` with strictness `STRICT` rejects mixed
activate+deactivate sets when chained-controller graphs are involved (the
joint_state_estimator → linear_feedback_controller chain qualifies). Doing it
in two separate calls with `BEST_EFFORT` avoids that and gives clearer error
messages on partial failure. The cost is one extra round-trip per direction
(~4 service calls total per cycle); negligible compared to the 4 s ramp.

**Fresh STORM goal on switchback:** after `AWAIT_SWITCH_BACK` succeeds and
`_advance_from(JOINT_HOME)` runs, the next `_tick` enters `PREGRASP` and
`_compute_phase_goal(PREGRASP)` publishes the pick goal as today. STORM
replans from current sensor state (it subscribes to `/joint_states`
continuously), and LFC takes over from the new `q0`. No special "kick STORM"
plumbing.

### Error semantics

Any service or action failure during `JOINT_HOME` logs an `error` line
identifying the step (e.g. `"JOINT_HOME failed at AWAIT_ACTIVATE_JTC: ..."`)
and transitions to `Phase.DONE`. This matches the existing `RESET` phase
error handling: the operator notices the failure in logs, ctrl-C's the demo,
and relaunches.

We deliberately do **not** try to auto-recover (e.g. attempt to reactivate
LFC after a JTC failure) because the controller_manager state at that point
is uncertain — best to halt and surface the failure.

### rclpy plumbing

- `self._switch_client = self.create_client(SwitchController, "/controller_manager/switch_controller")`
- `self._jtc_action_client = ActionClient(self, FollowJointTrajectory, f"/{joint_home_trajectory_controller_name}/follow_joint_trajectory")`
- Imports: `from controller_manager_msgs.srv import SwitchController`, `from control_msgs.action import FollowJointTrajectory`, `from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint`, `from rclpy.action import ActionClient`, `from builtin_interfaces.msg import Duration`.

The service and action clients are created once in `__init__` (after the
existing tf_listener / publisher / gripper setup). No `wait_for_service` /
`wait_for_server` is needed at construction — the service/action calls
happen well after startup (post-PLACE), giving controller_manager and the
JTC plenty of time to be ready.

## Cleanup (delete)

The old `RESET` cycle mode and rviz-restart workaround are dead code with
this design. In `pick_place_task_manager_node.py`, delete:

- `Phase.RESET` enum value.
- `_do_gz_reset()` and `_restart_rviz()` methods.
- State fields: `_reset_thread`, `_reset_returncode`, `_reset_stderr`,
  `_reset_completed_wall`.
- Params (declarations + `TaskParams` fields + `_get_params` reads):
  `reset_service`, `reset_settle_sec`, `restart_rviz_on_reset`,
  `rviz_config_path`.
- The `RESET` branches in `_tick` (lines ~330–356 of the current file),
  `_enter_phase` (the `Phase.RESET` block), and `_advance_from`
  (the `Phase.RESET` branch).
- The `cycle_mode == "reset"` branch in the OPEN advance logic
  (replaced by `cycle_mode == "joint_home"` per above).
- `import subprocess` and `import os` if no other use remains in the file.
- Update the `cycle_mode` parameter docstring: drop the `'reset' = …`
  description, add `'joint_home' = drive arm to home_joint_position via JTC
  between cycles (sim only)`.

In `pick_place_task_manager_params_shelf.yaml`, drop:

- `reset_service: /world/empty/control`
- `reset_settle_sec: 5.0`
- `restart_rviz_on_reset: true`

Replace `cycle_mode: reset` with `cycle_mode: joint_home` and add the new
`home_joint_position`, `joint_home_duration_sec`, `joint_home_settle_sec`
keys (defaults can be omitted; only override if the shelf task wants
non-default values).

The floor task config (`pick_place_task_manager_params.yaml`) does not use
any of these `reset_*` keys, so no change there.

## Validation

Run from a fresh shell:

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
cd /workspace/ros2_ws && colcon build --symlink-install \
    --packages-select storm_pick_place_demo agimus_demos_common
source /workspace/ros2_ws/install/setup.bash
```

Then in order:

1. **Floor regression.**
   `ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py
   armed:=true with_rviz:=true gz_headless:=true` (no `task:=` arg).
   Expect identical behavior to today: `cycle_mode: swap` ping-pong between
   pick and place. No `JOINT_HOME` log lines. No new controller activation
   in `ros2 control list_controllers` output (the
   `home_joint_trajectory_controller` is loaded but inactive).

2. **Cycle 1 — pick → place → joint home.** Same launch with `task:=shelf`.
   Watch one full cycle:
   - Pick → grasp → lift → preplace → place → open completes as before.
   - On entering `JOINT_HOME`, log line `"Entering phase: joint_home"`.
   - Subsequent log lines confirm switch_controller success and
     FollowJointTrajectory acceptance.
   - Arm ramps over ~4 s to: shoulder rotated to 0, elbow up, wrist neutral.
   - After the settle dwell, log line confirms switch back to LFC.
   - `ros2 topic echo /joint_states --once` immediately after the ramp
     completes: each of `fer_joint1..7` is within 5e-3 rad of the
     `home_joint_position` value.

3. **Cycle 2 reproducibility.** Continue running into a second cycle.
   Snapshot `/joint_states` immediately after the second `JOINT_HOME`
   settle (same settle time as cycle 1) and compare to cycle 1's snapshot.
   Per-joint absolute difference < 1e-3 rad.

4. **STORM resume.** After `JOINT_HOME` completes, the next `PREGRASP` goal
   publishes and STORM drives the arm to the pick pose without
   "controller not configured" or "claim conflict" errors in the
   controller_manager log. The arm executes the second pick.

5. **Failure mode sanity.** `pkill -SIGTERM ros2_control_node` partway
   through `JOINT_HOME` (during the ramp). Verify the task manager logs
   `"JOINT_HOME failed at <step>: ..."` and stops at `Phase.DONE` rather
   than hanging. (Demo can then be ctrl-C'd and relaunched.)

If validation step 2 or 3 fails because the JTC overshoots or oscillates
near the goal joints, tighten `constraints.stopped_velocity_tolerance` in
controllers.yaml or increase `joint_home_duration_sec` in the shelf yaml.
Either lever is a single-line tweak with its own commit.

## Out of scope

1. **Real-robot variant (`pick_place_real.launch.py`).** Sim only here. The
   joint_home cycle mode is not safe on a real Franka without first
   retreating from the workspace (collisions during JTC ramp).
2. **Multi-arm / non-`fer_` arm IDs.** Joint names are hardcoded `fer_joint1..7`,
   matching the existing pattern in `controllers.yaml` and
   `linear_feedback_controller_params.yaml`.
3. **Trajectory recording during the JOINT_HOME ramp.** The
   `mppi_dataset_recorder` segments by `Phase` enum; adding `JOINT_HOME` to
   the enum lets the recorder filter or classify HOME segments per its own
   rules. This spec does not modify the recorder.
4. **STORM joint-posture cost tuning to bias IK toward
   `home_joint_position`.** Joint reset directly via JTC supersedes that
   approach.
5. **A "soft" home mode that uses STORM Cartesian planning to a home pose**
   (i.e. the existing `cycle_mode: home`). Already exists; not modified.
6. **Reset of any non-arm state** (cube positions, sim time, gripper width
   beyond the existing `OPEN` phase). Cubes here are RViz markers, not
   physical bodies; sim-time reset is unnecessary for trajectory collection.

## Acceptance criteria

Spec is satisfied when:

- `home_joint_trajectory_controller` exists in
  `agimus_demos_common/config/franka/controllers.yaml` with the seven
  `fer_joint1..7` joints, `position` command interface, and
  `position`+`velocity` state interfaces.
- `pick_place_sim_isaacsim.launch.py` spawns the controller with
  `--inactive`, gated on `wait_for_non_zero_joints_node` exit.
- `pick_place_task_manager_node.py` defines a `JOINT_HOME` phase with the
  sub-state machine described above, and the old `RESET` phase + rviz
  restart code is removed.
- `pick_place_task_manager_params_shelf.yaml` sets `cycle_mode: joint_home`
  and no longer references `reset_service` / `reset_settle_sec` /
  `restart_rviz_on_reset`.
- Validation steps 1, 2, 3, 4, 5 above all pass.
- Real-robot launch behavior is unchanged.
