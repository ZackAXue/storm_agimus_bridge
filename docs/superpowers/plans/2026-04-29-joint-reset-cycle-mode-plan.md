# Joint-space cycle reset (`cycle_mode: joint_home`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a sim-only `cycle_mode: joint_home` to the pick-place task manager that drives the Franka arm back to a settable initial joint configuration (via a temporarily-activated `joint_trajectory_controller`) between cycles, so trajectory data is collected from a reproducible `q0`. Replaces the existing broken `cycle_mode: reset` (gz world reset + rviz restart).

**Architecture:** The task manager adds a new `JOINT_HOME` phase that runs a 6-step rclpy sub-state machine inside the existing 0.05 s `_tick` loop: deactivate the LFC chain → activate a JTC → send a `FollowJointTrajectory` goal → wait for result + settle → switch back to LFC. Two pure-function decisions (`_next_phase_after_open`, `_next_phase_after_joint_home`) are extracted for unit testing; the sub-state machine itself is integration-validated against a running demo.

**Tech Stack:** ROS 2 Humble, rclpy, ros2_control (`controller_manager_msgs/SwitchController`, `control_msgs/FollowJointTrajectory`, `joint_trajectory_controller/JointTrajectoryController`), pytest via `ament_cmake_pytest`, Gazebo Fortress.

**Spec:** `docs/superpowers/specs/2026-04-29-joint-reset-cycle-mode-design.md`

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `ros2_ws/src/agimus_demos_common/agimus_demos_common/config/franka/controllers.yaml` | Modify | Register `home_joint_trajectory_controller` (type + joint config). |
| `ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py` | Modify | Spawn the JTC `--inactive` in the sim launch, gated on `wait_for_non_zero_joints_node` exit. |
| `ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py` | Modify | Add `JOINT_HOME` phase + sub-state machine; delete dead `RESET` phase + rviz-restart code. |
| `ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml` | Modify | Set `cycle_mode: joint_home`; drop `reset_*` keys; add `home_joint_position` + JTC params. |
| `ros2_ws/src/storm_pick_place_demo/package.xml` | Modify | Add `controller_manager_msgs`, `trajectory_msgs` exec deps; add `python3-pytest`, `ament_cmake_pytest` test deps. |
| `ros2_ws/src/storm_pick_place_demo/CMakeLists.txt` | Modify | Add `ament_add_pytest_test` block for the new unit tests. |
| `ros2_ws/src/storm_pick_place_demo/test/test_phase_routing.py` | Create | Unit tests for `_next_phase_after_open()` and `_next_phase_after_joint_home()`. |

The phase-routing decisions live in `pick_place_task_manager_node.py` (the existing `_advance_from` method body is refactored to call two new pure functions). Sub-state machine logic stays inline in the same file — it owns rclpy futures and is tightly coupled to the Node lifecycle, so factoring it out wouldn't simplify testing.

---

## Pre-flight: working tree state

- [ ] **Step 1: Confirm branch and clean state**

```bash
cd /workspace
git status -s
git rev-parse --abbrev-ref HEAD
```

Expected: branch is `master` (or a feature branch already created); the only modified files are existing in-flight work documented in repo state. No staged changes related to this plan yet.

- [ ] **Step 2: Verify the spec exists and is committed**

```bash
test -f docs/superpowers/specs/2026-04-29-joint-reset-cycle-mode-design.md && \
  git log -1 --oneline -- docs/superpowers/specs/2026-04-29-joint-reset-cycle-mode-design.md
```

Expected: spec file exists, last commit message starts with `specs: joint-space cycle reset`.

---

## Task 1: Add controller_manager_msgs + trajectory_msgs deps to package.xml

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/package.xml`

The task manager will import `from controller_manager_msgs.srv import SwitchController`, `from control_msgs.action import FollowJointTrajectory`, and `from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint`. `control_msgs` is already declared. We need to add `controller_manager_msgs` and `trajectory_msgs`. We also add pytest test deps so we can run unit tests via `colcon test`.

- [ ] **Step 1: Open package.xml and add deps**

Use the Edit tool. Find the existing `<exec_depend>control_msgs</exec_depend>` line and insert new deps right after it. Then insert the test deps before the `<export>` block.

```xml
  <exec_depend>control_msgs</exec_depend>
  <exec_depend>controller_manager_msgs</exec_depend>
  <exec_depend>trajectory_msgs</exec_depend>
  <exec_depend>franka_msgs</exec_depend>
```

And before `<export>`:

```xml
  <test_depend>ament_cmake_pytest</test_depend>
  <test_depend>python3-pytest</test_depend>

  <export>
```

- [ ] **Step 2: Verify the additions parse**

```bash
xmllint --noout /workspace/ros2_ws/src/storm_pick_place_demo/package.xml && echo OK
```

Expected: `OK`. (If `xmllint` is missing, fall back to `python3 -c "import xml.etree.ElementTree as ET; ET.parse('/workspace/ros2_ws/src/storm_pick_place_demo/package.xml'); print('OK')"`.)

- [ ] **Step 3: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/package.xml
git commit -m "storm_pick_place_demo: add controller_manager_msgs/trajectory_msgs deps + pytest test deps"
```

---

## Task 2: Add `home_joint_trajectory_controller` to shared `controllers.yaml`

**Files:**
- Modify: `ros2_ws/src/agimus_demos_common/agimus_demos_common/config/franka/controllers.yaml`

Add a new `joint_trajectory_controller/JointTrajectoryController` entry that the sim launch will load `--inactive`. The controller name `home_joint_trajectory_controller` is unique (existing entries are `joint_state_broadcaster`, `gripper_action_controller`, `force_torque_sensor_broadcaster`, `net_ft_diagnostic_broadcaster`).

- [ ] **Step 1: Read the current file**

Use the Read tool on `/workspace/ros2_ws/src/agimus_demos_common/agimus_demos_common/config/franka/controllers.yaml` and note the exact indentation of the existing controller-type entries inside `controller_manager.ros__parameters:` — they use 4-space indent under `ros__parameters:`.

- [ ] **Step 2: Add the controller-type entry under `controller_manager`**

Use the Edit tool. Find:

```yaml
    net_ft_diagnostic_broadcaster:
      type: net_ft_diagnostic_broadcaster/NetFTDiagnosticBroadcaster
```

Replace with:

```yaml
    net_ft_diagnostic_broadcaster:
      type: net_ft_diagnostic_broadcaster/NetFTDiagnosticBroadcaster

    home_joint_trajectory_controller:
      type: joint_trajectory_controller/JointTrajectoryController
```

- [ ] **Step 3: Append the controller-params block at the end of the file**

After the existing `force_torque_sensor_broadcaster` top-level block, append (with one blank line of separation):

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
    command_interfaces:
      - position
    state_interfaces:
      - position
      - velocity
    allow_partial_joints_goal: false
    constraints:
      stopped_velocity_tolerance: 0.05
      goal_time: 1.0
```

- [ ] **Step 4: Sanity-check YAML parses**

```bash
python3 -c "import yaml; yaml.safe_load(open('/workspace/ros2_ws/src/agimus_demos_common/agimus_demos_common/config/franka/controllers.yaml')); print('OK')"
```

Expected: `OK`.

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/agimus_demos_common/agimus_demos_common/config/franka/controllers.yaml
git commit -m "agimus_demos_common: register home_joint_trajectory_controller (loaded inactively by sim launch)"
```

---

## Task 3: Spawn `home_joint_trajectory_controller --inactive` in sim launch

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py`

Add a `controller_manager.spawner` Node with `--inactive`, then register it in the same `OnProcessExit` handler that launches the planner/task nodes after `wait_for_non_zero_joints_node` exits.

- [ ] **Step 1: Add the spawner Node definition**

In `launch_setup`, after the `task_node` definition (around line 125 in the current file) and before `start_stack_on_ready`, add:

```python
    home_jtc_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "home_joint_trajectory_controller",
            "--controller-manager",
            "/controller_manager",
            "--inactive",
        ],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )
```

- [ ] **Step 2: Wire the spawner into the OnProcessExit handler**

Modify `start_stack_on_ready` to include `home_jtc_spawner` in `on_exit`:

```python
    start_stack_on_ready = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=wait_for_non_zero_joints_node,
            on_exit=[
                object_manager_node,
                storm_planner_node,
                task_node,
                home_jtc_spawner,
            ],
        )
    )
```

- [ ] **Step 3: Build and run the launch headless to verify the controller loads inactive**

```bash
cd /workspace/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select storm_pick_place_demo agimus_demos_common
source install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
    armed:=false with_rviz:=false gz_headless:=true task:=shelf &
LAUNCH_PID=$!
sleep 25  # gz + cm + spawners need time
ros2 control list_controllers
kill -SIGINT $LAUNCH_PID
wait $LAUNCH_PID 2>/dev/null
```

Expected: output of `list_controllers` includes a line like:

```
home_joint_trajectory_controller       joint_trajectory_controller/JointTrajectoryController  inactive
```

If it shows `unconfigured` instead of `inactive`, the spawner didn't run; check that the spawner started after controller_manager (it depends on `wait_for_non_zero_joints_node` exiting first).

- [ ] **Step 4: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py
git commit -m "storm_pick_place_demo: spawn home_joint_trajectory_controller --inactive in sim launch"
```

---

## Task 4: Set up pytest test infrastructure for storm_pick_place_demo

**Files:**
- Create: `ros2_ws/src/storm_pick_place_demo/test/__init__.py`
- Create: `ros2_ws/src/storm_pick_place_demo/test/test_phase_routing.py` (placeholder; populated in Task 5)
- Modify: `ros2_ws/src/storm_pick_place_demo/CMakeLists.txt`

The package uses `ament_cmake` (not `ament_python`), so we wire pytest via `ament_add_pytest_test`. The mppi_dataset_recorder package uses `ament_python` with a different mechanism — don't copy that pattern.

- [ ] **Step 1: Create the test directory and an empty `__init__.py`**

```bash
mkdir -p /workspace/ros2_ws/src/storm_pick_place_demo/test
touch /workspace/ros2_ws/src/storm_pick_place_demo/test/__init__.py
```

- [ ] **Step 2: Create a placeholder test file**

Create `ros2_ws/src/storm_pick_place_demo/test/test_phase_routing.py`:

```python
"""Unit tests for the cycle-mode → next-phase routing decisions."""

def test_placeholder():
    # Replaced in Task 5. Exists so ament_add_pytest_test discovers a test.
    assert True
```

- [ ] **Step 3: Modify CMakeLists.txt to add pytest test**

Use the Edit tool on `ros2_ws/src/storm_pick_place_demo/CMakeLists.txt`. Find:

```cmake
include(CTest)
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_auto_find_test_dependencies()
endif()
```

Replace with:

```cmake
include(CTest)
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_auto_find_test_dependencies()

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_phase_routing test/test_phase_routing.py
    TIMEOUT 60
  )
endif()
```

- [ ] **Step 4: Build and run the placeholder test**

```bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_pick_place_demo
colcon test --packages-select storm_pick_place_demo --event-handlers console_direct+
```

Expected: `1 test, 0 errors, 0 failures, 0 skipped`. The `test_placeholder` passes.

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/test/__init__.py \
        ros2_ws/src/storm_pick_place_demo/test/test_phase_routing.py \
        ros2_ws/src/storm_pick_place_demo/CMakeLists.txt
git commit -m "storm_pick_place_demo: add pytest infra for unit tests"
```

---

## Task 5: TDD — extract pure phase-routing functions

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/test/test_phase_routing.py`
- Modify: `ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py`

We extract the cycle-mode → next-phase decision (currently inlined in `_advance_from` and the OPEN advance branch in `_tick`) into two pure module-level functions, then write tests for them.

This is the only TDD'able part of the design (rclpy futures + sub-state machine is integration-tested in Task 9). The pure functions encode the most error-prone bit of routing logic.

### 5a — Write the failing tests

- [ ] **Step 1: Write the failing tests**

Replace the contents of `ros2_ws/src/storm_pick_place_demo/test/test_phase_routing.py` with:

```python
"""Unit tests for the cycle-mode → next-phase routing decisions."""

from storm_pick_place_demo.pick_place_task_manager_node import (
    Phase,
    next_phase_after_open,
    next_phase_after_joint_home,
)


def test_next_phase_after_open_swap_goes_retreat():
    assert next_phase_after_open("swap") == Phase.RETREAT


def test_next_phase_after_open_home_goes_retreat():
    # 'home' mode visits HOME *after* RETREAT — the OPEN branch still goes RETREAT.
    assert next_phase_after_open("home") == Phase.RETREAT


def test_next_phase_after_open_joint_home_goes_joint_home():
    assert next_phase_after_open("joint_home") == Phase.JOINT_HOME


def test_next_phase_after_open_unknown_falls_back_to_retreat():
    # Unknown cycle_mode strings must not silently route to JOINT_HOME.
    assert next_phase_after_open("bogus_value") == Phase.RETREAT


def test_next_phase_after_joint_home_loop_returns_pregrasp():
    assert next_phase_after_joint_home(loop_forever=True) == Phase.PREGRASP


def test_next_phase_after_joint_home_no_loop_returns_done():
    assert next_phase_after_joint_home(loop_forever=False) == Phase.DONE
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_pick_place_demo
colcon test --packages-select storm_pick_place_demo --event-handlers console_direct+
```

Expected: 6 errors (all `ImportError` / `AttributeError` because `next_phase_after_open`, `next_phase_after_joint_home`, and `Phase.JOINT_HOME` don't exist yet).

### 5b — Implement to make the tests pass

- [ ] **Step 3: Add `Phase.JOINT_HOME` and the two helper functions**

In `ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py`, do the following edits:

**Edit A:** add `JOINT_HOME` to the `Phase` enum (next to existing values, before `DONE`):

```python
class Phase(str, Enum):
    IDLE = "idle"
    PREGRASP = "pregrasp"
    GRASP = "grasp"
    CLOSE = "close_gripper"
    LIFT = "lift"
    PREPLACE = "preplace"
    PLACE = "place"
    OPEN = "open_gripper"
    RETREAT = "retreat"
    HOME = "home"
    RESET = "reset"
    JOINT_HOME = "joint_home"
    DONE = "done"
```

(The existing `RESET` member is removed in Task 8. Keep it for now so this task's diff is small.)

**Edit B:** add module-level functions just below the `Phase` class definition (before `@dataclass`):

```python
def next_phase_after_open(cycle_mode: str) -> "Phase":
    """Decide the phase to enter after OPEN completes (gripper released the cube).

    'joint_home' → JOINT_HOME (skip retreat, ramp joints back to q0 via JTC).
    Anything else → RETREAT (existing swap/home/reset behavior; reset is removed
    in a later task — for unknown values we fall back to the safe RETREAT path).
    """
    if cycle_mode == "joint_home":
        return Phase.JOINT_HOME
    return Phase.RETREAT


def next_phase_after_joint_home(loop_forever: bool) -> "Phase":
    """Decide the phase to enter after JOINT_HOME completes.

    loop_forever=True → PREGRASP (start next cycle).
    loop_forever=False → DONE.
    """
    return Phase.PREGRASP if loop_forever else Phase.DONE
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_pick_place_demo
colcon test --packages-select storm_pick_place_demo --event-handlers console_direct+
```

Expected: `6 tests, 0 errors, 0 failures`.

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/test/test_phase_routing.py \
        ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py
git commit -m "task_manager: extract next_phase_after_open / next_phase_after_joint_home (TDD)"
```

---

## Task 6: Add JOINT_HOME params and rclpy clients to the task manager

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py`

Add new params declarations + reads, plus the `SwitchController` service client and `FollowJointTrajectory` action client. No new behavior wiring yet — that's Task 7. Keep the diff small enough to review in isolation.

- [ ] **Step 1: Add imports**

At the top of the file (after the existing rclpy imports), add:

```python
from rclpy.action import ActionClient

from builtin_interfaces.msg import Duration
from controller_manager_msgs.srv import SwitchController
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
```

- [ ] **Step 2: Add new fields to `TaskParams` dataclass**

Insert before the closing of `@dataclass class TaskParams:` (i.e. before the gripper-* fields at the bottom):

```python
    # JOINT_HOME (cycle_mode='joint_home') params.
    home_joint_position: np.ndarray
    joint_home_duration_sec: float
    joint_home_settle_sec: float
    joint_home_trajectory_controller_name: str
    lfc_controller_names: list[str]
    joint_names: list[str]
```

- [ ] **Step 3: Declare the new ROS parameters in `_declare_parameters`**

After the existing `gripper_close_effort` declaration, append:

```python
        self.declare_parameter(
            "home_joint_position",
            [0.0, -0.78, 0.0, -2.35, 0.0, 1.57, 0.78],
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE_ARRAY,
                description="Target 7-DOF joint configuration for JOINT_HOME phase. "
                "Default matches franka_description URDF arg 'initial_joint_position'.",
            ),
        )
        self.declare_parameter("joint_home_duration_sec", 4.0)
        self.declare_parameter("joint_home_settle_sec", 0.5)
        self.declare_parameter(
            "joint_home_trajectory_controller_name",
            "home_joint_trajectory_controller",
        )
        self.declare_parameter(
            "lfc_controller_names",
            ["linear_feedback_controller", "joint_state_estimator"],
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING_ARRAY,
                description="LFC chain controller names. Deactivate-order = list-order; "
                "activate-order = reversed.",
            ),
        )
        self.declare_parameter(
            "joint_names",
            [
                "fer_joint1",
                "fer_joint2",
                "fer_joint3",
                "fer_joint4",
                "fer_joint5",
                "fer_joint6",
                "fer_joint7",
            ],
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING_ARRAY,
                description="Arm joint names sent in FollowJointTrajectory goals during JOINT_HOME. "
                "Order must match home_joint_position.",
            ),
        )
```

- [ ] **Step 4: Read the new params in `_get_params`**

Inside the `return TaskParams(...)` call, add at the end (before the closing `)`):

```python
            home_joint_position=arr("home_joint_position", 7),
            joint_home_duration_sec=float(self.get_parameter("joint_home_duration_sec").value),
            joint_home_settle_sec=float(self.get_parameter("joint_home_settle_sec").value),
            joint_home_trajectory_controller_name=str(
                self.get_parameter("joint_home_trajectory_controller_name").value
            ),
            lfc_controller_names=list(
                self.get_parameter("lfc_controller_names").value
            ),
            joint_names=list(self.get_parameter("joint_names").value),
```

- [ ] **Step 5: Create the service + action clients in `__init__`**

In `__init__`, after the existing `self._goal_pub = self.create_publisher(...)` block, add:

```python
        self._switch_client = self.create_client(
            SwitchController, "/controller_manager/switch_controller"
        )
        self._jtc_action_client = ActionClient(
            self,
            FollowJointTrajectory,
            f"/{self._params.joint_home_trajectory_controller_name}/follow_joint_trajectory",
        )

        # JOINT_HOME sub-state. None = not in JOINT_HOME or freshly entered.
        self._jh_step: Optional[str] = None
        self._jh_future = None
        self._jh_goal_handle = None
        self._jh_result_future = None
        self._jh_settle_started_wall: Optional[float] = None
```

- [ ] **Step 6: Build and verify nothing is broken yet**

```bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_pick_place_demo
colcon test --packages-select storm_pick_place_demo --event-handlers console_direct+
```

Expected: 6 tests pass (the routing tests from Task 5; nothing new tested here). No build errors.

- [ ] **Step 7: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py
git commit -m "task_manager: add JOINT_HOME params + SwitchController/FollowJointTrajectory clients"
```

---

## Task 7: Implement the JOINT_HOME sub-state machine

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py`

Implement the 6-step sub-state machine described in the spec. The machine runs entirely inside `_tick` and tracks rclpy futures, advancing one step per future-completion. Strictness is `BEST_EFFORT` to tolerate chained-controller order quirks; we do two switch calls per direction (deactivate-then-activate) for clearer error messages.

- [ ] **Step 1: Add a helper to call switch_controller asynchronously**

Add as a method on `PickPlaceTaskManagerNode`, near the other `_do_*` helpers (next to `_publish_goal`):

```python
    def _call_switch_controller(self, activate: list[str], deactivate: list[str]):
        """Send a SwitchController service request asynchronously. Returns a future."""
        req = SwitchController.Request()
        req.activate_controllers = list(activate)
        req.deactivate_controllers = list(deactivate)
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = False
        req.timeout = Duration(sec=0, nanosec=0)
        return self._switch_client.call_async(req)
```

- [ ] **Step 2: Add a helper to send the JTC action goal**

```python
    def _send_jtc_goal(self):
        """Send a FollowJointTrajectory goal to JOINT_HOME the arm. Returns the goal-handle future."""
        traj = JointTrajectory()
        traj.joint_names = list(self._params.joint_names)
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in self._params.home_joint_position]
        point.velocities = [0.0] * len(self._params.joint_names)
        d = float(self._params.joint_home_duration_sec)
        sec = int(d)
        nsec = int((d - sec) * 1e9)
        point.time_from_start = Duration(sec=sec, nanosec=nsec)
        traj.points.append(point)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        return self._jtc_action_client.send_goal_async(goal)
```

- [ ] **Step 3: Add `Phase.JOINT_HOME` handling in `_enter_phase`**

In `_enter_phase`, add a new branch after the existing `Phase.RESET` branch:

```python
        elif phase == Phase.JOINT_HOME:
            self._jh_step = "AWAIT_DEACTIVATE_LFC"
            self._jh_future = self._call_switch_controller(
                activate=[],
                deactivate=list(self._params.lfc_controller_names),
            )
            self._jh_goal_handle = None
            self._jh_result_future = None
            self._jh_settle_started_wall = None
            self.get_logger().info(
                f"JOINT_HOME: deactivating LFC chain {list(self._params.lfc_controller_names)}"
            )
```

- [ ] **Step 4: Add the `Phase.JOINT_HOME` branch in `_tick`**

Add immediately after the existing `if self._phase == Phase.RESET:` block (still inside `_tick`):

```python
        if self._phase == Phase.JOINT_HOME:
            self._tick_joint_home()
            return
```

Then add the `_tick_joint_home` method on the class (next to `_tick` itself):

```python
    def _tick_joint_home(self) -> None:
        step = self._jh_step

        if step == "AWAIT_DEACTIVATE_LFC":
            if not self._jh_future.done():
                return
            resp = self._jh_future.result()
            if resp is None or not resp.ok:
                self.get_logger().error(
                    f"JOINT_HOME failed at AWAIT_DEACTIVATE_LFC: ok={getattr(resp, 'ok', None)}"
                )
                self._enter_phase(Phase.DONE)
                return
            self._jh_step = "AWAIT_ACTIVATE_JTC"
            self._jh_future = self._call_switch_controller(
                activate=[self._params.joint_home_trajectory_controller_name],
                deactivate=[],
            )
            self.get_logger().info(
                f"JOINT_HOME: activating {self._params.joint_home_trajectory_controller_name}"
            )
            return

        if step == "AWAIT_ACTIVATE_JTC":
            if not self._jh_future.done():
                return
            resp = self._jh_future.result()
            if resp is None or not resp.ok:
                self.get_logger().error(
                    f"JOINT_HOME failed at AWAIT_ACTIVATE_JTC: ok={getattr(resp, 'ok', None)}"
                )
                self._enter_phase(Phase.DONE)
                return
            if not self._jtc_action_client.wait_for_server(timeout_sec=0.0):
                # Action server not ready yet; spin again next tick.
                return
            self._jh_step = "AWAIT_SEND_GOAL"
            self._jh_future = self._send_jtc_goal()
            target = list(self._params.home_joint_position)
            self.get_logger().info(
                f"JOINT_HOME: sending FollowJointTrajectory goal "
                f"target={target} duration={self._params.joint_home_duration_sec}s"
            )
            return

        if step == "AWAIT_SEND_GOAL":
            if not self._jh_future.done():
                return
            self._jh_goal_handle = self._jh_future.result()
            if self._jh_goal_handle is None or not self._jh_goal_handle.accepted:
                self.get_logger().error(
                    "JOINT_HOME failed at AWAIT_SEND_GOAL: goal rejected"
                )
                self._enter_phase(Phase.DONE)
                return
            self._jh_step = "AWAIT_TRAJ_RESULT"
            self._jh_result_future = self._jh_goal_handle.get_result_async()
            return

        if step == "AWAIT_TRAJ_RESULT":
            if not self._jh_result_future.done():
                return
            res = self._jh_result_future.result()
            error_code = getattr(getattr(res, "result", None), "error_code", None)
            if error_code != 0:
                self.get_logger().error(
                    f"JOINT_HOME failed at AWAIT_TRAJ_RESULT: error_code={error_code}"
                )
                self._enter_phase(Phase.DONE)
                return
            self._jh_step = "AWAIT_SETTLE"
            self._jh_settle_started_wall = time.time()
            self.get_logger().info(
                f"JOINT_HOME: trajectory complete; settling for "
                f"{self._params.joint_home_settle_sec:.2f}s"
            )
            return

        if step == "AWAIT_SETTLE":
            if (time.time() - self._jh_settle_started_wall) < self._params.joint_home_settle_sec:
                return
            self._jh_step = "AWAIT_DEACTIVATE_JTC"
            self._jh_future = self._call_switch_controller(
                activate=[],
                deactivate=[self._params.joint_home_trajectory_controller_name],
            )
            self.get_logger().info(
                f"JOINT_HOME: deactivating {self._params.joint_home_trajectory_controller_name}"
            )
            return

        if step == "AWAIT_DEACTIVATE_JTC":
            if not self._jh_future.done():
                return
            resp = self._jh_future.result()
            if resp is None or not resp.ok:
                self.get_logger().error(
                    f"JOINT_HOME failed at AWAIT_DEACTIVATE_JTC: ok={getattr(resp, 'ok', None)}"
                )
                self._enter_phase(Phase.DONE)
                return
            self._jh_step = "AWAIT_ACTIVATE_LFC"
            self._jh_future = self._call_switch_controller(
                activate=list(reversed(self._params.lfc_controller_names)),
                deactivate=[],
            )
            self.get_logger().info(
                f"JOINT_HOME: re-activating LFC chain "
                f"{list(reversed(self._params.lfc_controller_names))}"
            )
            return

        if step == "AWAIT_ACTIVATE_LFC":
            if not self._jh_future.done():
                return
            resp = self._jh_future.result()
            if resp is None or not resp.ok:
                self.get_logger().error(
                    f"JOINT_HOME failed at AWAIT_ACTIVATE_LFC: ok={getattr(resp, 'ok', None)}"
                )
                self._enter_phase(Phase.DONE)
                return
            self.get_logger().info("JOINT_HOME: complete; advancing.")
            self._advance_from(Phase.JOINT_HOME)
            return

        self.get_logger().error(f"JOINT_HOME: unknown sub-state '{step}'; aborting.")
        self._enter_phase(Phase.DONE)
```

- [ ] **Step 5: Build to catch syntax/import errors**

```bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_pick_place_demo
```

Expected: clean build, no warnings about undefined symbols.

- [ ] **Step 6: Run unit tests to ensure routing tests still pass**

```bash
cd /workspace/ros2_ws
colcon test --packages-select storm_pick_place_demo --event-handlers console_direct+
```

Expected: `6 tests, 0 errors, 0 failures`.

- [ ] **Step 7: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py
git commit -m "task_manager: implement JOINT_HOME sub-state machine (switch + JTC + settle + switch back)"
```

---

## Task 8: Wire JOINT_HOME into `_advance_from` and the OPEN advance branch

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py`

Replace the inline cycle-mode checks in `_tick`'s OPEN-advance branch and `_advance_from`'s post-RESET branch with calls to the pure functions from Task 5.

- [ ] **Step 1: Update the OPEN advance branch in `_tick`**

Find:

```python
        if self._phase in (Phase.CLOSE, Phase.OPEN):
            # Wait a short time for gripper action to take effect.
            if (time.time() - self._phase_start_wall) > 1.0:
                if self._phase == Phase.CLOSE:
                    next_phase = Phase.LIFT
                elif self._params.cycle_mode == "reset":
                    next_phase = Phase.RESET
                else:
                    next_phase = Phase.RETREAT
                self._enter_phase(next_phase)
            return
```

Replace with:

```python
        if self._phase in (Phase.CLOSE, Phase.OPEN):
            # Wait a short time for gripper action to take effect.
            if (time.time() - self._phase_start_wall) > 1.0:
                if self._phase == Phase.CLOSE:
                    next_phase = Phase.LIFT
                else:
                    next_phase = next_phase_after_open(self._params.cycle_mode)
                self._enter_phase(next_phase)
            return
```

- [ ] **Step 2: Add the post-JOINT_HOME branch in `_advance_from`**

Find the existing `Phase.RESET` branch in `_advance_from`:

```python
        elif phase == Phase.RESET:
            self._completed_cycles += 1
            if self._params.loop_forever:
                self.get_logger().info(
                    f"Completed cycle {self._completed_cycles} (post-reset). Returning to pregrasp."
                )
                self._enter_phase(Phase.PREGRASP)
            else:
                self._enter_phase(Phase.DONE)
```

Insert a new branch immediately after it (keep `Phase.RESET` for now — Task 9 deletes it):

```python
        elif phase == Phase.JOINT_HOME:
            self._completed_cycles += 1
            next_p = next_phase_after_joint_home(self._params.loop_forever)
            self.get_logger().info(
                f"Completed cycle {self._completed_cycles} (post-joint_home). Next: {next_p.value}."
            )
            self._enter_phase(next_p)
```

- [ ] **Step 3: Build and run unit tests**

```bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_pick_place_demo
colcon test --packages-select storm_pick_place_demo --event-handlers console_direct+
```

Expected: `6 tests, 0 errors, 0 failures`.

- [ ] **Step 4: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py
git commit -m "task_manager: route OPEN→JOINT_HOME via cycle_mode='joint_home'"
```

---

## Task 9: Update the shelf yaml to use `cycle_mode: joint_home`

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml`

Switch the shelf task to the new mode. New params (`home_joint_position`, `joint_home_duration_sec`, `joint_home_settle_sec`) inherit defaults from the task manager (URDF-init joints, 4 s, 0.5 s) — no need to set them explicitly unless we want to override.

- [ ] **Step 1: Edit the shelf yaml**

Find:

```yaml
    cycle_mode: reset
    reset_service: /world/empty/control
    reset_settle_sec: 5.0
    restart_rviz_on_reset: true
    loop_forever: true
```

Replace with:

```yaml
    cycle_mode: joint_home
    loop_forever: true
```

(The new JOINT_HOME params are not set here — they pick up the task manager's defaults. Override only if needed.)

- [ ] **Step 2: Sanity-check YAML parses**

```bash
python3 -c "import yaml; yaml.safe_load(open('/workspace/ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml')); print('OK')"
```

Expected: `OK`.

- [ ] **Step 3: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml
git commit -m "shelf task: switch cycle_mode reset → joint_home; drop reset_* keys"
```

---

## Task 10: Delete the dead `RESET` phase and rviz-restart code

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py`

The `RESET` phase, `_do_gz_reset`, `_restart_rviz`, and associated state/params are no longer reachable (no config sets `cycle_mode: reset` after Task 9). Remove them.

- [ ] **Step 1: Remove `Phase.RESET`**

In the `Phase` enum, delete the `RESET = "reset"` line.

- [ ] **Step 2: Remove reset-related fields from `TaskParams`**

Delete these fields from the `TaskParams` dataclass:

```python
    reset_service: str
    reset_settle_sec: float
    restart_rviz_on_reset: bool
    rviz_config_path: str
```

- [ ] **Step 3: Remove reset-related parameter declarations**

In `_declare_parameters`, delete:

```python
        self.declare_parameter("reset_service", "/world/empty/control")
        self.declare_parameter("reset_settle_sec", 1.0)
        self.declare_parameter("restart_rviz_on_reset", False)
        self.declare_parameter("rviz_config_path", "")
```

Update the `cycle_mode` parameter description: drop `'reset' = ...` from the description string and add `'joint_home' = drive arm to home_joint_position via JTC between cycles (sim only)`. Final form:

```python
        self.declare_parameter(
            "cycle_mode",
            "swap",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="'swap' = pingpong pick<->place each cycle; "
                "'home' = always pick same cube and return to home pose between cycles; "
                "'joint_home' = drive arm to home_joint_position via JTC between cycles (sim only).",
            ),
        )
```

- [ ] **Step 4: Remove reset reads in `_get_params`**

Delete these lines from the `return TaskParams(...)` call:

```python
            reset_service=str(self.get_parameter("reset_service").value),
            reset_settle_sec=float(self.get_parameter("reset_settle_sec").value),
            restart_rviz_on_reset=b("restart_rviz_on_reset"),
            rviz_config_path=str(self.get_parameter("rviz_config_path").value),
```

- [ ] **Step 5: Remove reset state fields from `__init__`**

Delete:

```python
        self._reset_thread: Optional[threading.Thread] = None
        self._reset_returncode: Optional[int] = None
        self._reset_stderr: str = ""
        self._reset_completed_wall: Optional[float] = None
```

- [ ] **Step 6: Remove the RESET branch in `_tick`**

Delete the entire block:

```python
        if self._phase == Phase.RESET:
            if self._reset_thread is None:
                ...
            ...
```

(spans roughly 25 lines; everything from `if self._phase == Phase.RESET:` up to the next `# Publish current phase goal.` comment)

- [ ] **Step 7: Remove the RESET branch in `_enter_phase`**

Delete:

```python
        elif phase == Phase.RESET:
            self._reset_thread = None
            self._reset_returncode = None
            self._reset_stderr = ""
            self._reset_completed_wall = None
```

- [ ] **Step 8: Remove the `_do_gz_reset` and `_restart_rviz` methods**

Delete the full method bodies of `_do_gz_reset(self)` and `_restart_rviz(self)`.

- [ ] **Step 9: Remove the RESET branch in `_advance_from`**

Delete:

```python
        elif phase == Phase.RESET:
            self._completed_cycles += 1
            if self._params.loop_forever:
                self.get_logger().info(
                    f"Completed cycle {self._completed_cycles} (post-reset). Returning to pregrasp."
                )
                self._enter_phase(Phase.PREGRASP)
            else:
                self._enter_phase(Phase.DONE)
```

- [ ] **Step 10: Remove unused imports**

If `import subprocess` and `import os` are no longer referenced, delete them. Also delete `import threading` if it has no other use (the JOINT_HOME machine doesn't use threads).

Verify with grep before deleting:

```bash
grep -nE "subprocess|threading|os\.path|os\.environ" /workspace/ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py
```

If grep returns no matches outside of the `import` lines themselves, delete the imports.

- [ ] **Step 11: Build and run unit tests**

```bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_pick_place_demo
colcon test --packages-select storm_pick_place_demo --event-handlers console_direct+
```

Expected: `6 tests, 0 errors, 0 failures`. No build warnings.

- [ ] **Step 12: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py
git commit -m "task_manager: remove dead RESET phase + rviz-restart code"
```

---

## Task 11: Integration validation (run the demo)

**Files:** none modified — this task runs the launch and verifies behavior.

Validate spec sections "Validation 1–5". This is integration-only because the sub-state machine depends on a live controller_manager + Gazebo + STORM bridge.

- [ ] **Step 1: Build the workspace fresh**

```bash
cd /workspace/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

Expected: clean build.

- [ ] **Step 2: Validation 1 — floor task regression**

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
    armed:=true with_rviz:=false gz_headless:=true
```

Watch the logs for ~60 seconds. Expected:

- Task manager logs cycle through `pregrasp → grasp → close_gripper → lift → preplace → place → open_gripper → retreat → pregrasp` with **no** `joint_home` log lines.
- After at least one full cycle completes successfully, `Ctrl-C` to terminate.

- [ ] **Step 3: Validation 2 — shelf task, cycle 1, joint reproducibility**

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
    armed:=true with_rviz:=false gz_headless:=true task:=shelf &
LAUNCH_PID=$!
```

In another terminal (with the workspace sourced), wait for the first JOINT_HOME phase to complete. Expected log lines (in order):

```
Entering phase: joint_home
JOINT_HOME: deactivating LFC chain ['linear_feedback_controller', 'joint_state_estimator']
JOINT_HOME: activating home_joint_trajectory_controller
JOINT_HOME: sending FollowJointTrajectory goal target=[0.0, -0.78, 0.0, -2.35, 0.0, 1.57, 0.78] duration=4.0s
JOINT_HOME: trajectory complete; settling for 0.50s
JOINT_HOME: deactivating home_joint_trajectory_controller
JOINT_HOME: re-activating LFC chain ['joint_state_estimator', 'linear_feedback_controller']
JOINT_HOME: complete; advancing.
Completed cycle 1 (post-joint_home). Next: pregrasp.
```

Immediately after the "JOINT_HOME: complete" line, capture joint state:

```bash
ros2 topic echo /joint_states --once > /tmp/joints_cycle1.yaml
```

Verify per-joint position is within ±5e-3 rad of the target:

```bash
python3 - <<'PY'
import yaml
target = [0.0, -0.78, 0.0, -2.35, 0.0, 1.57, 0.78]
data = yaml.safe_load(open('/tmp/joints_cycle1.yaml'))
names = data['name']
positions = data['position']
arm = {n: p for n, p in zip(names, positions) if n.startswith('fer_joint')}
for i, joint in enumerate(['fer_joint1','fer_joint2','fer_joint3','fer_joint4','fer_joint5','fer_joint6','fer_joint7']):
    err = abs(arm[joint] - target[i])
    status = "OK" if err < 5e-3 else "FAIL"
    print(f"{joint}: {arm[joint]:+.4f}  target={target[i]:+.4f}  err={err:.4e}  {status}")
PY
```

Expected: 7 lines, all `OK`.

- [ ] **Step 4: Validation 3 — cycle 2 reproducibility**

Continue running. Wait for the second JOINT_HOME phase to complete. Capture again:

```bash
ros2 topic echo /joint_states --once > /tmp/joints_cycle2.yaml
```

Compare to cycle 1:

```bash
python3 - <<'PY'
import yaml
d1 = yaml.safe_load(open('/tmp/joints_cycle1.yaml'))
d2 = yaml.safe_load(open('/tmp/joints_cycle2.yaml'))
arm1 = {n: p for n, p in zip(d1['name'], d1['position']) if n.startswith('fer_joint')}
arm2 = {n: p for n, p in zip(d2['name'], d2['position']) if n.startswith('fer_joint')}
for joint in [f'fer_joint{i}' for i in range(1, 8)]:
    diff = abs(arm1[joint] - arm2[joint])
    status = "OK" if diff < 1e-3 else "FAIL"
    print(f"{joint}: cycle1={arm1[joint]:+.4f} cycle2={arm2[joint]:+.4f} diff={diff:.4e} {status}")
PY
```

Expected: 7 lines, all `OK`.

- [ ] **Step 5: Validation 4 — STORM resume**

Continue watching logs after JOINT_HOME completes. Expected: the second PREGRASP phase publishes a goal pose, STORM drives the arm to the pick pose, and the second cycle proceeds normally. No `claim conflict` or `controller not configured` errors in the controller_manager log.

Then `kill -SIGINT $LAUNCH_PID` and `wait $LAUNCH_PID`.

- [ ] **Step 6: Validation 5 — failure mode sanity**

Relaunch:

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
    armed:=true with_rviz:=false gz_headless:=true task:=shelf &
LAUNCH_PID=$!
```

Wait until the logs show `JOINT_HOME: sending FollowJointTrajectory goal`. Then in another terminal:

```bash
pkill -SIGTERM ros2_control_node
```

Expected: task manager logs an error like `JOINT_HOME failed at AWAIT_TRAJ_RESULT: error_code=...` (or `AWAIT_DEACTIVATE_JTC: ok=False` depending on timing), then `Entering phase: done`. The task manager does not hang.

`kill -SIGINT $LAUNCH_PID` to clean up.

- [ ] **Step 7: Sanity-check no regressions in existing unit tests**

```bash
cd /workspace/ros2_ws
colcon test --packages-select storm_pick_place_demo --event-handlers console_direct+
```

Expected: `6 tests, 0 errors, 0 failures`.

- [ ] **Step 8: Final commit (only if anything was tweaked during validation)**

If validation surfaced minor issues (e.g. tighter `stopped_velocity_tolerance`, longer settle), commit the tweaks individually. Otherwise no commit needed; this task is verification-only.

---

## Self-Review Notes

- All spec sections covered: Goal (Tasks 6–9), File map (Tasks 1–3, 9, 10), Controller config (Task 2), Launch wiring (Task 3), Task manager changes (Tasks 5–8, 10), Cleanup (Task 10), Validation (Task 11).
- No placeholders: every code block in the plan is complete and copy-pasteable.
- Type consistency: `Phase.JOINT_HOME` defined in Task 5, used in Tasks 7–10. `next_phase_after_open` / `next_phase_after_joint_home` defined in Task 5, used in Task 8. `_jh_step` enum-like strings ("AWAIT_DEACTIVATE_LFC", etc.) used consistently in Task 7.
- Sub-state names in the spec match step strings in Task 7's implementation.

---

## Out of scope (per spec)

- Real-robot launch (`pick_place_real.launch.py`) — unchanged.
- Multi-arm support — joint names hardcoded `fer_joint1..7`.
- mppi_dataset_recorder integration with `JOINT_HOME` phase — separate work.
- STORM joint-posture cost tuning.
