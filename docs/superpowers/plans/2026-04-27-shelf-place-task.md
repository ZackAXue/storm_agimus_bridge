# Add a "shelf-place" task variant — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `task:={floor,shelf}` launch arg to `pick_place_sim_isaacsim.launch.py` that switches the demo's place pose between today's floor target and a new pose on top of the EKENABBEN middle slab at `(0.85, +0.20, 0.52)`.

**Architecture:** Two new config yamls (sibling copies of the existing `object_manager_params.yaml` and `pick_place_task_manager_params.yaml` with the place pose changed) plus one launch-file edit that resolves a `task` LaunchConfiguration into a (object-yaml, task-yaml) basename pair via a small dict. No Python node, no bridge, no MPPI cost, and no shelf-geometry changes.

**Tech Stack:** ROS 2 Humble (rclpy, launch, ament_cmake), Python 3.10, YAML, colcon, RViz2, Gazebo Ignition Fortress.

**Spec:** [`docs/superpowers/specs/2026-04-27-shelf-place-task-design.md`](../specs/2026-04-27-shelf-place-task-design.md)

---

## File map

| File | Action | Purpose |
|---|---|---|
| `ros2_ws/src/storm_pick_place_demo/config/object_manager_params_shelf.yaml` | **Create** | Sibling of `object_manager_params.yaml`. Identical except the place_xyzquat moves into the middle compartment. Drives the visualization markers (`pp_pick_object`, `pp_place_target`) and identifies which marker namespaces to publish. |
| `ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml` | **Create** | Sibling of `pick_place_task_manager_params.yaml`. Identical except the same place pose, with the top-down grasp quaternion. Drives the actual MPPI goal pose. |
| `ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py` | **Modify** | Declare `task:={floor,shelf}` arg with `choices=`; resolve in `launch_setup` and pick the (object, task-manager) yaml basename pair from a dict. |

The bridge config (`storm_mppi_planner_params.yaml`), shelf decomposition, MPPI cost weights, and `pick_place_real.launch.py` are **not** modified.

---

## Task 1: Create the shelf object_manager yaml

Add the marker-side config that points the cube and place-target visualizations into the middle compartment.

**Files:**
- Create: `ros2_ws/src/storm_pick_place_demo/config/object_manager_params_shelf.yaml`

- [ ] **Step 1: Confirm the existing file we're cloning**

```bash
cat /workspace/ros2_ws/src/storm_pick_place_demo/config/object_manager_params.yaml
```

Expected: file contents matching:
```yaml
object_manager:
  ros__parameters:
    base_frame: fer_link0
    objects_markers_topic: /storm_pick_place/objects_markers

    pick_frame: fer_link0
    pick_xyzquat: [0.40, -0.30, 0.20, 0.0, 0.0, 0.0, 1.0]
    pick_dims: [0.04, 0.04, 0.04]

    place_frame: fer_link0
    place_xyzquat: [0.40, 0.30, 0.20, 0.0, 0.0, 0.0, 1.0]
    place_dims: [0.06, 0.06, 0.02]

    barrier_enabled: false
    barrier_height: 2.0

    publish_rate_hz: 10.0
```

If anything has drifted (e.g. `pick_xyzquat` changed, new keys added), stop and reconcile — the new file should differ ONLY in the `place_xyzquat` line.

- [ ] **Step 2: Create the new yaml**

Write `/workspace/ros2_ws/src/storm_pick_place_demo/config/object_manager_params_shelf.yaml` with the following exact contents:

```yaml
object_manager:
  ros__parameters:
    base_frame: fer_link0
    objects_markers_topic: /storm_pick_place/objects_markers

    pick_frame: fer_link0
    pick_xyzquat: [0.40, -0.30, 0.20, 0.0, 0.0, 0.0, 1.0]
    pick_dims: [0.04, 0.04, 0.04]

    place_frame: fer_link0
    place_xyzquat: [0.85, 0.20, 0.52, 0.0, 0.0, 0.0, 1.0]
    place_dims: [0.06, 0.06, 0.02]

    barrier_enabled: false
    barrier_height: 2.0

    publish_rate_hz: 10.0
```

- [ ] **Step 3: Verify the diff vs. the floor yaml is exactly one line**

```bash
diff /workspace/ros2_ws/src/storm_pick_place_demo/config/object_manager_params.yaml \
     /workspace/ros2_ws/src/storm_pick_place_demo/config/object_manager_params_shelf.yaml
```

Expected output (one substitution, line 11):
```
11c11
<     place_xyzquat: [0.40, 0.30, 0.20, 0.0, 0.0, 0.0, 1.0]
---
>     place_xyzquat: [0.85, 0.20, 0.52, 0.0, 0.0, 0.0, 1.0]
```

Anything else in the diff means a transcription error — re-read both files and fix.

- [ ] **Step 4: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/config/object_manager_params_shelf.yaml
git commit -m "add object_manager_params_shelf.yaml (place on middle slab)"
```

---

## Task 2: Create the shelf task_manager yaml

Add the goal-side config — same place pose, top-down grasp quaternion.

**Files:**
- Create: `ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml`

- [ ] **Step 1: Confirm the existing file we're cloning**

```bash
cat /workspace/ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params.yaml
```

Expected: file contents matching:
```yaml
pick_place_task_manager:
  ros__parameters:
    goal_topic: /goal_pose
    base_frame: fer_link0
    ee_frame: fer_hand_tcp

    pick_frame: fer_link0
    pick_xyzquat: [0.40, -0.30, 0.20, 1.0, 0.0, 0.0, 0.0]

    place_frame: fer_link0
    place_xyzquat: [0.40, 0.30, 0.20, 1.0, 0.0, 0.0, 0.0]

    pregrasp_offset: [0.0, 0.0, 0.10]
    lift_offset: [0.0, 0.0, 0.15]
    retreat_offset: [0.0, 0.0, 0.10]

    pos_tolerance: 0.02
    rot_tolerance_rad: 0.6
    phase_timeout_sec: 60.0
    loop_forever: true

    gripper_open_width: 0.039
    gripper_open_effort: 10.0
    gripper_close_width: 0.01
    gripper_close_effort: 30.0
```

If anything has drifted, stop and reconcile.

- [ ] **Step 2: Create the new yaml**

Write `/workspace/ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml` with the following exact contents:

```yaml
pick_place_task_manager:
  ros__parameters:
    goal_topic: /goal_pose
    base_frame: fer_link0
    ee_frame: fer_hand_tcp

    pick_frame: fer_link0
    pick_xyzquat: [0.40, -0.30, 0.20, 1.0, 0.0, 0.0, 0.0]

    place_frame: fer_link0
    place_xyzquat: [0.85, 0.20, 0.52, 1.0, 0.0, 0.0, 0.0]

    pregrasp_offset: [0.0, 0.0, 0.10]
    lift_offset: [0.0, 0.0, 0.15]
    retreat_offset: [0.0, 0.0, 0.10]

    pos_tolerance: 0.02
    rot_tolerance_rad: 0.6
    phase_timeout_sec: 60.0
    loop_forever: true

    gripper_open_width: 0.039
    gripper_open_effort: 10.0
    gripper_close_width: 0.01
    gripper_close_effort: 30.0
```

- [ ] **Step 3: Verify the diff vs. the floor yaml is exactly one line**

```bash
diff /workspace/ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params.yaml \
     /workspace/ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml
```

Expected output (one substitution, line 11):
```
11c11
<     place_xyzquat: [0.40, 0.30, 0.20, 1.0, 0.0, 0.0, 0.0]
---
>     place_xyzquat: [0.85, 0.20, 0.52, 1.0, 0.0, 0.0, 0.0]
```

- [ ] **Step 4: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml
git commit -m "add pick_place_task_manager_params_shelf.yaml (goal on middle slab)"
```

---

## Task 3: Wire `task` arg into the launch file

Add the launch arg, resolve it, and route the two yaml `PathJoinSubstitution`s through a dict lookup.

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py`

- [ ] **Step 1: Read the launch file's current state**

```bash
cat /workspace/ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py
```

Note the structure:
- Lines 22-33: top of `launch_setup`, `LaunchConfiguration` aliases for existing args.
- Lines 77-79: `obj_yaml` defined with hardcoded `"object_manager_params.yaml"`.
- Lines 100-102: `task_yaml` defined with hardcoded `"pick_place_task_manager_params.yaml"`.
- Lines 144-157: `declared_arguments` list inside `generate_launch_description`.

- [ ] **Step 2: Add the dict at module scope (top of file, after imports)**

Insert this block immediately after the last `from agimus_demos_common ...` import line (around line 19), separated by one blank line:

```python
_TASK_TO_FILES: dict[str, tuple[str, str]] = {
    "floor": (
        "object_manager_params.yaml",
        "pick_place_task_manager_params.yaml",
    ),
    "shelf": (
        "object_manager_params_shelf.yaml",
        "pick_place_task_manager_params_shelf.yaml",
    ),
}
```

This sits at module scope (not inside `launch_setup`) so it doubles as a single-source-of-truth that both the function body and (if you later want to assert it) the `choices=` list can reference.

- [ ] **Step 3: Resolve the task arg inside `launch_setup`**

Find the existing line in `launch_setup`:

```python
    arm_id_str = context.perform_substitution(arm_id)
```

(currently around line 61, just before the `tf_env` block.)

Add immediately above it:

```python
    task_str = context.perform_substitution(LaunchConfiguration("task"))
    obj_basename, task_basename = _TASK_TO_FILES[task_str]

```

(Blank line after — separates the new resolution block from the existing arm_id resolution.)

- [ ] **Step 4: Route `obj_yaml` through the dict**

Find:
```python
    obj_yaml = PathJoinSubstitution(
        [FindPackageShare("storm_pick_place_demo"), "config", "object_manager_params.yaml"]
    )
```

Replace `"object_manager_params.yaml"` with `obj_basename`:

```python
    obj_yaml = PathJoinSubstitution(
        [FindPackageShare("storm_pick_place_demo"), "config", obj_basename]
    )
```

- [ ] **Step 5: Route `task_yaml` through the dict**

Find:
```python
    task_yaml = PathJoinSubstitution(
        [FindPackageShare("storm_pick_place_demo"), "config", "pick_place_task_manager_params.yaml"]
    )
```

Replace `"pick_place_task_manager_params.yaml"` with `task_basename`:

```python
    task_yaml = PathJoinSubstitution(
        [FindPackageShare("storm_pick_place_demo"), "config", task_basename]
    )
```

- [ ] **Step 6: Add the `task` arg declaration**

Find the `declared_arguments` list inside `generate_launch_description` (around line 144). It currently contains two entries (`armed`, `with_rviz`). Append a third entry so the list ends with:

```python
    declared_arguments = [
        DeclareLaunchArgument(
            "armed",
            default_value="true",
            description="Arm the demo (publish commands and operate gripper).",
            choices=["true", "false"],
        ),
        DeclareLaunchArgument(
            "with_rviz",
            default_value="true",
            description="Launch RViz2 (disable for headless smoke tests).",
            choices=["true", "false"],
        ),
        DeclareLaunchArgument(
            "task",
            default_value="floor",
            description="Goal selector: 'floor' (in front of shelf) or 'shelf' (middle-slab top).",
            choices=list(_TASK_TO_FILES.keys()),
        ),
    ]
```

`choices=list(_TASK_TO_FILES.keys())` keeps the choices list and the dict in sync — adding a third task only requires editing `_TASK_TO_FILES`.

- [ ] **Step 7: Sanity-grep the diff before building**

```bash
cd /workspace
git diff ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py
```

Confirm:
- One added module-scope `_TASK_TO_FILES` dict (~10 lines).
- One added `task_str = context.perform_substitution(...)` line plus the unpacking line.
- Two changed lines: the two yaml basenames replaced with `obj_basename` / `task_basename`.
- One added `DeclareLaunchArgument("task", ...)` block.
- No other changes.

- [ ] **Step 8: Build the package**

```bash
cd /workspace/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select storm_pick_place_demo
```

Expected: `Finished <<< storm_pick_place_demo` with no errors. (The build is needed even with `--symlink-install` because new files in `config/` need their share-directory symlinks created at install time.)

- [ ] **Step 9: Verify the new files appear in install/share**

```bash
ls /workspace/ros2_ws/install/storm_pick_place_demo/share/storm_pick_place_demo/config/
```

Expected: includes both `object_manager_params_shelf.yaml` and `pick_place_task_manager_params_shelf.yaml` alongside the existing yamls.

- [ ] **Step 10: Verify the launch arg appears**

```bash
source /workspace/ros2_ws/install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py --show-args
```

Expected output includes a line:
```
'task':
    Goal selector: 'floor' (in front of shelf) or 'shelf' (middle-slab top).
    Valid choices are: ['floor', 'shelf']
    (default: 'floor')
```

If this block is missing, Step 6 didn't take. Re-check the `declared_arguments` list and re-build.

- [ ] **Step 11: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py
git commit -m "wire task:={floor,shelf} arg into pick_place_sim_isaacsim launch"
```

---

## Task 4: Default-arg smoke test (validation step 1 — regression guard)

Confirm the existing demo behaves identically when no `task:=` arg is given.

**Files:** none.

- [ ] **Step 1: Launch with no task arg**

In a fresh terminal:

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true
```

- [ ] **Step 2: Verify the yaml-load log lines**

In the launch terminal, find the lines emitted when `object_manager` and `pick_place_task_manager` start. Both should be loading the **non-shelf** yamls. (No grep needed — they appear during node startup.)

If you see `object_manager_params_shelf.yaml` or `pick_place_task_manager_params_shelf.yaml` in the load logs, the default arg routing is broken. Stop and recheck Task 3 Step 3.

- [ ] **Step 3: Verify the markers in RViz**

In the RViz "Pick/Place Objects" display:
- `pp_pick_object` marker at world `(0.40, −0.30, 0.20)` (right side, in front of shelf).
- `pp_place_target` marker at world `(0.40, +0.30, 0.20)` (left side, in front of shelf).

Both should be on the floor in front of the shelf, NOT inside the shelf compartments.

- [ ] **Step 4: Stop the launch (Ctrl-C)**

No commit (verification only).

---

## Task 5: `task:=shelf` static visual (validation step 2)

Confirm the marker actually moves into the middle compartment when `task:=shelf` is selected.

**Files:** none.

- [ ] **Step 1: Launch with `task:=shelf`**

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=false with_rviz:=true gz_headless:=true task:=shelf
```

`armed:=false` keeps the arm idle while you visually verify markers — no actual planning yet.

- [ ] **Step 2: Verify yaml-load lines name the shelf yamls**

Look for `object_manager_params_shelf.yaml` and `pick_place_task_manager_params_shelf.yaml` in the per-node startup logs. If only the non-shelf names appear, the dict resolution didn't take — recheck Task 3 Step 3.

- [ ] **Step 3: Verify the place-target marker position**

In RViz, the `pp_place_target` marker should sit:
- At world position `(0.85, +0.20, 0.52)`.
- Visually on top of (or just above) the **middle** slab — not the lower or upper.
- Inside the compartment between the front-left and back-left columns (positive y side).

The `pp_pick_object` marker should still be at `(0.40, −0.30, 0.20)` — pick is unchanged.

- [ ] **Step 4: Stop the launch (Ctrl-C)**

No commit.

---

## Task 6: `task:=shelf` full cycle (validation step 3)

Run an armed cycle and confirm the planner threads through the front opening cleanly.

**Files:** none.

- [ ] **Step 1: Launch armed with `task:=shelf`**

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true task:=shelf
```

- [ ] **Step 2: Watch one full pick → pregrasp → place → retreat cycle**

Expected progression visible in the launch terminal task-manager logs:
```
state=PICK_PREGRASP
state=PICK_GRASP
state=PICK_LIFT
state=PLACE_PREGRASP
state=PLACE
state=PLACE_RETREAT
```

Cycle takes ~10–25 s depending on motion speed.

- [ ] **Step 3: Pass criterion A — no `vs shelf_*` collision warns**

In the launch terminal, watch for `[WARN] COLLISION:` lines. **Pass:** no line whose `vs <name>` field begins with `shelf_` fires during the cycle.

If a `vs shelf_*` warn DOES fire, note which slab/column and at which phase (`PLACE_PREGRASP`? `PLACE`? `PLACE_RETREAT`?), then proceed to Task 7.

- [ ] **Step 4: Pass criterion B — no red collision spheres against shelf**

In RViz with the "Collision Monitor" display enabled, watch the green spheres on the arm during the full cycle. **Pass:** none of them flip to red while overlapping a `shelf_*` cube.

(Spheres flickering red against `pp_barrier_0` would also indicate trouble, but `pp_barrier` is disabled in this scene so this should not occur.)

- [ ] **Step 5: Pass criterion C — task manager actually completes phases**

The state log must reach `PLACE_RETREAT` and loop back to `PICK_PREGRASP`. **Fail:** if it gets stuck on a phase for >`phase_timeout_sec` (60 s) and times out, that's a stall — proceed to Task 7.

- [ ] **Step 6: If all three criteria pass, stop the launch and skip Task 7**

```
Ctrl-C
```

Move to Task 8.

- [ ] **Step 7: If any criterion fails, stop the launch and proceed to Task 7**

```
Ctrl-C
```

Note the failure mode in your notes for the Task 7 commit message.

No commit either way.

---

## Task 7: Tuning contingency (CONDITIONAL — only if Task 6 fails)

If and only if Task 6 failed: relax `cat_primitive_collision.p_max` so MPPI doesn't terminate grazing rollouts during the placement.

**Files:**
- Modify: `storm/content/configs/mpc/franka_reacher.yml`

- [ ] **Step 1: Confirm Task 6 actually failed**

If you got here with Task 6 passing, do not run this task — close it without changes. The spec explicitly says this tuning only happens "if needed during implementation."

- [ ] **Step 2: Inspect the current p_max**

```bash
grep -n "cat_primitive_collision:" -A 5 /workspace/storm/content/configs/mpc/franka_reacher.yml
```

Expected: shows a `p_max:` line under `cat_primitive_collision:`. The current value should be `0.5` per the status doc; if it's already lower, stop and check what changed.

- [ ] **Step 3: Lower p_max to 0.2**

Edit `/workspace/storm/content/configs/mpc/franka_reacher.yml`:

```yaml
# Before
mppi:
  cat_primitive_collision:
    enabled: true
    p_max: 0.5
    tau_c: 0.90
    tau_b: 0.90

# After
mppi:
  cat_primitive_collision:
    enabled: true
    p_max: 0.2
    tau_c: 0.90
    tau_b: 0.90
```

(Other fields unchanged.)

- [ ] **Step 4: No rebuild needed (storm config is read at runtime)**

The bridge re-reads `franka_reacher.yml` at planner init. No `colcon build` needed.

- [ ] **Step 5: Re-run Task 6 from Step 1**

Launch armed with `task:=shelf` again and re-check the three pass criteria. If they pass now, proceed to Step 6. If not, stop and surface to the user — further tuning (or design rethink) is needed.

- [ ] **Step 6: Commit the tuning change separately**

```bash
cd /workspace
git add storm/content/configs/mpc/franka_reacher.yml
git commit -m "tune cat_primitive_collision.p_max for shelf-place grazing tolerance"
```

A separate commit makes this trivial to bisect or revert if it later affects the floor-only demo.

- [ ] **Step 7: Re-run Task 4 (default-arg smoke) to confirm no regression**

The tuning is global (affects all tasks), so the floor-only demo should also still work.

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true
```

Watch one full cycle. **Pass:** floor pick→place still runs cleanly, no new `vs *` warns.

If the floor demo now misbehaves, the tuning is over-relaxed for the floor scene — revert the commit and explore alternatives (e.g. lift the place pose to z=0.55 instead of tuning p_max).

---

## Task 8: Choices rejection (validation step 4)

One-line guard against typos.

**Files:** none.

- [ ] **Step 1: Try to launch with an invalid task value**

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  task:=foo
```

Expected: launch exits immediately (no node startup) with a message like:
```
Argument 'task' provided value 'foo' is not valid. Valid choices are: ['floor', 'shelf']
```

- [ ] **Step 2: Confirm no nodes started**

```bash
ros2 node list
```

Expected: empty (or only nodes from other sessions). If `object_manager`, `pick_place_task_manager`, or `storm_mppi_planner` appear, the choices guard didn't trigger.

No commit.

---

## Final state check

- [ ] **Step 1: Outer repo log**

```bash
cd /workspace
git log --oneline -5
```

Expected (newest first): three or four new commits since the spec commit (Task 1, Task 2, Task 3, optionally Task 7).

- [ ] **Step 2: Inner storm_agimus_bridge repo unchanged**

```bash
cd /workspace/ros2_ws/src/storm_agimus_bridge
git log --oneline -3
```

Expected: same as before this plan started — no new commits in the inner repo (we did not touch the bridge).

- [ ] **Step 3: Re-run Task 4 (default smoke) one last time**

Floor demo still works. (Already done in Task 4 and again in Task 7 Step 7 if applicable.)

- [ ] **Step 4: Re-run Task 6 (shelf cycle) one last time**

Shelf demo still works. (Already done in Task 6 and again in Task 7 Step 5 if applicable.)

Done.
