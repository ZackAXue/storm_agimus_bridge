# Add a "shelf-place" task variant for the pick-place demo

**Date:** 2026-04-27
**Status:** Design — pending user review

## Goal

Add a second goal pose to the `pick_place_sim_isaacsim.launch.py` demo: pick
the cube from its current floor position, place it on top of the **middle
slab** of the EKENABBEN shelf. Both the existing floor-only task and the new
shelf task must coexist; the operator picks one at launch time via a `task:=`
argument.

This is the "Pick-from-shelf demo" follow-up flagged as open in
[`docs/mppi_obstacles_status.md`](../../mppi_obstacles_status.md#pick-from-shelf-demo).
The shelf obstacles are already in MPPI's world from the
[2026-04-26 spec](2026-04-26-add-shelf-obstacle-design.md); this spec only
adds a new goal pose and a config-selection mechanism.

## Constraints

- **Existing demo unchanged at default args.** Running
  `ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py
  armed:=true with_rviz:=true` with no `task:=` arg must produce identical
  behavior to today (floor pick at `(0.40, −0.30, 0.20)`, floor place at
  `(0.40, +0.30, 0.20)`).
- **No code changes to the bridge or task-manager nodes.** The only Python
  file touched is the launch file itself.
- **No changes to the shelf obstacle geometry, MPPI cost weights, or CaT
  parameters in this spec.** Tuning is documented as a contingency for the
  implementation plan but is not a deliverable here.
- **Real-robot launch (`pick_place_real.launch.py`) is not modified.** The
  shelf-place task is sim-only for now.

## Naming & launch arg

A new launch argument on `pick_place_sim_isaacsim.launch.py`:

```
task:={floor,shelf}    default=floor
```

- `floor` — today's behavior. Loads the existing
  `object_manager_params.yaml` and `pick_place_task_manager_params.yaml`.
- `shelf` — new behavior. Loads sibling files
  `object_manager_params_shelf.yaml` and
  `pick_place_task_manager_params_shelf.yaml`.

The `choices=` enforcement on `DeclareLaunchArgument` rejects unknown values
at parse time so a typo fails fast instead of starting nodes that then can't
find a config.

## File map

| File | Action | Contents |
|---|---|---|
| `storm_pick_place_demo/config/object_manager_params_shelf.yaml` | **Create** | Full sibling of `object_manager_params.yaml`. Identical except `place_xyzquat: [0.85, 0.20, 0.52, 0.0, 0.0, 0.0, 1.0]` (identity quaternion — marker visualization). |
| `storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml` | **Create** | Full sibling of `pick_place_task_manager_params.yaml`. Identical except `place_xyzquat: [0.85, 0.20, 0.52, 1.0, 0.0, 0.0, 0.0]` (top-down grasp quaternion — TCP goal). |
| `storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py` | **Modify** | Declare `task` arg with `choices=["floor", "shelf"]`; in `launch_setup`, resolve the value and look up the (object, task-manager) yaml basename pair from a small dict. |

The `*_shelf.yaml` files are deliberately full copies, not partial overrides.
ROS 2 parameter files do not compose well — passing two files with the same
node namespace doesn't merge them, the second silently wins for shared keys.
Full copies keep each variant honest; the cost is one duplicated ~10-line
block per file.

`pick_xyzquat` is identical in both file pairs (`[0.40, −0.30, 0.20]`). Only
`place_xyzquat` differs. The pose-duplication problem flagged in the status
doc (the same place pose lives in both `object_manager_params.yaml` and
`pick_place_task_manager_params.yaml` with different quaternion conventions)
is unchanged in scope by this work and is explicitly out of scope here.

The `CMakeLists.txt` already does `INSTALL_TO_SHARE config`, so new files in
`config/` are picked up automatically — no build-system change.

## Place pose

| Field | Value | Rationale |
|---|---|---|
| Translation | `(0.85, +0.20, 0.52)` m in `fer_link0` | Inside the middle compartment, slightly back-of-center, mirrored across +y from the pick at (0.40, −0.30, 0.20) so the arm sweeps across the workspace through the shelf opening. |
| Marker quaternion (object_manager) | `(qx, qy, qz, qw) = (0, 0, 0, 1)` | Identity — RViz draws the cube marker upright. |
| TCP quaternion (task_manager) | `(qx, qy, qz, qw) = (1, 0, 0, 0)` | 180° about world-x — TCP +z points down (top-down grasp). Same convention as the existing floor place. |

Geometry sanity:
- Middle slab top is at world z ≈ **0.4965** (slab center 0.489 +
  half-thickness 0.0075). Place z = 0.52 puts the 4 cm cube's bottom face at
  z = 0.50, which is 3.5 mm above the slab top — the cube rests on the slab
  with a small visual gap (consistent with the existing floor place, where
  the cube also floats above the floor in RViz).
- Compartment x extent (between front and back columns) is roughly
  `[0.658, 0.943]`; x = 0.85 sits 0.09 m inside the back column.
- Compartment y extent (between left and right columns) is roughly
  `[−0.315, +0.315]`; y = +0.20 has 0.115 m clearance to the left column.
- Pregrasp height (place z + `pregrasp_offset` of +0.10) = 0.62. STORM's
  Franka hand collision spheres extend ~0.10 m above the TCP, putting the
  topmost hand sphere near z ≈ 0.72 — well clear of the upper slab top at
  z ≈ 0.825 (≈ 0.10 m clearance).
- Closer concern is the **fingertip-to-slab distance during placement**:
  TCP fingertips at z = 0.52 are 23.5 mm above the slab top, inside MPPI's
  `distance_threshold = 0.05` m soft-cost band. The planner will pay soft
  cost during placement; CaT may also engage. See "Tuning contingency".

The status doc's "Pick-from-shelf demo" open item sketches z = 0.50, which
would visually embed the cube ~16.5 mm into the slab marker. We use z = 0.52
to keep the cube above the slab. Everything else (x, y, quaternions) is as
proposed there.

## Launch wiring

Inside `launch_setup` (where the `LaunchContext` is in scope), the substitution
is resolved into a Python string and used as a dict key:

```python
task_str = context.perform_substitution(LaunchConfiguration("task"))
_TASK_TO_FILES = {
    "floor": (
        "object_manager_params.yaml",
        "pick_place_task_manager_params.yaml",
    ),
    "shelf": (
        "object_manager_params_shelf.yaml",
        "pick_place_task_manager_params_shelf.yaml",
    ),
}
obj_basename, task_basename = _TASK_TO_FILES[task_str]

obj_yaml = PathJoinSubstitution(
    [FindPackageShare("storm_pick_place_demo"), "config", obj_basename]
)
task_yaml = PathJoinSubstitution(
    [FindPackageShare("storm_pick_place_demo"), "config", task_basename]
)
```

And the argument declaration appended to `declared_arguments`:

```python
DeclareLaunchArgument(
    "task",
    default_value="floor",
    description="Goal selector: 'floor' (in front of shelf) or 'shelf' (middle-slab top).",
    choices=["floor", "shelf"],
),
```

The `choices=` enforcement and the `_TASK_TO_FILES` dict have a one-to-one
correspondence — adding a third task in the future means adding it to both.

## Visualization

No change. The existing static-world publisher renders the shelf cubes from
`pick_place_world.yml` as translucent brown cuboids regardless of the task
arg, and the object manager publishes the `pp_pick_object` and
`pp_place_target` markers from whichever yaml the launch file passes it.
With `task:=shelf`, the `pp_place_target` marker appears in the middle
compartment at the new pose; everything else is identical.

## Validation

After implementation, run from a fresh shell:

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
```

Then in order:

1. **Default smoke (regression guard).**
   `ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py
   armed:=true with_rviz:=true gz_headless:=true` (no `task:=` arg).
   Verify identical behavior to today: floor pick at (0.40, −0.30, 0.20),
   floor place at (0.40, +0.30, 0.20). Stop.

2. **`task:=shelf` static visual.**
   Same launch with `task:=shelf` appended. In RViz with the "Pick/Place
   Objects" display, the place-target marker (`pp_place_target` namespace)
   appears at `(0.85, +0.20, 0.52)`, sitting just above the middle slab in
   the middle compartment.

3. **`task:=shelf` full cycle.**
   Watch one full pick → pregrasp → place → retreat cycle. Pass criteria:
   - Arm reaches the in-shelf place pose; gripper opens; arm retreats.
   - No `[WARN] COLLISION:` line whose `vs <name>` field begins with
     `shelf_` fires during the cycle.
   - No collision-monitor sphere in RViz turns red against a shelf cube.

4. **Choices rejection.**
   `ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py
   task:=foo` exits with the standard launch-arg `choices` error before
   any nodes start. (One-line guard against typos.)

If validation step 3 fails because the planner stalls or hesitates near the
middle slab (fingertip grazing) or the upper slab (gripper-body clearance
during pregrasp), fall through to the tuning contingency below.

## Tuning contingency (deferred to implementation plan)

At placement, the fingertips sit 2.35 cm above the middle slab top — well
inside the SDF soft-cost band (`distance_threshold = 0.05` m) and within
the CaT termination zone if `p_max` is high. If the planner hesitates or
fails to converge on the place pose, the lever is
`cat_primitive_collision.p_max` in
`storm/content/configs/mpc/franka_reacher.yml` (currently `0.5`). Lowering
to `~0.2` would relax CaT termination probability on grazing rollouts; this
matches the open-item suggestion in `docs/mppi_obstacles_status.md`. The
implementation plan should include this as a conditional step gated on
"validation step 3 doesn't pass cleanly."

This tuning is **not** a deliverable of this spec. It only happens if needed
during implementation, and gets its own commit so it is easy to bisect or
revert.

## Out of scope

1. **Real-robot variant (`pick_place_real.launch.py`).** Sim only here. Easy
   to mirror later by applying the same launch-file diff plus task arg.
2. **Pose-duplication fix between `object_manager_params*.yaml` and
   `pick_place_task_manager_params*.yaml`.** Already flagged in the status
   doc; out of scope; doubled by this spec but not made worse in spirit.
3. **Pick from inside the shelf.** This spec only moves the place target
   into a compartment. Picking from a compartment is a separate task with
   its own approach-pose subtleties.
4. **Adding more `task` choices later.** The dict + `choices=` pattern
   scales to more entries trivially; not adding any in this spec.
5. **Gazebo physical shelf** (still no SDF model in the Gazebo world; same
   open item as before).

## Acceptance criteria

Spec is satisfied when:

- `object_manager_params_shelf.yaml` and
  `pick_place_task_manager_params_shelf.yaml` exist with the exact place
  poses listed above.
- `pick_place_sim_isaacsim.launch.py` declares the `task` arg with
  `choices=["floor", "shelf"]` and routes to the correct yaml pair.
- Validation steps 1, 2, 3, and 4 above all pass.
- No bridge code, no MPPI cost-weight changes, no shelf-geometry changes
  land in the same commit series unless validation step 3 explicitly
  requires the tuning contingency (which would be a separate, clearly-
  labelled commit).
