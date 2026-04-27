# MPPI Collision Obstacles — Status & Progress

**Last updated:** 2026-04-27 (shelf-place task variant in progress)
**Branch:** `master` (committed locally; outer repo ahead of `origin/master` by ~12 commits, inner `storm_agimus_bridge` repo by 4)

This document is the single reference for what MPPI's primitive-collision SDF
currently models, how those obstacles are wired through the bridge and RViz,
where to tune them, and what work has been done so far.

---

## TL;DR

- MPPI's analytical obstacle vocabulary is **`sphere` + `cube` only** (`storm_kit/geom/sdf/world.py`).
- The active world (post-merge of dynamic markers) contains **9 cubes**: 1 floor
  slab, 7 EKENABBEN shelf primitives, and (when re-enabled) 1 dynamic
  pick-place barrier.
- The bridge does **not** modify MPPI's world after planner init — markers
  present at init time are baked in; new/moved markers do not propagate.
  (This is a known limitation; see "Open items".)
- A CPU-side **collision monitor** runs in the bridge and publishes
  green/red sphere markers + a text overlay so collisions are visible
  end-to-end in RViz.

---

## Current world contents (the cubes MPPI sees)

Source of truth: [`storm/content/configs/gym/pick_place_world.yml`](../storm/content/configs/gym/pick_place_world.yml).

All poses are in `fer_link0` (the robot base). Pose format is
`[x, y, z, qx, qy, qz, qw]`. Dims are local-frame extents `[W, H, D]` rotated
by the pose's quaternion.

### Static (loaded from YAML at planner init)

| Name | Role | Dims (m) | Pose translation (m) | Notes |
|---|---|---|---|---|
| `table` | Ground / floor slab | `[2.00, 2.00, 0.20]` | `(0.00, 0.00, −0.20)` | Top at z = −0.10 (set deliberately to clear the `fer_link0` collision sphere; see "Why slab top is at z = −0.10"). |
| `shelf_slab_lower` | EKENABBEN bottom shelf | `[0.700, 0.015, 0.355]` | `(0.80, 0.00, +0.149)` | Top of slab ≈ z = 0.157. |
| `shelf_slab_middle` | EKENABBEN middle shelf | `[0.700, 0.015, 0.355]` | `(0.80, 0.00, +0.489)` | |
| `shelf_slab_upper` | EKENABBEN top shelf | `[0.700, 0.015, 0.355]` | `(0.80, 0.00, +0.817)` | |
| `shelf_column_front_left` | Corner column | `[0.035, 0.854, 0.035]` | `(0.640, +0.332, +0.427)` | "front" = robot-facing. |
| `shelf_column_front_right` | Corner column | `[0.035, 0.854, 0.035]` | `(0.640, −0.332, +0.427)` | |
| `shelf_column_back_left` | Corner column | `[0.035, 0.854, 0.035]` | `(0.960, +0.332, +0.427)` | "back" = far from robot. |
| `shelf_column_back_right` | Corner column | `[0.035, 0.854, 0.035]` | `(0.960, −0.332, +0.427)` | |

All shelf cubes share placement quaternion `(qx, qy, qz, qw) = (0.5, 0.5, 0.5, 0.5)`,
which is a 120° rotation about the (1, 1, 1) diagonal. It encodes the
mesh-Y-up → world-Z-up conversion **plus** a 90° yaw, with the net mapping:

```
mesh_x  →  world_y    (shelf width spans Y)
mesh_y  →  world_z    (shelf height runs along Z)
mesh_z  →  world_x    (shelf depth runs along X; +mesh_z = "back of shelf")
```

So the shelf at `x = 0.80` has its **open front face at world_x ≈ 0.625** and its
back at world_x ≈ 0.975, with the open compartments facing the robot.

### Dynamic (merged at planner init from `/storm_pick_place/objects_markers`)

| Marker namespace | Source | Currently active? | In MPPI obstacle space? |
|---|---|---|---|
| `pp_pick_object` | `object_manager_node` | yes | **No** — in `ignore_collision_namespaces` |
| `pp_place_target` | `object_manager_node` | yes | **No** — in `ignore_collision_namespaces` |
| `pp_barrier` | `object_manager_node` | **off** (`barrier_enabled: false`) | yes when on |

Filter list: `ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml`,
key `ignore_collision_namespaces` (currently `["pp_pick_object", "pp_place_target"]`).

### Summary count

```
slab + 7 shelf primitives                 = 8 active cubes (today, barrier off)
+ pp_barrier when re-enabled              → 9 active cubes
+ ignored visualization markers           = 2 (pick, place)
```

`Published static world markers: 8 primitive(s)` is the bridge's init log line
that confirms YAML load was successful.

### Why slab top is at z = −0.10 (and not 0)

`fer_link0` has a STORM collision sphere centered at `(0, 0, 0.05)` with
radius 0.08 m, so its bottom hangs to z = −0.03. With a slab at z_center = −0.10
(the original value), the slab spans z ∈ [−0.20, 0.00] and the base sphere was
permanently 30 mm "in collision" with it. That static violation polluted both
the MPPI cost landscape and CaT's running-max EMA, dulling its response to
real obstacles.

Fixed by lowering the slab to z_center = −0.20 (top at −0.10), giving 7 cm
clearance. See [`docs/superpowers/specs/2026-04-26-add-shelf-obstacle-design.md`](superpowers/specs/2026-04-26-add-shelf-obstacle-design.md)
"Static slab geometry" for full reasoning.

---

## How obstacles flow through the system

```
storm/content/configs/gym/pick_place_world.yml
         │
         │ loaded at init by:
         ▼
storm_agimus_bridge / storm_mppi_planner_node._initialize_storm()
         │
         │ + merged with /storm_pick_place/objects_markers (filtered)
         ▼
storm_kit MPPI subprocess (GPU)         RViz: Static World display
         │  ↑                                  (latched, transient_local)
         │  └────── /storm_pick_place/static_world_markers ←─┐
         │                                                    │
         ▼                                                    │
        SDF cost on each rollout step               CollisionMonitor
                                                    (per-tick CPU FK + SDF)
                                                              │
                                                              ▼
                                          /storm_pick_place/collision_markers
                                          (green = clear, red = penetrating)
                                          + throttled WARN log on penetration
```

### Code wiring

- **YAML load:** `storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py`
  → `_initialize_storm()` reads `storm_world` param, calls
  `load_yaml(...)`, merges markers with `_merge_markers_into_world(...)`,
  passes the merged dict to `ReacherTask(world_params=...)`.
- **Static-world publisher:** same file → `_publish_static_world_markers(world)`,
  emits one `Marker.CUBE` per YAML cube on
  `/storm_pick_place/static_world_markers` (latched).
- **Collision monitor:** [`storm_agimus_bridge/collision_monitor.py`](../ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/collision_monitor.py).
  Per-tick Pinocchio FK on the live joint state, transforms STORM's `franka.yml`
  collision spheres into world frame, computes signed distance to every
  cube/sphere in the merged world, publishes green/red marker spheres + a
  text overlay on `/storm_pick_place/collision_markers`. Pure observer — does
  not feed back into MPPI.

---

## Visualization topics

| Topic | Publisher | Purpose | RViz display |
|---|---|---|---|
| `/storm_pick_place/objects_markers` | `object_manager_node` | Pick / place / barrier visualization (and obstacle source) | "Pick/Place Objects" |
| `/storm_pick_place/static_world_markers` | `storm_mppi_planner_node` (latched) | Brown semi-transparent rendering of every YAML primitive (slab + shelf) | "Static World" |
| `/storm_pick_place/collision_markers` | `storm_mppi_planner_node` (per-tick) | One sphere per robot collision sphere — green when clear, red when penetrating; plus text overlay | "Collision Monitor" |

RViz config: [`ros2_ws/src/storm_pick_place_demo/rviz/pick_place.rviz`](../ros2_ws/src/storm_pick_place_demo/rviz/pick_place.rviz).

---

## MPPI tuning relevant to obstacles

File: [`storm/content/configs/mpc/franka_reacher.yml`](../storm/content/configs/mpc/franka_reacher.yml).

```yaml
cost:
  primitive_collision:
    weight: 2000.0           # was 1.0; bumped so the soft penalty actually bites
    distance_threshold: 0.05
    violation_clip_max: 0.2
    violation_scale: 0.25
mppi:
  cat_primitive_collision:
    enabled: true            # was false; CaT terminates colliding rollouts
    p_max: 0.5               # was 0.01; raised so termination probability is meaningful
    tau_c: 0.90              # was 0.95; slightly more responsive EMA
    tau_b: 0.90              # was 0.95
```

Net effect: with these settings, MPPI **refuses** to drive the gripper into a
shelf primitive; it will hesitate ("arm waits") rather than penetrate. This is
why the forced-collision verification step (Task 7 in the shelf plan) was
declared satisfied implicitly via Task 6's clean pick-and-place run rather
than executed literally.

---

## Tuning surfaces — where to edit what

| Goal | File |
|---|---|
| Move / resize / rotate one specific cube | [`pick_place_world.yml`](../storm/content/configs/gym/pick_place_world.yml) directly |
| Move the whole shelf or regenerate from mesh | [`storm/scripts/decompose_shelf.py`](../storm/scripts/decompose_shelf.py) — CLI args `--x --y --z`, then refresh `pick_place_world.yml` |
| Change column cross-section, slab thickness, cluster eps | constants at top of `decompose_shelf.py`, then re-validate (`storm/scripts/validate_decompose_shelf.py`) and regenerate |
| Swap which world YAML the bridge loads | `storm_world` in [`storm_mppi_planner_params.yaml`](../ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml) |
| Change pick / place pose | both [`object_manager_params.yaml`](../ros2_ws/src/storm_pick_place_demo/config/object_manager_params.yaml) (markers) **and** [`pick_place_task_manager_params.yaml`](../ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params.yaml) (goal poses); these duplicate the pose and must stay in sync |
| Re-enable the dynamic barrier | `barrier_enabled: true` in `object_manager_params.yaml` |
| Change which marker namespaces become MPPI obstacles | `ignore_collision_namespaces` in `storm_mppi_planner_params.yaml` |
| Tune how strongly MPPI dodges | `cost.primitive_collision.weight` and `mppi.cat_primitive_collision.*` in [`franka_reacher.yml`](../storm/content/configs/mpc/franka_reacher.yml) |

After most of these edits: no rebuild needed (config-only). For changes inside
the Python bridge package, run
`colcon build --symlink-install --packages-select storm_agimus_bridge`.

---

## Progress log

### 2026-04-25 — collision-avoidance debugging

- Diagnosed: arm plowing through the `pp_barrier` despite "obstacle present" → root cause was three-fold:
  1. `primitive_collision.weight = 1.0` vs `goal_pose.weight = [100, 200]` made the soft penalty negligible.
  2. `cat_primitive_collision.enabled = false` meant no hard rollout rejection.
  3. Floor slab top at z = 0 caused 30 mm permanent overlap with `fer_link0`'s collision sphere, polluting CaT's running-max EMA.
- Fixed all three.
- Result: arm cleanly swings around `pp_barrier`.

### 2026-04-25 — collision visualization & monitor

- Added [`collision_monitor.py`](../ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/collision_monitor.py): per-tick Pinocchio FK + analytic SDF check against the merged world, with green/red sphere markers and a text overlay.
- Added latched `/storm_pick_place/static_world_markers` publisher so YAML primitives are visible in RViz.
- Registered both as MarkerArray displays in [`pick_place.rviz`](../ros2_ws/src/storm_pick_place_demo/rviz/pick_place.rviz).

### 2026-04-26 — IKEA EKENABBEN shelf addition

- **Spec:** [`docs/superpowers/specs/2026-04-26-add-shelf-obstacle-design.md`](superpowers/specs/2026-04-26-add-shelf-obstacle-design.md)
- **Plan:** [`docs/superpowers/plans/2026-04-26-add-shelf-obstacle.md`](superpowers/plans/2026-04-26-add-shelf-obstacle.md)
- Mesh probe (`inspect_shelf_mesh.py`) found 4 horizontal-face Y clusters; lowest cluster (~7 mm spread at floor level) was column endcaps, not a real slab. Filtered with `_MIN_SLAB_CLUSTER_THICKNESS = 0.020`.
- Implemented [`decompose_shelf.py`](../storm/scripts/decompose_shelf.py): trimesh-based extractor → 7 cubes (3 slabs + 4 corner columns) with `(0.80, 0, 0)` placement and `(0.5, 0.5, 0.5, 0.5)` quaternion.
- Validator [`validate_decompose_shelf.py`](../storm/scripts/validate_decompose_shelf.py) asserts the 7-cube contract; passes.
- Built [`pick_place_world.yml`](../storm/content/configs/gym/pick_place_world.yml) (1 floor + 7 shelf cubes); bridge param flipped to point at it.
- Pulled pick/place forward to `(0.40, ±0.30, 0.20)` so the gripper has clear space in front of the shelf; barrier disabled.
- Verified end-to-end: full pick→place cycle completes with no `vs shelf_*` WARNs, no false reds.

### 2026-04-27 — shelf-place task variant (in progress)

Adding a `task:={floor,shelf}` launch arg to `pick_place_sim_isaacsim.launch.py`
so the operator selects which scene to demo. Floor task unchanged; shelf task
picks the cube from `(0.30, −0.30, 0.20)` and places it on the close-shelf's
middle slab using a frontal grasp.

- **Spec:** [`docs/superpowers/specs/2026-04-27-shelf-place-task-design.md`](superpowers/specs/2026-04-27-shelf-place-task-design.md)
- **Plan:** [`docs/superpowers/plans/2026-04-27-shelf-place-task.md`](superpowers/plans/2026-04-27-shelf-place-task.md)

#### Design (current)

| | Floor task (default) | Shelf task (`task:=shelf`) |
|---|---|---|
| World yaml | `pick_place_world.yml` (shelf at 0.80) | `pick_place_world_shelf_close.yml` (shelf at 0.45) |
| Pick xyzquat | `(0.40, −0.30, 0.20, 1, 0, 0, 0)` | `(0.30, −0.30, 0.20, 1, 0, 0, 0)` |
| Place xyzquat | `(0.40, +0.30, 0.20, 1, 0, 0, 0)` top-down | `(0.50, +0.20, 0.52, 0, +0.7071068, 0, 0.7071068)` frontal |
| pregrasp_offset | `(0, 0, +0.10)` vertical | `(−0.10, 0, 0)` along −X |
| retreat_offset | `(0, 0, +0.10)` vertical | `(−0.10, 0, 0)` along −X |
| lift_offset | `(0, 0, +0.15)` (vertical, post-pick) | same |

The launch file looks up an `(object_yaml, task_manager_yaml, world_yaml)`
3-tuple from a module-scope `_TASK_TO_FILES` dict and passes the world
basename as a `storm_world` ROS-param override to `storm_planner_node`. No
bridge code was modified.

#### Files changed (so far)

- **NEW:** `storm/content/configs/gym/pick_place_world_shelf_close.yml`
  (regenerable via `decompose_shelf.py --x 0.45`).
- **NEW:** `ros2_ws/src/storm_pick_place_demo/config/object_manager_params_shelf.yaml`
  (sibling of `object_manager_params.yaml`, only place pose differs).
- **NEW:** `ros2_ws/src/storm_pick_place_demo/config/pick_place_task_manager_params_shelf.yaml`
  (sibling of `pick_place_task_manager_params.yaml`, place pose + frontal-grasp
  offsets differ).
- **MODIFIED:** `ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py`
  (added `task` arg with `choices=["floor","shelf"]`, 3-tuple `_TASK_TO_FILES`
  dict, `storm_world` parameter override).

#### Validation status

| Plan task | What | Status |
|---|---|---|
| 1 | Create `object_manager_params_shelf.yaml` | ✓ committed |
| 2 | Create `pick_place_task_manager_params_shelf.yaml` | ✓ committed |
| 3 | Generate close-shelf world yaml at x=0.45 | ✓ committed (regenerated from x=0.50 → x=0.45 per user pref) |
| 4 | Wire launch file (`task` arg + `storm_world` override) | ✓ committed |
| 5 | Floor smoke (regression guard) | ✓ pass (after PyTorch reinstall — see Section 6 of `troubleshooting.md`) |
| 6 | `task:=shelf` static visual | **partial** — markers were placed, but qy quaternion sign was wrong (gripper faced base, not shelf); refined `(0, +0.7071068, 0, +0.7071068)` and shelf moved x=0.50 → x=0.45 per user request. **User to re-verify.** |
| 7 | `task:=shelf` full cycle | not yet started |
| 8 | Tuning contingency (conditional, p_max ↘ 0.2) | only if Task 7 fails |
| 9 | `task:=foo` choices rejection | already verified during initial impl (`ros2 launch ... --show-args` smoke) |

#### Detours during this iteration

1. **Reachability pivot** — original spec proposed place at `(0.85, +0.20, 0.52)` with top-down grasp. User-side validation showed that's beyond Franka FER's ~0.855 m reach. Pivoted to closer shelf + frontal grasp (committed as `1ae26a8`, `ef3fc40`, `930d2fa`, `fe6bcf5`).
2. **PyTorch reloc-type error** — bridge crashed at startup with `unexpected reloc type 0x08000001` on first re-launch. Root cause: cu128 PyTorch reinstall (RTX 5090 / sm_120) doesn't persist across container rebuilds. Fix: re-run the two `pip3 install` lines from `troubleshooting.md` Section 6. Permanent fix is a Dockerfile change (pending).
3. **Quaternion sign bug** — frontal-grasp quat written as `(0, −0.7071068, 0, 0.7071068)` is a −90° rotation about world Y, mapping EE +Z → world −X (gripper faces base). Correct rotation is +90° about world Y, quat `(0, +0.7071068, 0, +0.7071068)`. Fixed in commit `be33b03`.
4. **Shelf placement preference** — user iteratively tightened from x=0.80 → x=0.50 → x=0.45. Slab x extent at shelf=0.45 is `[0.2725, 0.6275]`, so the place pose `(0.50, …)` sits 0.05 m back of slab front. Reachability: place ~0.75 m, frontal pregrasp ~0.69 m, both comfortably inside 0.855 m envelope.

#### How to tune the shelf yourself (no Claude needed)

- **Move the shelf** — re-run `storm/scripts/decompose_shelf.py --x <new_x>` and pipe into `pick_place_world_shelf_close.yml` (recipe in spec or in the plan's Task 3). No rebuild needed; bridge re-reads at planner init.
- **Change place pose** — edit BOTH `object_manager_params_shelf.yaml` (marker, identity quat) AND `pick_place_task_manager_params_shelf.yaml` (TCP goal, frontal quat). The pose is duplicated by design — the two-file pose-duplication trap is acknowledged out-of-scope in the spec.
- **Slab x extent for shelf at world_x = X:** `[X − 0.1775, X + 0.1775]`. Place x must be in this range for the cube to actually rest on the slab.
- **Reach envelope:** place radial = `√(x² + 0.04 + 0.27)`; max ~0.855 m gives place x ≤ 0.65. Frontal pregrasp sits at place x − 0.10 so it's always closer to base than the place.

#### Next session pickup

1. Re-launch `task:=shelf` (with `armed:=false` first, then `armed:=true`) and confirm:
   - Shelf renders with slabs at x=0.45 (closer than the 0.50 the user previously saw).
   - `pp_place_target` marker sits inside the middle compartment at `(0.50, +0.20, 0.52)`.
   - Gripper EE +Z (the approach axis) points **into the shelf** (world +X), not toward the base, during PLACE_PREGRASP.
2. If static visual passes, run armed full cycle and check the three Task-7 criteria (no `vs shelf_*` WARNs, no red collision spheres, task manager loops `PLACE_RETREAT → PICK_PREGRASP`).
3. If a phase stalls, fall through to Task 8 (lower `cat_primitive_collision.p_max` to 0.2 in `storm/content/configs/mpc/franka_reacher.yml`) — separate commit so it's revertable.
4. Once Tasks 6 and 7 pass, dispatch the final code reviewer (Task #13 in the agentic todo list).

### Commit history (newest first, outer repo)

```
be33b03 shelf-task: shelf to (0.45,0,0); fix frontal grasp quat sign
fe6bcf5 docs: revise shelf-place spec/plan for closer shelf + frontal grasp
930d2fa launch: add storm_world override per task; map task to (obj, task, world) 3-tuple
ef3fc40 shelf configs: closer pick/place + frontal grasp + −X pregrasp/retreat
1ae26a8 add pick_place_world_shelf_close.yml for shelf-task close placement
0051e04 wire task:={floor,shelf} arg into pick_place_sim_isaacsim launch
e8dbe10 add pick_place_task_manager_params_shelf.yaml (goal on middle slab)
cc59396 add object_manager_params_shelf.yaml (place on middle slab)
09e3e32 docs: implementation plan for shelf-place task variant
1f1ba4f docs: design spec for shelf-place task variant
a1ac4fc docs: status summary of MPPI collision obstacles and progress
1143dea move pick/place forward and disable pp_barrier for shelf scene
c31ba26 bump storm_agimus_bridge: switch storm_world to pick_place_world.yml
b65a8b4 add pick_place_world.yml (floor slab + EKENABBEN 7-cube shelf)
f547c83 promote column cross-section and cluster eps to named constants
ec33676 add decompose_shelf.py + validator (7-cube EKENABBEN decomposition)
3fe3fb6 add inspect_shelf_mesh.py probe for EKENABBEN structure
417e29e docs: implementation plan for adding EKENABBEN shelf to MPPI
fe4eb3e docs: design spec for adding EKENABBEN shelf to MPPI obstacles
cb5e84b fix: make MPPI actually avoid primitive obstacles
aa410b0 Bump storm_agimus_bridge for visualization; refresh rviz config
```

Inner repo (`storm_agimus_bridge`):

```
bd1f0de switch storm_world to pick_place_world.yml
0fce73c Add visualization for MPPI planner
7363033 Add collision_monitor and tune MPPI cost weights
```

---

## Open items

### Backup / push to GitHub

Outer repo has its remote at `https://github.com/ZackAXue/mppi_arm.git`.
Inner repo has been repointed to the new fork
`https://github.com/ZackAXue/storm_agimus_bridge.git`. **Push pending GitHub
auth in the dev container** — the VSCode credential socket is currently not
connected to this shell. See [`docs/mppi_obstacles_status.md`](mppi_obstacles_status.md#) (here)
for the auth-fix options (VSCode terminal, SSH key, or PAT).

After auth is resolved, the push sequence is:

```bash
# Inner repo first (force-push, since it does not share history with the fork)
cd /workspace/ros2_ws/src/storm_agimus_bridge
git push --force origin master

# Then outer; convert nested repo into a registered submodule
cd /workspace
git rm --cached ros2_ws/src/storm_agimus_bridge
git submodule add -f https://github.com/ZackAXue/storm_agimus_bridge.git \
                    ros2_ws/src/storm_agimus_bridge
git add .gitmodules ros2_ws/src/storm_agimus_bridge
git commit -m "register storm_agimus_bridge as a submodule pointing at the fork"
git push origin master
```

### Per-tick world updates

`storm_mppi_planner_node._tick()` updates the goal pose every iteration but
does **not** push world updates into MPPI. Markers added or moved after init
are visible to the collision monitor (which re-merges every tick) but not to
MPPI's SDF. This is fine for the static shelf today; will need to be fixed
when adding perception-localized obstacles or moveable furniture.

### Pose duplication

`pick_xyzquat` and `place_xyzquat` are mirrored in
`object_manager_params.yaml` (visualization markers, identity orientation)
and `pick_place_task_manager_params.yaml` (planner goals, top-down quaternion).
The two drift if only one is updated — observed and fixed during the shelf
work. A single-source-of-truth refactor is overdue.

### Desk addition

Same pipeline as shelf, separate brainstorm pending. Rename
`decompose_shelf.py` → `decompose_furniture.py` and add a "tabletop + 4 legs"
extractor. The mesh is already on disk
(`mesh-20260426T150356Z-3-001/mesh/ImageToStl.com_LINNMON++OLOV+desk/`).

### Pick-from-shelf demo

Move pick/place inside compartments — e.g. pick from
`(0.85, −0.20, 0.30)` (lower compartment), place on
`(0.85, +0.20, 0.50)` (middle slab top). May require softening
`cat_primitive_collision.p_max` to let the gripper thread the ~63 cm-wide
front opening between the corner columns.

### Gazebo physical render

The shelf exists in MPPI's world and in RViz; **Gazebo physics has no shelf**.
For a more realistic sim (cameras / contacts), drop an SDF model into the
Gazebo world. Out of scope for the current obstacle-avoidance demo.

### Re-enable barrier

`barrier_enabled` is currently `false` because the original tall blue column
constrained the path between pick and place at `(0.40, ±0.30)`, which is far
forward of where the barrier was useful. Flip it back to `true` if you want
to re-test the original swing-around-column behavior.

---

## Reference files

- Spec: [`docs/superpowers/specs/2026-04-26-add-shelf-obstacle-design.md`](superpowers/specs/2026-04-26-add-shelf-obstacle-design.md)
- Plan: [`docs/superpowers/plans/2026-04-26-add-shelf-obstacle.md`](superpowers/plans/2026-04-26-add-shelf-obstacle.md)
- World: [`storm/content/configs/gym/pick_place_world.yml`](../storm/content/configs/gym/pick_place_world.yml)
- MPPI tuning: [`storm/content/configs/mpc/franka_reacher.yml`](../storm/content/configs/mpc/franka_reacher.yml)
- Helper script: [`storm/scripts/decompose_shelf.py`](../storm/scripts/decompose_shelf.py)
- Validator: [`storm/scripts/validate_decompose_shelf.py`](../storm/scripts/validate_decompose_shelf.py)
- Bridge: [`ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py`](../ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py)
- Monitor: [`ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/collision_monitor.py`](../ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/collision_monitor.py)
- RViz: [`ros2_ws/src/storm_pick_place_demo/rviz/pick_place.rviz`](../ros2_ws/src/storm_pick_place_demo/rviz/pick_place.rviz)
- Top-level: [`README.md`](../README.md), [`TROUBLESHOOTING.md`](../TROUBLESHOOTING.md), [`troubleshooting.md`](../troubleshooting.md)
