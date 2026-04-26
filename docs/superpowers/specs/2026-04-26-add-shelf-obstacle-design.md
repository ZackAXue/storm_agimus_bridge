# Add EKENABBEN shelf to MPPI's obstacle space

**Date:** 2026-04-26
**Status:** Design — pending user review

## Goal

Add the IKEA EKENABBEN open shelving unit (mesh at
`/workspace/mesh-20260426T150356Z-3-001/mesh/EKENABBEN open shelving unit/`)
as a **static** obstacle in MPPI's collision world for the
`pick_place_sim_isaacsim.launch.py` (Gazebo + RViz) demo, so that the planner
avoids the shelf during pick-and-place trajectories while remaining able to
reach into individual compartments.

This spec covers the shelf only. The desk will follow in a separate spec
that reuses the same pipeline.

## Constraints

- **MPPI iteration speed must not regress measurably.** Total active obstacles
  in MPPI's world must stay under ~30 cubes/spheres after this addition
  (today: 2 → after: ~9).
- **STORM's analytical primitives only.** Decomposition must produce
  axis-aligned-or-rotated cuboids (`cube`) — no mesh collision, no
  ellipsoids, no half-spaces.
- **Reach-into-compartments must be preserved.** The planner must be able to
  generate trajectories that enter the shelf's open compartments. A single
  bounding box around the entire shelf is therefore disallowed.
- **No bridge / planner code changes.** Plumbing for static-world primitives
  (YAML load + RViz visualization via `/storm_pick_place/static_world_markers`)
  already exists; this work only adds geometry data.

## Decomposition: 7 oriented cuboids (3 slabs + 4 corner columns)

The EKENABBEN is treated as a wireframe rack: three horizontal shelf surfaces
held up by four slender corner columns. Brackets, screws, lips, and rounded
edges are intentionally ignored — they have no influence on global collision
geometry at robot scale.

| Component | Count | Approx dims (m, W × H × D) | Notes |
|---|---:|---|---|
| Horizontal slab — lower | 1 | 0.70 × 0.015 × 0.35 | Y near the bottom |
| Horizontal slab — middle | 1 | 0.70 × 0.015 × 0.35 | Y near the middle |
| Horizontal slab — upper | 1 | 0.70 × 0.015 × 0.35 | Y near the top |
| Corner column — front-left | 1 | 0.035 × 0.85 × 0.035 | Spans full height |
| Corner column — front-right | 1 | 0.035 × 0.85 × 0.035 | |
| Corner column — back-left | 1 | 0.035 × 0.85 × 0.035 | |
| Corner column — back-right | 1 | 0.035 × 0.85 × 0.035 | |

Slab thicknesses, column cross-sections, and slab Y-heights shown above are
**placeholders to be replaced by values measured from the OBJ during
implementation.** The 7-piece structure is the contract; actual numbers are
pulled from the mesh's vertex data.

If mesh inspection finds 4 candidate horizontal levels rather than 3, the
implementation surfaces this and the user decides whether to drop one or
model it (changes the contract to 8 boxes; user-approved deviation).

## Pose

Fixed pose in the robot base frame (`fer_link0`):

| Field | Value |
|---|---|
| Translation | `(0.80, 0.00, 0.00)` m — in front of the robot, base on the floor |
| Orientation | Shelf width along world Y, depth along world X. Open compartments face **−X** (toward the robot). The pose's quaternion encodes Y-up→Z-up + 90° yaw. |

Each box's `pose` field in YAML is the **already-transformed world-frame
pose** (after applying the global shelf placement). The bridge does not need
to know about a "shelf root frame"; STORM treats every cube as an
independent primitive in the base frame.

## Box-generation helper script

Single-purpose helper at `storm/scripts/decompose_shelf.py`:

1. Loads the OBJ with `trimesh`.
2. Identifies horizontal slab faces by face normal (`|n_y_mesh| > 0.95`),
   clusters their centroids by Y to recover slab heights. Expected output:
   3 slab entries. If the cluster count differs (e.g. 4 levels detected),
   the script reports the count and aborts so the user can confirm before
   the YAML is written.
3. Identifies vertical column geometry by clustering vertices in the (X, Z)
   mesh plane near the four corners of the bounding box; produces 4 column
   entries with cross-sections from the local vertex spread.
4. Applies the global pose transform (translate `(0.80, 0, 0)` and rotate to
   front-face the robot) to convert each box's local mesh-frame pose into
   the YAML's robot-frame pose.
5. Emits a YAML block ready to paste / write into `pick_place_world.yml`.

The script is reusable for the desk in the follow-up spec (likely renamed to
`decompose_furniture.py` at that point). Inputs are the mesh path and the
target pose; outputs are deterministic YAML.

## Integration mechanism

One new YAML file plus one one-line parameter change.

```
storm/content/configs/gym/
  collision_table.yml        (unchanged)
  pick_place_world.yml       (NEW — slab + shelf, future home for desk)
```

`pick_place_world.yml` content shape:

```yaml
world_model:
  coll_objs:
    sphere: {}
    cube:
      table:               # carried over from collision_table.yml
        dims: [...]
        pose: [...]
      shelf_slab_lower:    # 7 entries from the decomposition above
        dims: [...]
        pose: [...]
      shelf_slab_middle:
        ...
      ...
      shelf_column_back_right:
        ...
```

```
ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml
  storm_world: collision_table.yml  →  pick_place_world.yml
```

The bridge's `_initialize_storm` already loads exactly one `storm_world`
file at planner init and merges runtime markers (`pp_barrier`, etc.) on top.
No bridge code change.

## Visualization

- **RViz** — already wired. The `_publish_static_world_markers` helper added
  earlier walks the YAML and emits one Marker per cube on
  `/storm_pick_place/static_world_markers` (latched, transient-local). The
  bundled `pick_place.rviz` already subscribes via the "Static World"
  display. The 7 shelf boxes appear as translucent brown cuboids at startup.
- **Gazebo** — **not in scope.** The Gazebo scene is not modified, so the
  shelf does not exist in Gazebo physics or cameras. MPPI's avoidance
  behavior is verified against MPPI's own world model; that is sufficient
  for the testing goal of this spec. Adding a Gazebo SDF model is listed
  under future work.

## Speed footprint

| Configuration | Active cubes | SDF ops/iter (rough) |
|---|---:|---:|
| Today (slab + dynamic barrier) | 2 | ~1.5 M |
| **After this spec** (slab + 7 shelf + dynamic barrier) | **9** | **~6.8 M** |
| Speed safety ceiling | ~30 | ~22 M |

Well under the safety ceiling. No measurable change to MPPI iteration
timing.

## Testing

After implementation, rebuild the bridge and relaunch:

```bash
colcon build --symlink-install --packages-select storm_agimus_bridge
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true
```

Verify in order:

1. **Init log:** the bridge's "MPPI world baked at init" line lists the
   shelf cubes, e.g.
   `cubes=[table, shelf_slab_lower, ..., shelf_column_back_right, pp_barrier_0]`.
2. **RViz visual:** the shelf appears as 7 translucent brown cuboids at
   `(0.80, 0, 0)`, oriented with open compartments facing the robot. Eyeball
   that the proportions roughly match the mesh.
3. **Collision monitor — no false reds:** during a normal pick→place cycle,
   no robot collision spheres turn red against any `shelf_*` obstacle. The
   trajectory clears the shelf.
4. **Forced-collision verification:** temporarily move the pick or place
   target into a shelf compartment by editing
   `storm_pick_place_demo/config/object_manager_params.yaml`
   (e.g. `pick_xyzquat: [0.85, -0.20, 0.40, 0,0,0,1]`) and relaunch. The
   planned approach should drive the arm into the shelf; the collision
   monitor must turn the relevant spheres red and the throttled
   `[WARN] COLLISION:` log must fire identifying a `shelf_*` obstacle.
   Then revert the edit. This step exists to confirm the new shelf cubes
   are actually wired into the monitor and the SDF, not just visualized.

## Out of scope

The following are deliberately deferred to keep this spec focused and the
implementation atomic:

1. **Desk addition** — same pipeline, separate spec, reuses
   `decompose_shelf.py` (likely renamed `decompose_furniture.py`).
2. **Pick/place targets inside shelf compartments** — the existing
   `(0.60, ±0.30, 0.20)` targets sit in front of the shelf, not inside it.
   Driving the arm into a compartment for a real pick is a follow-up
   `object_manager_params.yaml` edit.
3. **Gazebo physical render of the shelf** — drop an SDF model file and
   `<include>` it in the Gazebo world if cameras / physics need to see the
   shelf.
4. **Dynamic / perception-localized shelf pose** — runtime localization via
   fiducial or camera. Not needed for the static demo.

## Acceptance criteria

This spec is satisfied when:

- `pick_place_world.yml` exists with the 7 shelf boxes plus the carried-over
  table slab.
- `storm_mppi_planner_params.yaml` points at `pick_place_world.yml`.
- `storm/scripts/decompose_shelf.py` exists, runs without error, and emits
  the same 7 boxes (script is the source of truth; reproducible).
- All four testing steps above pass.
- MPPI's measured iteration time has not regressed (informal: no perceived
  slowdown in the demo).
