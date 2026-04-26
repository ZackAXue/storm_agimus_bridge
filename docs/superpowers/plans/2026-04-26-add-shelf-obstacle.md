# Add EKENABBEN shelf to MPPI obstacles — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the IKEA EKENABBEN open shelving unit as a static, 7-cube obstacle in MPPI's collision world, so the planner avoids it during pick-and-place trajectories while remaining able to reach into individual compartments.

**Architecture:** A reproducible `trimesh`-based helper script reads the OBJ, identifies the 3 horizontal slabs and 4 corner columns, and emits a YAML block for STORM's primitive-collision SDF. The block is assembled into a new `pick_place_world.yml` alongside the existing floor slab. The bridge's `storm_world` parameter switches to the new file; no bridge code changes. RViz already visualizes static-world primitives via `/storm_pick_place/static_world_markers`, so the shelf appears automatically.

**Tech Stack:** Python 3.10, trimesh 4.11, NumPy, PyYAML, ROS 2 Humble (colcon, rclpy), STORM (storm_kit), Gazebo Ignition Fortress, RViz2.

**Spec:** [`docs/superpowers/specs/2026-04-26-add-shelf-obstacle-design.md`](../specs/2026-04-26-add-shelf-obstacle-design.md)

---

## File map

| File | Action | Purpose |
|---|---|---|
| `storm/scripts/inspect_shelf_mesh.py` | **Create** | One-shot probe: prints bbox + slab-cluster counts + face-normal histogram so we know the mesh structure before writing the decomposer. |
| `storm/scripts/decompose_shelf.py` | **Create** | The reusable helper. Loads OBJ, returns a dict of named cubes with world-frame `dims` and `pose`. CLI prints YAML to stdout. |
| `storm/scripts/validate_decompose_shelf.py` | **Create** | Asserts the 7-cube contract (names, dimension ranges, world-frame translation/rotation). Pure assertions, exit 1 on failure. Mirrors the project's existing `validate_shifted_cat_primitive_collision.py` pattern. |
| `storm/content/configs/gym/pick_place_world.yml` | **Create** | Combined STORM world: carries forward the floor slab from `collision_table.yml`, then 7 shelf cubes from the helper. Future home for desk additions. |
| `ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml` | **Modify** | Flip `storm_world: collision_table.yml` → `pick_place_world.yml`. |

`collision_table.yml` is **not** modified — it stays as the legacy reference. The bridge node, monitor, and RViz config also stay untouched (the static-world publisher already added handles visualization).

---

## Task 1: Mesh inspection probe

Confirm the EKENABBEN OBJ actually has 3 horizontal slabs and 4 corner columns before writing the decomposer. If the mesh disagrees (e.g. 4 slabs detected), stop and ask the user how to proceed.

**Files:**
- Create: `storm/scripts/inspect_shelf_mesh.py`

- [ ] **Step 1: Write the probe**

```python
# storm/scripts/inspect_shelf_mesh.py
"""Probe the EKENABBEN OBJ: bbox, horizontal-face Y-clusters, corner columns.

Prints diagnostics. Used once before writing decompose_shelf.py to confirm
the 3-slab / 4-column structure. Idempotent; safe to keep around for future
furniture meshes.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import trimesh

MESH_PATH = Path(
    "/workspace/mesh-20260426T150356Z-3-001/mesh/"
    "EKENABBEN open shelving unit/EKENABBEN open shelving unit.obj"
)


def main() -> int:
    mesh = trimesh.load(MESH_PATH, force="mesh")
    bb_min, bb_max = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    print(f"verts: {len(mesh.vertices)}  faces: {len(mesh.faces)}")
    print(f"bbox min: {bb_min}")
    print(f"bbox max: {bb_max}")
    print(f"size (W_x H_y D_z): {bb_max - bb_min}")

    n = mesh.face_normals
    horiz = np.abs(n[:, 1]) > 0.95
    print(f"\nhorizontal faces (|n_y|>0.95): {int(horiz.sum())} / {len(n)}")

    if int(horiz.sum()) == 0:
        print("ERROR: no horizontal faces detected; mesh axis convention may differ.")
        return 1

    ys = np.sort(mesh.triangles_center[horiz, 1])
    print(f"horizontal-face Y range: [{ys.min():.4f}, {ys.max():.4f}]")

    eps = 0.05  # 5cm: merge plank top+bottom into one cluster
    clusters: list[tuple[float, float, float]] = []
    cur = [float(ys[0])]
    for y in ys[1:]:
        y = float(y)
        if y - cur[-1] < eps:
            cur.append(y)
        else:
            clusters.append((sum(cur) / len(cur), min(cur), max(cur)))
            cur = [y]
    clusters.append((sum(cur) / len(cur), min(cur), max(cur)))

    print(f"\nSlab clusters at eps={eps}: {len(clusters)}")
    for i, (mid, mn, mx) in enumerate(clusters):
        print(f"  cluster {i}: y_mid={mid:.4f}, range=[{mn:.4f}, {mx:.4f}], thickness={mx-mn:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run the probe**

```bash
cd /workspace && python3 storm/scripts/inspect_shelf_mesh.py
```

Expected output (approximate, exact numbers will vary slightly):
```
verts: 1975  faces: 2380
bbox min: [-0.34989...  0.       -0.17739...]
bbox max: [ 0.34987...  0.85362...  0.17738...]
size (W_x H_y D_z): [0.69976... 0.85362... 0.35477...]

horizontal faces (|n_y|>0.95): ~200-700 / 2380
horizontal-face Y range: [..., ...]

Slab clusters at eps=0.05: 3
  cluster 0: y_mid=~0.0,    range=[..., ...], thickness=...
  cluster 1: y_mid=~0.4-0.5, range=[..., ...], thickness=...
  cluster 2: y_mid=~0.85,   range=[..., ...], thickness=...
```

**Decision gate:**
- If `Slab clusters: 3` → proceed to Task 2.
- If `Slab clusters: 4` → **stop and surface to user**: print the four cluster heights and ask whether to drop one (e.g. a redundant top/bottom feet pair) or model all four. Update the spec/plan if the user wants 4 boxes.
- If `Slab clusters: 1 or 2` → mesh axis convention is different from expected; probe `|n_x|>0.95` and `|n_z|>0.95` to find the up axis, then re-run.

- [ ] **Step 3: Commit the probe**

```bash
cd /workspace
git add storm/scripts/inspect_shelf_mesh.py
git commit -m "add inspect_shelf_mesh.py probe for EKENABBEN structure"
```

---

## Task 2: Decomposition helper + validator (TDD)

Write the validator first (red), then the helper (green). The validator asserts the 7-cube contract from the spec.

**Files:**
- Create: `storm/scripts/validate_decompose_shelf.py`
- Create: `storm/scripts/decompose_shelf.py`

- [ ] **Step 1: Write the validator (failing — `decompose` doesn't exist yet)**

```python
# storm/scripts/validate_decompose_shelf.py
"""Validate the 7-cube contract of decompose_shelf.py against the EKENABBEN OBJ.

Asserts: 7 boxes, expected names, dimension ranges, world translation
~ (0.80, 0, 0), placement quaternion ~ (0.5, 0.5, 0.5, 0.5).
"""
from __future__ import annotations
import sys
from pathlib import Path

# Make the sibling module importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from decompose_shelf import decompose  # noqa: E402

MESH_PATH = Path(
    "/workspace/mesh-20260426T150356Z-3-001/mesh/"
    "EKENABBEN open shelving unit/EKENABBEN open shelving unit.obj"
)
WORLD_XYZ = (0.80, 0.0, 0.0)


def main() -> int:
    cubes = decompose(MESH_PATH, WORLD_XYZ)

    expected_names = {
        "shelf_slab_lower",
        "shelf_slab_middle",
        "shelf_slab_upper",
        "shelf_column_front_left",
        "shelf_column_front_right",
        "shelf_column_back_left",
        "shelf_column_back_right",
    }
    assert set(cubes.keys()) == expected_names, (
        f"name mismatch; missing={expected_names - set(cubes.keys())}, "
        f"extra={set(cubes.keys()) - expected_names}"
    )

    slabs = {k: v for k, v in cubes.items() if "slab" in k}
    columns = {k: v for k, v in cubes.items() if "column" in k}
    assert len(slabs) == 3, f"expected 3 slabs, got {len(slabs)}"
    assert len(columns) == 4, f"expected 4 columns, got {len(columns)}"

    for k, s in slabs.items():
        W, T, D = s["dims"]
        assert 0.65 < W < 0.75, f"{k} width {W} out of [0.65, 0.75]"
        assert 0.005 < T < 0.05, f"{k} thickness {T} out of [0.005, 0.05]"
        assert 0.30 < D < 0.40, f"{k} depth {D} out of [0.30, 0.40]"

    for k, c in columns.items():
        Wc, Hc, Dc = c["dims"]
        assert 0.005 < Wc < 0.07, f"{k} cross-W {Wc} out of [0.005, 0.07]"
        assert 0.80 < Hc < 0.90, f"{k} height {Hc} out of [0.80, 0.90]"
        assert 0.005 < Dc < 0.07, f"{k} cross-D {Dc} out of [0.005, 0.07]"

    quat_target = (0.5, 0.5, 0.5, 0.5)
    for k, c in cubes.items():
        x, y, z, qx, qy, qz, qw = c["pose"]
        assert 0.5 < x < 1.1, f"{k} world_x {x} out of [0.5, 1.1]"
        assert -0.5 < y < 0.5, f"{k} world_y {y} out of [-0.5, 0.5]"
        assert -0.05 < z < 0.95, f"{k} world_z {z} out of [-0.05, 0.95]"
        for got, want, label in zip(
            (qx, qy, qz, qw), quat_target, ("qx", "qy", "qz", "qw")
        ):
            assert abs(got - want) < 1e-3, f"{k} {label}={got} not ~{want}"

    print(f"[PASS] decompose() emits {len(cubes)} cubes for EKENABBEN at {WORLD_XYZ}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run validator and confirm it fails**

```bash
cd /workspace && python3 storm/scripts/validate_decompose_shelf.py
```

Expected: `ModuleNotFoundError: No module named 'decompose_shelf'` (or similar import failure).

- [ ] **Step 3: Implement `decompose_shelf.py`**

```python
# storm/scripts/decompose_shelf.py
"""Decompose an open shelving unit OBJ (e.g. IKEA EKENABBEN) into 7 cuboids.

Output structure: 3 horizontal slabs (lower / middle / upper) and 4 corner
columns (front_left, front_right, back_left, back_right). All cubes share
the same world-placement rotation.

Mesh axis convention (Y-up, Z is depth toward shelf back):
    mesh_x  -> width   (along world_y after placement)
    mesh_y  -> height  (along world_z)
    mesh_z  -> depth   (along world_x; positive mesh_z is the shelf "back",
                        away from the robot)

Robot placement (world == fer_link0 frame):
    Translation: (x, y, z) — default (0.80, 0.00, 0.00) per the design spec.
    Rotation: 120-degree turn about (1, 1, 1) — quaternion (0.5, 0.5, 0.5, 0.5).
    This produces a right-handed mapping
        mesh_x -> world_y, mesh_y -> world_z, mesh_z -> world_x
    so the shelf opens toward -world_x (toward the robot at the origin).
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import trimesh
import yaml


_QUAT_XYZW: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5)
_R = np.array(
    [[0.0, 0.0, 1.0],
     [1.0, 0.0, 0.0],
     [0.0, 1.0, 0.0]],
    dtype=float,
)


@dataclass
class _Cube:
    name: str
    dims: tuple[float, float, float]          # local extents (mesh-frame W, H, D)
    mesh_center: tuple[float, float, float]   # box center in mesh frame


def _slab_clusters(mesh: trimesh.Trimesh, eps: float = 0.05) -> list[float]:
    """Cluster Y-centroids of horizontal faces. Returns sorted cluster centers."""
    n = mesh.face_normals
    horizontal = np.abs(n[:, 1]) > 0.95
    if not horizontal.any():
        raise RuntimeError(
            "No horizontal faces detected (|n_y|>0.95). "
            "Mesh axis convention may differ from Y-up; rerun inspect_shelf_mesh.py."
        )
    ys = np.sort(mesh.triangles_center[horizontal, 1])
    centers: list[float] = []
    cur = [float(ys[0])]
    for y in ys[1:]:
        y = float(y)
        if y - cur[-1] < eps:
            cur.append(y)
        else:
            centers.append(sum(cur) / len(cur))
            cur = [y]
    centers.append(sum(cur) / len(cur))
    return centers


def _slab_thickness(mesh: trimesh.Trimesh, y_center: float, eps: float = 0.05) -> float:
    """Estimate slab thickness from the spread of horizontal-face Y centroids near y_center."""
    n = mesh.face_normals
    horizontal = np.abs(n[:, 1]) > 0.95
    centroids = mesh.triangles_center[horizontal, 1]
    in_cluster = (centroids > y_center - eps) & (centroids < y_center + eps)
    ys = centroids[in_cluster]
    if ys.size == 0:
        return 0.015  # nominal IKEA panel thickness
    spread = float(ys.max() - ys.min())
    # Floor at 0.01m so the cube isn't degenerately thin in MPPI's SDF.
    return max(spread, 0.010)


def _extract_slabs(mesh: trimesh.Trimesh, slab_y: Iterable[float]) -> list[_Cube]:
    bbox_min = mesh.vertices.min(axis=0)
    bbox_max = mesh.vertices.max(axis=0)
    width_x = float(bbox_max[0] - bbox_min[0])
    depth_z = float(bbox_max[2] - bbox_min[2])
    cubes: list[_Cube] = []
    for y_center, suffix in zip(sorted(slab_y), ("lower", "middle", "upper")):
        thickness = _slab_thickness(mesh, y_center)
        cubes.append(_Cube(
            name=f"shelf_slab_{suffix}",
            dims=(width_x, thickness, depth_z),
            mesh_center=(0.0, float(y_center), 0.0),
        ))
    return cubes


def _extract_columns(mesh: trimesh.Trimesh, cross_section: float = 0.035) -> list[_Cube]:
    """Four full-height columns at the corners of the mesh bounding box."""
    bbox_max = mesh.vertices.max(axis=0)
    bbox_min = mesh.vertices.min(axis=0)
    height = float(bbox_max[1] - bbox_min[1])
    half_x = float(bbox_max[0]) - cross_section / 2.0
    half_z = float(bbox_max[2]) - cross_section / 2.0
    cubes: list[_Cube] = []
    # depth_label: front = mesh_z negative (shelf side facing robot at -world_x).
    # side_label: left  = robot's left = world_y positive = mesh_x positive.
    for sz, depth_label in ((-1, "front"), (+1, "back")):
        for sx, side_label in ((+1, "left"), (-1, "right")):
            cubes.append(_Cube(
                name=f"shelf_column_{depth_label}_{side_label}",
                dims=(cross_section, height, cross_section),
                mesh_center=(sx * half_x, height / 2.0, sz * half_z),
            ))
    return cubes


def _to_world_pose(c: _Cube, world_xyz: tuple[float, float, float]) -> list[float]:
    cw = _R @ np.array(c.mesh_center) + np.array(world_xyz)
    qx, qy, qz, qw = _QUAT_XYZW
    return [float(cw[0]), float(cw[1]), float(cw[2]), qx, qy, qz, qw]


def decompose(
    mesh_path: Path,
    world_xyz: tuple[float, float, float] = (0.80, 0.0, 0.0),
) -> dict:
    """Decompose `mesh_path` into a dict {name: {dims, pose}} ready for STORM YAML."""
    mesh = trimesh.load(mesh_path, force="mesh")
    cluster_y = _slab_clusters(mesh)
    if len(cluster_y) != 3:
        raise RuntimeError(
            f"Expected 3 slab clusters, got {len(cluster_y)} at heights "
            f"{[round(y, 4) for y in cluster_y]}. Inspect mesh and adjust eps."
        )
    cubes = _extract_slabs(mesh, cluster_y) + _extract_columns(mesh)
    out: dict = {}
    for c in cubes:
        out[c.name] = {
            "dims": [float(d) for d in c.dims],
            "pose": _to_world_pose(c, world_xyz),
        }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mesh", type=Path, required=True, help="Path to the shelf OBJ.")
    p.add_argument("--x", type=float, default=0.80, help="World x (fer_link0 frame).")
    p.add_argument("--y", type=float, default=0.00, help="World y (fer_link0 frame).")
    p.add_argument("--z", type=float, default=0.00, help="World z (fer_link0 frame).")
    args = p.parse_args()
    cubes = decompose(args.mesh, (args.x, args.y, args.z))
    print(yaml.dump(cubes, default_flow_style=None, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run validator and confirm it passes**

```bash
cd /workspace && python3 storm/scripts/validate_decompose_shelf.py
```

Expected:
```
[PASS] decompose() emits 7 cubes for EKENABBEN at (0.8, 0.0, 0.0)
```

If any assertion fails: read the message, adjust `decompose_shelf.py` (most commonly: tweak the `eps` cluster threshold, or adjust the column `cross_section` default), rerun.

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add storm/scripts/decompose_shelf.py storm/scripts/validate_decompose_shelf.py
git commit -m "add decompose_shelf.py + validator (7-cube EKENABBEN decomposition)"
```

---

## Task 3: Generate and assemble `pick_place_world.yml`

Run the helper to produce the shelf YAML block, then manually compose the new world file from the carried-forward floor slab + the shelf entries.

**Files:**
- Create: `storm/content/configs/gym/pick_place_world.yml`

- [ ] **Step 1: Run the helper, capture output**

```bash
cd /workspace
python3 storm/scripts/decompose_shelf.py \
  --mesh "/workspace/mesh-20260426T150356Z-3-001/mesh/EKENABBEN open shelving unit/EKENABBEN open shelving unit.obj" \
  --x 0.80 --y 0.00 --z 0.00
```

Expected output: a YAML block with 7 entries (`shelf_slab_lower`, `shelf_slab_middle`, `shelf_slab_upper`, `shelf_column_front_left`, `shelf_column_front_right`, `shelf_column_back_left`, `shelf_column_back_right`), each with `dims` and `pose`. Copy this whole block.

- [ ] **Step 2: Read the existing floor slab block from `collision_table.yml`**

Inspect `storm/content/configs/gym/collision_table.yml` and copy the `table` cube entry (and the `sphere1` if you want to retain the ignored placeholder; it's optional).

- [ ] **Step 3: Create the new world file by re-running the helper and merging with the table block**

Build the file in two halves and concatenate. First write the static header + carried-forward floor slab:

```bash
cat > /workspace/storm/content/configs/gym/pick_place_world.yml <<'EOF'
##
## STORM world: floor slab + EKENABBEN open shelving unit (7 cubes).
## Generated by storm/scripts/decompose_shelf.py — re-run the helper to refresh.
##
world_model:
  coll_objs:
    sphere: {}
    cube:
      table:
        dims: [2.0, 2.0, 0.2]
        pose: [0.0, 0.0, -0.20, 0, 0, 0, 1.0]

      # --- BEGIN: emitted by storm/scripts/decompose_shelf.py ---
EOF
```

Then append the helper output, indented under `cube:` (each top-level key in the helper output becomes a sibling of `table`, so it must sit at the same 6-space indent):

```bash
python3 /workspace/storm/scripts/decompose_shelf.py \
  --mesh "/workspace/mesh-20260426T150356Z-3-001/mesh/EKENABBEN open shelving unit/EKENABBEN open shelving unit.obj" \
  --x 0.80 --y 0.00 --z 0.00 \
  | sed 's/^/      /' \
  >> /workspace/storm/content/configs/gym/pick_place_world.yml
```

Then close out the file:

```bash
cat >> /workspace/storm/content/configs/gym/pick_place_world.yml <<'EOF'
      # --- END: emitted ---
EOF
```

Sanity-check by parsing it as YAML and counting cubes:

```bash
python3 -c "
import yaml
with open('/workspace/storm/content/configs/gym/pick_place_world.yml') as f:
    w = yaml.safe_load(f)
cubes = w['world_model']['coll_objs']['cube']
print('cube count:', len(cubes))
print('cube names:', sorted(cubes.keys()))
"
```

Expected:
```
cube count: 8
cube names: ['shelf_column_back_left', 'shelf_column_back_right', 'shelf_column_front_left', 'shelf_column_front_right', 'shelf_slab_lower', 'shelf_slab_middle', 'shelf_slab_upper', 'table']
```

If the count is wrong or YAML fails to parse, inspect the file for indentation drift (the `sed` step above prepends 6 spaces to every helper-output line, matching the `table:` indent).

- [ ] **Step 4: Commit**

```bash
cd /workspace
git add storm/content/configs/gym/pick_place_world.yml
git commit -m "add pick_place_world.yml (floor slab + EKENABBEN 7-cube shelf)"
```

---

## Task 4: Wire up the new world file

Switch the bridge's `storm_world` parameter and rebuild the package.

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml`

- [ ] **Step 1: Show the current `storm_world` line**

```bash
grep -n "storm_world" /workspace/ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml
```

Expected: `17:    storm_world: collision_table.yml`

- [ ] **Step 2: Apply the one-line change**

Edit `/workspace/ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml`:

```yaml
# Before
storm_world: collision_table.yml

# After
storm_world: pick_place_world.yml
```

- [ ] **Step 3: Rebuild the bridge package**

```bash
cd /workspace/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select storm_agimus_bridge
```

Expected: `Finished <<< storm_agimus_bridge` with no errors.

- [ ] **Step 4: Commit (both the inner storm_agimus_bridge repo and the outer /workspace pointer bump)**

The bridge config lives inside the inner `storm_agimus_bridge` git repo. Inside that repo, the path to the config file is `config/storm_mppi_planner_params.yaml`:

```bash
cd /workspace/ros2_ws/src/storm_agimus_bridge
git add config/storm_mppi_planner_params.yaml
git commit -m "switch storm_world to pick_place_world.yml"
```

Then commit the submodule pointer bump in the outer repo:

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge
git commit -m "bump storm_agimus_bridge: switch storm_world to pick_place_world.yml"
```

---

## Task 5: Smoke test — launch + init log + RViz visual

Verify the shelf cubes flow into MPPI's world and render in RViz at the right pose.

**Files:** none (verification only).

- [ ] **Step 1: Source and launch the demo**

In a fresh terminal:

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true
```

- [ ] **Step 2: Verify the bridge's init log lists all shelf cubes**

In the launch terminal output, find the line:

```
[storm_mppi_planner] Published static world markers: 8 primitive(s) on /storm_pick_place/static_world_markers.
```

The static_world_markers count must be **8** (table + 7 shelf). Also look for the merged-world list (printed by the existing init log) — confirm it includes:

```
table, shelf_slab_lower, shelf_slab_middle, shelf_slab_upper,
shelf_column_front_left, shelf_column_front_right,
shelf_column_back_left, shelf_column_back_right, pp_barrier_0
```

If only `table` and `pp_barrier_0` appear (no `shelf_*`), the YAML didn't load — re-check Task 3 / Task 4.

- [ ] **Step 3: Verify the RViz visual**

In the RViz window, with the **"Static World"** display enabled, confirm:
- Three horizontal translucent brown slabs at the lower / middle / upper heights of a rack at world `(0.80, 0, 0)`.
- Four slender vertical brown columns at the four corners of that rack.
- Total visible footprint: roughly 0.70 m wide (along world Y) × 0.85 m tall × 0.35 m deep (along world X), with the openings on the side facing the robot (world `−X`).
- The original floor slab is also still visible below the robot.

- [ ] **Step 4: Note success and leave the launch running**

You'll keep this launch alive through Task 6. No commit (verification only).

---

## Task 6: Collision monitor — no false reds during a normal pick→place cycle

Confirm the planner's trajectory clears the shelf during a normal pick-and-place with the un-modified pick/place targets (which sit at `(0.60, ±0.30, 0.20)`, in front of the shelf).

**Files:** none.

- [ ] **Step 1: Watch one full pick→place cycle in the running launch**

The task manager rotates pick→place→pregrasp in a loop. Watch through one full cycle (~10–20 seconds). In RViz, observe the green collision spheres on the arm. In the launch terminal, watch for `[WARN] COLLISION:` lines.

- [ ] **Step 2: Confirm no `shelf_*` collisions**

The launch terminal must NOT print any `[WARN] COLLISION:` line whose `vs <obstacle_name>` field begins with `shelf_`. Pre-existing warns about `pp_barrier_0` (when the goal swing is being aggressive) are fine — that's the dynamic barrier we already validated.

- [ ] **Step 3: Confirm no shelf spheres turn red**

In RViz, no green collision sphere on the arm should flip to red while the arm operates within its normal pick/place reach envelope. (If a sphere flickers red against `pp_barrier_0` momentarily, that's the existing CaT regime, not a shelf collision.)

- [ ] **Step 4: Stop the launch (Ctrl-C)**

No commit (verification only).

---

## Task 7: Forced-collision verification

Confirm the new shelf cubes are actually wired into the collision SDF and the monitor (not merely visualized) by deliberately pointing the pick goal into a shelf compartment, observing red spheres + a `vs shelf_*` WARN, then reverting.

**Files:**
- Modify (TEMPORARY): `ros2_ws/src/storm_pick_place_demo/config/object_manager_params.yaml`

- [ ] **Step 1: Inspect the current pick pose**

```bash
grep -n "pick_xyzquat" /workspace/ros2_ws/src/storm_pick_place_demo/config/object_manager_params.yaml
```

Expected: `pick_xyzquat: [0.60, -0.30, 0.20, 0.0, 0.0, 0.0, 1.0]`

- [ ] **Step 2: Temporarily move the pick into a shelf compartment**

Edit `object_manager_params.yaml` and change the `pick_xyzquat` line to:

```yaml
pick_xyzquat: [0.85, -0.20, 0.40, 0.0, 0.0, 0.0, 1.0]
# WAS: [0.60, -0.30, 0.20, 0.0, 0.0, 0.0, 1.0]  -- restore at end of Task 7.
```

`(0.85, -0.20, 0.40)` is inside the shelf bounding region (world_x ≈ 0.62..0.98, world_y ≈ ±0.35, world_z = 0.40 is between the lower and middle slabs).

- [ ] **Step 3: Relaunch the demo**

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true
```

- [ ] **Step 4: Verify a `vs shelf_*` WARN fires**

As the planner attempts to drive the EE toward the in-compartment goal, the launch terminal must print a throttled `[WARN] COLLISION:` line where `vs <name>` begins with `shelf_` (e.g. `vs shelf_slab_middle` or `vs shelf_column_front_right`). If only `pp_barrier_0` or `table` appears, the shelf is not in the SDF — re-check Task 4.

- [ ] **Step 5: Verify red spheres in RViz against a shelf box**

Watch the green collision spheres on the arm while it approaches the in-compartment goal; at least one sphere must flip to opaque red while overlapping a shelf cube (any of the 7).

- [ ] **Step 6: Stop the launch (Ctrl-C)**

- [ ] **Step 7: Revert the pick pose**

Edit `object_manager_params.yaml` and restore the original line:

```yaml
pick_xyzquat: [0.60, -0.30, 0.20, 0.0, 0.0, 0.0, 1.0]
```

- [ ] **Step 8: Verify the revert is clean**

```bash
cd /workspace/ros2_ws/src/storm_pick_place_demo
git diff -- config/object_manager_params.yaml
```

Expected: empty diff (no remaining changes).

No commit (the temporary edit was reverted).

---

## Final state check

After all 7 tasks, verify the repo is in the right state:

- [ ] **Step 1: Outer repo `git status` shows only the spec + plan + bridge submodule pointer bump as committed history**

```bash
cd /workspace && git log --oneline -10 && echo "--- status ---" && git status
```

- [ ] **Step 2: Inner storm_agimus_bridge repo shows the param flip as a new commit**

```bash
cd /workspace/ros2_ws/src/storm_agimus_bridge && git log --oneline -5
```

- [ ] **Step 3: Re-run the validator one last time**

```bash
cd /workspace && python3 storm/scripts/validate_decompose_shelf.py
```

Expected: `[PASS] decompose() emits 7 cubes for EKENABBEN at (0.8, 0.0, 0.0)`.

Done.

---

## Notes on extending this to the desk (out of scope here — see spec)

The same `decompose_shelf.py` will not work as-is for the LINNMON/OLOV desk: the desk is a single tabletop on legs, not a stacked rack. When that brainstorm happens, expect to rename the script to `decompose_furniture.py` and add a "single tabletop + 4 legs" mode (5 boxes), keeping the shared bits (mesh load, axis convention, world-pose transform) factored out of the mode-specific extractors. No work on this in this plan.
