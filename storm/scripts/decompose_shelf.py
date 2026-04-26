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

Cluster filtering:
    The mesh's horizontal-face Y centroids cluster into 4 levels at eps=0.05,
    not 3. The lowest cluster (~y=0.003, ~7mm thick) is the bottom face of the
    four corner columns, NOT a real slab. We filter it out by requiring the
    cluster spread to exceed _MIN_SLAB_CLUSTER_THICKNESS so column endcaps
    are not mistaken for slabs. The three remaining clusters are the lower /
    middle / upper shelf surfaces.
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

# Filter for column-endcap-style clusters: real slabs have horizontal-face
# spread of several centimeters; column endcaps are within a few millimeters
# of one another. 20mm cleanly separates them on the EKENABBEN mesh
# (endcap cluster has spread ~7mm; slab clusters have spread >=52mm).
_MIN_SLAB_CLUSTER_THICKNESS = 0.020

# Nominal IKEA panel thickness baked into each slab cube. Cluster spread is
# unreliable (it picks up surrounding horizontal geometry), so we use a
# constant for the cube's thickness dimension.
_SLAB_NOMINAL_THICKNESS = 0.015

# Cross-section of the four corner columns. The EKENABBEN columns are slender
# square posts; 35 mm is a reasonable nominal value that matches the IKEA
# product spec. A degenerate mesh with bbox dims < 70 mm in either lateral
# direction will collide with the corner-placement formula in
# `_extract_columns`; we do not guard against this because all real furniture
# meshes far exceed that scale.
_COLUMN_CROSS_SECTION = 0.035

# Y-coordinate cluster threshold for grouping horizontal-face centroids into
# slab levels. 50 mm cleanly merges a plank's top and bottom faces (typical
# panel ~15-25 mm thick) into one cluster while keeping distinct shelf levels
# (typically separated by 15-35 cm) apart.
_SLAB_CLUSTER_EPS = 0.05


@dataclass
class _Cube:
    name: str
    dims: tuple[float, float, float]          # local extents (mesh-frame W, H, D)
    mesh_center: tuple[float, float, float]   # box center in mesh frame


def _slab_clusters(mesh: trimesh.Trimesh, eps: float = _SLAB_CLUSTER_EPS) -> list[float]:
    """Cluster Y-centroids of horizontal faces into slab levels.

    Filters out clusters with vertical spread below `_MIN_SLAB_CLUSTER_THICKNESS`
    so column endcaps (very thin clusters) are not mistaken for shelf surfaces.
    Returns sorted cluster centers of the surviving clusters.
    """
    n = mesh.face_normals
    horizontal = np.abs(n[:, 1]) > 0.95
    if not horizontal.any():
        raise RuntimeError(
            "No horizontal faces detected (|n_y|>0.95). "
            "Mesh axis convention may differ from Y-up; rerun inspect_shelf_mesh.py."
        )
    ys = np.sort(mesh.triangles_center[horizontal, 1])

    raw_clusters: list[tuple[float, float, float]] = []
    cur = [float(ys[0])]
    for y in ys[1:]:
        y = float(y)
        if y - cur[-1] < eps:
            cur.append(y)
        else:
            raw_clusters.append((sum(cur) / len(cur), min(cur), max(cur)))
            cur = [y]
    raw_clusters.append((sum(cur) / len(cur), min(cur), max(cur)))

    survivors = [
        mid for (mid, mn, mx) in raw_clusters
        if (mx - mn) >= _MIN_SLAB_CLUSTER_THICKNESS
    ]
    return sorted(survivors)


def _extract_slabs(mesh: trimesh.Trimesh, slab_y: Iterable[float]) -> list[_Cube]:
    bbox_min = mesh.vertices.min(axis=0)
    bbox_max = mesh.vertices.max(axis=0)
    width_x = float(bbox_max[0] - bbox_min[0])
    depth_z = float(bbox_max[2] - bbox_min[2])
    cubes: list[_Cube] = []
    for y_center, suffix in zip(sorted(slab_y), ("lower", "middle", "upper")):
        cubes.append(_Cube(
            name=f"shelf_slab_{suffix}",
            dims=(width_x, _SLAB_NOMINAL_THICKNESS, depth_z),
            mesh_center=(0.0, float(y_center), 0.0),
        ))
    return cubes


def _extract_columns(mesh: trimesh.Trimesh, cross_section: float = _COLUMN_CROSS_SECTION) -> list[_Cube]:
    """Four full-height columns at the corners of the mesh bounding box."""
    bbox_max = mesh.vertices.max(axis=0)
    bbox_min = mesh.vertices.min(axis=0)
    height = float(bbox_max[1] - bbox_min[1])
    half_x = float(bbox_max[0]) - cross_section / 2.0
    half_z = float(bbox_max[2]) - cross_section / 2.0
    cubes: list[_Cube] = []
    # depth_label: front = mesh_z negative (shelf side facing robot at -world_x).
    # side_label:  left  = robot's left   = world_y positive = mesh_x positive.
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
            f"Expected 3 slab clusters after filtering, got {len(cluster_y)} "
            f"at heights {[round(y, 4) for y in cluster_y]}. Inspect mesh."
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
