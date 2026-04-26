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
