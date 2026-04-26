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
