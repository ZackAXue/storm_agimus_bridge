# Diff-MPPI for shelf_mustard — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a diffusion-based per-episode warm-start to the STORM MPPI bridge for the shelf_mustard task, gated by a launch arg `diff:=true`.

**Architecture:** A new self-contained `diff_warmstart.py` module owns the dataset loader, diffusion model loader, sampling, cubic-spline interpolation, and per-tick acceleration computation. The bridge node lazily imports it when `diff_warmstart.enabled=true` and writes the spline-derived `(50, 7)` accelerations into `task.controller.mean_action` before each `get_command(...)` call. STORM internals are untouched.

**Tech Stack:** Python 3.10, PyTorch 2.11+cu128, NumPy, scipy.interpolate.CubicSpline, h5py, ROS 2 Humble (rclpy), STORM (storm_kit), pb_diff (PYTHONPATH-only).

**Spec:** [`docs/superpowers/specs/2026-05-04-diff-mppi-shelf-mustard-design.md`](../specs/2026-05-04-diff-mppi-shelf-mustard-design.md)

---

## File map

**Create:**
- `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py` — module (~250 LOC)
- `ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params_diff.yaml` — sibling config
- `ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py` — pytest

**Modify:**
- `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py` — declare params, init hook, per-tick hook (~40 LOC delta)
- `ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py` — `diff` launch arg (~10 LOC delta)

No changes to: `storm_agimus_bridge/CMakeLists.txt` (`ament_python_install_package` recurses; `INSTALL_TO_SHARE config` covers new YAMLs), `storm/storm_kit/`, `franka_reacher.yml`, `franka.yml`, the task manager, the floor task variants, or `pick_place_real.launch.py`.

---

## Conventions used throughout

- **Activation for diff_warmstart imports:** the module imports from `diffuser.*`, which lives at `/workspace/pb_diff/diffuser/`. The bridge is launched from a shell where `PYTHONPATH` already contains `/workspace/storm`. We need to add `/workspace/pb_diff` and `/workspace/pb_diff/pb_diff_envs`. The cleanest place is the launch file's `set_storm_env` block (Task 11), so the path is set once at launch time and inherited by the spawned MPPI process.
- **Constants `FRANKA7D_MIN`, `FRANKA7D_MAX`** are imported from `diffuser.datasets.franka_joint` rather than re-defined locally — single source of truth, matches what the model was trained against.
- **Tests run from `/workspace/ros2_ws/src/storm_agimus_bridge/`** with `PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm pytest test/test_diff_warmstart.py -v`. No ROS dependency, no colcon build needed for unit tests.
- **All commits use the project style** observed in `git log` (`spec:`, `plan:`, `<package>:`). For this work, use prefix `diff_mppi:` for module/test commits and `storm_agimus_bridge:` for bridge edits.

---

### Task 1: Module skeleton + Config dataclass

**Files:**
- Create: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`
- Create: `ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py`
- Create: `ros2_ws/src/storm_agimus_bridge/test/__init__.py` (empty)

- [ ] **Step 1: Write the failing test for the dataclass**

```python
# test/test_diff_warmstart.py
from pathlib import Path
import pytest

from storm_agimus_bridge.diff_warmstart import DiffWarmstartConfig


def test_config_constructs_with_required_fields():
    cfg = DiffWarmstartConfig(
        diffusion_checkpoint=Path("/tmp/ckpt.pt"),
        diffusion_logdir=Path("/tmp/logdir"),
        dataset_root=Path("/tmp/dataset"),
        device="cpu",
        v_max_rad_s=1.0,
        q_gap_max_rad=0.3,
        random_seed=-1,
        horizon_h=50,
        control_dt=0.02,
    )
    assert cfg.horizon_h == 50
    assert cfg.v_max_rad_s == 1.0
    assert cfg.device == "cpu"
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
cd /workspace/ros2_ws/src/storm_agimus_bridge
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py::test_config_constructs_with_required_fields -v
```
Expected: FAIL with `ModuleNotFoundError: No module named 'storm_agimus_bridge.diff_warmstart'`.

- [ ] **Step 3: Create the module skeleton with the dataclass**

```python
# storm_agimus_bridge/diff_warmstart.py
"""Per-episode diffusion warm-start for STORM MPPI.

Owns:
- dataset loading (q_start/q_end pairs from training episodes),
- diffusion model loading (UNet + GaussianDiffusionPB EMA weights),
- one-shot CFG sample per episode,
- cubic-spline interpolation of the 64-waypoint plan,
- per-tick acceleration computation (central differences twice).

The bridge node imports this lazily, only when `diff_warmstart.enabled=true`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class DiffWarmstartConfig:
    diffusion_checkpoint: Path
    diffusion_logdir: Path
    dataset_root: Path
    device: str
    v_max_rad_s: float
    q_gap_max_rad: float
    random_seed: int       # -1 = nondeterministic
    horizon_h: int         # MPPI horizon (50)
    control_dt: float      # MPPI control_dt (0.02 s)
```

Also create the empty `test/__init__.py`:
```python
```

- [ ] **Step 4: Run the test to verify it passes**

```bash
cd /workspace/ros2_ws/src/storm_agimus_bridge
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py::test_config_constructs_with_required_fields -v
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py \
        ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py \
        ros2_ws/src/storm_agimus_bridge/test/__init__.py
git commit -m "diff_mppi: module skeleton + DiffWarmstartConfig"
```

---

### Task 2: Dataset loader (q_start/q_end pairs)

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`
- Modify: `ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py`

**What:** Read every `ep_*.h5` under `cfg.dataset_root`, return a list of `(q_start, q_end)` numpy arrays (each shape `(7,)`, float32, radians).

- [ ] **Step 1: Write the failing test**

Append to `test/test_diff_warmstart.py`:

```python
import numpy as np

from storm_agimus_bridge.diff_warmstart import _load_dataset_endpoints

DATASET_ROOT = Path("/workspace/arm-dp/dataset/run_handeye_20260503_data_001_035_trimmed")


@pytest.mark.skipif(not DATASET_ROOT.exists(), reason="dataset not mounted")
def test_load_dataset_endpoints_returns_35_pairs():
    pairs = _load_dataset_endpoints(DATASET_ROOT)
    assert len(pairs) == 35, f"expected 35 episodes, got {len(pairs)}"
    for q_start, q_end in pairs:
        assert q_start.shape == (7,)
        assert q_end.shape == (7,)
        assert q_start.dtype == np.float32
        assert q_end.dtype == np.float32
        # All training demos start near the same canonical home (std max = 0.006 rad).
        assert -3.5 < q_start.min() < 3.5  # within Franka joint limits
        assert -3.5 < q_end.min() < 3.5
```

- [ ] **Step 2: Run to verify failure**

```bash
cd /workspace/ros2_ws/src/storm_agimus_bridge
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py::test_load_dataset_endpoints_returns_35_pairs -v
```
Expected: FAIL with `ImportError: cannot import name '_load_dataset_endpoints'`.

- [ ] **Step 3: Implement `_load_dataset_endpoints`**

Append to `diff_warmstart.py`:

```python
import h5py
import numpy as np


def _load_dataset_endpoints(dataset_root: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Read every ep_*.h5 under `dataset_root`, return (q_start, q_end) per episode.

    Each tuple element is a (7,) float32 array of joint angles in radians.
    Skips files missing 'q_cmd' or with malformed shape, with a console note.
    """
    files = sorted(Path(dataset_root).glob("ep_*.h5"))
    if not files:
        raise FileNotFoundError(f"no ep_*.h5 under {dataset_root}")

    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for fp in files:
        with h5py.File(fp, "r") as f:
            if "q_cmd" not in f:
                print(f"[diff_warmstart] skip {fp.name}: no 'q_cmd'")
                continue
            q = np.asarray(f["q_cmd"], dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != 7 or q.shape[0] < 2:
            print(f"[diff_warmstart] skip {fp.name}: bad shape {q.shape}")
            continue
        pairs.append((q[0].copy(), q[-1].copy()))
    if not pairs:
        raise RuntimeError(f"no usable episodes in {dataset_root}")
    return pairs
```

- [ ] **Step 4: Run to verify pass**

```bash
cd /workspace/ros2_ws/src/storm_agimus_bridge
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py::test_load_dataset_endpoints_returns_35_pairs -v
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py \
        ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py
git commit -m "diff_mppi: dataset loader for q_start/q_end pairs"
```

---

### Task 3: Sanity-gate check

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`
- Modify: `ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py`

**What:** Pure helper that returns the per-joint max gap between current `q` and demo `q_start`. Caller compares against `cfg.q_gap_max_rad`.

- [ ] **Step 1: Write the failing tests**

Append to `test/test_diff_warmstart.py`:

```python
from storm_agimus_bridge.diff_warmstart import _q_gap_inf


def test_q_gap_inf_zero_on_identical():
    q = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7], dtype=np.float32)
    assert _q_gap_inf(q, q) == 0.0


def test_q_gap_inf_returns_max_per_joint_difference():
    a = np.zeros(7, dtype=np.float32)
    b = np.array([0.1, -0.05, 0.4, 0.0, 0.0, 0.0, 0.2], dtype=np.float32)
    # max |a - b| over joints = 0.4 (joint 2)
    assert _q_gap_inf(a, b) == pytest.approx(0.4)
```

- [ ] **Step 2: Run to verify failure**

```bash
cd /workspace/ros2_ws/src/storm_agimus_bridge
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k q_gap
```
Expected: 2 FAIL with import error.

- [ ] **Step 3: Implement `_q_gap_inf`**

Append to `diff_warmstart.py`:

```python
def _q_gap_inf(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """Per-joint max absolute difference (infinity norm). Returns radians."""
    return float(np.max(np.abs(q_a - q_b)))
```

- [ ] **Step 4: Run to verify pass**

```bash
cd /workspace/ros2_ws/src/storm_agimus_bridge
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k q_gap
```
Expected: 2 PASS.

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py \
        ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py
git commit -m "diff_mppi: sanity-gate helper _q_gap_inf"
```

---

### Task 4: T_total computation from v_max

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`
- Modify: `ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py`

**What:** Pure helper. `T_total = 63 · max_k(‖q_{k+1} − q_k‖_∞) / v_max`. Spec §1, §5.

- [ ] **Step 1: Write the failing tests**

Append to `test/test_diff_warmstart.py`:

```python
from storm_agimus_bridge.diff_warmstart import _compute_t_total


def test_t_total_uniform_segment_displacement():
    # 64 waypoints, each segment moves joint 0 by 0.1 rad (others zero).
    q = np.zeros((64, 7), dtype=np.float32)
    q[:, 0] = np.linspace(0.0, 6.3, 64)  # 63 segments, each ~0.1 rad
    seg = q[1, 0] - q[0, 0]              # exactly 6.3/63 = 0.1
    v_max = 1.0
    expected = 63 * seg / v_max
    assert _compute_t_total(q, v_max) == pytest.approx(expected, rel=1e-5)


def test_t_total_clamped_by_largest_segment():
    # 64 waypoints, mostly tiny moves, one big segment of 0.3 rad.
    q = np.zeros((64, 7), dtype=np.float32)
    q[10, 3] = 0.3
    v_max = 1.0
    # max per-segment Δq = 0.3 → T_total = 63 * 0.3 / 1.0 = 18.9
    assert _compute_t_total(q, v_max) == pytest.approx(63 * 0.3 / 1.0, rel=1e-5)


def test_t_total_raises_on_zero_v_max():
    q = np.zeros((64, 7), dtype=np.float32)
    q[1, 0] = 0.1
    with pytest.raises(ValueError, match="v_max_rad_s"):
        _compute_t_total(q, 0.0)
```

- [ ] **Step 2: Run to verify failure**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k t_total
```
Expected: 3 FAIL with import error.

- [ ] **Step 3: Implement**

Append to `diff_warmstart.py`:

```python
def _compute_t_total(q_nom_64: np.ndarray, v_max_rad_s: float) -> float:
    """T_total = 63 · max_k(‖Δq_k‖_∞) / v_max. Preserves natural per-segment speed."""
    if v_max_rad_s <= 0.0:
        raise ValueError(f"v_max_rad_s must be > 0, got {v_max_rad_s}")
    if q_nom_64.shape != (64, 7):
        raise ValueError(f"expected q_nom_64 shape (64, 7), got {q_nom_64.shape}")
    seg_disp_inf = float(np.max(np.abs(np.diff(q_nom_64, axis=0))))  # max over (segment, joint)
    return 63.0 * seg_disp_inf / float(v_max_rad_s)
```

- [ ] **Step 4: Run to verify pass**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k t_total
```
Expected: 3 PASS.

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py \
        ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py
git commit -m "diff_mppi: T_total computation from v_max"
```

---

### Task 5: Cubic spline + acceleration computation

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`
- Modify: `ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py`

**What:** `_build_spline` wraps `scipy.interpolate.CubicSpline` over the 64 (t_k, q_k) knots. `_compute_a_nom_from_spline` evaluates at H+2 points and runs central differences twice.

- [ ] **Step 1: Write the failing tests**

Append to `test/test_diff_warmstart.py`:

```python
from storm_agimus_bridge.diff_warmstart import _build_spline, _compute_a_nom_from_spline


def test_build_spline_interpolates_knots():
    q = np.zeros((64, 7), dtype=np.float32)
    q[:, 0] = np.linspace(0.0, 6.3, 64)
    t_total = 12.6
    spline = _build_spline(q, t_total)
    # At each knot t_k, spline value matches q[k].
    for k in range(64):
        t_k = k * t_total / 63
        assert spline(t_k)[0] == pytest.approx(q[k, 0], abs=1e-5)
        assert spline(t_k)[6] == pytest.approx(q[k, 6], abs=1e-5)


def test_compute_a_nom_shape_and_finiteness():
    # Smooth quadratic q(t) = 0.5 * t² → q̈ = 1.0 (constant).
    q = np.zeros((64, 7), dtype=np.float32)
    t_total = 6.3  # arbitrary
    t_knots = np.linspace(0.0, t_total, 64)
    q[:, 0] = 0.5 * t_knots ** 2
    spline = _build_spline(q, t_total)
    H, dt = 50, 0.02
    # Pick t_now well inside the spline so H+2 evals stay in-range.
    a = _compute_a_nom_from_spline(spline, t_now=1.0, h=H, control_dt=dt, t_total=t_total)
    assert a.shape == (H, 7)
    assert np.all(np.isfinite(a))
    # Joint 0 acceleration ≈ 1.0 (constant) inside the well-conditioned region.
    assert a[H // 2, 0] == pytest.approx(1.0, abs=0.05)
    # Other joints stay near zero.
    assert np.max(np.abs(a[:, 1:])) < 1e-3


def test_compute_a_nom_after_t_total_returns_near_zero():
    q = np.zeros((64, 7), dtype=np.float32)
    q[:, 0] = np.linspace(0.0, 1.0, 64)
    t_total = 5.0
    spline = _build_spline(q, t_total)
    a = _compute_a_nom_from_spline(spline, t_now=t_total + 1.0,
                                   h=50, control_dt=0.02, t_total=t_total)
    # Past the last knot, every eval is clipped to t_total → constant q → a = 0.
    assert np.max(np.abs(a)) < 1e-6
```

- [ ] **Step 2: Run to verify failure**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k "spline or compute_a_nom"
```
Expected: 3 FAIL with import error.

- [ ] **Step 3: Implement**

Append to `diff_warmstart.py`:

```python
from scipy.interpolate import CubicSpline


def _build_spline(q_nom_64: np.ndarray, t_total: float) -> CubicSpline:
    """Cubic spline through 64 q-waypoints with uniform Δt = t_total/63."""
    if q_nom_64.shape != (64, 7):
        raise ValueError(f"expected (64, 7), got {q_nom_64.shape}")
    if t_total <= 0.0:
        raise ValueError(f"t_total must be > 0, got {t_total}")
    t = np.linspace(0.0, t_total, 64)
    return CubicSpline(t, q_nom_64.astype(np.float64), axis=0, bc_type="natural")


def _compute_a_nom_from_spline(
    spline: CubicSpline,
    t_now: float,
    h: int,
    control_dt: float,
    t_total: float,
) -> np.ndarray:
    """Evaluate spline at H+2 points centered on [t_now-dt, t_now+H·dt],
    central-difference twice → (H, 7) accelerations.

    Past `t_total`, all evals clip to `t_total` so the spline returns the last
    knot's value and a → 0.
    """
    # H+2 evaluation times: t_now - dt, t_now, ..., t_now + H·dt.
    t_grid = t_now + np.arange(-1, h + 1, dtype=np.float64) * control_dt
    t_grid = np.clip(t_grid, 0.0, t_total)
    q_grid = spline(t_grid)                              # (H+2, 7)
    v_grid = (q_grid[1:] - q_grid[:-1]) / control_dt     # (H+1, 7)
    a_nom = (v_grid[1:] - v_grid[:-1]) / control_dt      # (H,   7)
    return a_nom.astype(np.float32)
```

- [ ] **Step 4: Run to verify pass**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k "spline or compute_a_nom"
```
Expected: 3 PASS.

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py \
        ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py
git commit -m "diff_mppi: cubic spline + central-diff acceleration helper"
```

---

### Task 6: Diffusion model loader

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`
- Modify: `ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py`

**What:** `_load_diffusion(checkpoint, logdir, device)` mirrors the smoke test (`pb_diff/scripts/smoke_load_franka_ph.py`): reads `model_config.pkl` + `diffusion_config.pkl`, builds the UNet, builds `GaussianDiffusionPB`, loads the EMA weights from the checkpoint, sets `eval()`. Returns the diffusion module.

- [ ] **Step 1: Write the failing test (slow integration smoke)**

Append to `test/test_diff_warmstart.py`:

```python
from storm_agimus_bridge.diff_warmstart import _load_diffusion

DIFF_LOGDIR = Path("/workspace/pb_diff/logs/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100")
DIFF_CKPT = DIFF_LOGDIR / "state_95000.pt"


@pytest.mark.skipif(not DIFF_CKPT.exists(), reason="diffusion checkpoint not mounted")
@pytest.mark.slow
def test_load_diffusion_returns_eval_model_with_horizon_64():
    model = _load_diffusion(DIFF_CKPT, DIFF_LOGDIR, device="cpu")
    assert model.training is False
    assert int(model.horizon) == 64
    assert int(model.observation_dim) == 7
```

- [ ] **Step 2: Run to verify failure**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k load_diffusion
```
Expected: FAIL with import error.

- [ ] **Step 3: Implement**

Append to `diff_warmstart.py`:

```python
import pickle
import torch


def _load_diffusion(checkpoint: Path, logdir: Path, device: str):
    """Build UNet + GaussianDiffusionPB from pickled configs, load EMA weights."""
    with open(Path(logdir) / "model_config.pkl", "rb") as f:
        model_cfg = pickle.load(f)
    with open(Path(logdir) / "diffusion_config.pkl", "rb") as f:
        diffusion_cfg = pickle.load(f)

    unet = model_cfg().to(device)
    diffusion = diffusion_cfg(unet).to(device)

    state = torch.load(checkpoint, map_location=device, weights_only=False)
    if "ema" not in state:
        raise RuntimeError(
            f"checkpoint {checkpoint} has no 'ema' key (got {list(state.keys())})"
        )
    diffusion.load_state_dict(state["ema"])
    diffusion.eval()
    return diffusion
```

- [ ] **Step 4: Run to verify pass**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k load_diffusion
```
Expected: PASS (~10–20 s on CPU; the diffusion forward pass is not exercised here, just construction).

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py \
        ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py
git commit -m "diff_mppi: diffusion model loader (UNet + EMA weights)"
```

---

### Task 7: Normalize / unnormalize joint vectors

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`
- Modify: `ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py`

**What:** Diffusion expects joint vectors normalized to `[-1, 1]` via `LimitsNormalizer` over `FRANKA7D_MIN/MAX`. We re-use the same constants (imported from `diffuser.datasets.franka_joint`) but write our own thin wrappers so the bridge does not depend on `LimitsNormalizer`'s class API surface.

- [ ] **Step 1: Write the failing tests**

Append to `test/test_diff_warmstart.py`:

```python
from storm_agimus_bridge.diff_warmstart import _normalize_q, _unnormalize_q


def test_normalize_min_maps_to_minus_one():
    from diffuser.datasets.franka_joint import FRANKA7D_MIN
    out = _normalize_q(FRANKA7D_MIN.copy())
    assert np.allclose(out, -1.0, atol=1e-5)


def test_normalize_max_maps_to_plus_one():
    from diffuser.datasets.franka_joint import FRANKA7D_MAX
    out = _normalize_q(FRANKA7D_MAX.copy())
    assert np.allclose(out, 1.0, atol=1e-5)


def test_normalize_unnormalize_roundtrip():
    rng = np.random.default_rng(0)
    from diffuser.datasets.franka_joint import FRANKA7D_MIN, FRANKA7D_MAX
    q = rng.uniform(FRANKA7D_MIN, FRANKA7D_MAX).astype(np.float32)
    assert np.allclose(_unnormalize_q(_normalize_q(q)), q, atol=1e-5)
```

- [ ] **Step 2: Run to verify failure**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k normalize
```
Expected: FAIL with import error.

- [ ] **Step 3: Implement**

Append to `diff_warmstart.py`:

```python
def _normalize_q(q: np.ndarray) -> np.ndarray:
    """Map joint angles from radians to [-1, 1] via FRANKA7D_MIN/MAX."""
    from diffuser.datasets.franka_joint import FRANKA7D_MIN, FRANKA7D_MAX
    span = FRANKA7D_MAX - FRANKA7D_MIN
    return (2.0 * (q.astype(np.float32) - FRANKA7D_MIN) / span - 1.0).astype(np.float32)


def _unnormalize_q(q_norm: np.ndarray) -> np.ndarray:
    """Inverse of _normalize_q. Accepts (..., 7) arrays."""
    from diffuser.datasets.franka_joint import FRANKA7D_MIN, FRANKA7D_MAX
    span = FRANKA7D_MAX - FRANKA7D_MIN
    return (0.5 * (q_norm.astype(np.float32) + 1.0) * span + FRANKA7D_MIN).astype(np.float32)
```

- [ ] **Step 4: Run to verify pass**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k normalize
```
Expected: 3 PASS.

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py \
        ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py
git commit -m "diff_mppi: joint normalize/unnormalize helpers"
```

---

### Task 8: One-shot diffusion sample

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`
- Modify: `ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py`

**What:** `_sample_diffusion(model, q_start_norm, q_end_norm, device) -> np.ndarray (64, 7) rad`. Builds the FiLM `cond` dict and the dummy `walls_loc` zeros vector, calls `model.conditional_sample(...)`, unnormalizes.

- [ ] **Step 1: Write the failing test (slow)**

Append to `test/test_diff_warmstart.py`:

```python
from storm_agimus_bridge.diff_warmstart import _sample_diffusion


@pytest.mark.skipif(not DIFF_CKPT.exists() or not DATASET_ROOT.exists(),
                    reason="diffusion ckpt or dataset not mounted")
@pytest.mark.slow
def test_sample_diffusion_returns_64x7_rad_in_joint_limits():
    pairs = _load_dataset_endpoints(DATASET_ROOT)
    q_start, q_end = pairs[0]  # use the first demo's endpoints
    model = _load_diffusion(DIFF_CKPT, DIFF_LOGDIR, device="cpu")
    q_nom = _sample_diffusion(model, _normalize_q(q_start), _normalize_q(q_end), device="cpu")
    assert q_nom.shape == (64, 7)
    assert q_nom.dtype == np.float32
    from diffuser.datasets.franka_joint import FRANKA7D_MIN, FRANKA7D_MAX
    margin = 0.1  # small allowance for diffusion overshoot at extremes
    assert np.all(q_nom >= FRANKA7D_MIN - margin)
    assert np.all(q_nom <= FRANKA7D_MAX + margin)
```

- [ ] **Step 2: Run to verify failure**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k sample_diffusion
```
Expected: FAIL with import error.

- [ ] **Step 3: Implement**

Append to `diff_warmstart.py`:

```python
def _sample_diffusion(
    model,
    q_start_norm: np.ndarray,
    q_end_norm: np.ndarray,
    device: str,
) -> np.ndarray:
    """Run one CFG sample with FiLM start/end conditioning. Returns (64, 7) rad."""
    if q_start_norm.shape != (7,) or q_end_norm.shape != (7,):
        raise ValueError(f"expected (7,) endpoints, got {q_start_norm.shape}, {q_end_norm.shape}")

    horizon = int(model.horizon)        # 64
    obs_dim = int(model.observation_dim)  # 7
    cond = {
        0:           torch.from_numpy(q_start_norm).to(device).unsqueeze(0).float(),
        horizon - 1: torch.from_numpy(q_end_norm).to(device).unsqueeze(0).float(),
    }
    walls_loc = torch.zeros(1, 3, device=device, dtype=torch.float32)  # dummy 1x3

    with torch.no_grad():
        x = model.conditional_sample(cond=cond, walls_loc=walls_loc, horizon=horizon)
    # `x` is (B=1, H=64, 7) normalized in [-1, 1].
    q_nom_norm = x.squeeze(0).cpu().numpy().astype(np.float32)
    return _unnormalize_q(q_nom_norm)
```

- [ ] **Step 4: Run to verify pass**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k sample_diffusion
```
Expected: PASS (~30–60 s on CPU; one full DDPM sample with 100 denoising steps).

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py \
        ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py
git commit -m "diff_mppi: one-shot CFG sample wrapper"
```

---

### Task 9: `DiffWarmstart` class glue (try_arm / compute_a_nom / disarm)

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`
- Modify: `ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py`

**What:** Public class wrapping all the helpers. State machine: `armed = False` initially → `try_arm` returns True/False → `compute_a_nom` requires armed → `disarm` clears state.

- [ ] **Step 1: Write the failing tests**

Append to `test/test_diff_warmstart.py`:

```python
from storm_agimus_bridge.diff_warmstart import DiffWarmstart


def _make_cfg(seed=42):
    return DiffWarmstartConfig(
        diffusion_checkpoint=DIFF_CKPT,
        diffusion_logdir=DIFF_LOGDIR,
        dataset_root=DATASET_ROOT,
        device="cpu",
        v_max_rad_s=1.0,
        q_gap_max_rad=0.3,
        random_seed=seed,
        horizon_h=50,
        control_dt=0.02,
    )


@pytest.mark.skipif(not DIFF_CKPT.exists() or not DATASET_ROOT.exists(),
                    reason="diffusion ckpt or dataset not mounted")
@pytest.mark.slow
def test_diff_warmstart_lifecycle():
    dw = DiffWarmstart(_make_cfg())
    dw.load_model()
    assert not dw.is_armed
    # Use the dataset's q_start (within gate by construction).
    q_demo_start = _load_dataset_endpoints(DATASET_ROOT)[0][0]
    assert dw.try_arm(q_demo_start) is True
    assert dw.is_armed
    a = dw.compute_a_nom(0.0)
    assert isinstance(a, torch.Tensor)
    assert a.shape == (50, 7)
    assert a.dtype == torch.float32
    assert torch.isfinite(a).all()
    # After t_total, accelerations decay to ~zero.
    a_late = dw.compute_a_nom(dw.t_total + 5.0)
    assert torch.max(torch.abs(a_late)).item() < 1e-4
    dw.disarm()
    assert not dw.is_armed


@pytest.mark.skipif(not DIFF_CKPT.exists() or not DATASET_ROOT.exists(),
                    reason="diffusion ckpt or dataset not mounted")
@pytest.mark.slow
def test_diff_warmstart_sanity_gate_blocks_far_from_home():
    dw = DiffWarmstart(_make_cfg())
    dw.load_model()
    # Pick a q_current 0.5 rad away from any demo's q_start (gate threshold = 0.3).
    pairs = _load_dataset_endpoints(DATASET_ROOT)
    q_far = pairs[0][0] + 0.5
    assert dw.try_arm(q_far) is False
    assert not dw.is_armed
    with pytest.raises(RuntimeError, match="not armed"):
        dw.compute_a_nom(0.0)


@pytest.mark.skipif(not DIFF_CKPT.exists() or not DATASET_ROOT.exists(),
                    reason="diffusion ckpt or dataset not mounted")
@pytest.mark.slow
def test_diff_warmstart_seeded_runs_are_deterministic():
    pairs = _load_dataset_endpoints(DATASET_ROOT)
    q_demo_start = pairs[0][0]
    a1 = None
    a2 = None
    for store in ("a1", "a2"):
        dw = DiffWarmstart(_make_cfg(seed=123))
        dw.load_model()
        assert dw.try_arm(q_demo_start)
        a = dw.compute_a_nom(1.0)
        if store == "a1":
            a1 = a
        else:
            a2 = a
    assert torch.allclose(a1, a2, atol=1e-5)
```

- [ ] **Step 2: Run to verify failure**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k DiffWarmstart
```
Expected: 3 FAIL with import error.

- [ ] **Step 3: Implement**

Append to `diff_warmstart.py`:

```python
import logging
import random


class DiffWarmstart:
    """Per-episode warm-start lifecycle:

        dw = DiffWarmstart(cfg)
        dw.load_model()
        # ... per episode:
        if dw.try_arm(q_current):
            for tick:
                a_nom = dw.compute_a_nom(t_now)
                mppi.mean_action = a_nom
        dw.disarm()
    """

    def __init__(self, cfg: DiffWarmstartConfig):
        self._cfg = cfg
        self._log = logging.getLogger("diff_warmstart")
        self._diffusion = None
        self._endpoints: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._spline: CubicSpline | None = None
        self._t_total: float | None = None
        self._device = cfg.device

    @property
    def is_armed(self) -> bool:
        return self._spline is not None

    @property
    def t_total(self) -> float | None:
        return self._t_total

    def load_model(self) -> None:
        """One-time: load EMA weights and the dataset endpoints."""
        if self._diffusion is None:
            self._diffusion = _load_diffusion(
                self._cfg.diffusion_checkpoint, self._cfg.diffusion_logdir, self._device,
            )
        if self._endpoints is None:
            self._endpoints = _load_dataset_endpoints(self._cfg.dataset_root)

    def try_arm(self, q_current: np.ndarray) -> bool:
        """Sample one episode, gate, run diffusion, build spline. Returns False
        on sanity-gate failure (caller falls back to vanilla MPPI for the episode).
        """
        if self._diffusion is None or self._endpoints is None:
            raise RuntimeError("DiffWarmstart.load_model() not called.")

        rng = random.Random(None if self._cfg.random_seed < 0 else self._cfg.random_seed)
        idx = rng.randrange(len(self._endpoints))
        q_start_demo, q_end_demo = self._endpoints[idx]

        gap = _q_gap_inf(q_current.astype(np.float32), q_start_demo)
        if gap > self._cfg.q_gap_max_rad:
            self._log.warning(
                "diff warm-start skipped: q gap = %.3f rad > threshold %.3f "
                "(operator not at canonical home?)", gap, self._cfg.q_gap_max_rad,
            )
            return False

        # Seed torch for the diffusion sample so seeded runs are deterministic.
        if self._cfg.random_seed >= 0:
            torch.manual_seed(self._cfg.random_seed)

        q_nom_64 = _sample_diffusion(
            self._diffusion,
            _normalize_q(q_start_demo),
            _normalize_q(q_end_demo),
            self._device,
        )
        self._t_total = _compute_t_total(q_nom_64, self._cfg.v_max_rad_s)
        self._spline = _build_spline(q_nom_64, self._t_total)
        self._log.info(
            "diff warm-start sampled: episode=%d, T_total=%.2fs", idx, self._t_total,
        )
        return True

    def compute_a_nom(self, t_now: float) -> torch.Tensor:
        if self._spline is None or self._t_total is None:
            raise RuntimeError("DiffWarmstart not armed; call try_arm() first.")
        a_np = _compute_a_nom_from_spline(
            self._spline, t_now,
            h=self._cfg.horizon_h, control_dt=self._cfg.control_dt, t_total=self._t_total,
        )
        return torch.from_numpy(a_np).to(self._device)

    def disarm(self) -> None:
        self._spline = None
        self._t_total = None
```

- [ ] **Step 4: Run to verify pass**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/storm \
    pytest test/test_diff_warmstart.py -v -k DiffWarmstart
```
Expected: 3 PASS (each ~30–60 s on CPU; total ~3 min).

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py \
        ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart.py
git commit -m "diff_mppi: DiffWarmstart class glue (try_arm/compute_a_nom/disarm)"
```

---

### Task 10: ROS param declarations + bridge integration

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py`

**What:** Declare `diff_warmstart.*` params; in `_initialize_storm`, lazy-import and construct `DiffWarmstart`; in `_tick`, drive the arm/disarm/compute_a_nom lifecycle.

There's no isolated unit test for this step (the integration is exercised end-to-end by the sim acceptance run in Task 13). The build step itself is the verification gate.

- [ ] **Step 1: Add param declarations**

Insert at the end of `_declare_parameters` (after the `disarmed_behavior` block, around line 358):

```python
        self.declare_parameter(
            "diff_warmstart.enabled",
            False,
            ParameterDescriptor(
                description="Enable per-episode diffusion warm-start of MPPI mean_action.",
            ),
        )
        self.declare_parameter("diff_warmstart.diffusion_checkpoint", "")
        self.declare_parameter("diff_warmstart.diffusion_logdir", "")
        self.declare_parameter("diff_warmstart.dataset_root", "")
        self.declare_parameter("diff_warmstart.device", "cuda:0")
        self.declare_parameter("diff_warmstart.v_max_rad_s", 1.0)
        self.declare_parameter("diff_warmstart.q_gap_max_rad", 0.3)
        self.declare_parameter("diff_warmstart.random_seed", -1)
```

- [ ] **Step 2: Add an init hook in `_initialize_storm`**

Insert at the end of `_initialize_storm` (after the existing fixed-transform setup, at the end of the method around line 524):

```python
        self._diff_warmstart = None
        if bool(self.get_parameter("diff_warmstart.enabled").value):
            from .diff_warmstart import DiffWarmstart, DiffWarmstartConfig

            dw_cfg = DiffWarmstartConfig(
                diffusion_checkpoint=Path(str(self.get_parameter("diff_warmstart.diffusion_checkpoint").value)),
                diffusion_logdir=Path(str(self.get_parameter("diff_warmstart.diffusion_logdir").value)),
                dataset_root=Path(str(self.get_parameter("diff_warmstart.dataset_root").value)),
                device=str(self.get_parameter("diff_warmstart.device").value),
                v_max_rad_s=float(self.get_parameter("diff_warmstart.v_max_rad_s").value),
                q_gap_max_rad=float(self.get_parameter("diff_warmstart.q_gap_max_rad").value),
                random_seed=int(self.get_parameter("diff_warmstart.random_seed").value),
                horizon_h=int(self._storm_task.controller.horizon),
                control_dt=float(self._storm_control_dt),
            )
            for path_attr in ("diffusion_checkpoint", "diffusion_logdir", "dataset_root"):
                p = getattr(dw_cfg, path_attr)
                if str(p) == "" or str(p) == ".":
                    raise RuntimeError(
                        f"diff_warmstart.enabled=true but diff_warmstart.{path_attr} is empty"
                    )
                if not p.exists():
                    raise RuntimeError(
                        f"diff_warmstart.{path_attr}={p} does not exist"
                    )
            self._diff_warmstart = DiffWarmstart(dw_cfg)
            self._diff_warmstart.load_model()
            self.get_logger().info("diff_warmstart enabled.")
```

Also add the field initialization near the other `self._...` fields in `__init__` (around line 200, next to `self._t0_perf = None`):

```python
        self._diff_warmstart = None  # Set in _initialize_storm if enabled.
```

- [ ] **Step 3: Add a per-tick hook in `_tick`**

Find the lines computing `t_step` and the `cmd_des = self._storm_task.get_command(...)` call (around line 615–625). Insert the warm-start hook between them. The full updated block:

```python
        # Receding-horizon outer loop.
        if self._t0_perf is None:
            self._t0_perf = time.perf_counter()
        t_step = float(time.perf_counter() - self._t0_perf)

        # Diffusion warm-start lifecycle (no-op when disabled).
        if self._diff_warmstart is not None:
            if self._armed and not self._diff_warmstart.is_armed:
                self._diff_warmstart.try_arm(self._np_q.astype(np.float32, copy=True))
            if not self._armed and self._diff_warmstart.is_armed:
                self._diff_warmstart.disarm()
                self._t0_perf = None  # next episode's t_now starts at 0
            if self._diff_warmstart.is_armed:
                a_nom = self._diff_warmstart.compute_a_nom(t_step)
                self._storm_task.controller.mean_action = a_nom

        curr_state = {
            "position": self._np_q.astype(np.float32, copy=True),
            "velocity": self._np_dq.astype(np.float32, copy=True),
            "acceleration": np.zeros_like(self._np_q, dtype=np.float32),
        }
        cmd_des = self._storm_task.get_command(
            t_step, curr_state, control_dt=float(self._storm_control_dt), WAIT=False
        )
```

Note: `_t0_perf = None` on disarm is critical — without it, the next episode's `t_step` would be measured from episode 1's arm time, not from the new arm time. The next iteration's `if self._t0_perf is None: self._t0_perf = time.perf_counter()` line resets it.

- [ ] **Step 4: Build the package and verify it compiles + imports**

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_agimus_bridge
source install/setup.bash
python3 -c "from storm_agimus_bridge.storm_mppi_planner_node import StormMppiPlannerNode; print('ok')"
```
Expected: `ok` (build clean, no import error).

- [ ] **Step 5: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py
git commit -m "storm_agimus_bridge: diff_warmstart hooks (params + init + per-tick)"
```

---

### Task 11: Sibling YAML config for the diff variant

**Files:**
- Create: `ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params_diff.yaml`

**What:** Full copy of `storm_mppi_planner_params.yaml` with the `diff_warmstart` block enabled and the trained-checkpoint paths set.

- [ ] **Step 1: Create the file**

```yaml
# storm_mppi_planner_params_diff.yaml
/**:
  ros__parameters:
    # Inputs
    goal_topic: /goal_pose
    objects_markers_topic: /storm_pick_place/objects_markers
    ignore_collision_namespaces: ["pp_pick_object", "pp_place_target"]

    # Frames
    base_frame_name: fer_link0
    ee_frame_name: fer_hand_tcp

    # MPPI rate
    rate_hz: 50.0

    # STORM configs (resolved relative to /workspace/storm)
    storm_robot: franka
    storm_world: pick_place_world.yml

    # STORM MPPI task config (under storm/content/configs/mpc)
    storm_task_file: franka_reacher.yml

    # Torch device for STORM MPPI ("cpu", "cuda:0)
    mppi_device: cuda:0

    # LFC gains linear_feedback_controller_msgs/Control
    kp: [60.0]
    kd: [5.0]
    feedforward_mode: inverse_dynamics  # none | gravity | inverse_dynamics
    disarmed_behavior: hold  # hold | zero_torque

    # Diffusion warm-start (per-episode CFG sample → cubic spline → mean_action).
    diff_warmstart.enabled: true
    diff_warmstart.diffusion_checkpoint: /workspace/pb_diff/logs/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100/state_95000.pt
    diff_warmstart.diffusion_logdir:     /workspace/pb_diff/logs/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100
    diff_warmstart.dataset_root:         /workspace/arm-dp/dataset/run_handeye_20260503_data_001_035_trimmed
    diff_warmstart.device: cuda:0
    diff_warmstart.v_max_rad_s: 1.0
    diff_warmstart.q_gap_max_rad: 0.3
    diff_warmstart.random_seed: -1
```

- [ ] **Step 2: Build to verify the install picks it up**

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_agimus_bridge
ls install/storm_agimus_bridge/share/storm_agimus_bridge/config/
```
Expected: the listing contains both `storm_mppi_planner_params.yaml` and `storm_mppi_planner_params_diff.yaml`.

- [ ] **Step 3: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params_diff.yaml
git commit -m "storm_agimus_bridge: sibling YAML for diff-MPPI variant"
```

---

### Task 12: Launch arg `diff:=` + PYTHONPATH wiring

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py`

**What:** Add `diff` launch arg (default `false`); when true, swap the bridge's params YAML to the `_diff` sibling and prepend `/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs` onto `PYTHONPATH` so `import diffuser` works inside the bridge process.

- [ ] **Step 1: Wire the param-file swap and PYTHONPATH**

Replace the `storm_yaml = ...` block (currently around line 114) and the `set_storm_env` block (currently around line 154) with the diff-aware versions:

```python
    # New: read the diff arg.
    diff_str = context.perform_substitution(LaunchConfiguration("diff"))
    bridge_yaml_basename = (
        "storm_mppi_planner_params_diff.yaml" if diff_str == "true"
        else "storm_mppi_planner_params.yaml"
    )
    storm_yaml = PathJoinSubstitution(
        [FindPackageShare("storm_agimus_bridge"), "config", bridge_yaml_basename]
    )
    storm_planner_node = Node(
        package="storm_agimus_bridge",
        executable="storm_mppi_planner_node",
        name="storm_mppi_planner",
        parameters=[{"use_sim_time": True}, storm_yaml, {"armed": armed_param, "storm_world": world_basename}],
        output="screen",
        remappings=[("robot_description", "robot_description_with_collision")],
    )
```

Update `set_storm_env` to include the pb_diff paths when diff is on (always include them is also fine — they're inert for the non-diff case):

```python
    # Ensure STORM is importable from ROS nodes and from STORM's spawned MPPI process.
    # Always also include pb_diff paths so `import diffuser` works when diff_warmstart=true.
    storm_root = str(Path("/workspace/storm"))
    pb_diff_paths = "/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs"
    set_storm_env = [
        SetEnvironmentVariable("STORM_ROOT", storm_root),
        SetEnvironmentVariable(
            "PYTHONPATH",
            [
                TextSubstitution(text=storm_root + ":" + pb_diff_paths + ":"),
                EnvironmentVariable("PYTHONPATH"),
            ],
        ),
    ]
```

- [ ] **Step 2: Declare the `diff` launch arg**

In `generate_launch_description()`, add a new entry to `declared_arguments` (between the `task` and `n_cycles` entries):

```python
        DeclareLaunchArgument(
            "diff",
            default_value="false",
            description="Enable diffusion warm-start of MPPI (only meaningful for shelf_mustard tasks).",
            choices=["true", "false"],
        ),
```

- [ ] **Step 3: Verify launch file parses**

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_pick_place_demo
source install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py --show-args
```
Expected: the output lists `diff` among the launch args with `default: 'false'` and `choices: ['true', 'false']`.

- [ ] **Step 4: Commit**

```bash
cd /workspace
git add ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py
git commit -m "storm_pick_place_demo: diff:= launch arg + pb_diff PYTHONPATH"
```

---

### Task 13: Sim acceptance run

**Files:**
- None (manual run, no code changes)

**What:** Verify both the regression (default args still work) and the new path (diff:=true on shelf_mustard).

- [ ] **Step 1: Regression — default args still work (vanilla MPPI)**

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
    armed:=true with_rviz:=true gz_headless:=true
```
Expected, in the bridge's stdout:
- `storm_mppi_planner ready. Waiting for ...`
- `storm_mppi_planner initialized. Publishing linear_feedback_controller_msgs/Control at ~50.0 Hz ...`
- **No** `diff_warmstart enabled.` line.
- The robot performs the floor pick-place loop as before.

Stop with Ctrl-C.

- [ ] **Step 2: Diff path — diff:=true on shelf_mustard_retreat**

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
    task:=shelf_mustard_retreat diff:=true \
    armed:=true with_rviz:=true gz_headless:=true
```
Expected, in the bridge's stdout:
- `diff_warmstart enabled.` (once at startup)
- On the first armed tick after a goal: `diff warm-start sampled: episode=N, T_total=X.XXs` (once per episode)
- The motion is **visibly smoother through the shelf** than vanilla MPPI; fewer hesitations near the column edges.
- No `WARN: diff warm-start skipped: q gap = ...` (assuming the operator started the robot at the canonical home).
- No collision-monitor warns for sphere penetration.

Stop with Ctrl-C.

- [ ] **Step 3: Sanity-gate path — set robot away from home**

This is optional and depends on operator workflow. If easy to test: launch Isaac Sim with the robot intentionally jogged ~30° on a shoulder joint, then `diff:=true`. Expected: a single WARN line `diff warm-start skipped: q gap = ... rad > threshold 0.300`, and the rest of the episode runs vanilla MPPI without crashing.

- [ ] **Step 4: Document any deviation in `troubleshooting.md`**

If anything in steps 1–3 deviates from expectations, write a short note (1–3 lines) at the bottom of `/workspace/troubleshooting.md` capturing what failed, what you saw, and any workaround. Otherwise, skip this step.

- [ ] **Step 5: Commit any troubleshooting notes**

If Step 4 produced edits:
```bash
cd /workspace
git add troubleshooting.md
git commit -m "diff_mppi: sim acceptance notes"
```
Otherwise this task has no commit.

---

### Task 14: Update CLAUDE.md so future sessions know about the new mode

**Files:**
- Modify: `/workspace/CLAUDE.md`

**What:** One short bullet under "Running the Demo" so the next agent invocation can find this feature without re-discovering it.

- [ ] **Step 1: Append a `diff:=true` line to the simulation example**

Insert after the existing `pick_place_sim_isaacsim.launch.py` example (the one with `task:=` is around line 47), as a sub-bullet:

```markdown
# Simulation with diffusion warm-start (shelf_mustard tasks)
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
    task:=shelf_mustard_retreat diff:=true \
    armed:=true with_rviz:=true gz_headless:=true
```

Also add `storm_mppi_planner_params_diff.yaml` to the "Key Configuration Files" section under `storm_agimus_bridge`.

- [ ] **Step 2: Commit**

```bash
cd /workspace
git add CLAUDE.md
git commit -m "docs: CLAUDE.md note for diff:=true launch mode"
```

---

## Self-review

**Spec coverage:**
- §1 goal & rationale → Tasks 1–10 (module + integration).
- §2 non-goals → enforced by what we *don't* touch (no STORM edits, no PH/tube, no IK, no real-robot launch).
- §3 file map → Tasks 1, 10, 11, 12; test file in Tasks 1+.
- §4 configuration → Tasks 10 (params), 11 (sibling YAML), 12 (launch arg).
- §5 data flow → Tasks 4, 5, 8, 9 (T_total, spline, sample, glue) + Task 10 (per-tick hook).
- §6 module interface → Task 9 (final glue matches the documented public API).
- §7 integration points → Task 10.
- §8 testing → Tasks 1–9 (offline pytest), Task 13 (sim acceptance).
- §9 failure modes → Task 9 (sanity gate, raise on not-armed), Task 10 (path validation in init).
- §10 follow-ups → explicitly out of scope, named for traceability.

**Placeholder scan:** No "TBD/TODO/implement later/handle edge cases/similar to Task N". Every code step shows the actual code; every command step shows the exact command and expected output.

**Type/name consistency:** All public symbols (`DiffWarmstartConfig`, `DiffWarmstart`, `try_arm`, `compute_a_nom`, `disarm`, `is_armed`, `t_total`) match between Tasks 1, 9, and 10. Helper underscore-prefixed names (`_load_dataset_endpoints`, `_q_gap_inf`, `_compute_t_total`, `_build_spline`, `_compute_a_nom_from_spline`, `_load_diffusion`, `_normalize_q`, `_unnormalize_q`, `_sample_diffusion`) are introduced once each and reused by name. Param names (`diff_warmstart.enabled`, `.diffusion_checkpoint`, etc.) match between Task 10 (declarations), Task 11 (YAML keys), and the spec §4.1.
