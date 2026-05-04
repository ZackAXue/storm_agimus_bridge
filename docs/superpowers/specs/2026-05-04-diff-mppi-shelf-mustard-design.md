# Diff-MPPI for shelf_mustard — Design Spec

**Date:** 2026-05-04
**Status:** Draft (pending implementation plan)
**Scope:** Wire the trained Franka diffusion checkpoint at `pb_diff/logs/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100/state_95000.pt` into `storm_agimus_bridge` as a **per-episode warm-start** (nominal `mean_action`) for STORM MPPI. Tube/Precision-Head conditioning of the proposal covariance is **out of scope**; that's a follow-up spec.

## 1. Goal

Add a "diff-MPPI" mode to the `shelf_mustard` task variant. When enabled, the bridge:

1. At episode start, samples one demo from the training dataset, takes its `(q_start, q_end)`, runs **one** diffusion sample (CFG, FiLM-conditioned) → 64 q-waypoints in radians.
2. Fits a cubic spline through the 64 waypoints with a wall-time schedule that preserves the demo's natural per-segment speed pattern, capped by a configurable peak joint velocity.
3. At each MPPI tick, evaluates the spline over the lookahead window `[t_now, t_now + H·dt]`, takes central differences twice to get `(50, 7)` accelerations, and writes them into `task.controller.mean_action` **before** calling `task.get_command(...)`. (`task.controller` is directly the `MPPI` instance — see `storm/storm_kit/mpc/task/arm_task.py:90`.)
4. MPPI then samples around this nominal as usual; everything downstream (rollout cost, control output, LFC) is unchanged.

Default behavior (no launch flag) is unchanged: shelf_mustard runs vanilla MPPI, exactly as today.

### 1.1 Why these choices

- **One sample per episode, not per leg or per tick.** The diffusion was trained on full A2B demos (~20 s, single direction, single scene). It encodes the entire pick→retreat→place trajectory in 64 waypoints. Per-tick re-sampling would be wasteful (50 Hz × 100 denoising steps) and incoherent (each sample drawn from a different mode of the prior). Per-leg re-sampling would split the trajectory at points where the model's training distribution has no reason to align with our pose-machine boundaries.
- **Sample (q_start, q_end) from the dataset, not via IK.** The dataset (`run_handeye_20260503_data_001_035_trimmed`, 35 episodes, all `direction='A2B'`) starts from a near-fixed home (`q_start` std max = 0.006 rad) and ends near a fixed place pose (`q_end` std max = 0.118 rad). Sampling a random episode and taking its `(q[0], q[-1])` directly puts the conditioning vectors squarely inside the training distribution — no IK, no Cartesian↔joint mapping, no failure modes from poorly-seeded IK.
- **Hard warm-start in acceleration space, not soft tracking cost.** STORM MPPI's `control_space='acc'` means `mean_action` is `(50, 7)` accelerations. Setting it directly is a one-line surgery in the bridge (no STORM-side code changes, no cost re-balancing). Matches the `\u^{nom}_{0:H-1}(t) := \u^{(z)}_{t:t+H-1}` framing in the diff-MPPI paper excerpt that motivates this work.
- **Cubic-spline interpolation, not linear.** A linearly-interpolated 64-point curve has piecewise-constant first derivative and zero-with-spikes second derivative — useless as an acceleration warm-start. Cubic splines give C² continuity, smooth analytic `q̈`, and accurate central differences at the boundary of the warm-start window (we evaluate the spline one knot beyond each end and drop the boundary pair after differencing).
- **`init_cov` and `update_cov` unchanged.** STORM's running covariance EMA (`step_size_cov=0.7`) will adapt to the new prior on its own. Forcing a per-tick `reset_covariance()` would discard the directional information MPPI accumulates between ticks. If the warm-start drifts in practice, that's a follow-up tuning question, not a design question.
- **Sanity gate (`q_gap_max_rad`).** If the operator has not initialized the robot at the canonical home, the spline's `q_nom[0]` is far from `q_current` and the implied `a_nom[0]` is unphysically large (a few rad of joint error in 0.02 s → ~kilo-rad/s²). The gate catches this and falls back to vanilla MPPI for the episode rather than commanding a torque transient through the LFC's `kp=60`.

## 2. Non-goals (explicit)

- **Precision Head / tube-informed proposal covariance.** This spec is the "diff-MPPI without tube" variant. The PH and per-tick `Σ_{u,t} = γ · Diag(diag(Σ_{z,tt}))` adaptation are a follow-up spec.
- **Multi-mode mixture sampling.** The paper draws a mode `z ~ Cat(π)` and keeps it fixed for the episode. We pick one sample per episode (single-mode by construction); no mixture, no `z`.
- **Floor-task variant, real-robot launch, or any non-shelf_mustard task.** Default args of `pick_place_sim_isaacsim.launch.py` and `pick_place_real.launch.py` produce identical behavior to today.
- **Replacing STORM MPPI's covariance, cost weights, or rollout count.** No edits to `storm/storm_kit/`, `franka_reacher.yml`, or `franka.yml`.
- **Re-training the diffusion model, fine-tuning on shelf_mustard, or loading any other checkpoint.** Strictly inference with the existing 95k checkpoint.
- **Exposing the diffusion plan as a ROS topic for visualization.** Optional follow-up; not required for the controller to function.
- **Any IK code path.** Bridge does not gain a Pinocchio CLIK loop. (Pinocchio is still used for the existing feedforward torque computation — that's unchanged.)

## 3. File map

| File | Action | What changes |
|---|---|---|
| `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py` | **Create** | New module: dataset loader, diffusion model loader, spline builder, warm-start computation. ~250 LOC. Keeps the diffusion machinery isolated from the existing 853-LOC planner node. |
| `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py` | **Modify** | Declare `diff_warmstart.*` ROS params. On first armed+goal tick of an episode, call `DiffWarmstart.try_arm(...)` (skips on sanity-gate failure). In `_tick`, call `dw.compute_a_nom(t_now)` and write into `self._storm_task.controller.mean_action` before `get_command`. ~40 LOC delta. |
| `ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params_diff.yaml` | **Create** | Sibling of `storm_mppi_planner_params.yaml` with `diff_warmstart.enabled: true` and the diffusion paths/knobs. Floor and existing shelf_mustard variants don't load this. |
| `ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py` | **Modify** | New launch arg `diff:=false` (default) gating which bridge config gets loaded. Works with any `task:=` value (the existing `shelf_mustard_retreat` and `shelf_mustard_direct` variants are the intended targets). ~10 LOC delta. |
| `ros2_ws/src/storm_agimus_bridge/setup.py` | **Modify** | Add `diff_warmstart.py` to `package_data`/install scope (one-line change if `find_packages` already covers it). |
| `ros2_ws/src/storm_agimus_bridge/test/test_diff_warmstart_offline.py` | **Create** | Offline pytest: load dataset, build `DiffWarmstart`, sample one episode (CPU is fine; ~30 s with 100 denoising steps), assert spline shapes, monotone `t_k`, finite `a_nom`. No ROS dependency. |

`storm_agimus_bridge/CMakeLists.txt` already does `INSTALL_TO_SHARE config` and the Python package is colcon-installed via `setup.py`, so adding files in `config/` and `storm_agimus_bridge/` requires no build-system change beyond the `setup.py` line.

## 4. Configuration

### 4.1 New ROS params on `storm_mppi_planner_node`

All under namespace `diff_warmstart.*`. Grouping by prefix (rather than nesting) matches existing param style in this node.

```yaml
diff_warmstart:
  enabled: false                                       # master switch; default off
  diffusion_checkpoint: ""                             # absolute path to state_95000.pt
  diffusion_logdir: ""                                 # absolute path containing model_config.pkl + diffusion_config.pkl
  dataset_root: ""                                     # absolute path to run_handeye_20260503_data_001_035_trimmed/
  device: "cuda:0"                                     # torch device for diffusion forward
  v_max_rad_s: 1.0                                     # peak per-joint velocity used to set T_total
  q_gap_max_rad: 0.3                                   # sanity-gate threshold (max-norm)
  random_seed: -1                                      # -1 = nondeterministic; otherwise reproducible episode pick
  spline_kind: "cubic"                                 # "cubic" only, exposed for future "linear" comparison
```

Empty strings act as "unset" — if `enabled=true` but any of the three paths are empty, the bridge fails at init with a clear message. If `enabled=false`, the paths are not validated and the bridge runs exactly as today.

### 4.2 Sibling YAML for the diff variant

`storm_mppi_planner_params_diff.yaml` is a full copy of `storm_mppi_planner_params.yaml` with the `diff_warmstart` block enabled and paths set to:

```yaml
diff_warmstart:
  enabled: true
  diffusion_checkpoint: /workspace/pb_diff/logs/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100/state_95000.pt
  diffusion_logdir:     /workspace/pb_diff/logs/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100
  dataset_root:         /workspace/arm-dp/dataset/run_handeye_20260503_data_001_035_trimmed
  device: cuda:0
  v_max_rad_s: 1.0
  q_gap_max_rad: 0.3
  random_seed: -1
  spline_kind: cubic
```

Per the precedent in the [shelf-place spec](2026-04-27-shelf-place-task-design.md), full-copy is preferred over partial-overlay because ROS 2 silently drops shared keys when two files target the same node namespace.

### 4.3 Launch wiring

`pick_place_sim_isaacsim.launch.py` gains:

```python
DeclareLaunchArgument("diff", default_value="false", choices=["true", "false"])
```

In `launch_setup`, when `diff=='true'`, swap the bridge's params file from `storm_mppi_planner_params.yaml` → `storm_mppi_planner_params_diff.yaml`. Otherwise keeps today's behavior. The flag is task-agnostic (no per-task assertion); users wanting diff-MPPI on the floor task can pass `task:=floor diff:=true` and observe the result, but the diffusion was trained on shelf_mustard demos so floor-task results are not expected to be useful.

## 5. Data flow

```
Episode start (first armed=True tick after goal received):
┌──────────────────────────────────────────────────────────────────────────────┐
│ DiffWarmstart.try_arm(q_current):                                            │
│   1. Pick episode index e ∈ {0..34} uniformly (or by random_seed).           │
│   2. Read ep_{e:04d}.h5 → q_start_demo = q_cmd[0], q_end_demo = q_cmd[-1].   │
│   3. If max_j |q_current[j] − q_start_demo[j]| > q_gap_max_rad:              │
│        log WARN, mark episode "vanilla", return.                             │
│   4. Normalize q_start_demo, q_end_demo via FRANKA7D_MIN/MAX → cond dict.    │
│   5. Run diffusion.conditional_sample(cond, walls_loc=zeros(1,3), B=1).      │
│      Returns (1, 64, 7) normalized → unnormalize → q_nom_64 (64, 7) rad.     │
│   6. Compute T_total = 63 · max_k(‖q_nom_64[k+1] − q_nom_64[k]‖_∞) / v_max.  │
│   7. Build CubicSpline over (t_k = k·T_total/63, q_nom_64[k]) per joint.     │
│   8. Cache spline + t_arm = perf_counter().                                  │
└──────────────────────────────────────────────────────────────────────────────┘

Per MPPI tick (only if armed and DiffWarmstart cached):
┌──────────────────────────────────────────────────────────────────────────────┐
│ DiffWarmstart.compute_a_nom(t_now = perf_counter() - t_arm):                 │
│   t_grid = clip(t_now + arange(-1, H+1) · control_dt, 0, T_total)  # H+2     │
│   q_grid = spline(t_grid)                                          # (H+2,7) │
│   v_grid = (q_grid[1:] − q_grid[:-1]) / control_dt                 # (H+1,7) │
│   a_nom  = (v_grid[1:] − v_grid[:-1]) / control_dt                 # (H, 7)  │
│   return torch.tensor(a_nom, dtype=float32, device=mppi_device)              │
│                                                                              │
│ self._storm_task.controller.mppi.mean_action = a_nom                         │
│ cmd = self._storm_task.get_command(t_step, curr_state, control_dt, WAIT=False)│
│ # rest unchanged                                                             │
└──────────────────────────────────────────────────────────────────────────────┘
```

The `arange(-1, H+1)` window — i.e., one knot before `t_now` and one knot after `t_now + H·dt` — gives clean two-sided central differences at the boundaries. Without this, the boundary `a_nom[0]` and `a_nom[-1]` would be one-sided differences and noticeably noisier.

When `t_now > T_total`, the spline is clipped to `T_total` (i.e., last waypoint) and `a_nom → 0` naturally. This is the correct steady-state behavior at episode end.

## 6. Module interface

`storm_agimus_bridge/diff_warmstart.py`:

```python
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

@dataclass
class DiffWarmstartConfig:
    diffusion_checkpoint: Path
    diffusion_logdir: Path
    dataset_root: Path
    device: str
    v_max_rad_s: float
    q_gap_max_rad: float
    random_seed: int          # -1 for nondeterministic
    horizon_h: int            # MPPI horizon (50)
    control_dt: float         # MPPI control_dt (0.02)


class DiffWarmstart:
    """One diffusion sample per episode, cubic-spline warm-start per MPPI tick.

    Lifecycle:
        dw = DiffWarmstart(cfg)
        dw.load_model()            # one-time, ~3-5s on CUDA
        # ... per episode ...
        ok = dw.try_arm(q_current) # returns False on sanity-gate failure
        if ok:
            for tick:
                a_nom = dw.compute_a_nom(t_now)   # torch.Tensor (H, 7)
                mppi.mean_action = a_nom
                ...
        dw.disarm()                 # clears spline cache, ready for next episode
    """

    def __init__(self, cfg: DiffWarmstartConfig): ...
    def load_model(self) -> None:
        """Load diffusion checkpoint (EMA weights), dataset (q_start/q_end pairs).
        Reads model_config.pkl + diffusion_config.pkl from cfg.diffusion_logdir,
        builds UNet + GaussianDiffusionPB, loads cfg.diffusion_checkpoint['ema'],
        sets to eval(). Caches all 35 (q_start, q_end) tuples in memory.
        """
    def try_arm(self, q_current: np.ndarray) -> bool:
        """Sample episode, gate, sample diffusion, build spline. Returns False
        and logs WARN if sanity gate fails (no spline cached, caller should
        skip warm-start for the rest of the episode).
        """
    def compute_a_nom(self, t_now: float) -> torch.Tensor:
        """Evaluate spline at H+2 knots, central-diff twice. Shape (H, 7),
        on cfg.device, dtype float32. Raises if try_arm has not succeeded.
        """
    def disarm(self) -> None:
        """Clear spline + episode cache. Idempotent."""

    @property
    def is_armed(self) -> bool: ...
    @property
    def t_total(self) -> float | None: ...
```

The class owns its torch/numpy/scipy.interpolate.CubicSpline imports — they don't leak into `storm_mppi_planner_node.py`. The node imports `DiffWarmstart` lazily, only when `diff_warmstart.enabled=true`, so the disabled path keeps its current import surface.

## 7. Integration points in `storm_mppi_planner_node.py`

Two hook locations, both inside the existing `_tick` flow.

**At init** (in `_initialize_storm`, after `self._storm_task` is built):

```python
self._diff_warmstart = None
if bool(self.get_parameter("diff_warmstart.enabled").value):
    from .diff_warmstart import DiffWarmstart, DiffWarmstartConfig
    cfg = DiffWarmstartConfig(
        diffusion_checkpoint=Path(self.get_parameter("diff_warmstart.diffusion_checkpoint").value),
        diffusion_logdir=Path(self.get_parameter("diff_warmstart.diffusion_logdir").value),
        dataset_root=Path(self.get_parameter("diff_warmstart.dataset_root").value),
        device=str(self.get_parameter("diff_warmstart.device").value),
        v_max_rad_s=float(self.get_parameter("diff_warmstart.v_max_rad_s").value),
        q_gap_max_rad=float(self.get_parameter("diff_warmstart.q_gap_max_rad").value),
        random_seed=int(self.get_parameter("diff_warmstart.random_seed").value),
        horizon_h=int(self._storm_task.controller.horizon),
        control_dt=float(self._storm_control_dt),
    )
    self._diff_warmstart = DiffWarmstart(cfg)
    self._diff_warmstart.load_model()
    self.get_logger().info("diff_warmstart enabled.")
```

**Per tick** (in `_tick`, between `update_params(...)` and `get_command(...)`):

```python
if self._diff_warmstart is not None:
    if self._armed and not self._diff_warmstart.is_armed:
        # First armed tick of this episode (or after disarm).
        self._diff_warmstart.try_arm(self._np_q.copy())
    if not self._armed and self._diff_warmstart.is_armed:
        # Episode ended (operator disarmed).
        self._diff_warmstart.disarm()
    if self._diff_warmstart.is_armed:
        a_nom = self._diff_warmstart.compute_a_nom(t_step)
        self._storm_task.controller.mean_action = a_nom
```

`t_step` is the same `time.perf_counter() - self._t0_perf` value that `_tick` already computes (`storm_mppi_planner_node.py:617`), so no new clocks. `_t0_perf` is reset implicitly via the `if self._t0_perf is None` guard, but we should reset it on disarm so the next episode's `t_now` starts at 0 — that's a +1-line edit (`self._t0_perf = None`) inside the disarm branch above.

## 8. Testing

### 8.1 Offline unit test (`test_diff_warmstart_offline.py`)

Runs in CI without ROS, on CPU:

1. Construct `DiffWarmstartConfig` pointing at the real paths.
2. `dw.load_model()` — assert it succeeds, assert `dw.is_armed == False`.
3. `dw.try_arm(q_start_demo_0)` — assert returns True, `is_armed == True`, `t_total > 0`.
4. `a = dw.compute_a_nom(0.0)` — assert shape `(50, 7)`, dtype float32, all finite.
5. `a_late = dw.compute_a_nom(dw.t_total + 1.0)` — assert all `~0` (steady state).
6. `dw.try_arm(q_start_demo_0 + 0.5)` — assert returns False (sanity gate fires).
7. Determinism: with `random_seed=42`, two `DiffWarmstart` instances produce identical `a_nom(0.0)`.

CI-time budget: ~60 s on CPU (one diffusion sample dominates). Acceptable for a slow test that runs on demand only.

### 8.2 Sim integration test

Manual, run-on-demand (no CI):

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
    task:=shelf_mustard diff:=true armed:=true with_rviz:=true gz_headless:=true
```

Acceptance:

- Bridge logs `"diff_warmstart enabled."` once at startup.
- On first arm+goal, bridge logs `"diff warm-start sampled: episode=N, T_total=X.Xs"` once.
- The motion through the shelf is **visibly smoother** than vanilla MPPI through the same task — fewer hesitations near the column edges.
- No collision-monitor WARN lines for sphere penetration.
- No `WARN: diff warm-start skipped: q gap = ...` if the operator started at home.
- Toggling `diff:=false` reproduces today's behavior exactly (same logs, same trajectory shape). This is the regression check.

### 8.3 Real-robot — explicitly out of scope

Real-robot launch is not modified. Diff-MPPI on hardware is a follow-up gated on sim acceptance.

## 9. Failure modes and behavior

| Condition | Behavior |
|---|---|
| `enabled=true`, any path empty | Bridge fails at init with `RuntimeError("diff_warmstart enabled but path X is empty")`. |
| Diffusion checkpoint missing | Bridge fails at init. |
| Dataset directory empty | Bridge fails at init. |
| CUDA OOM during sample | Catch in `try_arm`, log ERROR, mark episode "vanilla", continue. |
| Sanity gate fires | Log WARN once per episode, episode runs vanilla MPPI. |
| `compute_a_nom` raises | Log ERROR (rate-limited), this tick falls back to whatever `mean_action` already is. Persistent failure should be debugged, not silently absorbed. |
| `t_now > t_total` | `a_nom → 0` (spline clipped at last knot). MPPI's other costs (goal_pose, stop_cost) hold the robot at the place pose. |
| MPPI's running `cov_action` drifts large | Out of scope here — by design, we don't intervene. If observed, follow-up tuning. |

## 10. Open follow-ups (out of scope, named for traceability)

- **Tube head.** Add `precision_head_*.pt` loading and per-tick `Σ_{u,t}` adaptation. Will need a STORM-side hook to override `cov_action` per timestep; today's MPPI uses one cov per action, not per `(time, dim)`.
- **Mode mixture (`K>1`).** Sample K plans, score each by a cheap heuristic (e.g., shortest path through obstacles), pick one. Or: keep all K and let MPPI pick via importance weights.
- **Per-leg re-sampling.** If end-effector deviates too far from the spline, optionally re-fire diffusion with `q_start = q_current`. Needs an "off-track" detector and bounded re-plan rate.
- **Real-robot launch wiring.** Mirror `pick_place_sim_isaacsim.launch.py` changes into `pick_place_real.launch.py` once sim performance is validated.
- **Visualization.** Publish the 64-waypoint plan as a `nav_msgs/Path` for RViz, plus `MarkerArray` of the spline samples and the gate's `q_gap` value.
- **Tighter init_cov / one-shot reset_covariance.** Revisit if the natural cov EMA drifts off the warm-start within a few ticks. Documented here as a known knob.
