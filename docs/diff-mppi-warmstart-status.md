# Diff-MPPI Warm-Start Investigation — Status

Last updated: 2026-05-05

This doc captures everything we've learned so far about why the diffusion
warm-start path through MPPI is misbehaving, and what to try next.

---

## The user-facing symptoms (in chronological order)

1. **Original** (`p_max=0.07`, `step_size_mean=0.98`, no Fix 1, natural BC):
   "Arm tries to reach L2 a bit, then drifts to L3 and gets stuck. The
   diff-warmstart cursor in RViz freezes."

2. **After lowering CaT knobs** (`p_max=0.01`, `distance_threshold=0.05`,
   still `step_size_mean=0.98`): arm becomes *aggressive*, moves directly
   toward goal but ignores the diffuser entirely.

3. **After Fix 1 + clamped BC** + tuning `step_size_mean`:
   - `step_size_mean = 0.5`: trajectories *visually look reasonable* in
     RViz, but the task doesn't complete.
   - `step_size_mean ∈ {0.01, 0.1, 0.2}`: **arm falls to the floor and
     rotates wildly**.
   - `step_size_mean = 0`: arm doesn't move.

The fact that **lower `step_size_mean` causes worse behavior** is the
critical clue — it's the *opposite* of what should happen if the
warm-start were clean. Heavier reliance on a clean feedforward should
*help* tracking, not break it.

---

## Changes applied so far

All changes are committed to working files (uncommitted to git as of writing).

### 1. CaT collision repulsion lowered

**File**: `storm/content/configs/mpc/franka_reacher.yml:193-204`

```yaml
cat_primitive_collision:
  enabled: true
  p_max: 0.01      # was 0.07
  tau_c: 0.90
  tau_b: 0.90
  eps: 1.0e-6
  distance_threshold: 0.05 # was 0.025
  violation_clip_max: 0.2
  violation_scale: 0.25
```

**Why**: at `p_max=0.07` and `distance_threshold=0.025`, the hazard fires
the moment the EE comes within 2.5 cm of the shelf — but grasping a
mustard bottle on the shelf REQUIRES being that close. The hazard was
repelling MPPI from the goal surface itself. Reverted to pre-feedback values.

**Verified by**: arm no longer deflects at L2 during pick approach.

### 2. Spline boundary condition: natural → clamped

**File**: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py:_build_spline`

Replaced `bc_type="natural"` with `bc_type=((1, zero_vel), (1, zero_vel))`
(zero velocity at both endpoints).

**Why**: natural BC enforces zero curvature at endpoints, but
`spline'(0)` is non-zero — the spline starts moving immediately. The
real robot starts at rest. This velocity mismatch caused the
forward-integrated `q_des` to drift 2-12 rad off the spline over 24 s of
warmstart execution, blowing up `q_des` until LFC saturated.

**Verified by replay** (`pb_diff/scripts/check_diff_a_nom.py`):

| BC | drift (no Fix 1) | drift (Fix 1 +0.02 rad gap) |
|----|------------------|-----------------------------|
| natural | 2.07 rad / 118° | 12 rad |
| **clamped** | **0.14 rad / 8°** | **0.28 rad / 16°** |

### 3. Fix 1 (currently still active)

**File**: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py:try_arm`

Diffusion is conditioned on `q_current` rather than `q_start_demo`.

**Status**: empirically a no-op because the dataset's 35 episodes all
start at the *same canonical home pose* with std ~0.005 rad and max
deviation 0.02 rad across all episodes. So `q_current ≈ q_start_demo`
within 1° in normal operation, and conditioning the diffuser on either
gives nearly identical output.

**Decision pending**: revert vs leave. Leaving costs ~0.14 rad of extra
drift relative to using `q_start_demo`. Both are within LFC tracking authority.

### 4. Cost weights tuned by user (in `franka_reacher.yml`)

- `goal_pose.weight`: `[10, 20]` → `[20, 40]` (doubled)
- `primitive_collision.weight`: `0` → `10` (was off)
- `step_size_mean`: `0.98` → currently `0.01` in the file (was being
  tuned interactively)

These changes might be exacerbating the current failure mode but were
made to push MPPI harder toward the goal. Possibly worth reverting to
isolate variables.

---

## What we verified empirically

The replay script `pb_diff/scripts/check_diff_a_nom.py` walks the cursor
uniformly through the spline and checks:

- `a_nom` magnitudes per tick
- forward-integration of a perfect double-integrator from rest

**Run it with**:

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:/workspace/ros2_ws/src/storm_agimus_bridge \
    python3 /workspace/pb_diff/scripts/check_diff_a_nom.py [--use-q-current --perturbation 0.02] [--plot]
```

**Key findings from replay (current state of code)**:

- `a_nom[0]` boundary artifact ≈ 1.7 rad/s² (bounded, dropped by `_shift`)
- `a_nom[1..H-1]` median ≈ 0.08 rad/s², max ≈ 1.7 rad/s² — well under `max_acc=5`
- forward-integration drift: 0.14 rad baseline, 0.28 rad with Fix 1+0.02
- 0/8000 entries exceed max_acc

**Conclusion**: the warm-start `a_nom` itself is now physically clean. The
drift is small enough for LFC's `Kp=60` to close. So the live failure
**must come from somewhere downstream** — what runs in production but not
in the replay simulation.

---

## Suspected root cause (current best hypothesis)

**`state_filter.integrate_acc` accumulates `v_des` and `q_des` without
ever re-syncing to the actual robot's velocity / position.**

Trace (`storm/storm_kit/mpc/task/task_base.py:71`):

```python
qdd_des = next_command                                # MPPI's emitted action
self.prev_qdd_des = qdd_des
cmd_des = self.state_filter.integrate_acc(qdd_des)    # NO raw_joint_state passed
```

And `state_filter.integrate_acc` (`storm/storm_kit/mpc/utils/state_filter.py:111`):

```python
def integrate_acc(self, qdd_des, raw_joint_state=None, dt=None):
    if raw_joint_state is not None:
        self.filter_joint_state(raw_joint_state)        # ← never called!
    self.cmd_joint_state['acceleration'] = qdd_des
    self.cmd_joint_state['velocity'] = self.cmd_joint_state['velocity'] + qdd_des * dt
    self.cmd_joint_state['position'] = self.cmd_joint_state['position'] + self.cmd_joint_state['velocity'] * dt
```

`raw_joint_state` is `None`, so `cmd_joint_state` is purely a running integral.
It is initialized once when the filter is constructed and then evolves only
via integration. It is not corrected by the actual robot's measured velocity
or position.

This is fragile. For it to stay sane, MPPI must emit a `qdd_des` whose
integral over each tick matches what the *actual* robot achieves under
LFC's control. If MPPI emits `qdd_des` that the robot can't actually track
(or that's stale because the cursor froze), `cmd_joint_state` drifts:

- `v_des = v_des_prev + qdd · dt` (accumulates indefinitely)
- `q_des = q_des_prev + v_des · dt` (accumulates quadratically)

After enough ticks of biased `qdd`, `v_des` is meters per second and
`q_des` is wildly off the actual robot pose. LFC's torque becomes
`M(q_des)·a_des + Kp·(q_des − q) + …` with a giant `q_des − q` term;
torques saturate; the arm goes ballistic.

### Why this explains the symptoms

| `step_size_mean` | mechanism |
|---|---|
| **0.01–0.2** | μ ≈ a_nom (small noise from cost). When the state-based cursor freezes (because the robot lags the spline by even a small amount), `a_nom` returned to MPPI is stale. MPPI keeps emitting the same `qdd`. `integrate_acc` keeps accumulating. After 50–100 ticks, `q_des` is far enough off that LFC saturates and the arm flails. |
| **0.5** | μ is 50% cost-driven. Cost contributions are *responsive to current state* (rollouts always start at live `q_current`), so they *counteract* `integrate_acc` drift. Trajectories look reasonable because cost is doing the planning. But warmstart still pulls μ off-direction enough that the actual goal isn't reliably reached → "looks ok but doesn't work." |
| **0** | μ is locked exactly to `a_nom_shifted` after each tick. With clamped BC, `a_nom` near `s=0` is very small, so the integrated `v_des` and `q_des` barely move. Possibly some other corner case. |
| **0.98** (pre-tuning) | μ is essentially pure cost-driven. Diffuser ignored entirely. Arm goes straight at goal. |

### Cursor-freeze mechanism (secondary)

`_project_onto_spline` (`diff_warmstart.py:379-393`) is forward-only:

```python
delta_max = 5.0 * self._cfg.control_dt
s_lo = float(self._s_prev)                     # ← can never go backwards
s_hi = min(s_lo + delta_max, float(self._t_total))
ss = np.linspace(s_lo, s_hi, 50)
qs = self._spline(ss)
dists = np.linalg.norm(qs - q_current, axis=1)
return ss[argmin(dists)]
```

If the robot lags the spline (always slightly behind), `argmin` lands at
index 0 (= `s_lo`) because moving forward on the spline only increases
distance to `q_current`. Cursor freezes at `s_prev`. From then on `a_nom`
is stale, and the `integrate_acc` accumulation kicks in.

---

## What to do next

### Diagnostic (do this first, no code changes)

In a live run, instrument:

1. `s_prev` (cursor position) — does it advance monotonically?
2. `np.abs(cmd_des['velocity']).max()` and `np.abs(cmd_des['acceleration']).max()`
   per tick — do they stay bounded or grow?
3. `np.linalg.norm(cmd_des['position'] - q_current)` per tick — does the
   `q_des - q` gap stay small or balloon?

If `s_prev` freezes AND `cmd_des['velocity']` balloons over time, both
hypotheses are confirmed and the fixes below directly address them.

### Fix A — pass `raw_joint_state` to `integrate_acc`

In `storm/storm_kit/mpc/task/task_base.py:71`:

```python
cmd_des = self.state_filter.integrate_acc(qdd_des, raw_joint_state=curr_state)
```

This re-syncs `cmd_joint_state` to the live robot every tick (filter
coefficients in `franka_reacher.yml: cmd_filter_coeff: {position: 1.0,
velocity: 1.0, acceleration: 0.0}` mean the filter is essentially
"reset to live state" each tick). Stops the unbounded accumulation.

**Risk**: changes STORM upstream behavior. May regress the non-diff path.

### Fix B — make the cursor robust

In `diff_warmstart.py:_project_onto_spline`, allow a small backward
range:

```python
s_lo = max(0.0, float(self._s_prev) - 1.0 * self._cfg.control_dt)
```

So if the robot lags by less than one tick of spline-time, the cursor
can settle on the closest point rather than freezing.

Or replace with whole-spline projection:

```python
ss = np.linspace(0.0, self._t_total, 200)
qs = self._spline(ss)
dists = np.linalg.norm(qs - q_current, axis=1)
return float(ss[argmin(dists)])
```

Loses temporal coherence but guarantees forward progress.

### Fix C — the principled long-term fix: diff-tracking cost

Add a cost term in `franka_reacher.yml` that penalizes
`||q_t − q_spline(s_t)||²`. With this in place:

- `step_size_mean` can go back to 0.98.
- The diffuser becomes a real attractor, not a feedforward.
- `integrate_acc` drift is absorbed by the cost gradient pulling MPPI
  back to the spline.
- Cursor freezes are self-correcting because the cost will move MPPI in
  the spline direction regardless.

This is invasive: requires plumbing the spline reference into MPPI's
rollout cost. ~half a day. The replay script becomes a unit test for it.

### Recommended sequence

1. Run the diagnostic above first (10 min). Confirms or refutes the hypotheses.
2. If `cmd_joint_state` drift is confirmed: try **Fix A** (one line in
   STORM). It should immediately allow low `step_size_mean` to work.
3. If cursor freeze is also confirmed: also do **Fix B** (one line in bridge).
4. Long-term, do **Fix C** to make the system structurally robust.

---

## Open questions

- Why does `step_size_mean = 0` give "arm doesn't move" instead of
  "arm follows a_nom slowly"? My analysis says μ should still be
  `a_nom_shifted` and the integrated `qdd` should produce motion. Worth
  double-checking — possibly a corner case in MPPI's cov update at
  `step_size_mean = 0` that makes Σ collapse to zero.
- Does the `update_cov: True` + `step_size_cov: 0.7` interaction
  amplify `integrate_acc` drift? Probably yes — if Σ contracts in a
  direction the cost prefers (which differs from `a_nom`), samples are
  spread along that direction; the cov update further concentrates
  there; any drift in that direction is reinforced. Could matter for
  why `step_size_mean=0.2` is worse than `0.01` (more cost weight =
  more cov-collapse pressure).
- Does the user's `goal_pose.weight: [20, 40]` + newly-active
  `primitive_collision.weight: 10` interact with cov collapse? Higher
  cost magnitudes → softmax saturation → single-particle dominance →
  Σ contracts more aggressively.

---

## Reference: file paths

- Bridge node: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py`
- Diff warm-start: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`
- Bridge config (diff): `ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params_diff.yaml`
- STORM MPPI: `storm/storm_kit/mpc/control/mppi.py`, `olgaussian_mpc.py`
- STORM task base: `storm/storm_kit/mpc/task/task_base.py` (line 71 is integrate_acc call)
- STORM state filter: `storm/storm_kit/mpc/utils/state_filter.py:62-119`
- MPPI cost YAML: `storm/content/configs/mpc/franka_reacher.yml`
- Replay script: `pb_diff/scripts/check_diff_a_nom.py`
- Original MPPI explainer: `docs/mppi-explained.md` (math + parameter reference)
