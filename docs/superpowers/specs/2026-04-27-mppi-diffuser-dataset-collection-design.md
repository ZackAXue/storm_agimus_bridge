# MPPI Diffuser Dataset Collection — Design Spec

**Date:** 2026-04-27
**Status:** Draft (pending implementation plan)
**Scope:** v1 — Sim, fixed scene, A→B pick-and-place only, floor variant
**Baseline launch:** `ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py armed:=true with_rviz:=true gz_headless:=true` (default `task:=floor`)

## 1. Goal

Collect a behavioral-cloning dataset of successful A→B pick-and-place trajectories from the existing Isaac Sim demo, suitable for training a diffuser that predicts a future joint-position sequence

```
q_seq ∈ ℝ^[H=50, 7]
```

conditioned on the instantaneous robot state and current task goal:

```
X = (q_t, dq_t, goal_pose_t)   ∈ ℝ^17
Y = q_cmd[t : t+H]              ∈ ℝ^[50, 7]
```

At inference, the diffused `q_seq` will be double-differentiated (or spline-fitted) to joint accelerations and used to warm-start STORM's `MPPI.mean_action`. MPPI continues to refine via 1000 sampled rollouts; the diffuser only improves the seed.

### 1.1 Why these choices

- **Warm-start, not replace.** Keeping MPPI in the loop preserves obstacle/constraint handling and gives a clean before/after to evaluate the diffuser. The diffuser only needs to land in the right basin.
- **Joint-position target, not acceleration.** Positions are smoother than accelerations; differentiating once or twice at inference is well-defined and noise-tolerant when the data is clean (commanded `q`, not measured `q`).
- **State + goal conditioning.** Goal pose already encodes "what phase looks like" implicitly (different goals per phase). Avoids per-phase one-hot encoding, lets one diffuser cover the whole pick-and-place sequence.
- **Whole-episode success filter.** Per-phase labels would require modifying the existing task manager extensively; one binary label per episode is enough for v1 BC.
- **Sim-only, fixed scene, A→B only.** Smallest viable dataset to prove the warm-start improves MPPI. A dedicated task with proper resets is deferred.

## 2. Non-goals (explicit)

- Diffuser model architecture, training loop, dataloader.
- Inference-time integration with MPPI (warm-start path in the bridge).
- Real-robot data collection.
- Scene randomization / cube re-spawn service.
- A new dedicated A→B-only task (deferred — user will build later).
- Modifying STORM internals or the bridge node.
- **Cube physics / cube-on-shelf success verification.** The current demo does not simulate a cube — `object_manager_node` only publishes the configured pickup/place *target* poses as TF + markers; the gripper closes on air. Adding cube physics would be its own project. v1 success is purely motion-based (see §5.4).

## 3. What "nominal control" means in this codebase

Documented here to avoid ambiguity throughout the spec.

| Property | Value | Source |
|---|---|---|
| MPPI's nominal sequence | `MPPI.mean_action` | `/workspace/storm/storm_kit/mpc/control/mppi.py` |
| Shape | `[H=50, n_dof=7]` | `franka_reacher.yml:30` |
| Units | joint accelerations (m/s²), clamped to ±5 | `franka_reacher.yml` |
| Per-step update | `mean_action.roll(-1, 0)`; last step `repeat` | `olgaussian_mpc.py:240` |
| K rollouts around it | 1000 Halton-knot samples, Σ=`0.05·I_7` | `franka_reacher.yml:168, 175, 186` |
| Published per tick | `mean_action[0]` integrated by `control_dt=0.02 s` → `(q_des, dq_des, ddq_des)` | `mpc_process_wrapper.py:193` |

The diffuser replaces the **warm-start of `mean_action`**. At inference:

```
q_seq  ←  diffuser(q_t, dq_t, goal_pose_t)         # ℝ^[50, 7]
ddq    ←  ∂²q_seq / ∂t²                            # central diff or spline
mean_action  ←  ddq                                # warm-start
# MPPI then samples 1000 rollouts around mean_action and converges
```

## 4. Architecture

```
            ┌──────────────────────────────────────────────────────────┐
            │  Isaac Sim + ros2_control + storm_agimus_bridge          │
            │  (existing demo, untouched except for §4.1)              │
            └──────────────────────────────────────────────────────────┘
                  │                           │
   /joint_states  │   /storm_mppi_planner/control     │  /goal_pose
   (~1 kHz)       │   (50 Hz, LFC msg)                │  (per phase)
                  ▼                           ▼                  ▼
            ┌─────────────────────────────────────────────────────────┐
            │  mppi_dataset_recorder  (NEW ROS 2 Python pkg)          │
            │  passive observer; BEST_EFFORT QoS on all subs          │
            │  - tick-aligned per-row buffer                          │
            │  - cycle segmenter (PREGRASP edges)                     │
            │  - direction classifier (A2B vs B2A)                    │
            │  - success classifier (phase==DONE, no timeout)         │
            │  - async HDF5 writer (background thread + Queue)        │
            └─────────────────────────────────────────────────────────┘
                                  │
                                  ▼
                       data/episodes/<run_id>/ep_NNNN.h5
```

### 4.1 Edits to existing code (two small additions)

Both edits live in `pick_place_task_manager_node.py`:

1. **`/pick_place/phase` publisher** (`std_msgs/String`, RELIABLE QoS, depth=10). Created in `__init__`; published inside `_enter_phase()`. ~6 lines.
2. **`n_cycles` parameter** (int, default `-1` = infinite, preserves current `loop_forever: true` behaviour). When `n_cycles > 0`, the `_advance_from(RETREAT)` branch transitions to `Phase.DONE` once `_completed_cycles >= n_cycles`, otherwise current logic. ~5 lines.

Total addition to existing code: ~11 lines, no behavior change to today's defaults. The recorder itself is a new, separately-launched package.

### 4.2 New package layout

```
ros2_ws/src/mppi_dataset_recorder/
├── package.xml
├── setup.py
├── mppi_dataset_recorder/
│   ├── __init__.py
│   ├── recorder_node.py          # ROS 2 node
│   ├── episode_writer.py         # pure-Python HDF5 serializer
│   ├── success_check.py          # pure-Python classifier
│   ├── direction.py              # pure-Python classifier
│   ├── segmenter.py              # phase-transition state machine
│   └── validate.py               # CLI: open one .h5, schema check
├── launch/
│   └── collect.launch.py
├── config/
│   └── recorder_params.yaml
└── test/
    ├── test_success_check.py
    ├── test_direction_classifier.py
    ├── test_episode_writer.py
    ├── test_segmenter.py
    └── integration/
        ├── test_recorder_node_offline.py
        └── test_collect_smoke.sh
```

### 4.3 No-recorder default has zero MPPI impact

- Recorder is a separate process. With `record:=false` (launch default), it isn't started.
- The only added cost in the demo path is the `/pick_place/phase` publisher firing ~8 times per cycle (~0.5 Hz). Negligible.
- With `record:=true`: BEST_EFFORT + KEEP_LAST(1) QoS on every recorder subscription guarantees no DDS back-pressure on the planner. HDF5 writes happen on a background thread off the hot path. CPU footprint of the recorder is microseconds per tick (numpy appends).

## 5. Data flow & episode lifecycle

### 5.1 Per-tick (50 Hz) hot path

The recorder samples on receipt of each LFC `Control` message. This guarantees one row per planner tick and avoids interpolation. All "latest_*" reads are O(1) cache lookups.

```python
def on_control(msg):
    if active_episode is None:
        return                                   # not in PREGRASP..RETREAT
    row = dict(
        t_rel       = now() - active_episode.start_t,
        q_meas      = latest_joint_state.position[:7],
        dq_meas     = latest_joint_state.velocity[:7],
        q_cmd       = msg.initial_state.joint_state.position,
        dq_cmd      = msg.initial_state.joint_state.velocity,
        tau_ff      = msg.feedforward.data,
        goal_pose   = pose_to_xyzquat(latest_goal_pose),
        phase       = PHASE_ENUM[latest_phase],
    )
    active_episode.append(row)
```

### 5.2 Cycle segmentation

Driven entirely by `/pick_place/phase` transitions:

| Phase transition | Action |
|---|---|
| `IDLE → PREGRASP` *(first cycle)* | start episode 0 |
| `RETREAT → PREGRASP` *(cycle N → N+1)* | finalize episode N (enqueue for write), start episode N+1 |
| `RETREAT → DONE` *(end of run)* | finalize last episode, signal recorder shutdown |
| any phase → `DONE` while N < `n_cycles` | finalize current episode marked `aborted=True` |

### 5.3 Direction classification (A→B vs B→A)

Done at episode finalization, from buffered rows:

```python
first_pregrasp_goal_xy = first row where phase == PREGRASP → goal_pose[:2]
direction = "A2B" if dist(first_pregrasp_goal_xy, A_xy) < dist(first_pregrasp_goal_xy, B_xy) else "B2A"
```

`A_xy` and `B_xy` are recorder launch params, defaults sourced from `object_manager_params.yaml`.

### 5.4 Success classification (whole-episode, A→B only kept)

Phase-based only (no cube physics in this codebase — see §2). The task manager already
gates each non-gripper phase transition on EE-pose tolerance (`pos_tolerance=0.02 m`,
`rot_tolerance_rad=0.6`, `pick_place_task_manager_node.py:198–199`), so reaching `DONE`
without timeout means the robot followed the full 8-phase trajectory within tolerance.

```python
def classify(ep):
    if ep.direction != "A2B":            return "drop_wrong_direction"
    if ep.aborted:                       return "drop_aborted"        # phase timeout
    if not reached_phase(ep, DONE):      return "drop_not_done"        # never finalized
    if ep.n_ticks < min_ticks:           return "drop_too_short"       # sanity
    return "keep"
```

Defaults (override in launch): `min_ticks = 100` (~2 s @ 50 Hz; guards against degenerate
truncated episodes from unexpected restarts).

### 5.5 Async write path

```
ROS callback ──► finished episode dict ──► queue.Queue(maxsize=4)
                                              │
                                              ▼
                          background writer thread ──► h5py.File(...)
```

Queue full → recorder drops oldest queued episode (logged). MPPI is unaffected. In practice writes take ~50–100 ms each; the queue stays empty.

## 6. On-disk format

### 6.1 Run directory

```
data/episodes/2026-04-27_142318/        ← timestamped run_id
├── ep_0000.h5      A→B, success
├── ep_0002.h5      A→B, success
├── ep_0006.h5      A→B, success
├── …
├── manifest.json    {n_attempts, n_kept, drop_reasons, world_yaml_sha, params, host, git_sha}
└── collection.log
```

Skipped indices (e.g. 0001, 0003, 0004, 0005) correspond to B→A or failed cycles. We keep the original cycle index in the filename for traceability against `collection.log`.

### 6.2 Per-episode HDF5 schema

```
ep_NNNN.h5
├── attrs/
│   ├── success            : bool   = True
│   ├── direction          : str    = "A2B"
│   ├── cycle_index        : int    = 0
│   ├── world_yaml_sha     : str
│   ├── control_dt         : float  = 0.02
│   ├── n_ticks            : int    = T
│   ├── duration_sec       : float
│   ├── A_xy               : float[2]    # source: object_manager pick_xyzquat[:2]
│   ├── B_xy               : float[2]    # source: object_manager place_xyzquat[:2]
│   ├── min_ticks          : int         # success-filter threshold used
│   └── recorder_version   : str
└── datasets/             (each [T, …], dtype=float64 except phase)
    ├── t                  [T]            # seconds since episode start
    ├── q_meas             [T, 7]
    ├── dq_meas            [T, 7]
    ├── q_cmd              [T, 7]         # ← Y source (windowed at train time)
    ├── dq_cmd             [T, 7]
    ├── tau_ff             [T, 7]
    ├── goal_pose          [T, 7]         # xyz + quat (xyzw)  ← X source
    └── phase              [T]            # uint8 enum
```

### 6.3 Phase enum

`uint8` mapping declared once in `mppi_dataset_recorder/segmenter.py` and stored in HDF5 root attr `phase_enum`:

```
0=IDLE, 1=PREGRASP, 2=GRASP, 3=CLOSE, 4=LIFT, 5=PREPLACE, 6=PLACE, 7=OPEN, 8=RETREAT, 9=DONE
```

## 7. Orchestration

### 7.1 Single launch, many episodes

The existing `pick_place_task_manager_node` already pingpongs A↔B for `n_cycles` cycles, then transitions to `Phase.DONE`. We piggyback on this:

- Set `n_cycles:=1000` in the launch.
- Treat each cycle (PREGRASP → … → RETREAT) as one episode.
- Filter to A→B at finalization; drop B→A on disk.

**No Isaac Sim restart between episodes.** Every A→B episode begins from the end-of-B→A retreat pose with the cube at A — a *fully deterministic* initial state, exactly matching the "fixed scene" intent.

### 7.2 Topic subscriptions

| Topic | Type | Rate | Use |
|---|---|---|---|
| `/joint_states` | `sensor_msgs/JointState` | ~1 kHz | `q_meas`, `dq_meas` |
| `/storm_mppi_planner/control` | `linear_feedback_controller_msgs/Control` | 50 Hz | `q_cmd`, `dq_cmd`, `tau_ff`; **clock source** |
| `/goal_pose` | `geometry_msgs/PoseStamped` | per phase | `goal_pose` |
| `/pick_place/phase` *(NEW)* | `std_msgs/String` | per phase | segmentation, phase label |

### 7.3 Launch wrapper

`launch/collect.launch.py` composes:
1. existing `pick_place_sim_isaacsim.launch.py` with `armed:=true`, `gz_headless:=true`, and the new task-manager param `n_cycles:=<arg>` (passed via launch param override)
2. the new `recorder_node` with `output_dir:=<arg>`

Top-level args: `n_cycles` (default 1000), `output_dir` (default `data/episodes/<UTC-timestamp>`), `min_ticks` (default 100), `A_xy` and `B_xy` (defaults read from `object_manager_params.yaml`: `[0.40, -0.30]` and `[0.40, 0.30]`).

Default behavior of the existing demo path (no recorder, `n_cycles=-1`) is byte-identical to today.

## 8. Volumes & success rate

- Per row: ~50 floats × 8 bytes ≈ 0.4 KB. Per tick (50 Hz) → 20 KB/s.
- Per episode (~15 s, T≈750): ~300 KB raw, ~1 MB after HDF5 metadata.
- 1000 cycles × 50% A→B × expected ≥90% no-timeout ≈ **~450 successful A→B episodes**, ~450 MB on disk.
- Wall clock: ~15 s/cycle × 1000 cycles ≈ 4 hours unattended.

## 9. Testing

### 9.1 Unit tests (`colcon test`)

| Test | Asserts |
|---|---|
| `test_success_check.py` | direction filter; aborted-phase drop; not-DONE drop; min_ticks drop; happy path keep |
| `test_direction_classifier.py` | goal near A → "A2B"; near B → "B2A"; midway → ValueError |
| `test_episode_writer.py` | round-trip of synthetic episode dict via HDF5; dtypes preserved (`float64`); attrs match |
| `test_segmenter.py` | scripted phase transitions → correct episode boundaries; timeout-abort case |

### 9.2 Integration test — recorder isolated, no Isaac Sim

`test/integration/test_recorder_node_offline.py`: launch recorder alone; from the test, publish a scripted sequence on all subscribed topics (one cycle's worth of fake messages). Assert one HDF5 file appears with correct schema, success=True, direction=A2B. Runs in ~5 s, no GPU.

### 9.3 Smoke test — full stack, 2 cycles

`test/integration/test_collect_smoke.sh`:
```
ros2 launch mppi_dataset_recorder collect.launch.py \
    n_cycles:=2 with_rviz:=false gz_headless:=true output_dir:=/tmp/smoke
```
Wait for `ep_0000.h5` or 180 s timeout. Validate via `python -m mppi_dataset_recorder.validate /tmp/smoke/ep_0000.h5`. Manually invoked; documented in package README.

### 9.4 Live sanity log

Recorder prints rolling per-50-cycle summary:
```
[recorder] cycles=50 attempted=50 a2b=25 kept=23 (success_rate=92%)
           drops: aborted=1, not_done=1, too_short=0, wrong_direction=25
```
Operator can abort early if success rate is anomalous.

### 9.5 Acceptance criteria for declaring v1 "done"

1. `colcon test --packages-select mppi_dataset_recorder` → all green.
2. Smoke test produces a valid `ep_0000.h5`.
3. Final manifest: `n_kept ≥ 200` and per-A→B-cycle success rate ≥ 0.7.
4. Manually inspect 3 random episodes — plot `q_cmd` per joint vs time and `goal_pose[:,:3]` vs time, confirm phase transitions look sensible (PREGRASP → … → RETREAT).

## 10. Resolved facts (locked into the plan)

| # | Item | Value / source |
|---|---|---|
| 1 | LFC `Control` topic name | `/storm_mppi_planner/control` (`storm_mppi_planner_node.py:234–238`) |
| 2 | A_xy default | `[0.40, -0.30]` from `object_manager_params.yaml:7` |
| 3 | B_xy default | `[0.40, 0.30]` from `object_manager_params.yaml:11` |
| 4 | Phase enum values | from `pick_place_task_manager_node.py:62–72` |

## 11. Risks accepted

- **Halton-knot sampling not seeded** — runs aren't bit-reproducible. Acceptable: we want diversity within fixed scene.
- **No cube physics** — phase-based success is the strongest signal available; we can't detect "would-be cube failures". Out of scope; flag for v2.
- **B→A halves wall-clock efficiency** — accepted; deferred to dedicated A→B-only task.
- **Diffuser may overfit to one fixed init** — out of scope here; flag for v2 with scene randomization.
