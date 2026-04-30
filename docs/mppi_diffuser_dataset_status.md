# MPPI Diffuser Dataset Collection — Status & Progress

**Last updated:** 2026-04-30
**Branch:** `master` (commits `2ff7257..25bd89c`, 13 commits)
**Spec:** [`docs/superpowers/specs/2026-04-27-mppi-diffuser-dataset-collection-design.md`](superpowers/specs/2026-04-27-mppi-diffuser-dataset-collection-design.md)
**Plan:** [`docs/superpowers/plans/2026-04-27-mppi-diffuser-dataset-collection.md`](superpowers/plans/2026-04-27-mppi-diffuser-dataset-collection.md)

This document is the single reference for the dataset recorder we built to collect
behavioral-cloning trajectories from the existing pick-and-place demo, what's
done, what's deferred, and how to actually run a collection.

---

## TL;DR

- New ROS 2 package `mppi_dataset_recorder` records each pick-and-place cycle
  to a per-episode HDF5 file, suitable for training a diffuser that warm-starts
  STORM's `MPPI.mean_action`.
- Two small additions to `pick_place_task_manager_node.py` (a `/pick_place/phase`
  publisher and an `n_cycles` parameter); default behavior unchanged when
  `n_cycles=-1` (today's `loop_forever`).
- All 21 unit + integration tests pass (`colcon test`); end-to-end Gazebo smoke
  test still has to be run by the operator (script in place).
- v1 scope is **floor task, swap mode, A→B kept only** — every other variant is
  flagged below as out-of-scope or latent-broken.

---

## What got built

### New package `ros2_ws/src/mppi_dataset_recorder/`

| File | Role |
|---|---|
| `mppi_dataset_recorder/segmenter.py` | Pure-Python phase state machine; `PHASE_ENUM` (11 wire strings idle..home), `Segmenter`, `SegmentEvent` |
| `mppi_dataset_recorder/direction.py` | `classify_direction(goal_xy, A_xy, B_xy, min_margin)` — A2B vs B2A |
| `mppi_dataset_recorder/success_check.py` | `classify_episode(ep, *, min_ticks)` — keep / `drop_<reason>` per spec §5.4 |
| `mppi_dataset_recorder/episode_writer.py` | `EpisodeBuffer` + atomic `write_episode` HDF5 serializer |
| `mppi_dataset_recorder/recorder_node.py` | Single rclpy Node; 4 subs; async writer thread, bounded queue, live sanity log |
| `mppi_dataset_recorder/validate.py` | CLI: `ros2 run mppi_dataset_recorder validate <file>` → exit 0/1/2 |
| `launch/collect.launch.py` | Wraps `pick_place_sim_isaacsim.launch.py` (Gazebo) + recorder Node |
| `config/recorder_params.yaml` | Defaults; loaded as base layer, launch args override |
| `test/test_*.py` + `test/integration/test_recorder_node_offline.py` | 4 unit suites + 1 offline integration test |
| `test/integration/test_collect_smoke.sh` | Manual full-stack smoke (operator runs) |
| `README.md` | Quick reference |

### Edits to existing code

- **`pick_place_task_manager_node.py`**:
  - `/pick_place/phase` publisher (`std_msgs/String`, RELIABLE depth=10), fires every `_enter_phase` with `phase.value`.
  - `n_cycles` integer param (default `-1`); RETREAT and HOME branches gated by
    `should_continue = (n_cycles>0 and completed<n_cycles) or (n_cycles<=0 and loop_forever)`.
  - Added `Phase.HOME` + `cycle_mode={swap,home}` (out-of-band cleanup; default
    `swap` is what we use for collection).
- **`pick_place_sim_isaacsim.launch.py`**: declares `n_cycles` (default `"-1"`)
  and forwards it into the task manager Node via `ParameterValue(..., value_type=int)`.

---

## How to collect data

### One-time setup (per shell)

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
```

Build first if you haven't (or after edits):
```bash
cd /workspace/ros2_ws && colcon build --symlink-install \
    --packages-select storm_pick_place_demo mppi_dataset_recorder
source install/setup.bash
```

### Step 1 — smoke test first (~3–5 min)

```bash
bash /workspace/ros2_ws/src/mppi_dataset_recorder/test/integration/test_collect_smoke.sh
```

Watch for `SMOKE PASSED: /tmp/mppi_recorder_smoke/ep_0000.h5`. If it fails, tail
`/tmp/mppi_recorder_smoke/launch.log`. Common failures:
- Gazebo fails to spawn → check the log for `gz sim` errors and TF tree.
- STORM CUDA init fails → `nvidia-smi` to confirm GPU is reachable.
- `/storm_mppi_planner/control` never publishes → `ros2 topic list` after launch
  shows what's actually up.

### Step 2 — the real collection (~4 hours, unattended)

Run inside `tmux` so the SSH disconnect doesn't kill it:

```bash
tmux new -s collect

# inside the tmux pane:
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 launch mppi_dataset_recorder collect.launch.py \
    n_cycles:=1000 \
    output_dir:=$HOME/data/cosmik_diffuser/run_$(date +%Y%m%d_%H%M%S)

# detach: Ctrl-B then D
# reattach later: tmux attach -t collect
```

Defaults (override any with `key:=value`): `with_rviz:=false`,
`gz_headless:=true`, `task:=floor`, `armed:=true`, `min_ticks:=100`,
`A_xy:=[0.40, -0.30]`, `B_xy:=[0.40, 0.30]`. Persistent overrides go in
`share/mppi_dataset_recorder/config/recorder_params.yaml` (loaded as base
layer; launch args win on conflict).

### Step 3 — monitor (optional, separate terminal)

```bash
source /opt/ros/humble/setup.bash && source /workspace/ros2_ws/install/setup.bash
ros2 topic echo /pick_place/phase                                 # phase progression
ls $HOME/data/cosmik_diffuser/run_*/ep_*.h5 | wc -l               # files so far
```

The recorder also self-logs every 50 cycles:

```
[recorder] cycles=50 kept=23 (46%) drops: drop_wrong_direction=25, drop_aborted=2
```

If `kept` falls below ~40% sustained, abort with `Ctrl-C` and investigate.

### Step 4 — sanity check after the run

```bash
RUN_DIR=$(ls -dt $HOME/data/cosmik_diffuser/run_* | head -1)
ls "$RUN_DIR" | wc -l                                             # total files
ros2 run mppi_dataset_recorder validate "$RUN_DIR/ep_0000.h5"     # spot-check schema

# Peek at one episode
python3 - <<PY
import h5py, numpy as np
f = h5py.File("$RUN_DIR/ep_0000.h5", "r")
print("attrs:", dict(f.attrs))
print("q_cmd shape:", f["q_cmd"].shape)
print("phases:", np.unique(f["phase"][:]))
PY
```

Spec §9.5 acceptance target: ≥200 kept episodes, success rate ≥0.7.

---

## What's recorded

### Scope (v1)

- **Task:** `floor` — A→B floor pick-and-place (hard-coded in launch wrapper).
  - A = cube1 at xy `[0.40, -0.30]`
  - B = cube2 at xy `[0.40,  0.30]`
- **Cycle mode:** `swap` (default) — pingpongs A↔B; only A→B kept on disk.
- **Phases recorded** (one row per ~50 Hz LFC tick, phase column tagged
  per spec §6.3):
  ```
  1 PREGRASP       → arm above pickup
  2 GRASP          → descend to cube
  3 CLOSE_GRIPPER  → close (~1 s settle)
  4 LIFT           → raise cube
  5 PREPLACE       → above placement
  6 PLACE          → descend to place
  7 OPEN_GRIPPER   → release (~1 s settle)
  8 RETREAT        → withdraw
  ```
  IDLE / DONE / HOME are not recorded (recorder is only "active" between the
  PREGRASP edge and the next RETREAT→{PREGRASP,DONE} boundary).

### HDF5 schema (per spec §6.2)

```
ep_NNNN.h5
├── attrs
│   ├── success           : bool   = True       # only kept episodes are written
│   ├── direction         : str    = "A2B"
│   ├── cycle_index       : int                 # original index, gaps = B→A or aborts
│   ├── world_yaml_sha    : str                 # see deferred item below
│   ├── control_dt        : float  = 0.02
│   ├── n_ticks           : int    = T
│   ├── duration_sec      : float
│   ├── A_xy, B_xy        : float[2]
│   ├── min_ticks         : int                 # threshold used
│   └── recorder_version  : str    = "0.1.0"
└── datasets (each [T, …], dtype=float64 except phase)
    ├── t          [T]            # seconds since episode start (monotonic)
    ├── q_meas     [T, 7]
    ├── dq_meas    [T, 7]
    ├── q_cmd      [T, 7]         # ← Y source for diffuser training
    ├── dq_cmd     [T, 7]
    ├── tau_ff     [T, 7]
    ├── goal_pose  [T, 7]         # xyz + xyzw quat ← X source
    └── phase      [T]            # uint8 enum
```

The diffuser's training target per spec §1 is the sliding window
`q_cmd[t : t+50]` (~1 second of commanded joint positions) conditioned on
`(q_meas[t], dq_meas[t], goal_pose[t])`.

### Topology (passive observer)

```
Gazebo + ros2_control + storm_agimus_bridge
   │  /joint_states (~1 kHz)        │  /storm_mppi_planner/control (50 Hz)
   │                                │                          │  /goal_pose
   ▼                                ▼                          ▼
                  mppi_dataset_recorder (separate process)
                  - BEST_EFFORT QoS on high-rate topics
                  - tick-aligned per-row buffer
                  - phase segmenter, direction classifier, success classifier
                  - async HDF5 writer thread + Queue(maxsize=4)
                                  │
                                  ▼
                       data/episodes/<run_id>/ep_NNNN.h5
```

Recorder is a separate ROS 2 process — zero impact on the planner when off
(`record:=false` path means it isn't started).

---

## Test status (as of HEAD `25bd89c`)

```
$ colcon test --packages-select mppi_dataset_recorder
21 passed, 0 errors, 0 failures, 0 skipped
  - 7 segmenter        (test_segmenter.py)
  - 4 direction        (test_direction.py)
  - 6 success_check    (test_success_check.py)
  - 3 episode_writer   (test_episode_writer.py)
  - 1 integration      (test_recorder_node_offline.py — drives RecorderNode
                        with scripted topics, no Gazebo/GPU required)
```

Live Gazebo smoke test (`test_collect_smoke.sh`): not yet run by us — operator
to invoke as Step 1 above.

---

## Commit chain (BASE `2ff7257` → HEAD `25bd89c`)

| SHA | Message |
|---|---|
| `306f049` | bootstrap empty ament_python package |
| `d0e865a` | phase segmenter with TDD |
| `e99f002` | add HOME to PHASE_ENUM (matches live Phase enum) |
| `7b4fc32` | direction classifier with TDD |
| `7379acc` | phase-based success classifier with TDD |
| `8b5474f` | HDF5 episode writer with TDD |
| `9de7fc5` | task_manager: HOME phase + cycle_mode (out-of-band cleanup) |
| `45bdcff` | publish /pick_place/phase + add n_cycles param |
| `948ee54` | ROS 2 node + offline integration test |
| `79941c0` | validate CLI for HDF5 schema check |
| `b1a01ce` | validate also checks cycle_index/world_yaml_sha + handles non-HDF5 input |
| `ced1729` | launch wrapper with n_cycles override |
| `1721799` | smoke test + README + acceptance gate |
| `61e775b` | load recorder_params.yaml as base; launch args override |
| `25bd89c` | smoke test — drop set -u (ROS env doesn't tolerate it) |

All commits authored as `ZaclAXue <zwxue2021@gmail.com>`, no AI attribution.

---

## Known limitations & deferred items

### Out of v1 scope (intentional, per spec §2)

- **Diffuser model, training loop, inference integration.** v1 only collects
  the dataset; warm-starting `MPPI.mean_action` from a diffused `q_seq` is a
  separate workstream.
- **Real-robot data.** Sim-only.
- **Cube physics.** `object_manager_node` publishes pose targets as TF/markers;
  the gripper actually closes on air. Success is purely motion-based
  (phase==DONE within tolerance + `min_ticks≥100`).
- **Scene randomization.** Fixed A/B positions across the run.
- **Shelf task.** `pick_place_task_manager_params_shelf.yaml:24` still
  references `cycle_mode: reset` (a removed phase); shelf collection would need
  separate config + launch wiring.

### Deferred follow-ups (flagged by final code review)

| Item | Severity | What to do |
|---|---|---|
| `cycle_mode='home'` segmentation gap — segmenter doesn't recognize `retreat→home` as boundary, would treat multiple cycles as one mega-episode | Medium | Don't run `home` mode for collection. If needed later, extend `Segmenter` to also end on `retreat→home` and start on `home→pregrasp`. |
| `Queue.Full` drops the **newest** finalized episode; spec §5.5 says "drops oldest" | Low | Unlikely to fire in practice (writer ~50 ms vs ~15 s/cycle). Either swap to `get_nowait()` then `put_nowait()` in the except block, or update the spec wording. |
| `world_yaml_sha` falls back to `"unknown"` because `STORM_WORLD_PATH` env is not set by `collect.launch.py` | Low | Validator passes; reproducibility is just weaker. Set the env var in the launch (it's available as `world_basename` in the demo's `launch_setup`). |
| `RecorderNode.shutdown()` is not exercised by the offline integration test | Low | Daemon writer thread cleans up at process tear-down anyway. Add a test if regressions appear. |
| `_wall_time` uses `time.monotonic()` — not `Node.get_clock().now()`; with future `use_sim_time`/sim-time scaling, `t_rel` would diverge from sim time | Low | Document the choice or switch when sim-time scaling is needed. |

### Acceptance criteria (per spec §9.5)

| # | Criterion | Status |
|---|---|---|
| 1 | `colcon test` all green | ✅ 21/21 |
| 2 | Smoke test produces a valid `ep_0000.h5` | ⏳ pending operator run |
| 3 | Final manifest: `n_kept ≥ 200`, success rate ≥ 0.7 | ⏳ pending real collection |
| 4 | Manually inspect 3 random episodes | ⏳ pending real collection |

---

## Quick troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| Smoke test fails immediately with `AMENT_TRACE_SETUP_FILES: unbound variable` | Old smoke script with `set -u` (fixed in `25bd89c`) | Pull latest; rebuild not needed (script is in source, not installed). |
| Smoke test runs but no `ep_*.h5` after 240 s | Gazebo cold start, missing GPU, or `/storm_mppi_planner/control` not published | Tail `/tmp/mppi_recorder_smoke/launch.log`; `ros2 topic list` in another shell while it's running. |
| All episodes drop as `drop_wrong_direction` | Either truly running B→A only, or `A_xy`/`B_xy` mismatch with the actual cube positions | Verify `ros2 param get /mppi_dataset_recorder A_xy` and check object_manager config. |
| All episodes drop as `drop_aborted` | Phase timeouts (`phase_timeout_sec=60` in task manager) — usually a TF or controller issue | Inspect logs for `Phase timeout in <phase>`; check that LFC + bridge are publishing. |
| Episodes drop as `drop_too_short` (n_ticks < min_ticks) | Cycle aborted very early; rare | Bump `min_ticks` only if you understand why; usually just a sign of a deeper problem. |
| Validator says `INVALID: cannot open as HDF5` | Power cut mid-write; the `.tmp` file was orphaned | Atomic writes mean only complete files reach the final path; an orphan `.h5.tmp` is safe to delete. |

---

## Where to look in the code

- **Hot path (one row per LFC tick)**: `recorder_node.py` `_on_control` (~line 148)
- **Phase segmentation rules**: `segmenter.py` `Segmenter.on_phase`
- **Keep/drop logic**: `success_check.py` `classify_episode`
- **HDF5 schema (writer)**: `episode_writer.py` `write_episode`
- **HDF5 schema (validator)**: `validate.py` `REQUIRED_DATASETS` + `REQUIRED_ATTRS`
- **Phase publisher source**: `pick_place_task_manager_node.py` `_enter_phase`
- **`n_cycles` gate**: `pick_place_task_manager_node.py` `_advance_from`,
  RETREAT and HOME branches (look for `should_continue`)
- **Launch composition**: `mppi_dataset_recorder/launch/collect.launch.py`
- **`n_cycles` plumbing into demo launch**: `pick_place_sim_isaacsim.launch.py`
  (search `n_cycles_param`)
