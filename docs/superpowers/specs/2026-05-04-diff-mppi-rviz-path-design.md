# Diff-MPPI warm-start RViz path — Design Spec

**Date:** 2026-05-04
**Status:** Draft (pending implementation plan)
**Scope:** Visualize the per-episode 64-waypoint diffusion plan as a `nav_msgs/Path` of end-effector poses in RViz. Resolves the "Visualization" follow-up named in [2026-05-04-diff-mppi-shelf-mustard-design.md §10](2026-05-04-diff-mppi-shelf-mustard-design.md).

## 1. Goal

When `diff_warmstart.enabled=true`, every successful `try_arm` publishes a latched `nav_msgs/Path` containing 64 TCP poses — one per diffusion waypoint, in the bridge's `base_frame_name` (default `world`) — on `/storm_pick_place/diff_warmstart_path`. The path is visible in RViz as a single curve so the operator can confirm the diffusion plan threads through the shelf the way it should before the robot starts executing.

The path persists across `disarm` and across sanity-gate failures: it is overwritten only on the next successful `try_arm`. This makes "did the plan match the actual trail" inspection possible after a run completes (the robot's TCP trail comes from the existing TF display).

When `diff_warmstart.enabled=false`, the publisher is never created and no topic appears — zero overhead on the vanilla MPPI path.

### 1.1 Why these choices

- **`nav_msgs/Path`, not `MarkerArray` or `Marker(LINE_STRIP)`.** RViz renders `Path` natively with a single display, with built-in axes/lines toggle and color picker. The 64 poses include orientation (the diffusion plans full 7-DoF joint configurations, so the TCP frame has a meaningful orientation per waypoint), which a LINE_STRIP would discard.
- **TCP poses, not joint-space stick figures or robot ghosts.** The most common diff-MPPI failure mode worth catching visually is the EE path threading into an obstacle. A single curve answers that in one glance. Per-waypoint robot poses (option B in brainstorming) are useful for catching elbow-collision cases but cost ~150 LOC and an RViz reconfiguration; deferred until needed.
- **Publish in the bridge node, not in `diff_warmstart.py`.** The bridge already owns Pinocchio FK (the `_fk_tcp` closure built in `_initialize_storm` for goal override). Reusing it keeps `diff_warmstart.py` ROS-free and avoids loading `rclpy`/`nav_msgs` into a module that is also tested offline.
- **Latched (`TRANSIENT_LOCAL`, depth 1), publish only on `try_arm` success.** The 64 waypoints don't change tick-to-tick — the spline used for `compute_a_nom` is just a smoother evaluation of the same 64 points. Per-tick re-publish would burn ~3 KB/s for no information gain. Latching also lets a late-joining RViz client see the current plan immediately.
- **Persist across `disarm`, overwrite on next `try_arm`.** Selected over "clear on disarm" in brainstorming. Lets the operator compare the plan against what the robot actually executed; also leaves the previous plan visible if the next episode's gate fails (helpful for "is the operator at the wrong home" diagnosis).
- **No per-tick "spline lookahead" overlay.** Out of scope (option D from brainstorming). The 64-waypoint path already covers the "is the plan reasonable" question; the spline window is a debugging aid for timing issues, not a routine display. Can be added as a separate topic later without touching this design.
- **Defensive try/except around the FK loop.** The 64 q-values come from the trained dataset's joint-angle range, so `forwardKinematics` should never fail. The catch exists so that if an unexpected NaN slips through (e.g., a future model produces out-of-bounds angles), the bridge logs once and lets MPPI run rather than crashing the visualization codepath and taking the planner down.

## 2. Non-goals (explicit)

- **Per-tick visualization of the spline lookahead window** (`compute_a_nom`'s `[t_now-dt, t_now+H·dt]` evaluation). Separate concern, separate topic, not needed for this question.
- **Color-by-time gradient or past-vs-future split at `t_now`.** Single-color line is sufficient for the EE-vs-shelf check. RViz's Path display does not support per-pose color natively without switching to `MarkerArray`.
- **Robot-pose ghosts at intermediate waypoints** (brainstorming option B). Deferred.
- **Visualizing the q_gap value or sanity-gate state.** Stays in the existing WARN log line.
- **Real-robot launch wiring.** The rviz config is shared between sim and real launches, so the display works on real once the sim path is validated. No launch file changes needed for hardware.
- **Adding a config knob to disable the publisher independently of `diff_warmstart.enabled`.** YAGNI — if you don't want the topic, use the vanilla bridge config.

## 3. File map

| File | Action | What changes |
|---|---|---|
| `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py` | **Modify** | Cache `q_nom_64` after sampling in `try_arm`; clear in `disarm`; expose via `q_nom_64` read-only property. ~5 LOC. |
| `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py` | **Modify** | Promote `_fk_tcp` from local closure in `_initialize_storm` to instance attribute `self._fk_tcp_world`; declare latched `Path` publisher inside the existing `if diff_warmstart_enabled:` init block; add helper `_publish_diff_warmstart_path()` called once after each successful `try_arm`. ~40 LOC delta. |
| `ros2_ws/src/storm_pick_place_demo/rviz/pick_place.rviz` | **Modify** | Add a `rviz_default_plugins/Path` display targeting `/storm_pick_place/diff_warmstart_path`. Cyan, line width 0.005, "Lines" buffer style. ~15 LOC of YAML. |

No new tests. The visualization is observed manually as part of the existing `diff:=true` sim acceptance run; an automated test would have to spin up RViz to verify what's drawn, which isn't useful. The unit test for `diff_warmstart.py` continues to pass without change (the new property doesn't affect existing behavior).

No launch or config-file changes. The `diff:=true` flag already gates everything; the publisher is created lazily inside the existing diff-warmstart init block.

## 4. Topic + QoS

| Field | Value |
|---|---|
| Topic | `/storm_pick_place/diff_warmstart_path` |
| Type | `nav_msgs/msg/Path` |
| Reliability | `RELIABLE` |
| Durability | `TRANSIENT_LOCAL` |
| History depth | 1 |
| Frame | `base_frame_name` parameter (default `world`) |

The QoS profile mirrors `_pub_static_world_markers` (`storm_mppi_planner_node.py:253`) — same latched-for-late-joiners behavior, same depth.

The `Path.header.stamp` is `self.get_clock().now().to_msg()` at publish time. Each contained `PoseStamped.header` uses the same stamp + frame; this matches RViz's rendering expectations and keeps all 64 poses pinned to a single TF lookup.

## 5. Module interface changes

### 5.1 `diff_warmstart.py`

Add cached field and property:

```python
class DiffWarmstart:
    def __init__(self, cfg: DiffWarmstartConfig):
        # ... existing ...
        self._q_nom_64: np.ndarray | None = None

    @property
    def q_nom_64(self) -> np.ndarray | None:
        """The 64-waypoint joint trajectory (radians) sampled at the last
        successful try_arm. None if not currently armed. Shape (64, 7) float32.
        """
        return self._q_nom_64

    def try_arm(self, q_current: np.ndarray) -> bool:
        # ... existing logic up through _sample_diffusion ...
        self._q_nom_64 = q_nom_64.copy()  # NEW: cache before building spline
        # ... existing _compute_t_total / _build_spline / _armed_tcp_pose ...

    def disarm(self) -> None:
        self._spline = None
        self._t_total = None
        self._q_nom_64 = None  # NEW
        # _armed_tcp_pose intentionally left as-is to match existing behavior
```

The cache is a `.copy()` because `_sample_diffusion` returns a fresh array, but defensive copying makes the property safe against external mutation.

### 5.2 `storm_mppi_planner_node.py`

**Refactor (`_initialize_storm`):** the existing `_fk_tcp` closure built around line 579 becomes an instance attribute so `_tick` can call it:

```python
# In _initialize_storm, replacing the current closure (~line 568-587):
ee_frame_name = str(self.get_parameter("ee_frame_name").value)
tcp_frame_id = self._pin_model.getFrameId(ee_frame_name)
if tcp_frame_id >= self._pin_model.nframes:
    raise RuntimeError(f"frame '{ee_frame_name}' not found in reduced Pinocchio model")
self._tcp_frame_id = tcp_frame_id

def _fk_tcp_world(q7: np.ndarray) -> pin.SE3:
    qfull = pin.neutral(self._pin_model)
    for i in range(7):
        qfull[self._pin_q_idx[i]] = float(q7[i])
    pin.forwardKinematics(self._pin_model, self._pin_data, qfull)
    pin.updateFramePlacements(self._pin_model, self._pin_data)
    return self._pin_data.oMf[tcp_frame_id].copy()

self._fk_tcp_world = _fk_tcp_world
```

`load_model` continues to receive `self._fk_tcp_world` for the goal-override precompute. The rename from `_fk_tcp` to `_fk_tcp_world` makes the base-frame-ness explicit at call sites.

**New imports** (top of file): `nav_msgs.msg.Path` must be aliased because `pathlib.Path` is already imported on line 9.

```python
from nav_msgs.msg import Path as PathMsg
```

`PoseStamped` is already imported on line 15.

**Publisher (`_initialize_storm`, inside the existing `if diff_warmstart_enabled:` block):**

```python
self._pub_diff_warmstart_path = self.create_publisher(
    PathMsg,
    "/storm_pick_place/diff_warmstart_path",
    qos_profile=QoSProfile(
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        reliability=ReliabilityPolicy.RELIABLE,
    ),
)
```

Created only when diff-warmstart is enabled — matches the lazy-import pattern already used for `DiffWarmstart` itself.

**Hook (`_tick`):** the existing `try_arm` call gains a publish on success. Today (around line 666):

```python
if self._armed and not self._diff_warmstart.is_armed:
    self._diff_warmstart.try_arm(self._np_q.astype(np.float32, copy=True))
```

Becomes:

```python
if self._armed and not self._diff_warmstart.is_armed:
    if self._diff_warmstart.try_arm(self._np_q.astype(np.float32, copy=True)):
        self._publish_diff_warmstart_path()
```

`try_arm` already returns a bool; today's code ignores it. The publish call only fires on True (gate passed, plan sampled).

**Helper:**

```python
def _publish_diff_warmstart_path(self) -> None:
    q_nom_64 = self._diff_warmstart.q_nom_64
    if q_nom_64 is None:
        return  # defensive; shouldn't fire if try_arm returned True

    base_frame = str(self.get_parameter("base_frame_name").value)
    stamp = self.get_clock().now().to_msg()

    msg = PathMsg()
    msg.header.stamp = stamp
    msg.header.frame_id = base_frame

    try:
        for k in range(int(q_nom_64.shape[0])):
            M = self._fk_tcp_world(q_nom_64[k])
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = base_frame
            ps.pose = se3_to_pose_msg(M)
            msg.poses.append(ps)
    except Exception as exc:  # noqa: BLE001
        self.get_logger().error(
            f"diff warm-start path publish failed during FK: {exc}", once=True
        )
        return

    self._pub_diff_warmstart_path.publish(msg)
```

`se3_to_pose_msg` is already defined at module scope (line 114). The `once=True` rate-limit on the error log avoids spamming if the failure mode is persistent across episodes.

### 5.3 RViz config

Add to `pick_place.rviz` after the existing MarkerArray displays (around line 180):

```yaml
- Class: rviz_default_plugins/Path
  Enabled: true
  Name: Diff warm-start path
  Topic:
    Depth: 1
    Durability Policy: Transient Local
    Filter size: 10
    History Policy: Keep Last
    Reliability Policy: Reliable
    Value: /storm_pick_place/diff_warmstart_path
  Color: 0; 255; 255    # cyan
  Alpha: 1
  Buffer Length: 1
  Line Style: Lines
  Line Width: 0.005
  Pose Style: None
```

`Pose Style: None` keeps the display as a single line (no per-pose axis triads). Operators who want to inspect waypoint orientation can flip it to `Axes` interactively in RViz.

## 6. Failure modes

| Condition | Behavior |
|---|---|
| `diff_warmstart.enabled=false` | Publisher never created, topic never appears. |
| `try_arm` returns False (gate fail) | No publish call. Last episode's path stays latched in RViz. Existing WARN log unchanged. |
| `disarm` called | No publish, no clear. Path persists in RViz until next successful `try_arm`. `q_nom_64` clears in the module so a stale property read can't return outdated data. |
| FK raises during the 64-waypoint loop | Catch, log ERROR once, skip publish for this episode. Bridge continues, MPPI runs, warm-start works (the FK closure is independent of `compute_a_nom`). |
| RViz client connects after publish | TRANSIENT_LOCAL latching delivers the cached message. Single Path replays cleanly. |
| Two episodes in quick succession | Second `try_arm`'s publish overwrites the latched message. Late-joining RViz sees only the latest. |

## 7. Testing

### 7.1 No new automated tests

The unit test for `diff_warmstart.py` doesn't need updates — the new `q_nom_64` property is incidental to existing assertions. An RViz-rendering test would require a graphical context and verify nothing meaningful that the manual check doesn't already cover.

### 7.2 Sim acceptance (manual, run-on-demand)

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
    task:=shelf_mustard_retreat diff:=true \
    armed:=true with_rviz:=true gz_headless:=true
```

Acceptance criteria:

- On first arm, the bridge logs `"diff warm-start sampled: episode=N, T_total=X.Xs"` (existing) and a new latched `Path` appears in RViz: a cyan curve of 64 nodes from the home-pose TCP through the shelf to the place pose.
- The curve's start coincides (within ~1 cm) with the current TCP location reported by TF.
- The robot's actual motion follows close to the curve. After the run completes (operator disarms), the curve stays visible.
- `ros2 topic echo /storm_pick_place/diff_warmstart_path --once` shows 64 PoseStamped entries, all with `frame_id == "world"`.
- Toggling `diff:=false` reproduces today's behavior: no `diff_warmstart_path` topic exists, no curve in RViz.
- If the robot is started away from the canonical home (e.g., manually move it), the gate WARN fires and the previously latched curve remains visible (no new curve, no clear).

### 7.3 Real-robot

Out of scope for this spec. The rviz config is shared, so the display will work on real-robot launches once `diff_warmstart` is enabled there — that's gated on the broader real-robot diff-MPPI rollout (a separate follow-up).
