# Diff-MPPI RViz Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish the diffusion warm-start's 64-waypoint plan as a latched `nav_msgs/Path` of TCP poses, visible as a cyan curve in RViz when `diff:=true`.

**Architecture:** Bridge node owns the publisher and the FK loop (Pinocchio is already loaded there). `DiffWarmstart` exposes the raw 64-waypoint joint trajectory via a new property; the bridge runs FK on each waypoint and publishes once per successful `try_arm`. Latched `TRANSIENT_LOCAL` QoS so a late-joining RViz still sees the current plan; persists across disarm and gate-fail, overwritten only on the next successful arm.

**Tech Stack:** ROS 2 Humble (rclpy), Pinocchio (FK), `nav_msgs/Path`, RViz2.

**Spec:** [`docs/superpowers/specs/2026-05-04-diff-mppi-rviz-path-design.md`](../specs/2026-05-04-diff-mppi-rviz-path-design.md)

**Testing posture:** No automated tests. User validates manually in sim. Skip TDD ritual.

---

### Task 1: Expose `q_nom_64` from `DiffWarmstart`

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`

- [ ] **Step 1: Add the cache field in `__init__`**

In `DiffWarmstart.__init__` (around line 220, just before `self._device = cfg.device`), add:

```python
        self._q_nom_64: np.ndarray | None = None
```

- [ ] **Step 2: Cache the trajectory in `try_arm`**

In `try_arm` (around line 287, immediately after the `q_nom_64 = _sample_diffusion(...)` block and before the `self._t_total = _compute_t_total(...)` line), add:

```python
        self._q_nom_64 = q_nom_64.copy()
```

- [ ] **Step 3: Clear in `disarm`**

Replace the existing `disarm` method (currently `_spline = None; _t_total = None`) with:

```python
    def disarm(self) -> None:
        self._spline = None
        self._t_total = None
        self._q_nom_64 = None
```

(Do not clear `_armed_tcp_pose` — that matches the existing pre-change behavior and is used by the goal-override path.)

- [ ] **Step 4: Add the property**

Add this property right after the existing `t_total` property (around line 228):

```python
    @property
    def q_nom_64(self) -> np.ndarray | None:
        """The 64-waypoint joint trajectory (radians) sampled at the last
        successful try_arm. None if not currently armed. Shape (64, 7) float32.
        """
        return self._q_nom_64
```

- [ ] **Step 5: Commit**

```bash
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py
git commit -m "diff_warmstart: cache q_nom_64 for visualization access"
```

---

### Task 2: Promote `_fk_tcp` to instance attribute in bridge node

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py:568-587`

The current code (around line 568-587 of `_initialize_storm`) defines `_fk_tcp` as a local closure used only for `load_model(fk_tcp=...)`. We need it accessible from `_tick` for path publishing.

- [ ] **Step 1: Replace the closure block with an instance-attribute version**

Find the block starting at the comment `# FK closure: q7 -> base-frame TCP pose ...` and ending at `self._diff_warmstart.load_model(fk_tcp=_fk_tcp)`. Replace the whole block with:

```python
            # FK closure: q7 -> base-frame TCP pose (pin.SE3) using the bridge's
            # already-built reduced ROS Pinocchio model. Used by the goal-override
            # path and by the per-episode warm-start path publisher.
            ee_frame_name = str(self.get_parameter("ee_frame_name").value)
            tcp_frame_id = self._pin_model.getFrameId(ee_frame_name)
            if tcp_frame_id >= self._pin_model.nframes:
                raise RuntimeError(f"frame '{ee_frame_name}' not found in reduced Pinocchio model")
            pin_q_idx_local = list(self._pin_q_idx)
            pin_model_local = self._pin_model
            pin_data_local = self._pin_data

            def _fk_tcp_world(q7: np.ndarray) -> pin.SE3:
                qfull = pin.neutral(pin_model_local)
                for i in range(7):
                    qfull[pin_q_idx_local[i]] = float(q7[i])
                pin.forwardKinematics(pin_model_local, pin_data_local, qfull)
                pin.updateFramePlacements(pin_model_local, pin_data_local)
                return pin_data_local.oMf[tcp_frame_id].copy()

            self._fk_tcp_world = _fk_tcp_world
            self._diff_warmstart.load_model(fk_tcp=self._fk_tcp_world)
            self.get_logger().info("diff_warmstart enabled.")
```

The change vs. today is just the rename `_fk_tcp` → `_fk_tcp_world` and storing it on `self`. The closure body and `load_model(fk_tcp=...)` call are unchanged in behavior.

- [ ] **Step 2: Build to verify the refactor still compiles and runs**

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_agimus_bridge
```

Expected: build succeeds, no errors.

- [ ] **Step 3: Commit**

```bash
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py
git commit -m "storm_agimus_bridge: promote diff-warmstart FK closure to instance attr"
```

---

### Task 3: Add the path publisher and per-arm publish hook

**Files:**
- Modify: `ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py`

- [ ] **Step 1: Add the `nav_msgs.msg.Path` import (aliased)**

Find line 25 (`from visualization_msgs.msg import Marker, MarkerArray`). Add immediately after it:

```python
from nav_msgs.msg import Path as PathMsg
```

`pathlib.Path` is already imported on line 9 — the alias avoids the name collision.

- [ ] **Step 2: Declare the publisher inside the diff-warmstart init block**

Inside `_initialize_storm`, in the existing `if diff_warmstart_enabled:` block, immediately after `self._diff_warmstart = DiffWarmstart(dw_cfg)` and before the `# FK closure` block (so it gets created before the first possible `try_arm` call), add:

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

`QoSProfile`, `DurabilityPolicy`, `ReliabilityPolicy` are already imported on line 20.

- [ ] **Step 3: Add the helper method**

Add this method to the node class. Place it next to the other `_publish_*` methods — search for `def _publish_disarmed_control` (around line 699) and insert this method immediately above it:

```python
    def _publish_diff_warmstart_path(self) -> None:
        q_nom_64 = self._diff_warmstart.q_nom_64
        if q_nom_64 is None:
            return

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
                f"diff warm-start path publish failed during FK: {exc}"
            )
            return

        self._pub_diff_warmstart_path.publish(msg)
```

`PoseStamped` is already imported on line 15. `se3_to_pose_msg` is defined at module scope on line 114.

- [ ] **Step 4: Hook the publish into the `try_arm` call site**

Find the existing `_tick` block (around line 666):

```python
        if self._diff_warmstart is not None:
            if self._armed and not self._diff_warmstart.is_armed:
                self._diff_warmstart.try_arm(self._np_q.astype(np.float32, copy=True))
```

Replace the inner `try_arm` call line with:

```python
            if self._armed and not self._diff_warmstart.is_armed:
                if self._diff_warmstart.try_arm(self._np_q.astype(np.float32, copy=True)):
                    self._publish_diff_warmstart_path()
```

The publish only fires when `try_arm` returns True (gate passed, plan sampled). On gate failure or disarm, no publish — last latched message stays in RViz.

- [ ] **Step 5: Build**

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_agimus_bridge
```

Expected: build succeeds.

- [ ] **Step 6: Commit**

```bash
git add ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py
git commit -m "storm_agimus_bridge: publish diff-warmstart 64-waypoint plan as nav_msgs/Path"
```

---

### Task 4: Add the RViz Path display

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/rviz/pick_place.rviz:183-184`

- [ ] **Step 1: Insert the Path display in the RViz config**

Find the existing `Collision Capsules` MarkerArray block (lines 174-183, ending with `      Value: true`). Immediately after that block and before the line `  Enabled: true` (line 184, two-space indent — this closes the Displays list), insert:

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
      Color: 0; 255; 255
      Alpha: 1
      Buffer Length: 1
      Line Style: Lines
      Line Width: 0.005
      Pose Style: None
      Value: true
```

Match the four-space indent of the surrounding `- Class:` entries.

- [ ] **Step 2: Sanity-check the YAML parses**

```bash
python3 -c "import yaml; yaml.safe_load(open('/workspace/ros2_ws/src/storm_pick_place_demo/rviz/pick_place.rviz'))" && echo OK
```

Expected: `OK` printed.

- [ ] **Step 3: Build the package so the symlinked rviz file is in install/share**

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select storm_pick_place_demo
```

Expected: build succeeds.

- [ ] **Step 4: Commit**

```bash
git add ros2_ws/src/storm_pick_place_demo/rviz/pick_place.rviz
git commit -m "storm_pick_place_demo: add RViz Path display for diff-warmstart plan"
```

---

### Task 5: Hand off to user for sim acceptance

- [ ] **Step 1: Surface the launch command for the user**

Print this for the user to run in their own shell:

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
    task:=shelf_mustard_retreat diff:=true \
    armed:=true with_rviz:=true gz_headless:=true
```

What to look for: on first arm, a cyan curve of 64 nodes appears in RViz tracing the diffusion plan from the home-pose TCP through the shelf to the place pose. The "Diff warm-start path" display in the left panel can be toggled or re-styled (e.g., switch `Pose Style` to `Axes` to inspect per-waypoint orientation).

- [ ] **Step 2: Wait for user feedback before any follow-up changes.**
