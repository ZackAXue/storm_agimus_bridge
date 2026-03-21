# Real Robot Troubleshooting Guide

## Issue 1: `communication_constraints_violation` (CRITICAL)

**Symptom:** Robot crashes immediately after controllers activate:
```
libfranka: Move command aborted: motion aborted by reflex! ["communication_constraints_violation"]
```

**Root cause:** USB Ethernet adapter connecting to the Franka. USB adds 0.5–2ms jitter, exceeding libfranka's 1ms real-time deadline at 1kHz.

**Diagnosis:**
```bash
cat /proc/net/route                # find interface for 172.16.0.x subnet
# Interface name starting with "enx" = USB adapter

# Confirm USB driver:
ls /sys/class/net/<interface>/device/driver/module/drivers/
# "usb:cdc_ncm" = USB adapter (BAD)
# "pci:e1000e" or "pci:igc" = native PCIe (GOOD)
```

**Fix:** Use a **native PCIe/onboard Ethernet port** — not USB, not Wi-Fi, no switches. Direct cable to robot.

**Will this recur after container restart?** YES, if you still use a USB Ethernet adapter. This is a hardware issue. Use a native Ethernet port permanently.

---

## Issue 2: Franka Gripper Node Crash (Robotiq gripper)

**Symptom:**
```
[franka_gripper_node] [FATAL]: libfranka: Connection to FCI refused.
```

**Root cause:** Default launch loads the Franka Hand gripper node, but a Robotiq gripper is attached.

**Fix:** Add `load_gripper:=false`:
```bash
ros2 launch storm_pick_place_demo pick_place_real.launch.py \
  robot_ip:=172.16.0.2 arm_id:=fer enable_motion:=true \
  with_rviz:=true load_gripper:=false
```

**Will this recur after container restart?** YES — `load_gripper` defaults to `true`. Always pass `load_gripper:=false` when using Robotiq.

---

## Issue 3: ROS 2 Daemon Stale — Controller Activation Fails

**Symptom:** `ros2 control switch_controllers` fails with:
```
xmlrpc.client.Fault: <Fault 1: "<class 'RuntimeError'>:!rclpy.ok()">
```
Controllers stay `inactive` even though they loaded successfully.

**Root cause:** ROS 2 daemon cache is stale/corrupted, common in Docker containers.

**Fix:** Restart daemon before launching:
```bash
ros2 daemon stop && ros2 daemon start
```
If controllers are still inactive after launch, activate manually from a second terminal:
```bash
ros2 control switch_controllers --activate linear_feedback_controller joint_state_estimator
```

**Will this recur after container restart?** LIKELY — the daemon often starts in a bad state in Docker. Always restart it before launching.

---

## Issue 4: Stale URDF — `IgnitionSystem` Plugin Error

**Symptom:**
```
The published robot description file (urdf) seems not to be genuine...
franka_ign_ros2_control/IgnitionSystem... does not exist
```

**Root cause:** Previous Gazebo/sim session left stale ROS state. Controller manager picks up old URDF with Gazebo plugin.

**Fix:** Kill all ROS processes before relaunching:
```bash
pkill -f ros2_control_node; pkill -f storm_mppi; pkill -f robot_state_publisher
sleep 2
```

**Will this recur after container restart?** NO — container restart cleans all processes. This only happens when relaunching within the same session.

---

## Clean Launch Procedure

Run this every time before launching the real robot:

```bash
# 1. Clean up (skip if fresh container)
pkill -f ros2_control_node; pkill -f storm_mppi; pkill -f robot_state_publisher 2>/dev/null
sleep 2

# 2. Restart ROS 2 daemon (ALWAYS do this)
source /opt/ros/humble/setup.bash
ros2 daemon stop && ros2 daemon start

# 3. Source workspace and launch
source /workspace/ros2_ws/install/setup.bash
ros2 launch storm_pick_place_demo pick_place_real.launch.py \
  robot_ip:=172.16.0.2 arm_id:=fer \
  enable_motion:=true with_rviz:=true load_gripper:=false

# 4. If controllers don't activate automatically, run in a second terminal:
source /opt/ros/humble/setup.bash && source /workspace/ros2_ws/install/setup.bash
ros2 control list_controllers              # check status
ros2 control switch_controllers --activate linear_feedback_controller joint_state_estimator
```

## Issue 5: Stale Controllers — "Controller already loaded" on Relaunch

**Symptom:**
```
[spawner] Controller already loaded, skipping load_controller
[spawner] [ERROR] Failed to configure controller
```

**Root cause:** Previous launch's controller_manager or Gazebo process is still running. The new launch tries to load controllers that already exist.

**Fix:** Kill ALL ROS/Gazebo processes before relaunching:
```bash
pkill -f "ign gazebo"; pkill -f ros2_control_node; pkill -f storm_mppi
pkill -f robot_state_publisher; pkill -f controller_manager; pkill -f parameter_bridge
sleep 2
ros2 daemon stop && ros2 daemon start
```

**Will this recur after container restart?** NO — fresh container has no leftover processes. Only happens when relaunching within the same session.

---

## Issue 6: Simulation Frozen — RViz Shows Only Base Link

**Symptom:** After launching the simulation, RViz only displays the robot base link. The full URDF model does not load, and the robot arm links are missing.

**Root cause:** The Gazebo-to-ROS `/clock` bridge (`parameter_bridge`) is in a zombie state. With `use_sim_time:=true`, all ROS nodes (including `joint_state_publisher`) wait for `/clock`. When the bridge doesn't forward clock messages, the chain breaks:
- `/clock` not published → `joint_state_publisher` frozen → `/joint_states` empty → `robot_state_publisher` has no joint data → RViz only shows the base link (the only link that doesn't need joint data).

**Diagnosis:**
```bash
# Check if /clock is actually delivering messages (not just registered)
ros2 topic hz /clock --window 3
# If no output after 5 seconds → clock bridge is broken

# Verify Gazebo itself is running fine
ign topic -e -t /world/empty/stats -n 1
# Should show sim_time advancing and real_time_factor > 0

# Check /franka/joint_states (from controller_manager, bypasses clock issue)
ros2 topic hz /franka/joint_states --window 3
# If this shows ~1kHz → Gazebo + controllers are fine, only the bridge is broken
```

**Fix:** Force-kill ALL processes (use `-9` to avoid zombies) and relaunch from scratch:
```bash
pkill -9 -f "ign gazebo"; pkill -9 -f parameter_bridge; pkill -9 -f ros2_control
pkill -9 -f storm_mppi; pkill -9 -f robot_state_pub; pkill -9 -f rviz
pkill -9 -f joint_state
sleep 3
ros2 daemon stop && ros2 daemon start
```
Then relaunch the simulation. Restarting just the bridge alone does NOT work — the new bridge process won't connect to the existing Gazebo's Ignition transport domain.

**Common trigger:** Switching between real robot and simulation launches without fully killing all processes. The real robot launch uses `FrankaHardwareInterface` and the simulation uses `IgnitionSystem` — they share the same ROS topic names but different backends, so leftover processes from one mode corrupt the other.

**Will this recur after container restart?** NO — fresh container has no zombie processes.

---

## Clean Launch Procedure (Simulation)

```bash
# 1. Clean up (skip if fresh container) — use -9 to avoid zombies
pkill -9 -f "ign gazebo"; pkill -9 -f ros2_control_node; pkill -9 -f storm_mppi
pkill -9 -f robot_state_publisher; pkill -9 -f controller_manager; pkill -9 -f parameter_bridge
pkill -9 -f rviz; pkill -9 -f joint_state
sleep 3

# 2. Restart ROS 2 daemon
source /opt/ros/humble/setup.bash
ros2 daemon stop && ros2 daemon start

# 3. Launch simulation
source /workspace/ros2_ws/install/setup.bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true
```

---

## Summary: What Happens After Container Restart?

| Issue | Recurs? | Action Needed |
|-------|---------|---------------|
| USB Ethernet jitter | **YES** | Use native PCIe Ethernet (hardware fix) |
| Gripper crash | **YES** | Always pass `load_gripper:=false` |
| Stale daemon | **LIKELY** | Always run `ros2 daemon stop && ros2 daemon start` |
| Stale URDF/controllers | **NO** | Fresh container = clean state |
| Sim frozen (clock bridge) | **NO** | Always `pkill -9` before switching real↔sim |
