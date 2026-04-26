# COSMIK-MPPI Architecture Notes

Notes from discussion on 2026-03-23 covering system architecture, integration points, and design decisions.

## Table of Contents

- [System Overview](#system-overview)
- [MPPI and Gripper Control](#mppi-and-gripper-control)
- [Obstacle / Collision Avoidance](#obstacle--collision-avoidance)
- [COSMIK Integration](#cosmik-integration)
- [Camera-to-Robot Calibration](#camera-to-robot-calibration)
- [Replacing the Gripper (Robotiq)](#replacing-the-gripper-robotiq)
- [Key Concepts](#key-concepts)
- [Reach-Back Demo](#reach-back-demo)

---

## System Overview

```
goal_pose (PoseStamped)
    → STORM MPPI planner (GPU, ~50 Hz)
        → Control (feedforward torques + gain matrices)
            → Linear Feedback Controller (ros2_control, 1 kHz)
                → Franka hardware
```

STORM MPPI only controls the **7 arm joints**. The gripper is controlled separately by the task manager.

---

## MPPI and Gripper Control

MPPI has no knowledge of the gripper. The `pick_place_task_manager_node` orchestrates the full pick-and-place via a state machine:

```
IDLE → PREGRASP → GRASP → CLOSE → LIFT → PREPLACE → PLACE → OPEN → RETREAT → loop
       arm        arm      grip    arm    arm         arm     grip    arm
```

- **Arm phases**: Task manager publishes a `PoseStamped` on `/goal_pose`. MPPI moves the arm. Task manager checks convergence by looking up the end-effector pose via TF and comparing position/rotation error against tolerances (`pos_tolerance: 0.02m`, `rot_tolerance_rad: 0.6`).
- **Gripper phases**: Task manager calls `FrankaGripperClient` directly (action client for `GripperCommand` / `Grasp`), waits ~1s, then advances.

MPPI is effectively a "go to pose" service from the task manager's perspective.

---

## Obstacle / Collision Avoidance

Obstacles are defined at two layers that get merged together:

### Layer 1: Static World (STORM YAML)

File: `storm/content/configs/gym/collision_table.yml`

```yaml
world_model:
  coll_objs:
    sphere:
      sphere1:
        radius: 0.001
        position: [10.2, -0.0, 0.4]       # far away, effectively disabled
    cube:
      table:
        dims: [2.0, 2.0, 0.2]             # 2m x 2m x 20cm slab
        pose: [0.0, 0.0, -0.1, 0, 0, 0, 1.0]  # below robot base
```

Loaded once at startup. "Cube" means a rectangular box primitive (not necessarily equal sides).

### Layer 2: Dynamic Objects (ROS MarkerArray)

The `object_manager_node` publishes `MarkerArray` on `/storm_pick_place/objects_markers` at 10 Hz:

- **Pick object**: orange cube (4x4x4 cm)
- **Place target**: green cube (6x6x2 cm)
- **Barrier** (optional): tall blue cube between pick and place

Configured in: `storm_pick_place_demo/config/object_manager_params.yaml`

### How They Merge

`storm_mppi_planner_node._merge_markers_into_world()` takes the base YAML world and adds every incoming `Marker.SPHERE` or `Marker.CUBE` as a STORM collision object. Namespaces in `ignore_collision_namespaces` are skipped.

The same `MarkerArray` is also visualized in RViz automatically.

### Robot Self-Collision

The robot's own collision geometry is defined as spheres attached to URDF links in:
- `storm/content/configs/robot/franka.yml`
- `storm/content/configs/robot/franka_real_robot.yml`

These approximate each link (including `panda_hand`, `panda_leftfinger`, `panda_rightfinger`) with spheres. MPPI checks these against world obstacles during GPU rollouts.

---

## COSMIK Integration

COSMIK runs on a separate computer on the same ROS 2 network (DDS multicast). No code changes are needed for integration.

### Data Flow

```
COSMIK (other computer)
    ├── MarkerArray ──→ /storm_pick_place/objects_markers
    │                         → storm_mppi_planner merges into collision world
    │
    ├── Detection2DArray ──→ /happypose/detections
    │                         → happypose_to_tf_node converts to TF frames
    │
    └── PoseStamped ──→ /goal_pose
                          → MPPI plans collision-free trajectory
```

### Entry Points

| Topic | Message Type | Purpose |
|-------|-------------|---------|
| `/storm_pick_place/objects_markers` | `MarkerArray` | Obstacles/humans for collision avoidance |
| `/goal_pose` | `PoseStamped` | Dynamic goal poses |
| `/happypose/detections` | `Detection2DArray` | Vision detections converted to TF |
| TF tree | transforms | Any frame broadcast by COSMIK is visible |

The `object_manager_node` currently publishes static markers from config, but can be replaced or supplemented by COSMIK's live data on the same topic.

---

## Camera-to-Robot Calibration

### Current Setup (camera on robot wrist)

A pre-calibrated transform is stored at:
`franka_description/end_effectors/ati_mini45_with_camera/fer/calibrated_params.yaml`

TF chain: `fer_link0 → (FK) → fer_ati_mini45_with_camera → (calibrated offset) → camera frames`

Since the camera moves with the arm, forward kinematics + fixed offset gives the full transform at all times.

### External Camera (COSMIK on separate computer, no camera on robot)

For an external camera, you need to establish a `fer_link0 → cosmik_camera` transform. Options:

1. **AprilTag on/near robot base**: Place a tag at a known offset from `fer_link0`. COSMIK detects it and computes the transform. The repo has `apriltag_tf_to_world_pose.py` for this pattern.
2. **Manual measurement**: Measure camera position/orientation relative to robot base.
3. **Publish from COSMIK side**: COSMIK broadcasts the static TF after its own calibration.

The `happypose_to_tf_node` does: `wMo = wMc * cMo` (world = world-to-camera * camera-to-object), where `wMc` is looked up from TF at runtime.

---

## Replacing the Gripper (Robotiq)

### Scope: Medium — ~5-6 files to create or modify

The arm control pipeline (STORM → LFC → Franka hardware) stays untouched since it only controls 7 arm joints.

### What Changes

| Area | Files | Change |
|------|-------|--------|
| URDF/xacro | `franka_description/end_effectors/` | New Robotiq xacro, update `franka_robot.xacro` |
| Gripper launch | New launch file | Robotiq driver node instead of `franka_gripper_node` |
| Gripper client | New `RobotiqGripperClient` | Different action interface (standard `GripperCommand` works) |
| Task manager | `pick_place_task_manager_node.py` | Swap client class |
| Config | `pick_place_task_manager_params.yaml` | Update width/force ranges (Robotiq: 0–0.085m) |
| STORM collision | `storm/configs/robot/franka.yml` | Replace hand/finger spheres with Robotiq geometry |

### What Stays the Same

- STORM MPPI planner
- Linear feedback controller
- `storm_agimus_bridge`
- Launch file structure (use existing `load_gripper:=false`)
- Reach-back demo (no gripper)

The `load_gripper` parameter description already says: *"Set to false when using a different gripper (e.g. Robotiq)."*

### Collision Geometry

STORM approximates the gripper as collision spheres in the robot config YAML. You need to replace the `panda_hand`/`panda_leftfinger`/`panda_rightfinger` sphere definitions with spheres that approximate the Robotiq shape. Slightly oversized spheres are safer (conservative avoidance).

---

## Key Concepts

### TF (Transform)

ROS 2's coordinate frame tree. Tells you the position/orientation of any frame relative to any other.

```
fer_link0 (base)
  → fer_link1 → ... → fer_link7 → fer_hand → fer_hand_tcp
  → pp_pick_object
  → pp_place_target
```

`robot_state_publisher` reads joint states + URDF to compute all link frames automatically. Any node can look up any transform:

```python
tf = tf_buffer.lookup_transform("fer_link0", "fer_hand_tcp", Time())
```

### STORM Collision Primitives

- **Sphere**: `{radius, position: [x,y,z]}` — used for robot self-collision and simple obstacles
- **Cube**: `{dims: [x,y,z], pose: [x,y,z,qx,qy,qz,qw]}` — used for tables, boxes, objects

---

## Reach-Back Demo

A simplified demo that extends the arm forward and retracts back in a loop. No gripper, no object tracking (though object_manager is still launched because STORM requires markers to initialize).

```bash
ros2 launch storm_pick_place_demo reach_back_real.launch.py \
  robot_ip:=172.16.0.2 arm_id:=fer enable_motion:=true with_rviz:=true
```

Config: `storm_pick_place_demo/config/reach_back_task_manager_params.yaml`

Two phases: `EXTEND` (forward pose) → `RETRACT` (back pose) → loop. Dwells at each pose for `dwell_sec` (default 1s) before switching.
