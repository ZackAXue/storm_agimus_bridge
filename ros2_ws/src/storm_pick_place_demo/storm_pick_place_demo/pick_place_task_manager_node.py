from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from enum import Enum
from typing import Optional

import numpy as np
import pinocchio as pin
import rclpy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32, Float32MultiArray, String
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformException
from tf2_ros.transform_listener import TransformListener

from .franka_gripper_client import FrankaGripperClient


def _quat_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = float(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1.0e-12:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    x, y, z, w = float(qx), float(qy), float(qz), float(qw)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - s * (yy + zz), s * (xy - wz), s * (xz + wy)],
            [s * (xy + wz), 1.0 - s * (xx + zz), s * (yz - wx)],
            [s * (xz - wy), s * (yz + wx), 1.0 - s * (xx + yy)],
        ],
        dtype=np.float64,
    )


def transform_msg_to_se3(tf) -> pin.SE3:
    R = _quat_to_matrix(tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w)
    t = np.array([tf.translation.x, tf.translation.y, tf.translation.z], dtype=np.float64)
    return pin.SE3(R, t)


def se3_to_pose_msg(M: pin.SE3):
    from geometry_msgs.msg import Pose

    xyzquat = pin.SE3ToXYZQUAT(M)
    msg = Pose()
    msg.position.x = float(xyzquat[0])
    msg.position.y = float(xyzquat[1])
    msg.position.z = float(xyzquat[2])
    msg.orientation.x = float(xyzquat[3])
    msg.orientation.y = float(xyzquat[4])
    msg.orientation.z = float(xyzquat[5])
    msg.orientation.w = float(xyzquat[6])
    return msg


class Phase(str, Enum):
    IDLE = "idle"
    PREGRASP = "pregrasp"
    GRASP = "grasp"
    CLOSE = "close_gripper"
    POSTGRASP_RETREAT = "postgrasp_retreat"
    PREPLACE = "preplace"
    PLACE = "place"
    OPEN = "open_gripper"
    RETREAT = "retreat"
    HOME = "home"
    DONE = "done"


@dataclass
class TaskParams:
    goal_topic: str
    base_frame: str
    ee_frame: str
    pick_frame: str
    pick_xyzquat: np.ndarray
    place_frame: str
    place_xyzquat: np.ndarray
    home_frame: str
    home_xyzquat: np.ndarray
    pregrasp_offset: np.ndarray
    preplace_offset: np.ndarray
    postgrasp_retreat_offset: np.ndarray
    retreat_offset: np.ndarray
    pos_tolerance: float
    rot_tolerance_rad: float
    loose_postgrasp_retreat: bool
    postgrasp_retreat_pos_tolerance: float
    postgrasp_retreat_rot_tolerance_rad: float
    phase_timeout_sec: float
    cycle_mode: str
    loop_forever: bool
    n_cycles: int
    auto_start: bool
    armed: bool
    gripper_open_width: float
    gripper_open_effort: float
    gripper_open_speed: float
    gripper_open_action: str
    gripper_close_width: float
    gripper_close_effort: float
    use_diff_event_poses: bool
    diff_open_end_hold_sec: float
    diff_event_indices_topic: str
    diff_cursor_idx_topic: str
    diff_reference_cursor_idx_topic: str
    run_logging_enabled: bool
    run_log_dir: str
    phase_sequence: list


class PickPlaceTaskManagerNode(Node):
    """Sequences a pick-and-place task by publishing goals and operating the gripper."""

    def __init__(self) -> None:
        super().__init__("pick_place_task_manager")

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._declare_parameters()
        self._params = self._get_params()

        self._arm_id = self._derive_arm_id(self._params.base_frame, self._params.ee_frame)
        self.get_logger().info(f"Using arm_id '{self._arm_id}'.")

        self._gripper = FrankaGripperClient(self, arm_id=self._arm_id)

        self._goal_pub = self.create_publisher(
            PoseStamped,
            self._params.goal_topic,
            qos_profile=QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )
        self._phase_pub = self.create_publisher(
            String,
            "/pick_place/phase",
            qos_profile=QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )

        self._phase: Phase = Phase.IDLE
        self._phase_start_wall: Optional[float] = None
        self._current_goal_M: Optional[pin.SE3] = None
        self._diff_close_idx: Optional[float] = None
        self._diff_open_idx: Optional[float] = None
        self._diff_n_waypoints: Optional[float] = None
        self._diff_cursor_idx: Optional[float] = None
        self._diff_reference_cursor_idx: Optional[float] = None
        self._diff_open_end_reached_wall: Optional[float] = None
        self._diff_close_consumed: bool = False
        self._diff_open_consumed: bool = False
        self._forward_pick_to_place: bool = True
        self._completed_cycles: int = 0
        self._run_log_active: bool = False
        self._run_log_rows: list[dict] = []
        self._run_log_start_wall: Optional[float] = None
        self._run_log_last_wall: Optional[float] = None
        self._run_log_last_pos: Optional[np.ndarray] = None
        self._run_log_path_length: float = 0.0
        self._run_log_index: int = 0

        if self._params.use_diff_event_poses:
            event_qos = QoSProfile(
                depth=1,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                reliability=ReliabilityPolicy.RELIABLE,
            )
            self._sub_diff_event_indices = self.create_subscription(
                Float32MultiArray,
                self._params.diff_event_indices_topic,
                self._diff_event_indices_callback,
                qos_profile=event_qos,
            )
            self._sub_diff_cursor_idx = self.create_subscription(
                Float32,
                self._params.diff_cursor_idx_topic,
                self._diff_cursor_idx_callback,
                qos_profile=QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
            )
            self._sub_diff_reference_cursor_idx = self.create_subscription(
                Float32,
                self._params.diff_reference_cursor_idx_topic,
                self._diff_reference_cursor_idx_callback,
                qos_profile=QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
            )
            self.get_logger().info(
                "Using diffusion gripper event topics: "
                f"indices={self._params.diff_event_indices_topic}, "
                f"cursor={self._params.diff_cursor_idx_topic}, "
                f"reference_cursor={self._params.diff_reference_cursor_idx_topic}"
            )

        # Build phase->next map from the configured phase_sequence.
        seq = self._params.phase_sequence
        self._phase_next: dict = {}
        for i, p in enumerate(seq):
            self._phase_next[p] = seq[i + 1] if i + 1 < len(seq) else None
        self.get_logger().info(
            "phase_sequence: " + " -> ".join(p.value for p in seq)
        )

        self._loop_timer = self.create_timer(0.05, self._tick)
        self.get_logger().info(
            f"PickPlace task manager ready. armed={self._params.armed} auto_start={self._params.auto_start}"
        )

    def _read_bool_param(self, name: str) -> bool:
        v = self.get_parameter(name).value
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "t", "yes", "y", "on")
        return bool(v)

    def _diff_event_indices_callback(self, msg: Float32MultiArray) -> None:
        if len(msg.data) < 2:
            self.get_logger().warn("Ignoring diffusion event indices message with fewer than 2 values.")
            return
        close_idx = float(msg.data[0])
        open_idx = float(msg.data[1])
        n_waypoints = float(msg.data[2]) if len(msg.data) >= 3 else -1.0
        self._diff_close_idx = close_idx if close_idx >= 0.0 else None
        self._diff_open_idx = open_idx if open_idx >= 0.0 else None
        self._diff_n_waypoints = n_waypoints if n_waypoints > 0.0 else None
        self._diff_close_consumed = False
        self._diff_open_consumed = False
        self._diff_open_end_reached_wall = None
        self.get_logger().info(
            f"Updated diffusion gripper event indices: close_idx={self._diff_close_idx}, "
            f"open_idx={self._diff_open_idx}, n_waypoints={self._diff_n_waypoints}"
        )

    def _diff_cursor_idx_callback(self, msg: Float32) -> None:
        self._diff_cursor_idx = float(msg.data)

    def _diff_reference_cursor_idx_callback(self, msg: Float32) -> None:
        self._diff_reference_cursor_idx = float(msg.data)

    @staticmethod
    def _derive_arm_id(base_frame: str, ee_frame: str) -> str:
        for token in ("_hand", "_link"):
            if token in ee_frame:
                return ee_frame.split(token)[0]
        if "_link" in base_frame:
            return base_frame.split("_link")[0]
        raise RuntimeError(
            f"Unable to derive arm_id from base_frame='{base_frame}' ee_frame='{ee_frame}'."
        )

    def _declare_parameters(self) -> None:
        self.declare_parameter(
            "goal_topic",
            "/goal_pose",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="PoseStamped topic used as goal input for the high-level planner.",
            ),
        )
        self.declare_parameter("base_frame", "fer_link0")
        self.declare_parameter("ee_frame", "fer_hand_tcp")

        self.declare_parameter(
            "auto_start",
            False,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_BOOL,
                description="When true, start the task automatically (pregrasp -> ...).",
            ),
        )
        self.declare_parameter(
            "armed",
            False,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_BOOL,
                description="Safety gate. When false, the node publishes goals but does not command the gripper."
            ),
        )

        self.declare_parameter("pick_frame", "fer_link0")
        self.declare_parameter(
            "pick_xyzquat",
            [0.60, -0.30, 0.20, 0.0, 1.0, 0.0, 0.0],
            ParameterDescriptor(description="Pick pose as [x,y,z,qx,qy,qz,qw]."),
        )
        self.declare_parameter("place_frame", "fer_link0")
        self.declare_parameter(
            "place_xyzquat",
            [0.40, 0.30, 0.20, 0.0, 1.0, 0.0, 0.0],
            ParameterDescriptor(description="Place pose as [x,y,z,qx,qy,qz,qw]."),
        )

        self.declare_parameter("home_frame", "fer_link0")
        self.declare_parameter(
            "home_xyzquat",
            [0.30, 0.0, 0.50, 1.0, 0.0, 0.0, 0.0],
            ParameterDescriptor(
                description="Home pose visited between cycles when cycle_mode='home'."
            ),
        )
        self.declare_parameter(
            "cycle_mode",
            "swap",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="'swap' = pingpong pick<->place each cycle; "
                "'home' = always pick same cube and return to home pose between cycles.",
            ),
        )

        self.declare_parameter("pregrasp_offset", [0.0, 0.0, 0.10])
        self.declare_parameter("preplace_offset", [0.0, 0.0, 0.10])
        self.declare_parameter("postgrasp_retreat_offset", [0.0, 0.0, 0.15])
        self.declare_parameter("retreat_offset", [0.0, 0.0, 0.10])

        self.declare_parameter("pos_tolerance", 0.02)
        self.declare_parameter("rot_tolerance_rad", 0.6)
        self.declare_parameter("loose_postgrasp_retreat", False)
        self.declare_parameter("postgrasp_retreat_pos_tolerance", 0.08)
        self.declare_parameter("postgrasp_retreat_rot_tolerance_rad", 3.14)
        self.declare_parameter("phase_timeout_sec", 60.0)
        self.declare_parameter("loop_forever", True)
        self.declare_parameter(
            "n_cycles",
            -1,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_INTEGER,
                description="If > 0, finalize Phase.DONE after this many completed cycles "
                            "(overrides loop_forever). Default -1 preserves loop_forever behavior.",
            ),
        )

        self.declare_parameter("gripper_open_width", 0.039)
        self.declare_parameter("gripper_open_effort", 10.0)
        self.declare_parameter("gripper_open_speed", 0.2)
        self.declare_parameter("gripper_open_action", "command")
        self.declare_parameter("gripper_close_width", 0.01)
        self.declare_parameter("gripper_close_effort", 30.0)
        self.declare_parameter("use_diff_event_poses", True)
        self.declare_parameter("diff_open_end_hold_sec", 0.5)
        self.declare_parameter("diff_event_indices_topic", "/storm_pick_place/diff_gripper_event_indices")
        self.declare_parameter("diff_cursor_idx_topic", "/storm_pick_place/diff_warmstart_cursor_idx")
        self.declare_parameter(
            "diff_reference_cursor_idx_topic",
            "/storm_pick_place/diff_warmstart_reference_cursor_idx",
        )
        self.declare_parameter("run_logging_enabled", False)
        self.declare_parameter("run_log_dir", "/workspace/data/real_robot_runs")

        # Ordered list of phase names that defines the per-cycle FSM. The cycle
        # starts at the first entry and restarts there after the last entry
        # completes. Valid names: pregrasp, grasp, close_gripper, postgrasp_retreat, preplace,
        # place, open_gripper, retreat, home.
        self.declare_parameter(
            "phase_sequence",
            [
                "pregrasp",
                "grasp",
                "close_gripper",
                "postgrasp_retreat",
                "preplace",
                "place",
                "open_gripper",
                "retreat",
            ],
            ParameterDescriptor(
                description="Ordered phase names for the per-cycle FSM.",
            ),
        )

    def _get_params(self) -> TaskParams:
        def b(name: str) -> bool:
            v = self.get_parameter(name).value
            if isinstance(v, bool):
                return v
            if isinstance(v, str):
                return v.strip().lower() in ("1", "true", "t", "yes", "y", "on")
            return bool(v)

        def arr(name: str, n: int) -> np.ndarray:
            v = np.array(self.get_parameter(name).value, dtype=np.float64)
            if v.size != n:
                raise ValueError(f"{name} must have length {n}, got {v.size}")
            return v

        return TaskParams(
            goal_topic=str(self.get_parameter("goal_topic").value),
            base_frame=str(self.get_parameter("base_frame").value),
            ee_frame=str(self.get_parameter("ee_frame").value),
            pick_frame=str(self.get_parameter("pick_frame").value),
            pick_xyzquat=arr("pick_xyzquat", 7),
            place_frame=str(self.get_parameter("place_frame").value),
            place_xyzquat=arr("place_xyzquat", 7),
            home_frame=str(self.get_parameter("home_frame").value),
            home_xyzquat=arr("home_xyzquat", 7),
            pregrasp_offset=arr("pregrasp_offset", 3),
            preplace_offset=arr("preplace_offset", 3),
            postgrasp_retreat_offset=arr("postgrasp_retreat_offset", 3),
            retreat_offset=arr("retreat_offset", 3),
            pos_tolerance=float(self.get_parameter("pos_tolerance").value),
            rot_tolerance_rad=float(self.get_parameter("rot_tolerance_rad").value),
            loose_postgrasp_retreat=b("loose_postgrasp_retreat"),
            postgrasp_retreat_pos_tolerance=float(
                self.get_parameter("postgrasp_retreat_pos_tolerance").value
            ),
            postgrasp_retreat_rot_tolerance_rad=float(
                self.get_parameter("postgrasp_retreat_rot_tolerance_rad").value
            ),
            phase_timeout_sec=float(self.get_parameter("phase_timeout_sec").value),
            cycle_mode=str(self.get_parameter("cycle_mode").value),
            loop_forever=b("loop_forever"),
            n_cycles=int(self.get_parameter("n_cycles").value),
            auto_start=b("auto_start"),
            armed=b("armed"),
            gripper_open_width=float(self.get_parameter("gripper_open_width").value),
            gripper_open_effort=float(self.get_parameter("gripper_open_effort").value),
            gripper_open_speed=float(self.get_parameter("gripper_open_speed").value),
            gripper_open_action=str(self.get_parameter("gripper_open_action").value),
            gripper_close_width=float(self.get_parameter("gripper_close_width").value),
            gripper_close_effort=float(self.get_parameter("gripper_close_effort").value),
            use_diff_event_poses=b("use_diff_event_poses"),
            diff_open_end_hold_sec=float(self.get_parameter("diff_open_end_hold_sec").value),
            diff_event_indices_topic=str(self.get_parameter("diff_event_indices_topic").value),
            diff_cursor_idx_topic=str(self.get_parameter("diff_cursor_idx_topic").value),
            diff_reference_cursor_idx_topic=str(
                self.get_parameter("diff_reference_cursor_idx_topic").value
            ),
            run_logging_enabled=b("run_logging_enabled"),
            run_log_dir=str(self.get_parameter("run_log_dir").value),
            phase_sequence=self._parse_phase_sequence(),
        )

    def _parse_phase_sequence(self) -> list:
        raw = self.get_parameter("phase_sequence").value
        if not raw:
            raise ValueError("phase_sequence must not be empty")
        phases = []
        for s in raw:
            try:
                phases.append(Phase(s))
            except ValueError as exc:
                valid = ", ".join(p.value for p in Phase if p not in (Phase.IDLE, Phase.DONE))
                raise ValueError(
                    f"Invalid phase name '{s}' in phase_sequence. Valid names: {valid}"
                ) from exc
        return phases

    def _tick(self) -> None:
        # Refresh params that users may toggle at runtime.
        self._params.armed = self._read_bool_param("armed")
        self._params.auto_start = self._read_bool_param("auto_start")
        self._params.loop_forever = self._read_bool_param("loop_forever")

        if self._phase == Phase.IDLE:
            if self._params.auto_start:
                self._enter_phase(self._params.phase_sequence[0])
            return

        self._record_run_log_sample()

        if self._phase in (Phase.DONE,):
            return

        if self._phase_start_wall is None:
            self._phase_start_wall = time.time()

        if (time.time() - self._phase_start_wall) > self._params.phase_timeout_sec:
            self.get_logger().error(f"Phase timeout in {self._phase}. Aborting.")
            self._enter_phase(Phase.DONE)
            return

        if self._phase in (Phase.CLOSE, Phase.OPEN):
            # Wait a short time for gripper action to take effect.
            if (time.time() - self._phase_start_wall) > 1.0:
                self._advance_from(self._phase)
            return

        # Publish current phase goal.
        goal_M = self._compute_phase_goal(self._phase)
        if goal_M is None:
            return
        self._current_goal_M = goal_M
        self._publish_goal(goal_M)

        if self._phase in (Phase.PREGRASP, Phase.GRASP) and self._diff_close_event_due():
            self.get_logger().info(
                "Diffusion close event reached: "
                f"cursor_idx={self._diff_cursor_idx:.2f}, close_idx={self._diff_close_idx:.2f}. "
                "Entering close_gripper."
            )
            self._diff_close_consumed = True
            self._enter_phase(Phase.CLOSE)
            return
        if self._diff_open_event_due():
            self.get_logger().info(
                "Diffusion open event reached: "
                f"reference_cursor_idx={self._diff_reference_cursor_idx:.2f}, "
                f"end_idx={float(self._diff_n_waypoints or 1.0) - 1.0:.2f}. "
                "Entering open_gripper."
            )
            self._diff_open_consumed = True
            self._enter_phase(Phase.OPEN)
            return

        # Check convergence.
        ee_M = self._lookup_ee_in_base()
        if ee_M is None:
            return

        pos_err = np.linalg.norm(ee_M.translation - goal_M.translation)
        rot_vec = pin.log3(goal_M.rotation.T @ ee_M.rotation)
        rot_err = float(np.linalg.norm(rot_vec))

        pos_tol, rot_tol = self._phase_tolerances(self._phase)
        if pos_err < pos_tol and rot_err < rot_tol:
            if (
                self._phase == Phase.PLACE
                and self._params.use_diff_event_poses
                and self._diff_n_waypoints is not None
                and not self._diff_open_consumed
            ):
                self.get_logger().info(
                    "PLACE pose reached; waiting for diffusion cursor end before opening gripper.",
                    throttle_duration_sec=1.0,
                )
                return
            self.get_logger().info(
                f"Phase {self._phase.value} reached: pos_err={pos_err:.3f} m, rot_err={rot_err:.3f} rad"
            )
            self._advance_from(self._phase)
        elif self._phase == Phase.GRASP:
            self.get_logger().info(
                f"Waiting for GRASP convergence: pos_err={pos_err:.3f} m "
                f"(tol {self._params.pos_tolerance:.3f}), rot_err={rot_err:.3f} rad "
                f"(tol {self._params.rot_tolerance_rad:.3f})",
                throttle_duration_sec=1.0,
            )

    def _phase_tolerances(self, phase: Phase) -> tuple[float, float]:
        if phase == Phase.POSTGRASP_RETREAT and self._params.loose_postgrasp_retreat:
            return (
                self._params.postgrasp_retreat_pos_tolerance,
                self._params.postgrasp_retreat_rot_tolerance_rad,
            )
        return self._params.pos_tolerance, self._params.rot_tolerance_rad

    def _diff_close_event_due(self) -> bool:
        if not self._params.use_diff_event_poses:
            return False
        if self._diff_close_consumed:
            return False
        if self._diff_close_idx is None or self._diff_cursor_idx is None:
            return False
        return float(self._diff_cursor_idx) >= float(self._diff_close_idx)

    def _diff_open_event_due(self) -> bool:
        if not self._params.use_diff_event_poses:
            return False
        if self._diff_open_consumed:
            return False
        if not self._diff_close_consumed:
            return False
        if self._phase in (Phase.IDLE, Phase.DONE, Phase.CLOSE, Phase.OPEN):
            return False
        if self._diff_reference_cursor_idx is None or self._diff_n_waypoints is None:
            return False
        end_idx = max(0.0, float(self._diff_n_waypoints) - 1.0)
        if float(self._diff_reference_cursor_idx) < end_idx:
            return False
        now = time.time()
        if self._diff_open_end_reached_wall is None:
            self._diff_open_end_reached_wall = now
            self.get_logger().info(
                "Diffusion reference cursor reached final waypoint: "
                f"reference_cursor_idx={self._diff_reference_cursor_idx:.2f}, "
                f"end_idx={end_idx:.2f}. Waiting {self._params.diff_open_end_hold_sec:.2f}s before opening."
            )
            return False
        return (now - self._diff_open_end_reached_wall) >= self._params.diff_open_end_hold_sec

    def _enter_phase(self, phase: Phase) -> None:
        self._phase = phase
        self._phase_start_wall = time.time()
        self.get_logger().info(f"Entering phase: {phase.value}")
        self._phase_pub.publish(String(data=phase.value))

        if phase == Phase.PREGRASP:
            self._start_run_log()
            self._diff_close_consumed = False
            self._diff_open_consumed = False
            self._diff_open_end_reached_wall = None
            # Always start with open gripper.
            if self._params.armed:
                self._command_open_gripper()
        elif phase == Phase.GRASP:
            if self._params.phase_sequence[0] == Phase.GRASP.value:
                self._start_run_log()
                self._diff_close_consumed = False
                self._diff_open_consumed = False
                self._diff_open_end_reached_wall = None
                if self._params.armed:
                    self._command_open_gripper()
        elif phase == Phase.CLOSE:
            self._diff_close_consumed = True
            if self._params.armed:
                self.get_logger().info(
                    f"Commanding gripper close: width={self._params.gripper_close_width:.3f}, "
                    f"effort={self._params.gripper_close_effort:.1f}"
                )
                # In simulation, only GripperCommand is typically available.
                # On hardware, prefer the Franka Grasp action when available.
                res = self._gripper.grasp(
                    width=self._params.gripper_close_width,
                    force=self._params.gripper_close_effort,
                    timeout_sec=0.2,
                )
                if res is None:
                    self.get_logger().info("Grasp action unavailable; falling back to GripperCommand close.")
                    self._gripper.command(
                        position=self._params.gripper_close_width,
                        max_effort=self._params.gripper_close_effort,
                    )
            else:
                self.get_logger().info("Skipping gripper close because armed=false.")
        elif phase == Phase.PLACE:
            self._diff_open_end_reached_wall = None
        elif phase == Phase.OPEN:
            self._finish_run_log()
            if self._params.armed:
                self._command_open_gripper()

    def _command_open_gripper(self) -> None:
        action = self._params.gripper_open_action.strip().lower()
        if action == "move":
            self.get_logger().info(
                f"Commanding gripper open via Move: width={self._params.gripper_open_width:.3f}, "
                f"speed={self._params.gripper_open_speed:.3f}"
            )
            self._gripper.move(
                width=self._params.gripper_open_width,
                speed=self._params.gripper_open_speed,
            )
            return
        if action != "command":
            self.get_logger().warn(
                f"Unknown gripper_open_action={self._params.gripper_open_action!r}; using command."
            )
        self.get_logger().info(
            f"Commanding gripper open via GripperCommand: width={self._params.gripper_open_width:.3f}, "
            f"effort={self._params.gripper_open_effort:.1f}"
        )
        self._gripper.command(
            position=self._params.gripper_open_width,
            max_effort=self._params.gripper_open_effort,
        )

    def _advance_from(self, phase: Phase) -> None:
        # Auto-inserted post-cycle HOME (when cycle_mode='home' but HOME wasn't
        # part of phase_sequence): treat its completion as cycle end.
        if phase == Phase.HOME and Phase.HOME not in self._params.phase_sequence:
            self._handle_cycle_end(via_home=True)
            return

        next_phase = self._phase_next.get(phase)
        if next_phase is not None:
            self._enter_phase(next_phase)
            return

        # End of phase_sequence reached.
        if self._params.cycle_mode == "home" and Phase.HOME not in self._params.phase_sequence:
            self._enter_phase(Phase.HOME)
            return
        self._handle_cycle_end(via_home=False)

    def _handle_cycle_end(self, via_home: bool) -> None:
        self._completed_cycles += 1
        should_continue = (
            self._params.n_cycles > 0 and self._completed_cycles < self._params.n_cycles
        ) or (self._params.n_cycles <= 0 and self._params.loop_forever)
        if not should_continue:
            self._enter_phase(Phase.DONE)
            return

        if self._params.cycle_mode != "home":
            self._forward_pick_to_place = not self._forward_pick_to_place
            direction = "cube1->cube2" if self._forward_pick_to_place else "cube2->cube1"
            self.get_logger().info(
                f"Completed cycle {self._completed_cycles}. Switching direction to {direction}."
            )
        else:
            self.get_logger().info(
                f"Completed cycle {self._completed_cycles}. Restarting phase_sequence."
            )
        self._enter_phase(self._params.phase_sequence[0])

    def _start_run_log(self) -> None:
        if not self._params.run_logging_enabled:
            return
        self._run_log_active = True
        self._run_log_rows = []
        self._run_log_start_wall = time.time()
        self._run_log_last_wall = None
        self._run_log_last_pos = None
        self._run_log_path_length = 0.0
        self._run_log_index += 1
        self.get_logger().info(
            f"Started run log #{self._run_log_index}: dir={self._params.run_log_dir}"
        )
        self._record_run_log_sample()

    def _record_run_log_sample(self) -> None:
        if not self._run_log_active or self._run_log_start_wall is None:
            return
        ee_M = self._lookup_ee_in_base()
        if ee_M is None:
            return

        now = time.time()
        pos = np.asarray(ee_M.translation, dtype=np.float64).reshape(3)
        if self._run_log_last_wall is None or self._run_log_last_pos is None:
            dt = 0.0
            ds = 0.0
            speed = 0.0
        else:
            dt = max(0.0, now - self._run_log_last_wall)
            ds = float(np.linalg.norm(pos - self._run_log_last_pos))
            speed = ds / dt if dt > 1.0e-9 else 0.0
            if math.isfinite(ds):
                self._run_log_path_length += ds

        self._run_log_last_wall = now
        self._run_log_last_pos = pos.copy()
        self._run_log_rows.append(
            {
                "wall_time": now,
                "t": now - self._run_log_start_wall,
                "phase": self._phase.value,
                "x": float(pos[0]),
                "y": float(pos[1]),
                "z": float(pos[2]),
                "dt": float(dt),
                "ds": float(ds),
                "ee_linear_speed": float(speed),
                "path_length": float(self._run_log_path_length),
            }
        )

    def _finish_run_log(self) -> None:
        if not self._run_log_active or self._run_log_start_wall is None:
            return
        self._record_run_log_sample()
        end_wall = time.time()
        duration = end_wall - self._run_log_start_wall
        self._run_log_active = False

        if not self._run_log_rows:
            self.get_logger().warn("Run log had no EE samples; skipping file write.")
            return

        speeds = [float(row["ee_linear_speed"]) for row in self._run_log_rows]
        mean_speed = float(np.mean(speeds)) if speeds else 0.0
        max_speed = float(np.max(speeds)) if speeds else 0.0

        log_dir = Path(os.path.expanduser(self._params.run_log_dir))
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.get_logger().error(f"Failed to create run log dir '{log_dir}': {exc}")
            return

        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(self._run_log_start_wall))
        stem = f"run_{stamp}_{self._run_log_index:03d}"
        csv_path = log_dir / f"{stem}.csv"
        json_path = log_dir / f"{stem}.json"

        fieldnames = [
            "wall_time",
            "t",
            "phase",
            "x",
            "y",
            "z",
            "dt",
            "ds",
            "ee_linear_speed",
            "path_length",
        ]
        try:
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self._run_log_rows)
            with json_path.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "run_index": self._run_log_index,
                        "start_wall_time": self._run_log_start_wall,
                        "end_wall_time": end_wall,
                        "duration_sec_until_open_gripper": float(duration),
                        "traverse_length_m": float(self._run_log_path_length),
                        "mean_ee_linear_speed_mps": mean_speed,
                        "max_ee_linear_speed_mps": max_speed,
                        "num_samples": len(self._run_log_rows),
                        "base_frame": self._params.base_frame,
                        "ee_frame": self._params.ee_frame,
                        "phase_sequence": [p.value for p in self._params.phase_sequence],
                        "csv": str(csv_path),
                    },
                    f,
                    indent=2,
                )
        except OSError as exc:
            self.get_logger().error(f"Failed to write run log '{stem}': {exc}")
            return

        self.get_logger().info(
            f"Saved run log: duration={duration:.3f}s, "
            f"traverse_length={self._run_log_path_length:.3f}m, "
            f"mean_ee_speed={mean_speed:.3f}m/s, csv={csv_path}, summary={json_path}"
        )

    def _compute_phase_goal(self, phase: Phase) -> Optional[pin.SE3]:
        pick_frame, pick_xyzquat, place_frame, place_xyzquat = self._active_pick_place_targets()

        if phase == Phase.PREGRASP:
            return self._lookup_pose_in_base(pick_frame, pick_xyzquat, self._params.pregrasp_offset)
        if phase == Phase.GRASP:
            return self._lookup_pose_in_base(pick_frame, pick_xyzquat, np.zeros(3))
        if phase == Phase.POSTGRASP_RETREAT:
            return self._lookup_pose_in_base(pick_frame, pick_xyzquat, self._params.postgrasp_retreat_offset)
        if phase == Phase.PREPLACE:
            return self._lookup_pose_in_base(place_frame, place_xyzquat, self._params.preplace_offset)
        if phase == Phase.PLACE:
            return self._lookup_pose_in_base(place_frame, place_xyzquat, np.zeros(3))
        if phase == Phase.RETREAT:
            return self._lookup_pose_in_base(place_frame, place_xyzquat, self._params.retreat_offset)
        if phase == Phase.HOME:
            return self._lookup_pose_in_base(
                self._params.home_frame, self._params.home_xyzquat, np.zeros(3)
            )
        return None

    def _active_pick_place_targets(self) -> tuple[str, np.ndarray, str, np.ndarray]:
        if self._forward_pick_to_place:
            return (
                self._params.pick_frame,
                self._params.pick_xyzquat,
                self._params.place_frame,
                self._params.place_xyzquat,
            )
        return (
            self._params.place_frame,
            self._params.place_xyzquat,
            self._params.pick_frame,
            self._params.pick_xyzquat,
        )

    def _lookup_pose_in_base(self, frame: str, xyzquat: np.ndarray, offset: np.ndarray) -> Optional[pin.SE3]:
        # Pose in the requested frame.
        M_local = pin.XYZQUATToSE3(xyzquat)
        M_local.translation = M_local.translation + offset

        if frame == self._params.base_frame:
            return M_local

        try:
            tf = self._tf_buffer.lookup_transform(self._params.base_frame, frame, Time())
        except TransformException as exc:
            self.get_logger().warn(f"TF lookup failed {frame}->{self._params.base_frame}: {exc}")
            return None

        base_T_frame = transform_msg_to_se3(tf.transform)
        return base_T_frame * M_local

    def _lookup_ee_in_base(self) -> Optional[pin.SE3]:
        try:
            tf = self._tf_buffer.lookup_transform(self._params.base_frame, self._params.ee_frame, Time())
        except TransformException as exc:
            self.get_logger().warn(f"TF lookup failed for ee: {exc}")
            return None
        return transform_msg_to_se3(tf.transform)

    def _publish_goal(self, goal_M: pin.SE3) -> None:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._params.base_frame
        msg.pose = se3_to_pose_msg(goal_M)
        self._goal_pub.publish(msg)

def main(args=None) -> None:
    rclpy.init(args=args)
    node = PickPlaceTaskManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
