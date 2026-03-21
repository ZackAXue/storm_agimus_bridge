from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import pinocchio as pin
import rclpy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformException
from tf2_ros.transform_listener import TransformListener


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
    EXTEND = "extend"
    RETRACT = "retract"
    DONE = "done"


@dataclass
class TaskParams:
    goal_topic: str
    base_frame: str
    ee_frame: str
    extend_frame: str
    extend_xyzquat: np.ndarray
    retract_frame: str
    retract_xyzquat: np.ndarray
    pos_tolerance: float
    rot_tolerance_rad: float
    phase_timeout_sec: float
    dwell_sec: float
    loop_forever: bool
    auto_start: bool
    armed: bool


class ReachBackTaskManagerNode(Node):
    """Simple reach-forward / retract-back task manager. No gripper."""

    def __init__(self) -> None:
        super().__init__("reach_back_task_manager")

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._declare_parameters()
        self._params = self._get_params()

        self._goal_pub = self.create_publisher(
            PoseStamped,
            self._params.goal_topic,
            qos_profile=QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )

        self._phase: Phase = Phase.IDLE
        self._phase_start_wall: Optional[float] = None
        self._converged_wall: Optional[float] = None
        self._completed_cycles: int = 0

        self._loop_timer = self.create_timer(0.05, self._tick)
        self.get_logger().info(
            f"ReachBack task manager ready. armed={self._params.armed} auto_start={self._params.auto_start}"
        )

    def _read_bool_param(self, name: str) -> bool:
        v = self.get_parameter(name).value
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "t", "yes", "y", "on")
        return bool(v)

    def _declare_parameters(self) -> None:
        self.declare_parameter(
            "goal_topic", "/goal_pose",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="PoseStamped topic used as goal input for the planner.",
            ),
        )
        self.declare_parameter("base_frame", "fer_link0")
        self.declare_parameter("ee_frame", "fer_hand_tcp")

        self.declare_parameter(
            "auto_start", False,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_BOOL,
                description="When true, start automatically.",
            ),
        )
        self.declare_parameter(
            "armed", False,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_BOOL,
                description="Safety gate. Must be true for the planner to be armed.",
            ),
        )

        self.declare_parameter("extend_frame", "fer_link0")
        self.declare_parameter(
            "extend_xyzquat",
            [0.50, 0.0, 0.40, 1.0, 0.0, 0.0, 0.0],
            ParameterDescriptor(description="Forward/extended pose as [x,y,z,qx,qy,qz,qw]."),
        )
        self.declare_parameter("retract_frame", "fer_link0")
        self.declare_parameter(
            "retract_xyzquat",
            [0.30, 0.0, 0.50, 1.0, 0.0, 0.0, 0.0],
            ParameterDescriptor(description="Retracted pose as [x,y,z,qx,qy,qz,qw]."),
        )

        self.declare_parameter("pos_tolerance", 0.02)
        self.declare_parameter("rot_tolerance_rad", 0.6)
        self.declare_parameter("phase_timeout_sec", 60.0)
        self.declare_parameter("dwell_sec", 1.0,
                               ParameterDescriptor(description="Time to dwell at each pose before switching."))
        self.declare_parameter("loop_forever", True)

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
            extend_frame=str(self.get_parameter("extend_frame").value),
            extend_xyzquat=arr("extend_xyzquat", 7),
            retract_frame=str(self.get_parameter("retract_frame").value),
            retract_xyzquat=arr("retract_xyzquat", 7),
            pos_tolerance=float(self.get_parameter("pos_tolerance").value),
            rot_tolerance_rad=float(self.get_parameter("rot_tolerance_rad").value),
            phase_timeout_sec=float(self.get_parameter("phase_timeout_sec").value),
            dwell_sec=float(self.get_parameter("dwell_sec").value),
            loop_forever=b("loop_forever"),
            auto_start=b("auto_start"),
            armed=b("armed"),
        )

    def _tick(self) -> None:
        self._params.armed = self._read_bool_param("armed")
        self._params.auto_start = self._read_bool_param("auto_start")
        self._params.loop_forever = self._read_bool_param("loop_forever")

        if self._phase == Phase.IDLE:
            if self._params.auto_start:
                self._enter_phase(Phase.EXTEND)
            return

        if self._phase == Phase.DONE:
            return

        if self._phase_start_wall is None:
            self._phase_start_wall = time.time()

        if (time.time() - self._phase_start_wall) > self._params.phase_timeout_sec:
            self.get_logger().error(f"Phase timeout in {self._phase}. Aborting.")
            self._enter_phase(Phase.DONE)
            return

        # Publish current goal.
        goal_M = self._compute_phase_goal(self._phase)
        if goal_M is None:
            return
        self._publish_goal(goal_M)

        # Check convergence.
        ee_M = self._lookup_ee_in_base()
        if ee_M is None:
            return

        pos_err = np.linalg.norm(ee_M.translation - goal_M.translation)
        rot_vec = pin.log3(goal_M.rotation.T @ ee_M.rotation)
        rot_err = float(np.linalg.norm(rot_vec))

        converged = pos_err < self._params.pos_tolerance and rot_err < self._params.rot_tolerance_rad

        if converged:
            if self._converged_wall is None:
                self._converged_wall = time.time()
            elif (time.time() - self._converged_wall) >= self._params.dwell_sec:
                self._converged_wall = None
                self._advance_from(self._phase)
        else:
            self._converged_wall = None

    def _enter_phase(self, phase: Phase) -> None:
        self._phase = phase
        self._phase_start_wall = time.time()
        self._converged_wall = None
        self.get_logger().info(f"Entering phase: {phase.value}")

    def _advance_from(self, phase: Phase) -> None:
        if phase == Phase.EXTEND:
            self._enter_phase(Phase.RETRACT)
        elif phase == Phase.RETRACT:
            self._completed_cycles += 1
            self.get_logger().info(f"Completed cycle {self._completed_cycles}.")
            if self._params.loop_forever:
                self._enter_phase(Phase.EXTEND)
            else:
                self._enter_phase(Phase.DONE)

    def _compute_phase_goal(self, phase: Phase) -> Optional[pin.SE3]:
        if phase == Phase.EXTEND:
            return self._lookup_pose_in_base(self._params.extend_frame, self._params.extend_xyzquat)
        if phase == Phase.RETRACT:
            return self._lookup_pose_in_base(self._params.retract_frame, self._params.retract_xyzquat)
        return None

    def _lookup_pose_in_base(self, frame: str, xyzquat: np.ndarray) -> Optional[pin.SE3]:
        M_local = pin.XYZQUATToSE3(xyzquat)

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
    node = ReachBackTaskManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
