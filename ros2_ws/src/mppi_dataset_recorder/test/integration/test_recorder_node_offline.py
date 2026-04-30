"""Offline integration test: drives the recorder node with scripted ROS topics
inside a pytest process. No Isaac Sim, no GPU."""
import os
import time
import threading
from pathlib import Path

import h5py
import numpy as np
import pytest

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
from linear_feedback_controller_msgs.msg import Control, Sensor
from std_msgs.msg import Float64MultiArray, MultiArrayDimension

from mppi_dataset_recorder.recorder_node import RecorderNode


JOINT_NAMES = [f"fer_joint{i}" for i in range(1, 8)]


class FakeUpstream(Node):
    def __init__(self):
        super().__init__("fake_upstream")
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_phase  = self.create_publisher(String, "/pick_place/phase", qos)
        self.pub_goal   = self.create_publisher(PoseStamped, "/goal_pose", qos)
        self.pub_js     = self.create_publisher(JointState, "/joint_states", qos)
        self.pub_ctrl   = self.create_publisher(Control, "/storm_mppi_planner/control", qos)

    def emit_phase(self, p: str):
        self.pub_phase.publish(String(data=p))

    def emit_goal(self, xy):
        m = PoseStamped()
        m.header.frame_id = "fer_link0"
        m.pose.position.x = float(xy[0])
        m.pose.position.y = float(xy[1])
        m.pose.position.z = 0.20
        m.pose.orientation.w = 1.0
        self.pub_goal.publish(m)

    def emit_joint_states(self, q):
        m = JointState()
        m.name = JOINT_NAMES
        m.position = list(q)
        m.velocity = [0.0] * 7
        self.pub_js.publish(m)

    def emit_control(self, q_cmd):
        c = Control()
        c.header.stamp = self.get_clock().now().to_msg()
        s = Sensor()
        s.joint_state.name = JOINT_NAMES
        s.joint_state.position = list(q_cmd)
        s.joint_state.velocity = [0.0] * 7
        s.joint_state.effort = [0.0] * 7
        c.initial_state = s
        ff = Float64MultiArray()
        ff.layout.dim = [MultiArrayDimension(label="joint", size=7, stride=7)]
        ff.data = [0.5] * 7
        c.feedforward = ff
        # feedback_gain not used by recorder; minimal init
        c.feedback_gain = Float64MultiArray()
        self.pub_ctrl.publish(c)


def spin_in_background(executor, stop_event):
    while rclpy.ok() and not stop_event.is_set():
        executor.spin_once(timeout_sec=0.05)


def test_recorder_writes_one_a2b_episode(tmp_path):
    rclpy.init()
    try:
        rec = RecorderNode(
            output_dir=str(tmp_path),
            A_xy=[0.40, -0.30],
            B_xy=[0.40,  0.30],
            min_ticks=10,
        )
        fake = FakeUpstream()

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(rec)
        executor.add_node(fake)

        stop = threading.Event()
        t = threading.Thread(target=spin_in_background, args=(executor, stop), daemon=True)
        t.start()

        # Script: PREGRASP near A -> 30 control msgs -> RETREAT -> DONE
        time.sleep(0.2)
        fake.emit_phase("idle")
        time.sleep(0.05)
        fake.emit_goal([0.40, -0.29])  # near A -> A2B
        fake.emit_phase("pregrasp")
        for i in range(30):
            fake.emit_joint_states([0.01 * i] * 7)
            fake.emit_control([0.011 * i] * 7)
            time.sleep(0.02)
        fake.emit_phase("retreat")
        time.sleep(0.05)
        fake.emit_phase("done")
        time.sleep(0.5)  # let writer thread flush

        stop.set()
        t.join(timeout=2.0)
        executor.shutdown()
        rec.destroy_node()
        fake.destroy_node()
    finally:
        rclpy.shutdown()

    files = sorted(tmp_path.glob("ep_*.h5"))
    assert len(files) == 1, f"expected 1 episode file, got {files}"
    with h5py.File(files[0], "r") as f:
        assert f.attrs["success"] == np.True_
        d = f.attrs["direction"]
        assert (d.decode() if isinstance(d, bytes) else d) == "A2B"
        assert f.attrs["n_ticks"] >= 10
        assert f["q_cmd"].shape[1] == 7
