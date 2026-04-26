#!/usr/bin/env python3
"""Interactive goal sender for COSMIK-MPPI demo.

Usage:
  # Terminal 1: launch simulation
  ros2 launch /workspace/ycheng/demo_launch.launch.py

  # Terminal 2: run this script
  python3 /workspace/ycheng/demo_goal_sender.py

Commands:
  x y z          - Send goal position (e.g. "0.5 0.2 0.4")
  obs x y z      - Add obstacle at position (e.g. "obs 0.4 0.0 0.4")
  clear          - Remove all dynamic obstacles
  stop           - Stop sending goal (robot holds position)
  quit           - Exit

Preset positions:
  1 - Front center  [0.4, 0.0, 0.4]
  2 - Left high     [0.4, 0.3, 0.5]
  3 - Right high    [0.4, -0.3, 0.5]
  4 - Front low     [0.5, 0.0, 0.25]
  5 - Far front     [0.6, 0.0, 0.4]
"""

import sys
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker, MarkerArray

PRESETS = {
    "1": ([0.4, 0.0, 0.4], "front center"),
    "2": ([0.4, 0.3, 0.5], "left high"),
    "3": ([0.4, -0.3, 0.5], "right high"),
    "4": ([0.5, 0.0, 0.25], "front low"),
    "5": ([0.6, 0.0, 0.4], "far front"),
}

FRAME_ID = "fer_link0"


class DemoGoalSender(Node):
    def __init__(self):
        super().__init__("demo_goal_sender")
        self._goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 10)
        marker_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._marker_pub = self.create_publisher(MarkerArray, "/storm_pick_place/objects_markers", marker_qos)

        self._current_goal = None
        self._obstacles = {}  # id -> (x, y, z)
        self._next_obs_id = 100
        self._publishing = False
        self._timer = self.create_timer(0.1, self._tick)  # 10Hz

    def _tick(self):
        if self._current_goal is not None:
            msg = PoseStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = FRAME_ID
            msg.pose.position.x = self._current_goal[0]
            msg.pose.position.y = self._current_goal[1]
            msg.pose.position.z = self._current_goal[2]
            # Gripper pointing down
            msg.pose.orientation.x = 1.0
            msg.pose.orientation.w = 0.0
            self._goal_pub.publish(msg)

        if self._obstacles:
            self._publish_obstacles()

    def set_goal(self, x, y, z):
        self._current_goal = [x, y, z]
        self.get_logger().info(f"Goal set: [{x:.3f}, {y:.3f}, {z:.3f}]")

    def stop_goal(self):
        self._current_goal = None
        self.get_logger().info("Goal stopped")

    def add_obstacle(self, x, y, z):
        obs_id = self._next_obs_id
        self._next_obs_id += 1
        self._obstacles[obs_id] = (x, y, z)
        self.get_logger().info(f"Obstacle #{obs_id} added at [{x:.3f}, {y:.3f}, {z:.3f}]")
        return obs_id

    def clear_obstacles(self):
        # Publish DELETE_ALL
        ma = MarkerArray()
        m = Marker()
        m.action = Marker.DELETEALL
        ma.markers.append(m)
        self._marker_pub.publish(ma)
        self._obstacles.clear()
        self.get_logger().info("All obstacles cleared")

    def _publish_obstacles(self):
        ma = MarkerArray()
        for obs_id, (x, y, z) in self._obstacles.items():
            m = Marker()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = FRAME_ID
            m.ns = "demo_obstacle"
            m.id = obs_id
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = x
            m.pose.position.y = y
            m.pose.position.z = z
            m.pose.orientation.w = 1.0
            m.scale.x = 0.08
            m.scale.y = 0.25
            m.scale.z = 0.25
            m.color.r = 1.0
            m.color.a = 1.0
            ma.markers.append(m)
        self._marker_pub.publish(ma)


def print_help():
    print("\n=== COSMIK-MPPI Demo ===")
    print("Commands:")
    print("  x y z        - Send goal (e.g. 0.5 0.2 0.4)")
    print("  1-5          - Preset positions")
    for k, (pos, name) in PRESETS.items():
        print(f"    {k} - {name:15s} {pos}")
    print("  obs x y z    - Add obstacle")
    print("  clear        - Remove all obstacles")
    print("  stop         - Stop sending goal")
    print("  help         - Show this message")
    print("  quit         - Exit")
    print()


def input_loop(node: DemoGoalSender):
    print_help()
    while rclpy.ok():
        try:
            line = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not line:
            continue

        if line == "quit":
            break
        elif line == "help":
            print_help()
        elif line == "stop":
            node.stop_goal()
        elif line == "clear":
            node.clear_obstacles()
        elif line in PRESETS:
            pos, name = PRESETS[line]
            print(f"  -> {name}: {pos}")
            node.set_goal(*pos)
        elif line.startswith("obs "):
            parts = line.split()
            if len(parts) == 4:
                try:
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    node.add_obstacle(x, y, z)
                except ValueError:
                    print("  Error: obs x y z (numbers)")
            else:
                print("  Usage: obs x y z")
        else:
            parts = line.split()
            if len(parts) == 3:
                try:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    node.set_goal(x, y, z)
                except ValueError:
                    print("  Error: enter 3 numbers (x y z)")
            else:
                print(f"  Unknown command: {line}. Type 'help'.")


def main():
    rclpy.init()
    node = DemoGoalSender()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    input_loop(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
