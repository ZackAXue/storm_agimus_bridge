"""ROS 2 passive observer that records pick-and-place episodes to HDF5.

Spec: docs/superpowers/specs/2026-04-27-mppi-diffuser-dataset-collection-design.md
"""
from __future__ import annotations
import hashlib
import logging
import os
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from std_msgs.msg import String
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
from linear_feedback_controller_msgs.msg import Control

from mppi_dataset_recorder.segmenter import Segmenter, SegmentEvent, PHASE_ENUM
from mppi_dataset_recorder.direction import classify_direction
from mppi_dataset_recorder.success_check import classify_episode
from mppi_dataset_recorder.episode_writer import EpisodeBuffer, write_episode

JOINT_NAMES_DEFAULT = [f"fer_joint{i}" for i in range(1, 8)]


class _PendingEpisode:
    def __init__(self, index: int, start_t: float):
        self.index   = index
        self.buf     = EpisodeBuffer(start_t=start_t)
        self.first_pregrasp_goal_xy: Optional[np.ndarray] = None
        self.reached_done = False
        self.aborted      = False


class _FinishedEpisode:
    def __init__(self, pe: _PendingEpisode, end_t: float, aborted: bool):
        self.index   = pe.index
        self.buf     = pe.buf
        self.start_t = pe.buf.start_t
        self.end_t   = end_t
        self.aborted = aborted
        self.first_pregrasp_goal_xy = pe.first_pregrasp_goal_xy
        self.reached_done = not aborted


class _ClassifiedEpisode:
    def __init__(self, fe: _FinishedEpisode, direction: str):
        self.direction    = direction
        self.aborted      = fe.aborted
        self.reached_done = fe.reached_done
        self.n_ticks      = fe.buf.n_ticks()


class RecorderNode(Node):

    def __init__(
        self, *,
        output_dir: str,
        A_xy: List[float],
        B_xy: List[float],
        min_ticks: int = 100,
        joint_names: List[str] = None,
        report_every_n_cycles: int = 50,
    ):
        super().__init__("mppi_dataset_recorder")

        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._A_xy = np.asarray(A_xy, dtype=np.float64)
        self._B_xy = np.asarray(B_xy, dtype=np.float64)
        self._min_ticks = int(min_ticks)
        self._report_every = int(report_every_n_cycles)
        self._joint_names = list(joint_names or JOINT_NAMES_DEFAULT)
        self._joint_idx: Optional[List[int]] = None

        self._seg = Segmenter()
        self._active: Optional[_PendingEpisode] = None
        self._latest_joint: Optional[JointState] = None
        self._latest_goal: Optional[PoseStamped] = None
        self._latest_phase_str: str = "idle"

        self._n_attempted = 0
        self._n_kept      = 0
        self._drops: dict[str, int] = {}

        self._write_q: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=4)
        self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._writer_thread.start()

        be = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)
        rl = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                        history=HistoryPolicy.KEEP_LAST)

        self.create_subscription(JointState, "/joint_states",
                                 self._on_joint_state, be)
        self.create_subscription(PoseStamped, "/goal_pose",
                                 self._on_goal, rl)
        self.create_subscription(String, "/pick_place/phase",
                                 self._on_phase, rl)
        self.create_subscription(Control, "/control",
                                 self._on_control, be)

        self.get_logger().info(
            f"recorder ready. output_dir={self._output_dir} "
            f"A_xy={self._A_xy.tolist()} B_xy={self._B_xy.tolist()} "
            f"min_ticks={self._min_ticks}"
        )

    # ---------------- Callbacks ----------------

    def _on_joint_state(self, msg: JointState) -> None:
        if self._joint_idx is None and msg.name:
            try:
                self._joint_idx = [list(msg.name).index(n) for n in self._joint_names]
            except ValueError:
                return
        self._latest_joint = msg

    def _on_goal(self, msg: PoseStamped) -> None:
        self._latest_goal = msg
        if self._active is not None and self._latest_phase_str == "pregrasp" \
                and self._active.first_pregrasp_goal_xy is None:
            self._active.first_pregrasp_goal_xy = np.array(
                [msg.pose.position.x, msg.pose.position.y], dtype=np.float64
            )

    def _on_phase(self, msg: String) -> None:
        t = self._wall_time()
        self._latest_phase_str = msg.data
        try:
            events = self._seg.on_phase(t, msg.data)
        except ValueError as e:
            self.get_logger().warn(f"segmenter rejected phase {msg.data!r}: {e}")
            return
        for ev in events:
            self._handle_event(ev)

    def _on_control(self, msg: Control) -> None:
        if self._active is None or self._latest_joint is None or self._joint_idx is None:
            return
        if self._latest_goal is None:
            return

        idx = self._joint_idx
        q_meas  = np.array([self._latest_joint.position[i] for i in idx], dtype=np.float64)
        dq_meas = np.array([self._latest_joint.velocity[i] for i in idx], dtype=np.float64) \
            if len(self._latest_joint.velocity) >= max(idx) + 1 else np.zeros(7, dtype=np.float64)

        q_cmd  = np.asarray(msg.initial_state.joint_state.position, dtype=np.float64)
        dq_cmd = np.asarray(msg.initial_state.joint_state.velocity, dtype=np.float64)
        if q_cmd.size != 7:
            return
        tau_ff = np.asarray(msg.feedforward.data, dtype=np.float64)
        if tau_ff.size != 7:
            tau_ff = np.zeros(7, dtype=np.float64)

        gp = self._latest_goal.pose
        goal = np.array([
            gp.position.x, gp.position.y, gp.position.z,
            gp.orientation.x, gp.orientation.y, gp.orientation.z, gp.orientation.w,
        ], dtype=np.float64)

        phase_int = PHASE_ENUM.get(self._latest_phase_str, 0)

        self._active.buf.append(
            t_rel=self._wall_time() - self._active.buf.start_t,
            q_meas=q_meas, dq_meas=dq_meas,
            q_cmd=q_cmd, dq_cmd=dq_cmd, tau_ff=tau_ff,
            goal_pose=goal, phase=phase_int,
        )

    # ---------------- Segmenter event handling ----------------

    def _handle_event(self, ev: SegmentEvent) -> None:
        if ev.kind == "episode_start":
            self._active = _PendingEpisode(index=ev.index, start_t=ev.t)
            # If a goal arrived before the pregrasp transition, snapshot it now.
            if self._latest_goal is not None:
                gp = self._latest_goal.pose
                self._active.first_pregrasp_goal_xy = np.array(
                    [gp.position.x, gp.position.y], dtype=np.float64
                )
        elif ev.kind == "episode_end":
            if self._active is None:
                return
            fe = _FinishedEpisode(self._active, end_t=ev.t, aborted=ev.aborted)
            self._active = None
            try:
                self._write_q.put_nowait(("finalize", fe))
            except queue.Full:
                self.get_logger().warn(
                    f"write queue full; dropping episode {fe.index}"
                )

    # ---------------- Writer thread ----------------

    def _writer_loop(self) -> None:
        while True:
            item = self._write_q.get()
            if item is None:
                return
            kind, fe = item
            try:
                self._finalize_and_write(fe)
            except Exception as e:
                logging.exception(f"writer error on episode {fe.index}: {e}")

    def _finalize_and_write(self, fe: _FinishedEpisode) -> None:
        self._n_attempted += 1

        if fe.first_pregrasp_goal_xy is None:
            self._bump_drop("no_pregrasp_goal")
            self.get_logger().info(f"episode {fe.index} dropped: no_pregrasp_goal")
            return
        try:
            direction = classify_direction(
                fe.first_pregrasp_goal_xy, A_xy=self._A_xy, B_xy=self._B_xy
            )
        except ValueError:
            self._bump_drop("ambiguous_direction")
            self.get_logger().info(f"episode {fe.index} dropped: ambiguous_direction")
            return

        cls_view = _ClassifiedEpisode(fe, direction)
        verdict = classify_episode(cls_view, min_ticks=self._min_ticks)
        if verdict != "keep":
            self._bump_drop(verdict)
            self.get_logger().info(
                f"episode {fe.index} dropped: {verdict} "
                f"(direction={direction}, ticks={fe.buf.n_ticks()})"
            )
            return

        out = self._output_dir / f"ep_{fe.index:04d}.h5"
        attrs = dict(
            success=True,
            direction=direction,
            cycle_index=fe.index,
            world_yaml_sha=self._world_yaml_sha(),
            control_dt=0.02,
            A_xy=self._A_xy, B_xy=self._B_xy,
            min_ticks=self._min_ticks,
        )
        write_episode(out, fe.buf, attrs=attrs)
        self._n_kept += 1
        self.get_logger().info(
            f"episode {fe.index} kept ({direction}, {fe.buf.n_ticks()} ticks) -> {out.name}"
        )

        if self._n_attempted % self._report_every == 0:
            self._log_summary()

    def _bump_drop(self, reason: str) -> None:
        self._drops[reason] = self._drops.get(reason, 0) + 1

    def _log_summary(self) -> None:
        drops = ", ".join(f"{k}={v}" for k, v in sorted(self._drops.items()))
        rate = (self._n_kept / max(1, self._n_attempted)) * 100.0
        self.get_logger().info(
            f"[recorder] cycles={self._n_attempted} kept={self._n_kept} "
            f"({rate:.0f}%) drops: {drops or 'none'}"
        )

    # ---------------- Utilities ----------------

    def _wall_time(self) -> float:
        return time.monotonic()

    def _world_yaml_sha(self) -> str:
        try:
            world_path = os.environ.get("STORM_WORLD_PATH", "")
            if world_path and Path(world_path).exists():
                h = hashlib.sha256()
                h.update(Path(world_path).read_bytes())
                return h.hexdigest()[:16]
        except Exception:
            pass
        return "unknown"

    def shutdown(self) -> None:
        self._log_summary()
        self._write_q.put(None)
        self._writer_thread.join(timeout=5.0)


def main(args=None) -> None:
    rclpy.init(args=args)

    bootstrap = rclpy.create_node("mppi_dataset_recorder_bootstrap")
    bootstrap.declare_parameter(
        "output_dir",
        f"data/episodes/{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
    )
    bootstrap.declare_parameter("A_xy", [0.40, -0.30])
    bootstrap.declare_parameter("B_xy", [0.40,  0.30])
    bootstrap.declare_parameter("min_ticks", 100)
    output_dir = str(bootstrap.get_parameter("output_dir").value)
    A_xy = list(bootstrap.get_parameter("A_xy").value)
    B_xy = list(bootstrap.get_parameter("B_xy").value)
    min_ticks = int(bootstrap.get_parameter("min_ticks").value)
    bootstrap.destroy_node()

    node = RecorderNode(
        output_dir=output_dir,
        A_xy=A_xy, B_xy=B_xy,
        min_ticks=min_ticks,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()
