"""Phase-transition state machine.

Source of truth for phase strings is the `Phase` enum `.value` in
storm_pick_place_demo/pick_place_task_manager_node.py — these are the strings
published on /pick_place/phase. This module is pure Python (no rclpy) so it
is unit-testable without ROS.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

PHASE_ENUM: dict[str, int] = {
    "idle":          0,
    "pregrasp":      1,
    "grasp":         2,
    "close_gripper": 3,
    "lift":          4,
    "preplace":      5,
    "place":         6,
    "open_gripper":  7,
    "retreat":       8,
    "done":          9,
    "home":          10,
}


@dataclass(frozen=True)
class SegmentEvent:
    kind: str          # "episode_start" or "episode_end"
    index: int
    t: float
    aborted: bool = False


class Segmenter:
    """Consume (t, phase_str) → emit episode boundary events.

    Episode lifecycle:
      first IDLE → PREGRASP            -> start episode 0
      RETREAT    → PREGRASP            -> end episode N (normal), start N+1
      RETREAT    → DONE                -> end last episode (normal)
      anything else → DONE             -> end current episode (aborted=True)
    """

    def __init__(self) -> None:
        self._prev: Optional[str] = None
        self._index: int = -1
        self._in_episode: bool = False

    def on_phase(self, t: float, phase: str) -> List[SegmentEvent]:
        if phase not in PHASE_ENUM:
            raise ValueError(f"unknown phase: {phase!r}")
        events: List[SegmentEvent] = []
        prev = self._prev

        # Retreat → pregrasp: end the current episode first (normal), then fall
        # through to the start-new-episode branch below.
        if self._in_episode and phase == "pregrasp" and prev == "retreat":
            events.append(SegmentEvent(
                "episode_end", self._index, t, aborted=False
            ))
            self._in_episode = False

        # Episode start: any → PREGRASP, only if not already in an episode.
        if phase == "pregrasp" and not self._in_episode:
            self._index += 1
            self._in_episode = True
            events.append(SegmentEvent("episode_start", self._index, t))

        # Episode end on DONE: aborted unless we came from retreat.
        if self._in_episode and phase == "done":
            aborted = (prev != "retreat")
            events.append(SegmentEvent(
                "episode_end", self._index, t, aborted=aborted
            ))
            self._in_episode = False

        self._prev = phase
        return events
