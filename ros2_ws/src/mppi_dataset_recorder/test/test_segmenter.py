import pytest
from mppi_dataset_recorder.segmenter import (
    PHASE_ENUM, Segmenter, SegmentEvent
)

def feed(seg, transitions):
    """transitions: [(t_sec, phase_str)] -> list of emitted events."""
    out = []
    for t, p in transitions:
        out.extend(seg.on_phase(t, p))
    return out

def test_phase_enum_values_match_task_manager():
    # Source of truth: pick_place_task_manager_node.py — Phase enum .value strings
    expected = ["idle", "pregrasp", "grasp", "close_gripper", "lift",
                "preplace", "place", "open_gripper", "retreat", "done", "home"]
    for i, name in enumerate(expected):
        assert PHASE_ENUM[name] == i

def test_home_phase_does_not_emit_events_mid_episode():
    seg = Segmenter()
    # Start an episode, then transition to HOME — should not finalize.
    feed(seg, [(0.0, "idle"), (1.0, "pregrasp")])
    events = feed(seg, [(2.0, "home")])
    # No events emitted by HOME alone — it's just a recognized phase string.
    assert events == []

def test_first_pregrasp_starts_episode_zero():
    seg = Segmenter()
    events = feed(seg, [(0.0, "idle"), (1.0, "pregrasp")])
    assert events == [SegmentEvent(kind="episode_start", index=0, t=1.0)]

def test_retreat_to_pregrasp_finalizes_and_starts_next():
    seg = Segmenter()
    events = feed(seg, [
        (0.0, "idle"), (1.0, "pregrasp"), (5.0, "retreat"),
        (6.0, "pregrasp"),
    ])
    assert events == [
        SegmentEvent(kind="episode_start", index=0, t=1.0),
        SegmentEvent(kind="episode_end",   index=0, t=6.0, aborted=False),
        SegmentEvent(kind="episode_start", index=1, t=6.0),
    ]

def test_retreat_to_done_finalizes_last_episode_normal():
    seg = Segmenter()
    events = feed(seg, [
        (0.0, "idle"), (1.0, "pregrasp"), (5.0, "retreat"), (6.0, "done"),
    ])
    assert events[-1] == SegmentEvent(
        kind="episode_end", index=0, t=6.0, aborted=False
    )

def test_non_retreat_to_done_marks_aborted():
    seg = Segmenter()
    events = feed(seg, [
        (0.0, "idle"), (1.0, "pregrasp"), (3.0, "lift"), (4.0, "done"),
    ])
    assert events[-1] == SegmentEvent(
        kind="episode_end", index=0, t=4.0, aborted=True
    )

def test_unknown_phase_raises():
    seg = Segmenter()
    with pytest.raises(ValueError):
        seg.on_phase(0.0, "unknown_phase")
