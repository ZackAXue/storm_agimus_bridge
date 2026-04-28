# MPPI Diffuser Dataset Collection — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Spec:** `docs/superpowers/specs/2026-04-27-mppi-diffuser-dataset-collection-design.md`

**Goal:** Build a ROS 2 package `mppi_dataset_recorder` that passively records successful A→B pick-and-place trajectories from the existing Isaac Sim demo into per-episode HDF5 files, suitable for behavioral cloning of a diffuser that warm-starts STORM's `MPPI.mean_action`.

**Architecture:** New ament_python package containing a single passive observer node + four small pure-Python modules (segmenter, direction classifier, success classifier, episode writer). Two small additions to the existing `pick_place_task_manager_node.py` (a `/pick_place/phase` publisher and an `n_cycles` parameter). One launch wrapper composes the existing demo launch with the recorder.

**Tech Stack:** ROS 2 Humble (rclpy), Python 3.10, h5py, numpy, pytest. No GPU/CUDA. No new dependencies beyond what's already installed in the container.

**File map:**

```
ros2_ws/src/mppi_dataset_recorder/                                       # NEW PACKAGE
├── package.xml
├── setup.py
├── setup.cfg
├── resource/mppi_dataset_recorder
├── README.md
├── mppi_dataset_recorder/
│   ├── __init__.py
│   ├── segmenter.py            # Phase enum + boundary state machine
│   ├── direction.py            # A2B / B2A classifier
│   ├── success_check.py        # keep/drop classifier (phase-based)
│   ├── episode_writer.py       # HDF5 serializer (pure-Python)
│   ├── validate.py             # CLI: schema-check one .h5 file
│   └── recorder_node.py        # ROS 2 node — only file with rclpy imports
├── launch/
│   └── collect.launch.py
├── config/
│   └── recorder_params.yaml
└── test/
    ├── test_segmenter.py
    ├── test_direction.py
    ├── test_success_check.py
    ├── test_episode_writer.py
    └── integration/
        ├── test_recorder_node_offline.py
        └── test_collect_smoke.sh

ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/
└── pick_place_task_manager_node.py                                      # MODIFY
```

---

## Task 1: Bootstrap the `mppi_dataset_recorder` ament_python package

**Files:**
- Create: `ros2_ws/src/mppi_dataset_recorder/package.xml`
- Create: `ros2_ws/src/mppi_dataset_recorder/setup.py`
- Create: `ros2_ws/src/mppi_dataset_recorder/setup.cfg`
- Create: `ros2_ws/src/mppi_dataset_recorder/resource/mppi_dataset_recorder` (empty file, ament marker)
- Create: `ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/__init__.py` (empty)

- [ ] **Step 1: Create `package.xml`**

```xml
<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>mppi_dataset_recorder</name>
  <version>0.1.0</version>
  <description>Passive recorder of pick-and-place trajectories for diffuser BC training.</description>
  <maintainer email="clearlabnus@gmail.com">cosmik</maintainer>
  <license>Proprietary</license>

  <depend>rclpy</depend>
  <depend>std_msgs</depend>
  <depend>sensor_msgs</depend>
  <depend>geometry_msgs</depend>
  <depend>linear_feedback_controller_msgs</depend>

  <test_depend>ament_copyright</test_depend>
  <test_depend>ament_flake8</test_depend>
  <test_depend>ament_pep257</test_depend>
  <test_depend>python3-pytest</test_depend>

  <export>
    <build_type>ament_python</build_type>
  </export>
</package>
```

- [ ] **Step 2: Create `setup.py`**

```python
from setuptools import find_packages, setup

package_name = "mppi_dataset_recorder"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
         ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/collect.launch.py"]),
        ("share/" + package_name + "/config", ["config/recorder_params.yaml"]),
    ],
    install_requires=["setuptools", "h5py", "numpy"],
    zip_safe=True,
    maintainer="cosmik",
    maintainer_email="clearlabnus@gmail.com",
    description="Passive recorder of pick-and-place trajectories for diffuser BC training.",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "recorder_node = mppi_dataset_recorder.recorder_node:main",
            "validate = mppi_dataset_recorder.validate:main",
        ],
    },
)
```

- [ ] **Step 3: Create `setup.cfg`**

```ini
[develop]
script_dir=$base/lib/mppi_dataset_recorder
[install]
install_scripts=$base/lib/mppi_dataset_recorder
```

- [ ] **Step 4: Create the ament marker and the empty package init**

Run:
```bash
mkdir -p /workspace/ros2_ws/src/mppi_dataset_recorder/resource
mkdir -p /workspace/ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder
mkdir -p /workspace/ros2_ws/src/mppi_dataset_recorder/launch
mkdir -p /workspace/ros2_ws/src/mppi_dataset_recorder/config
mkdir -p /workspace/ros2_ws/src/mppi_dataset_recorder/test/integration
touch /workspace/ros2_ws/src/mppi_dataset_recorder/resource/mppi_dataset_recorder
touch /workspace/ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/__init__.py
```

The `launch/collect.launch.py` and `config/recorder_params.yaml` files referenced in `setup.py` will be created in Task 9 — for now `setup.py` will fail to build until they exist. To unblock Task 1's build verification, also create empty placeholders:
```bash
touch /workspace/ros2_ws/src/mppi_dataset_recorder/launch/collect.launch.py
touch /workspace/ros2_ws/src/mppi_dataset_recorder/config/recorder_params.yaml
```

- [ ] **Step 5: Build and verify the empty package**

Run:
```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select mppi_dataset_recorder
```
Expected: build succeeds, no errors. Warnings about empty launch/config are OK.

- [ ] **Step 6: Commit**

```bash
git -C /workspace add ros2_ws/src/mppi_dataset_recorder
git -C /workspace commit -m "mppi_dataset_recorder: bootstrap empty ament_python package"
```

---

## Task 2: Phase segmenter (TDD)

**Goal:** A pure-Python state machine that consumes a stream of `(t, phase_str)` events and emits episode-boundary events: `episode_start`, `episode_end(aborted)`, `episode_end(done_normal)`.

**Files:**
- Create: `ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/segmenter.py`
- Test: `ros2_ws/src/mppi_dataset_recorder/test/test_segmenter.py`

- [ ] **Step 1: Write the failing test**

`ros2_ws/src/mppi_dataset_recorder/test/test_segmenter.py`:
```python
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
    # Source of truth: pick_place_task_manager_node.py:62-72
    expected = ["idle", "pregrasp", "grasp", "close", "lift",
                "preplace", "place", "open", "retreat", "done"]
    for i, name in enumerate(expected):
        assert PHASE_ENUM[name] == i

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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select mppi_dataset_recorder
source install/setup.bash
pytest src/mppi_dataset_recorder/test/test_segmenter.py -v
```
Expected: import error (`segmenter` module doesn't exist).

- [ ] **Step 3: Implement segmenter**

`ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/segmenter.py`:
```python
"""Phase-transition state machine.

Source of truth for phase names is pick_place_task_manager_node.py:62-72.
This module is pure Python (no rclpy) so it is unit-testable without ROS.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

PHASE_ENUM: dict[str, int] = {
    "idle": 0, "pregrasp": 1, "grasp": 2, "close": 3, "lift": 4,
    "preplace": 5, "place": 6, "open": 7, "retreat": 8, "done": 9,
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

        # Episode start: any → PREGRASP, only if not already in an episode.
        if phase == "pregrasp" and not self._in_episode:
            self._index += 1
            self._in_episode = True
            events.append(SegmentEvent("episode_start", self._index, t))

        # Episode end: only meaningful if we are inside one.
        if self._in_episode and phase == "done":
            aborted = (prev != "retreat")
            events.append(SegmentEvent(
                "episode_end", self._index, t, aborted=aborted
            ))
            self._in_episode = False
        elif self._in_episode and phase == "pregrasp" and prev == "retreat":
            # End previous, start next, both at the same t.
            events.insert(0, SegmentEvent(
                "episode_end", self._index - 1, t, aborted=False
            ))

        self._prev = phase
        return events
```

Note the subtle ordering in the RETREAT→PREGRASP branch: the previous-episode `episode_end` must be emitted *before* the new episode's `episode_start`, even though the start was created first in code (because the index increment happens up top). That's why we `insert(0, ...)` for the end. The test `test_retreat_to_pregrasp_finalizes_and_starts_next` pins this ordering.

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /workspace/ros2_ws
colcon build --symlink-install --packages-select mppi_dataset_recorder
source install/setup.bash
pytest src/mppi_dataset_recorder/test/test_segmenter.py -v
```
Expected: all 6 tests pass.

- [ ] **Step 5: Commit**

```bash
git -C /workspace add ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/segmenter.py \
                     ros2_ws/src/mppi_dataset_recorder/test/test_segmenter.py
git -C /workspace commit -m "mppi_dataset_recorder: phase segmenter with TDD"
```

---

## Task 3: Direction classifier (TDD)

**Goal:** Given the first PREGRASP `goal_pose[:2]` of an episode and the configured `A_xy`, `B_xy`, classify direction as `"A2B"` or `"B2A"`.

**Files:**
- Create: `ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/direction.py`
- Test: `ros2_ws/src/mppi_dataset_recorder/test/test_direction.py`

- [ ] **Step 1: Write the failing test**

`ros2_ws/src/mppi_dataset_recorder/test/test_direction.py`:
```python
import numpy as np
import pytest
from mppi_dataset_recorder.direction import classify_direction

A = np.array([0.40, -0.30])
B = np.array([0.40,  0.30])

def test_goal_near_A_is_A2B():
    # First PREGRASP is *over* the pickup location → direction is from-A
    goal_xy = np.array([0.40, -0.29])
    assert classify_direction(goal_xy, A_xy=A, B_xy=B) == "A2B"

def test_goal_near_B_is_B2A():
    goal_xy = np.array([0.41, 0.30])
    assert classify_direction(goal_xy, A_xy=A, B_xy=B) == "B2A"

def test_midway_raises():
    midway = (A + B) / 2.0
    with pytest.raises(ValueError, match="ambiguous"):
        classify_direction(midway, A_xy=A, B_xy=B, min_margin=0.05)

def test_explicit_margin_within_tolerance():
    # Closer to A by ~6 cm in y; with margin=0.05 it should still classify.
    goal_xy = np.array([0.40, -0.24])
    assert classify_direction(goal_xy, A_xy=A, B_xy=B, min_margin=0.05) == "A2B"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /workspace/ros2_ws && colcon build --symlink-install --packages-select mppi_dataset_recorder && source install/setup.bash
pytest src/mppi_dataset_recorder/test/test_direction.py -v
```
Expected: import error.

- [ ] **Step 3: Implement classifier**

`ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/direction.py`:
```python
"""A→B vs B→A direction classifier.

Classifies an episode by its first-PREGRASP goal_pose xy: the closer of
A_xy and B_xy is the *pickup*, hence the from-side of the direction label.
"""
from __future__ import annotations
import numpy as np


def classify_direction(
    first_pregrasp_goal_xy: np.ndarray,
    A_xy: np.ndarray,
    B_xy: np.ndarray,
    min_margin: float = 0.02,
) -> str:
    """Returns "A2B" or "B2A".

    Raises ValueError if the goal is closer than `min_margin` to the midpoint
    (i.e. roughly equidistant from A and B), since the direction would be
    ambiguous and almost certainly indicates an unexpected goal.
    """
    g = np.asarray(first_pregrasp_goal_xy, dtype=np.float64)
    a = np.asarray(A_xy, dtype=np.float64)
    b = np.asarray(B_xy, dtype=np.float64)

    d_a = float(np.linalg.norm(g - a))
    d_b = float(np.linalg.norm(g - b))
    if abs(d_a - d_b) < min_margin:
        raise ValueError(
            f"ambiguous direction: goal_xy={g.tolist()} d_A={d_a:.3f} d_B={d_b:.3f}"
        )
    return "A2B" if d_a < d_b else "B2A"
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /workspace/ros2_ws && colcon build --symlink-install --packages-select mppi_dataset_recorder && source install/setup.bash
pytest src/mppi_dataset_recorder/test/test_direction.py -v
```
Expected: all 4 tests pass.

- [ ] **Step 5: Commit**

```bash
git -C /workspace add ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/direction.py \
                     ros2_ws/src/mppi_dataset_recorder/test/test_direction.py
git -C /workspace commit -m "mppi_dataset_recorder: direction classifier with TDD"
```

---

## Task 4: Success classifier (TDD)

**Goal:** Apply spec §5.4 keep/drop logic to a finalized episode dict, returning a `"keep"` or `"drop_*"` reason string.

**Files:**
- Create: `ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/success_check.py`
- Test: `ros2_ws/src/mppi_dataset_recorder/test/test_success_check.py`

- [ ] **Step 1: Write the failing test**

`ros2_ws/src/mppi_dataset_recorder/test/test_success_check.py`:
```python
from dataclasses import dataclass
from mppi_dataset_recorder.success_check import classify_episode

@dataclass
class FakeEpisode:
    direction: str
    aborted: bool
    reached_done: bool
    n_ticks: int

def test_keep_happy_path():
    ep = FakeEpisode(direction="A2B", aborted=False, reached_done=True, n_ticks=750)
    assert classify_episode(ep, min_ticks=100) == "keep"

def test_drop_wrong_direction():
    ep = FakeEpisode(direction="B2A", aborted=False, reached_done=True, n_ticks=750)
    assert classify_episode(ep, min_ticks=100) == "drop_wrong_direction"

def test_drop_aborted():
    ep = FakeEpisode(direction="A2B", aborted=True, reached_done=True, n_ticks=300)
    assert classify_episode(ep, min_ticks=100) == "drop_aborted"

def test_drop_not_done():
    ep = FakeEpisode(direction="A2B", aborted=False, reached_done=False, n_ticks=750)
    assert classify_episode(ep, min_ticks=100) == "drop_not_done"

def test_drop_too_short():
    ep = FakeEpisode(direction="A2B", aborted=False, reached_done=True, n_ticks=50)
    assert classify_episode(ep, min_ticks=100) == "drop_too_short"

def test_drop_order_direction_first():
    # Wrong direction takes precedence over abortion.
    ep = FakeEpisode(direction="B2A", aborted=True, reached_done=False, n_ticks=10)
    assert classify_episode(ep, min_ticks=100) == "drop_wrong_direction"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /workspace/ros2_ws && colcon build --symlink-install --packages-select mppi_dataset_recorder && source install/setup.bash
pytest src/mppi_dataset_recorder/test/test_success_check.py -v
```
Expected: import error.

- [ ] **Step 3: Implement classifier**

`ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/success_check.py`:
```python
"""Whole-episode success classifier (phase-based; no cube physics).

Implements spec §5.4 "Option X" decision: A→B-only kept, must reach DONE
without timeout, must clear `min_ticks` (~2 s @ 50 Hz) sanity threshold.
"""
from __future__ import annotations
from typing import Protocol


class _EpisodeView(Protocol):
    direction: str
    aborted: bool
    reached_done: bool
    n_ticks: int


def classify_episode(ep: _EpisodeView, *, min_ticks: int) -> str:
    """Returns 'keep' or one of 'drop_<reason>'.

    Order of checks matters for diagnostics: direction is checked first because
    half the cycles are B→A by construction and we want to count them
    separately from genuine planner failures.
    """
    if ep.direction != "A2B":
        return "drop_wrong_direction"
    if ep.aborted:
        return "drop_aborted"
    if not ep.reached_done:
        return "drop_not_done"
    if ep.n_ticks < min_ticks:
        return "drop_too_short"
    return "keep"
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /workspace/ros2_ws && colcon build --symlink-install --packages-select mppi_dataset_recorder && source install/setup.bash
pytest src/mppi_dataset_recorder/test/test_success_check.py -v
```
Expected: all 6 tests pass.

- [ ] **Step 5: Commit**

```bash
git -C /workspace add ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/success_check.py \
                     ros2_ws/src/mppi_dataset_recorder/test/test_success_check.py
git -C /workspace commit -m "mppi_dataset_recorder: phase-based success classifier with TDD"
```

---

## Task 5: HDF5 episode writer (TDD)

**Goal:** Pure-Python serializer that takes an episode dict (lists of per-tick rows + metadata) and writes one HDF5 file per spec §6.2.

**Files:**
- Create: `ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/episode_writer.py`
- Test: `ros2_ws/src/mppi_dataset_recorder/test/test_episode_writer.py`

- [ ] **Step 1: Write the failing test**

`ros2_ws/src/mppi_dataset_recorder/test/test_episode_writer.py`:
```python
import os
import tempfile
import h5py
import numpy as np
import pytest

from mppi_dataset_recorder.episode_writer import (
    EpisodeBuffer, write_episode, RECORDER_VERSION
)


def make_buffer(n_ticks: int = 200) -> EpisodeBuffer:
    buf = EpisodeBuffer(start_t=0.0)
    for i in range(n_ticks):
        buf.append(
            t_rel=i * 0.02,
            q_meas=np.full(7, 0.1 * i, dtype=np.float64),
            dq_meas=np.full(7, 0.01 * i, dtype=np.float64),
            q_cmd=np.full(7, 0.11 * i, dtype=np.float64),
            dq_cmd=np.full(7, 0.011 * i, dtype=np.float64),
            tau_ff=np.full(7, 0.5, dtype=np.float64),
            goal_pose=np.array([0.4, -0.3, 0.2, 0, 0, 0, 1], dtype=np.float64),
            phase=1,  # PREGRASP
        )
    return buf


def test_round_trip_datasets_and_attrs(tmp_path):
    buf = make_buffer(n_ticks=200)
    out = tmp_path / "ep_0000.h5"
    write_episode(
        out,
        buf,
        attrs=dict(
            success=True, direction="A2B", cycle_index=0,
            world_yaml_sha="deadbeef", control_dt=0.02,
            A_xy=np.array([0.40, -0.30]), B_xy=np.array([0.40, 0.30]),
            min_ticks=100,
        ),
    )
    assert out.exists()

    with h5py.File(out, "r") as f:
        # Datasets
        assert f["q_meas"].shape == (200, 7)
        assert f["q_meas"].dtype == np.float64
        assert f["q_cmd"].shape == (200, 7)
        assert f["goal_pose"].shape == (200, 7)
        assert f["phase"].shape == (200,)
        assert f["phase"].dtype == np.uint8
        np.testing.assert_array_equal(f["phase"][:], np.full(200, 1, np.uint8))
        # Attrs
        assert f.attrs["success"] == np.True_
        assert f.attrs["direction"].decode() == "A2B" \
            if isinstance(f.attrs["direction"], bytes) else f.attrs["direction"] == "A2B"
        assert f.attrs["n_ticks"] == 200
        assert f.attrs["recorder_version"] == RECORDER_VERSION \
            if isinstance(f.attrs["recorder_version"], str) \
            else f.attrs["recorder_version"].decode() == RECORDER_VERSION
        np.testing.assert_allclose(f.attrs["A_xy"], [0.40, -0.30])


def test_empty_buffer_raises(tmp_path):
    buf = EpisodeBuffer(start_t=0.0)
    with pytest.raises(ValueError, match="empty"):
        write_episode(tmp_path / "x.h5", buf, attrs=dict(success=False))


def test_atomic_write_no_partial_files(tmp_path, monkeypatch):
    """If the write fails midway, no .h5 file should be left at the target path."""
    buf = make_buffer(n_ticks=10)
    out = tmp_path / "ep_0001.h5"

    # Force h5py.File to raise after the .tmp is created.
    real_rename = os.replace
    def boom(*a, **kw):
        raise IOError("simulated rename failure")
    monkeypatch.setattr(os, "replace", boom)

    with pytest.raises(IOError):
        write_episode(out, buf, attrs=dict(success=True, direction="A2B"))
    assert not out.exists()
    monkeypatch.setattr(os, "replace", real_rename)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /workspace/ros2_ws && colcon build --symlink-install --packages-select mppi_dataset_recorder && source install/setup.bash
pytest src/mppi_dataset_recorder/test/test_episode_writer.py -v
```
Expected: import error.

- [ ] **Step 3: Implement writer**

`ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/episode_writer.py`:
```python
"""HDF5 episode writer.

Per-episode file schema is spec §6.2. All numeric datasets are float64 except
`phase` which is uint8. Strings are stored as fixed-length attrs (h5py default).

Writes are atomic: we write to `<path>.tmp` then `os.replace` to `<path>`.
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping

import h5py
import numpy as np

RECORDER_VERSION = "0.1.0"


@dataclass
class EpisodeBuffer:
    """In-memory accumulator for one episode.

    All numeric per-tick fields are stored as Python lists of np.float64 arrays;
    `write_episode` stacks them at write time. This keeps `append` O(1) and
    avoids realloc thrash on growing 2D arrays.
    """
    start_t: float
    t_rel:        List[float]                = field(default_factory=list)
    q_meas:       List[np.ndarray]           = field(default_factory=list)
    dq_meas:      List[np.ndarray]           = field(default_factory=list)
    q_cmd:        List[np.ndarray]           = field(default_factory=list)
    dq_cmd:       List[np.ndarray]           = field(default_factory=list)
    tau_ff:       List[np.ndarray]           = field(default_factory=list)
    goal_pose:    List[np.ndarray]           = field(default_factory=list)
    phase:        List[int]                  = field(default_factory=list)

    def append(
        self, *, t_rel: float,
        q_meas: np.ndarray, dq_meas: np.ndarray,
        q_cmd: np.ndarray, dq_cmd: np.ndarray,
        tau_ff: np.ndarray, goal_pose: np.ndarray, phase: int,
    ) -> None:
        self.t_rel.append(float(t_rel))
        self.q_meas.append(np.asarray(q_meas, dtype=np.float64))
        self.dq_meas.append(np.asarray(dq_meas, dtype=np.float64))
        self.q_cmd.append(np.asarray(q_cmd, dtype=np.float64))
        self.dq_cmd.append(np.asarray(dq_cmd, dtype=np.float64))
        self.tau_ff.append(np.asarray(tau_ff, dtype=np.float64))
        self.goal_pose.append(np.asarray(goal_pose, dtype=np.float64))
        self.phase.append(int(phase))

    def n_ticks(self) -> int:
        return len(self.t_rel)


def write_episode(
    path: os.PathLike,
    buf: EpisodeBuffer,
    *,
    attrs: Mapping[str, Any],
) -> None:
    if buf.n_ticks() == 0:
        raise ValueError("cannot write empty episode buffer")

    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    t        = np.asarray(buf.t_rel, dtype=np.float64)
    q_meas   = np.stack(buf.q_meas,   axis=0)
    dq_meas  = np.stack(buf.dq_meas,  axis=0)
    q_cmd    = np.stack(buf.q_cmd,    axis=0)
    dq_cmd   = np.stack(buf.dq_cmd,   axis=0)
    tau_ff   = np.stack(buf.tau_ff,   axis=0)
    goal     = np.stack(buf.goal_pose, axis=0)
    phase    = np.asarray(buf.phase, dtype=np.uint8)

    try:
        with h5py.File(tmp_path, "w") as f:
            f.create_dataset("t",         data=t,       dtype=np.float64)
            f.create_dataset("q_meas",    data=q_meas,  dtype=np.float64)
            f.create_dataset("dq_meas",   data=dq_meas, dtype=np.float64)
            f.create_dataset("q_cmd",     data=q_cmd,   dtype=np.float64)
            f.create_dataset("dq_cmd",    data=dq_cmd,  dtype=np.float64)
            f.create_dataset("tau_ff",    data=tau_ff,  dtype=np.float64)
            f.create_dataset("goal_pose", data=goal,    dtype=np.float64)
            f.create_dataset("phase",     data=phase,   dtype=np.uint8)

            # Required attrs always present
            f.attrs["recorder_version"] = RECORDER_VERSION
            f.attrs["n_ticks"]          = int(buf.n_ticks())
            f.attrs["duration_sec"]     = float(t[-1] - t[0]) if len(t) > 1 else 0.0

            # User-supplied attrs
            for k, v in attrs.items():
                if isinstance(v, np.ndarray):
                    f.attrs[k] = np.asarray(v, dtype=np.float64)
                else:
                    f.attrs[k] = v
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /workspace/ros2_ws && colcon build --symlink-install --packages-select mppi_dataset_recorder && source install/setup.bash
pytest src/mppi_dataset_recorder/test/test_episode_writer.py -v
```
Expected: all 3 tests pass.

- [ ] **Step 5: Commit**

```bash
git -C /workspace add ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/episode_writer.py \
                     ros2_ws/src/mppi_dataset_recorder/test/test_episode_writer.py
git -C /workspace commit -m "mppi_dataset_recorder: HDF5 episode writer with TDD"
```

---

## Task 6: Modify `pick_place_task_manager_node.py` — phase publisher + n_cycles

**Goal:** Add the two small additions described in spec §4.1. No behavioral change to today's defaults.

**Files:**
- Modify: `ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py`

- [ ] **Step 1: Read the current file to find exact insertion points**

```bash
grep -n "from std_msgs\|^class \|_goal_pub = \|self\._completed_cycles\|loop_forever\|_advance_from\|_enter_phase" \
    /workspace/ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py
```
Take note of the exact line numbers; the edits below assume the file has not changed since the spec was written. If line numbers shift, adapt — the patterns to match are textually unique.

- [ ] **Step 2: Add the import for `std_msgs/String`**

Find the existing imports near the top and add `from std_msgs.msg import String` next to the existing `geometry_msgs` import. Use Edit:
```
old: from geometry_msgs.msg import PoseStamped
new: from geometry_msgs.msg import PoseStamped
     from std_msgs.msg import String
```

- [ ] **Step 3: Add the phase publisher to `__init__`**

Locate the existing `self._goal_pub = self.create_publisher(...)` block (around line 116) and insert the phase publisher immediately after it:
```
old: self._goal_pub = self.create_publisher(
            PoseStamped,
            self._params.goal_topic,
            qos_profile=QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )
new: self._goal_pub = self.create_publisher(
            PoseStamped,
            self._params.goal_topic,
            qos_profile=QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )
        self._phase_pub = self.create_publisher(
            String,
            "/pick_place/phase",
            qos_profile=QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )
```

- [ ] **Step 4: Publish phase string inside `_enter_phase`**

Locate `_enter_phase`. Currently it sets `self._phase`, resets `self._phase_start_wall`, and logs. Insert the publish call right after the `self.get_logger().info(...)` line:
```
old: def _enter_phase(self, phase: Phase) -> None:
        self._phase = phase
        self._phase_start_wall = time.time()
        self.get_logger().info(f"Entering phase: {phase.value}")
new: def _enter_phase(self, phase: Phase) -> None:
        self._phase = phase
        self._phase_start_wall = time.time()
        self.get_logger().info(f"Entering phase: {phase.value}")
        self._phase_pub.publish(String(data=phase.value))
```

- [ ] **Step 5: Add `n_cycles` parameter declaration**

In `_declare_parameters` add the new parameter alongside `loop_forever`. Use Edit:
```
old: self.declare_parameter("loop_forever", True)
new: self.declare_parameter("loop_forever", True)
        self.declare_parameter(
            "n_cycles",
            -1,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_INTEGER,
                description="If > 0, finalize Phase.DONE after this many completed cycles "
                            "(overrides loop_forever). Default -1 preserves loop_forever behavior.",
            ),
        )
```

- [ ] **Step 6: Add `n_cycles` to `TaskParams`**

The `TaskParams` dataclass and the `_get_params` method need a new field. Find the `loop_forever: bool` field in `TaskParams` and add `n_cycles: int` next to it. Then in `_get_params`, set:
```
n_cycles=int(self.get_parameter("n_cycles").value),
```

- [ ] **Step 7: Honor `n_cycles` in `_advance_from(RETREAT)`**

Find the RETREAT branch in `_advance_from` (around line 338). The current logic increments `_completed_cycles` and (if `loop_forever`) re-enters PREGRASP, else enters DONE. Modify the termination condition so `n_cycles > 0` overrides `loop_forever`:
```
old: if self._params.loop_forever:
                ...
                self._enter_phase(Phase.PREGRASP)
            else:
                self._enter_phase(Phase.DONE)
new: should_continue = (
                self._params.n_cycles > 0 and self._completed_cycles < self._params.n_cycles
            ) or (self._params.n_cycles <= 0 and self._params.loop_forever)
            if should_continue:
                ...
                self._enter_phase(Phase.PREGRASP)
            else:
                self._enter_phase(Phase.DONE)
```
Replace `...` with the *exact* existing body of the `if loop_forever` branch (direction switching + log line). Read the file first to copy it verbatim — do NOT rewrite it from memory, the direction-switching logic is non-trivial.

- [ ] **Step 8: Build storm_pick_place_demo and verify**

```bash
cd /workspace/ros2_ws && colcon build --symlink-install --packages-select storm_pick_place_demo && source install/setup.bash
```
Expected: build succeeds.

- [ ] **Step 9: Smoke-verify the topic exists (optional, no sim launch needed)**

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 run storm_pick_place_demo pick_place_task_manager_node --ros-args -p auto_start:=false &
NODE_PID=$!
sleep 2
ros2 topic info /pick_place/phase
kill $NODE_PID
```
Expected: `Type: std_msgs/msg/String`, `Publisher count: 1`.

- [ ] **Step 10: Commit**

```bash
git -C /workspace add ros2_ws/src/storm_pick_place_demo/storm_pick_place_demo/pick_place_task_manager_node.py
git -C /workspace commit -m "storm_pick_place_demo: publish /pick_place/phase + add n_cycles param"
```

---

## Task 7: Recorder ROS 2 node + offline integration test

**Goal:** The single rclpy node that wires everything together, plus an offline integration test that drives it with scripted topics (no Isaac Sim required).

**Files:**
- Create: `ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/recorder_node.py`
- Test: `ros2_ws/src/mppi_dataset_recorder/test/integration/test_recorder_node_offline.py`

- [ ] **Step 1: Write the failing integration test**

`ros2_ws/src/mppi_dataset_recorder/test/integration/test_recorder_node_offline.py`:
```python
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

        # Script: PREGRASP near A → 30 control msgs → RETREAT → DONE
        time.sleep(0.2)
        fake.emit_phase("idle")
        time.sleep(0.05)
        fake.emit_goal([0.40, -0.29])  # near A → A2B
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /workspace/ros2_ws && colcon build --symlink-install --packages-select mppi_dataset_recorder && source install/setup.bash
pytest src/mppi_dataset_recorder/test/integration/test_recorder_node_offline.py -v
```
Expected: import error or attribute error (`RecorderNode` doesn't exist).

- [ ] **Step 3: Implement the recorder node**

`ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/recorder_node.py`:
```python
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
    """Buffer + per-episode metadata held while the episode is active."""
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
        # `reached_done` is true iff this episode ended via RETREAT→DONE or
        # RETREAT→PREGRASP boundary (i.e. not aborted).
        self.reached_done = not aborted


class _ClassifiedEpisode:
    """Adapter for success_check.classify_episode (Protocol _EpisodeView)."""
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
        self._joint_idx: Optional[List[int]] = None  # set on first JointState

        self._seg = Segmenter()
        self._active: Optional[_PendingEpisode] = None
        self._latest_joint: Optional[JointState] = None
        self._latest_goal: Optional[PoseStamped] = None
        self._latest_phase_str: str = "idle"

        # Stats
        self._n_attempted = 0
        self._n_kept      = 0
        self._drops: dict[str, int] = {}

        # Async writer
        self._write_q: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=4)
        self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._writer_thread.start()

        # QoS — BEST_EFFORT, KEEP_LAST(1) for high-rate streams; RELIABLE for phase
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
        self.create_subscription(Control, "/storm_mppi_planner/control",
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
                # Joints not yet present (e.g., gripper-only msg). Keep waiting.
                return
        self._latest_joint = msg

    def _on_goal(self, msg: PoseStamped) -> None:
        self._latest_goal = msg
        # Capture first PREGRASP goal of the active episode for direction classification.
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
        # If an active episode hasn't yet seen a goal, skip the row (rare; first tick).
        if self._latest_goal is None:
            return

        idx = self._joint_idx
        q_meas  = np.array([self._latest_joint.position[i] for i in idx], dtype=np.float64)
        dq_meas = np.array([self._latest_joint.velocity[i] for i in idx], dtype=np.float64) \
            if len(self._latest_joint.velocity) >= max(idx) + 1 else np.zeros(7, dtype=np.float64)

        q_cmd  = np.asarray(msg.initial_state.joint_state.position, dtype=np.float64)
        dq_cmd = np.asarray(msg.initial_state.joint_state.velocity, dtype=np.float64)
        if q_cmd.size != 7:
            return  # malformed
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
            return
        try:
            direction = classify_direction(
                fe.first_pregrasp_goal_xy, A_xy=self._A_xy, B_xy=self._B_xy
            )
        except ValueError:
            self._bump_drop("ambiguous_direction")
            return

        cls_view = _ClassifiedEpisode(fe, direction)
        verdict = classify_episode(cls_view, min_ticks=self._min_ticks)
        if verdict != "keep":
            self._bump_drop(verdict)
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
        # Best-effort: hash the storm world yaml referenced by the bridge node's
        # storm_world parameter. If unavailable (e.g., test mode), return "unknown".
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

    # Declare ROS params on a temporary node to read them, then build RecorderNode.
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
```

- [ ] **Step 4: Run integration test to verify it passes**

```bash
cd /workspace/ros2_ws && colcon build --symlink-install --packages-select mppi_dataset_recorder && source install/setup.bash
pytest src/mppi_dataset_recorder/test/integration/test_recorder_node_offline.py -v
```
Expected: test passes; one `ep_0000.h5` file is written and validated.

- [ ] **Step 5: Run all unit + integration tests together as a sanity check**

```bash
cd /workspace/ros2_ws && colcon test --packages-select mppi_dataset_recorder --event-handlers console_direct+
colcon test-result --verbose --test-result-base build/mppi_dataset_recorder
```
Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
git -C /workspace add ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/recorder_node.py \
                     ros2_ws/src/mppi_dataset_recorder/test/integration/test_recorder_node_offline.py
git -C /workspace commit -m "mppi_dataset_recorder: ROS 2 node + offline integration test"
```

---

## Task 8: Validator CLI

**Goal:** A small CLI that opens one HDF5 file and reports schema violations. Used in the smoke test and by humans to spot-check episodes.

**Files:**
- Create: `ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/validate.py`

- [ ] **Step 1: Implement validator**

`ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/validate.py`:
```python
"""CLI: open one ep_NNNN.h5 and check it conforms to spec §6.2."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

REQUIRED_DATASETS = {
    "t":         ((1,), np.float64),
    "q_meas":    ((2,), np.float64),
    "dq_meas":   ((2,), np.float64),
    "q_cmd":     ((2,), np.float64),
    "dq_cmd":    ((2,), np.float64),
    "tau_ff":    ((2,), np.float64),
    "goal_pose": ((2,), np.float64),
    "phase":     ((1,), np.uint8),
}

REQUIRED_ATTRS = [
    "success", "direction", "n_ticks", "duration_sec",
    "control_dt", "recorder_version", "A_xy", "B_xy", "min_ticks",
]


def validate_file(path: Path) -> list[str]:
    issues: list[str] = []
    with h5py.File(path, "r") as f:
        for name, (rank_shape, dtype) in REQUIRED_DATASETS.items():
            if name not in f:
                issues.append(f"missing dataset: {name}")
                continue
            d = f[name]
            if d.ndim != len(rank_shape):
                issues.append(f"{name}: ndim={d.ndim}, expected {len(rank_shape)}")
            if d.dtype != dtype:
                issues.append(f"{name}: dtype={d.dtype}, expected {dtype}")
        # Per-tick datasets must agree on T
        if "t" in f:
            T = f["t"].shape[0]
            for name in ("q_meas", "dq_meas", "q_cmd", "dq_cmd",
                         "tau_ff", "goal_pose", "phase"):
                if name in f and f[name].shape[0] != T:
                    issues.append(f"{name}: T={f[name].shape[0]} disagrees with t.T={T}")
        for a in REQUIRED_ATTRS:
            if a not in f.attrs:
                issues.append(f"missing attr: {a}")
        # Sanity
        if "n_ticks" in f.attrs and "t" in f:
            if int(f.attrs["n_ticks"]) != f["t"].shape[0]:
                issues.append("n_ticks attr disagrees with t length")
    return issues


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    args = p.parse_args(argv)

    if not args.path.exists():
        print(f"file not found: {args.path}", file=sys.stderr)
        return 2

    issues = validate_file(args.path)
    if issues:
        print(f"INVALID: {args.path}", file=sys.stderr)
        for i in issues:
            print(f"  - {i}", file=sys.stderr)
        return 1
    print(f"OK: {args.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Quick manual smoke against an integration-test artifact**

```bash
cd /workspace/ros2_ws && colcon build --symlink-install --packages-select mppi_dataset_recorder && source install/setup.bash

# Re-run integration test to leave a fresh artifact
pytest src/mppi_dataset_recorder/test/integration/test_recorder_node_offline.py -v -s

# Validate one of the produced files (path printed by pytest tmp_path)
# Or use a hand-rolled file:
python3 - <<'PY'
import h5py, numpy as np, tempfile, os
from mppi_dataset_recorder.episode_writer import EpisodeBuffer, write_episode
buf = EpisodeBuffer(start_t=0.0)
for i in range(50):
    buf.append(t_rel=i*0.02, q_meas=np.zeros(7), dq_meas=np.zeros(7),
               q_cmd=np.zeros(7), dq_cmd=np.zeros(7), tau_ff=np.zeros(7),
               goal_pose=np.zeros(7), phase=1)
out = "/tmp/manual_validate.h5"
write_episode(out, buf, attrs=dict(success=True, direction="A2B",
              cycle_index=0, world_yaml_sha="x", control_dt=0.02,
              A_xy=np.array([0.4,-0.3]), B_xy=np.array([0.4,0.3]),
              min_ticks=10))
PY
ros2 run mppi_dataset_recorder validate /tmp/manual_validate.h5
echo "exit=$?"
```
Expected: `OK: /tmp/manual_validate.h5` and exit code 0.

- [ ] **Step 3: Commit**

```bash
git -C /workspace add ros2_ws/src/mppi_dataset_recorder/mppi_dataset_recorder/validate.py
git -C /workspace commit -m "mppi_dataset_recorder: validate CLI for HDF5 schema check"
```

---

## Task 9: Launch wrapper + recorder params yaml

**Goal:** `ros2 launch mppi_dataset_recorder collect.launch.py n_cycles:=1000 output_dir:=...` runs the existing demo + the recorder. Default behavior of the demo path (no recorder) remains byte-identical to today.

**Files:**
- Modify (overwrite the placeholder from Task 1): `ros2_ws/src/mppi_dataset_recorder/launch/collect.launch.py`
- Modify (overwrite the placeholder from Task 1): `ros2_ws/src/mppi_dataset_recorder/config/recorder_params.yaml`

- [ ] **Step 1: Write `recorder_params.yaml`**

`ros2_ws/src/mppi_dataset_recorder/config/recorder_params.yaml`:
```yaml
mppi_dataset_recorder:
  ros__parameters:
    # output_dir is overridden by the launch file with a UTC timestamp
    output_dir: "data/episodes/default"
    A_xy: [0.40, -0.30]
    B_xy: [0.40,  0.30]
    min_ticks: 100
```

- [ ] **Step 2: Write the launch wrapper**

`ros2_ws/src/mppi_dataset_recorder/launch/collect.launch.py`:
```python
"""Composes the existing pick_place_sim_isaacsim demo with the recorder.

Usage:
  ros2 launch mppi_dataset_recorder collect.launch.py n_cycles:=1000

By default n_cycles=1000 (≈ 4 h sim time at ~15 s/cycle); the recorder will
keep ~50% of cycles (A→B only) of which most should reach Phase.DONE without
timeout. See spec §8 for volume estimates.
"""
from datetime import datetime, timezone
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _setup(context, *args, **kwargs):
    n_cycles_str   = LaunchConfiguration("n_cycles").perform(context)
    output_dir_str = LaunchConfiguration("output_dir").perform(context)
    min_ticks_str  = LaunchConfiguration("min_ticks").perform(context)
    A_xy_str       = LaunchConfiguration("A_xy").perform(context)
    B_xy_str       = LaunchConfiguration("B_xy").perform(context)

    Path(output_dir_str).mkdir(parents=True, exist_ok=True)

    demo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            FindPackageShare("storm_pick_place_demo"),
            "/launch/pick_place_sim_isaacsim.launch.py",
        ]),
        launch_arguments={
            "armed":       "true",
            "with_rviz":   LaunchConfiguration("with_rviz"),
            "gz_headless": "true",
            "task":        "floor",
            "n_cycles":    n_cycles_str,
        }.items(),
    )

    recorder = Node(
        package="mppi_dataset_recorder",
        executable="recorder_node",
        name="mppi_dataset_recorder",
        output="screen",
        parameters=[{
            "output_dir": output_dir_str,
            "A_xy":       [float(x) for x in A_xy_str.strip("[] ").split(",")],
            "B_xy":       [float(x) for x in B_xy_str.strip("[] ").split(",")],
            "min_ticks":  int(min_ticks_str),
        }],
    )

    return [demo_launch, recorder]


def generate_launch_description() -> LaunchDescription:
    default_out = f"data/episodes/{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    return LaunchDescription([
        DeclareLaunchArgument("n_cycles",   default_value="1000"),
        DeclareLaunchArgument("output_dir", default_value=default_out),
        DeclareLaunchArgument("min_ticks",  default_value="100"),
        DeclareLaunchArgument("A_xy",       default_value="[0.40, -0.30]"),
        DeclareLaunchArgument("B_xy",       default_value="[0.40,  0.30]"),
        DeclareLaunchArgument("with_rviz",  default_value="false"),
        OpaqueFunction(function=_setup),
    ])
```

- [ ] **Step 3: Wire `n_cycles` into the demo launch path**

The wrapper above passes `n_cycles` through to the demo launch as a launch argument. The demo launch must therefore declare and consume it. Edit `ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py`:

1. **Add a launch argument.** Near the other `DeclareLaunchArgument` calls, add:
   ```python
   DeclareLaunchArgument(
       "n_cycles",
       default_value="-1",
       description="If > 0, finalize Phase.DONE after this many cycles. -1 = preserve loop_forever.",
   ),
   ```

2. **Forward it to the task-manager node.** Find the `Node(...)` block that launches `pick_place_task_manager_node` (search the file: `grep -n pick_place_task_manager_node`). On its `parameters=` list, add an entry alongside the existing yaml:
   ```python
   from launch_ros.parameter_descriptions import ParameterValue
   ...
   parameters=[
       <existing entries>,
       {"n_cycles": ParameterValue(LaunchConfiguration("n_cycles"), value_type=int)},
   ],
   ```
   `ParameterValue(..., value_type=int)` is required because `LaunchConfiguration` substitutions are strings by default.

Read `pick_place_sim_isaacsim.launch.py` first to find the exact node block and existing imports — do not guess.

- [ ] **Step 4: Build everything**

```bash
cd /workspace/ros2_ws && colcon build --symlink-install --packages-select storm_pick_place_demo mppi_dataset_recorder && source install/setup.bash
```
Expected: both packages build cleanly.

- [ ] **Step 5: Smoke-validate the launch syntax (no Isaac Sim)**

```bash
ros2 launch mppi_dataset_recorder collect.launch.py --print-description n_cycles:=2 with_rviz:=false output_dir:=/tmp/smoke_print
```
Expected: launch description prints without errors. (We are not actually running it yet.)

- [ ] **Step 6: Commit**

```bash
git -C /workspace add ros2_ws/src/mppi_dataset_recorder/launch/collect.launch.py \
                     ros2_ws/src/mppi_dataset_recorder/config/recorder_params.yaml \
                     ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py
git -C /workspace commit -m "mppi_dataset_recorder: launch wrapper with n_cycles override"
```

---

## Task 10: Smoke test, README, and acceptance gate

**Goal:** Full-stack smoke test that actually launches the demo for 2 cycles and produces a valid HDF5. Documents how to run a real collection.

**Files:**
- Create: `ros2_ws/src/mppi_dataset_recorder/test/integration/test_collect_smoke.sh`
- Create: `ros2_ws/src/mppi_dataset_recorder/README.md`

- [ ] **Step 1: Write the smoke test script**

`ros2_ws/src/mppi_dataset_recorder/test/integration/test_collect_smoke.sh`:
```bash
#!/usr/bin/env bash
# Full-stack smoke test: launch the demo for 2 cycles, verify HDF5 output.
# This is NOT part of `colcon test` — it requires Isaac Sim to be installed.
set -euo pipefail

OUT=${OUT:-/tmp/mppi_recorder_smoke}
rm -rf "$OUT"
mkdir -p "$OUT"

source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

# Launch in background; redirect to log
ros2 launch mppi_dataset_recorder collect.launch.py \
    n_cycles:=2 with_rviz:=false output_dir:="$OUT" \
    > "$OUT/launch.log" 2>&1 &
LAUNCH_PID=$!
trap 'kill -INT $LAUNCH_PID 2>/dev/null || true; wait $LAUNCH_PID 2>/dev/null || true' EXIT

# Wait for at least one episode file or 240s timeout
deadline=$(( $(date +%s) + 240 ))
while [ $(date +%s) -lt $deadline ]; do
    if compgen -G "$OUT/ep_*.h5" > /dev/null; then
        echo "Found episode file:"
        ls -la "$OUT"/ep_*.h5
        break
    fi
    sleep 5
done

if ! compgen -G "$OUT/ep_*.h5" > /dev/null; then
    echo "FAIL: no episode file produced within 240s. Tail of launch log:"
    tail -100 "$OUT/launch.log"
    exit 1
fi

# Validate the first file
FIRST=$(ls "$OUT"/ep_*.h5 | head -1)
ros2 run mppi_dataset_recorder validate "$FIRST"
echo "SMOKE PASSED: $FIRST"
```

```bash
chmod +x /workspace/ros2_ws/src/mppi_dataset_recorder/test/integration/test_collect_smoke.sh
```

- [ ] **Step 2: Run the smoke test**

```bash
bash /workspace/ros2_ws/src/mppi_dataset_recorder/test/integration/test_collect_smoke.sh
```
Expected: `SMOKE PASSED: /tmp/mppi_recorder_smoke/ep_0000.h5` (the test should produce at least one A→B episode in 2 cycles; if it produces none because both cycles happened to be B→A, re-run with `n_cycles:=4`).

If the smoke test fails: investigate the log at `/tmp/mppi_recorder_smoke/launch.log`. Most likely failure modes are missing topic name (recheck `/storm_mppi_planner/control` in `ros2 topic list`) or unexpected joint names in `/joint_states`.

- [ ] **Step 3: Write README**

`ros2_ws/src/mppi_dataset_recorder/README.md`:
```markdown
# mppi_dataset_recorder

Passive ROS 2 node that records successful A→B pick-and-place trajectories
from `storm_pick_place_demo` into per-episode HDF5 files for diffuser
behavioral-cloning training.

See `docs/superpowers/specs/2026-04-27-mppi-diffuser-dataset-collection-design.md`
for the full design spec.

## Run a collection

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

ros2 launch mppi_dataset_recorder collect.launch.py \
    n_cycles:=1000 \
    output_dir:=$HOME/data/cosmik_diffuser/run_$(date +%Y%m%d_%H%M%S)
```

Expected output: ~400 successful A→B episodes in ~4 hours, ~450 MB on disk.
The recorder logs a rolling per-50-cycle summary so you can monitor health.

## Inspect one episode

```bash
ros2 run mppi_dataset_recorder validate path/to/ep_0042.h5
python3 - <<'PY'
import h5py, numpy as np
f = h5py.File("path/to/ep_0042.h5", "r")
print("attrs:", dict(f.attrs))
print("q_cmd shape:", f["q_cmd"].shape)
print("phases:", np.unique(f["phase"][:]))
PY
```

## Run the unit test suite

```bash
cd /workspace/ros2_ws
colcon test --packages-select mppi_dataset_recorder --event-handlers console_direct+
```

## Run the smoke test (requires Isaac Sim)

```bash
bash /workspace/ros2_ws/src/mppi_dataset_recorder/test/integration/test_collect_smoke.sh
```
```

- [ ] **Step 4: Acceptance gate — final check against spec §9.5**

Run all four checks in spec §9.5:

```bash
# 1. unit tests
cd /workspace/ros2_ws && colcon test --packages-select mppi_dataset_recorder --event-handlers console_direct+
colcon test-result --verbose --test-result-base build/mppi_dataset_recorder

# 2. smoke test
bash src/mppi_dataset_recorder/test/integration/test_collect_smoke.sh
```

Steps 3 and 4 from §9.5 (real run with 1000 cycles + manual inspection) require ~4 hours of unattended sim time and human-in-the-loop visual inspection. Defer those to actual data collection — they are not part of this implementation plan.

- [ ] **Step 5: Final commit**

```bash
git -C /workspace add ros2_ws/src/mppi_dataset_recorder/test/integration/test_collect_smoke.sh \
                     ros2_ws/src/mppi_dataset_recorder/README.md
git -C /workspace commit -m "mppi_dataset_recorder: smoke test + README + acceptance gate"
```

---

## Self-review (run these against the plan before handoff)

**Spec coverage check** (§-by-§ from the spec):

| Spec section | Implemented in |
|---|---|
| §1 goal & X/Y shapes | Tasks 5 (writer schema), 7 (recorder fills q_cmd, goal_pose) |
| §1.1 design choices | Encoded in Task 5 schema + Task 7 callback |
| §2 non-goals | N/A (negative space) |
| §3 nominal control reference | N/A (background) |
| §4 architecture | Tasks 1, 6, 7, 9 |
| §4.1 task manager edits | Task 6 |
| §4.2 package layout | Task 1 |
| §4.3 zero-impact when off | Task 6 default `n_cycles=-1` preserves current behavior; recorder is a separate process |
| §5.1 hot path | Task 7 `_on_control` |
| §5.2 cycle segmentation | Task 2 |
| §5.3 direction classification | Task 3 |
| §5.4 success classification | Task 4 |
| §5.5 async write path | Task 7 (`_writer_loop`) |
| §6 on-disk format | Task 5 |
| §7 orchestration | Tasks 6 (n_cycles) + 9 (launch) |
| §8 volumes | informational |
| §9.1 unit tests | Tasks 2, 3, 4, 5 |
| §9.2 offline integration | Task 7 |
| §9.3 smoke test | Task 10 |
| §9.4 live sanity log | Task 7 (`_log_summary`) |
| §9.5 acceptance | Task 10 step 4 |
| §10 resolved facts | hard-coded in Task 7 (topic name) and config defaults (A_xy, B_xy) |

No spec sections are uncovered.

**Type/name consistency check:** `PHASE_ENUM`, `Segmenter`, `SegmentEvent`, `EpisodeBuffer`, `write_episode`, `RECORDER_VERSION`, `classify_direction`, `classify_episode`, `RecorderNode` — all referenced names match between definitions and call sites.

**Placeholder scan:** No "TODO", "TBD", "implement later" anywhere. Two known unknowns are explicitly handled inline in Task 6 step 1 ("if line numbers shift, adapt") and Task 9 step 3 ("read the demo launch first to find the exact node block, do not guess") — these instruct the implementer how to resolve, not when to skip.
