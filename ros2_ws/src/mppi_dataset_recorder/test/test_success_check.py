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
