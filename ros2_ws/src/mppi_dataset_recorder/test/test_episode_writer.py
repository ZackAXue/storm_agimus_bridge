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
