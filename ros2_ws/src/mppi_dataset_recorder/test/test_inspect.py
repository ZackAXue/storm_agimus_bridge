"""Smoke tests for the inspect CLI: it should run without error on a valid
episode, print a summary, and produce a non-empty PNG when asked to save."""
import os

import numpy as np

from mppi_dataset_recorder.episode_writer import EpisodeBuffer, write_episode
from mppi_dataset_recorder.inspect import main as inspect_main


def _make_episode(path, n_ticks=300, direction="A2B"):
    buf = EpisodeBuffer(start_t=0.0)
    # Fake but realistic-ish: q_cmd is a smooth ramp, q_meas lags by a small
    # constant offset; phase walks pregrasp→grasp→close→lift→preplace→place→
    # open→retreat in equal blocks.
    phases = [1, 2, 3, 4, 5, 6, 7, 8]
    for i in range(n_ticks):
        ph = phases[(i * len(phases)) // n_ticks]
        q_cmd = np.linspace(0.0, 0.5, 7) * (i / n_ticks)
        q_meas = q_cmd - 0.005
        buf.append(
            t_rel=i * 0.02,
            q_meas=q_meas,
            dq_meas=np.zeros(7),
            q_cmd=q_cmd,
            dq_cmd=np.zeros(7),
            tau_ff=np.zeros(7),
            goal_pose=np.array([0.40, -0.30 + 0.6 * (i / n_ticks),
                                0.20, 0, 0, 0, 1], dtype=np.float64),
            phase=ph,
        )
    write_episode(
        path, buf,
        attrs=dict(
            success=True, direction=direction, cycle_index=0,
            world_yaml_sha="deadbeef", control_dt=0.02,
            A_xy=np.array([0.40, -0.30]), B_xy=np.array([0.40, 0.30]),
            min_ticks=100,
        ),
    )


def test_inspect_runs_and_saves_png(tmp_path, capsys, monkeypatch):
    # Force headless so matplotlib doesn't try to open a window in CI
    monkeypatch.delenv("DISPLAY", raising=False)
    h5 = tmp_path / "ep_0000.h5"
    _make_episode(h5)

    out_png = tmp_path / "out.png"
    rc = inspect_main([str(h5), "--save", str(out_png), "--no-show"])
    assert rc == 0, "inspect should exit 0 on a valid file"
    assert out_png.exists(), "PNG should be written"
    assert out_png.stat().st_size > 1000, "PNG should be non-trivial"

    captured = capsys.readouterr()
    assert "Episode:" in captured.out
    assert "direction:" in captured.out
    assert "phases seen:" in captured.out


def test_inspect_missing_file(tmp_path, capsys):
    rc = inspect_main([str(tmp_path / "nope.h5")])
    assert rc == 2


def test_inspect_invalid_file(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    bad = tmp_path / "junk.h5"
    bad.write_bytes(b"not an hdf5 file")
    rc = inspect_main([str(bad), "--save", str(tmp_path / "x.png"), "--no-show"])
    assert rc == 1


def test_inspect_html_output(tmp_path, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    h5 = tmp_path / "ep_0000.h5"
    _make_episode(h5)
    out_html = tmp_path / "out.html"
    rc = inspect_main([str(h5), "--html", str(out_html), "--no-show"])
    assert rc == 0
    assert out_html.exists()
    text = out_html.read_text()
    # Self-contained HTML with embedded plotly.js
    assert "<html" in text.lower()
    assert "plotly" in text.lower()
    # Trajectory data should be embedded
    assert "Scatter3d" in text or "scatter3d" in text
