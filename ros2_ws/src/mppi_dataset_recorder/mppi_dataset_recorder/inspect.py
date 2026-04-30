"""CLI: plot one ep_NNNN.h5 to sanity-check the recorded trajectory.

Shows: ee xy trace, phase timeline, per-joint q_meas vs q_cmd with phase
background. Prints summary attrs to stdout.

Usage:
  ros2 run mppi_dataset_recorder inspect <ep_file.h5> [--save out.png] [--no-show]
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np

PHASE_NAMES = {
    0: "idle", 1: "pregrasp", 2: "grasp", 3: "close_gripper",
    4: "lift", 5: "preplace", 6: "place", 7: "open_gripper",
    8: "retreat", 9: "done", 10: "home",
}
PHASE_COLORS = {
    1: "#bee9e8",  # pregrasp
    2: "#62b6cb",  # grasp
    3: "#1b4965",  # close_gripper
    4: "#cae9ff",  # lift
    5: "#ffc8a2",  # preplace
    6: "#dd6e42",  # place
    7: "#ffd166",  # open_gripper
    8: "#9ad7d0",  # retreat
}


def _load(path: Path):
    with h5py.File(path, "r") as f:
        attrs = {k: v for k, v in f.attrs.items()}
        names = ["t", "q_meas", "q_cmd", "dq_meas", "dq_cmd",
                 "tau_ff", "goal_pose", "phase"]
        data = {k: f[k][:] for k in names if k in f}
    return attrs, data


def _phase_segments(t, phase):
    """Yield (phase_int, t_start, t_end) for contiguous runs of the same phase."""
    if len(phase) == 0:
        return
    cur = int(phase[0])
    start_idx = 0
    for i in range(1, len(phase)):
        if int(phase[i]) != cur:
            yield cur, float(t[start_idx]), float(t[i])
            cur = int(phase[i])
            start_idx = i
    yield cur, float(t[start_idx]), float(t[-1])


def _attr_str(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _print_summary(path: Path, attrs: dict, data: dict) -> None:
    t = data["t"]
    phases_seen = sorted(set(int(p) for p in data["phase"]))
    q_err = data["q_cmd"] - data["q_meas"]
    print(f"Episode: {path.name}")
    print(f"  direction:    {_attr_str(attrs.get('direction', '?'))}")
    print(f"  cycle_index:  {_attr_str(attrs.get('cycle_index', '?'))}")
    print(f"  ticks:        {len(t)}  (duration {t[-1]:.2f}s, "
          f"control_dt={_attr_str(attrs.get('control_dt', '?'))})")
    print(f"  A_xy / B_xy:  {_attr_str(attrs.get('A_xy', []))} / "
          f"{_attr_str(attrs.get('B_xy', []))}")
    print(f"  phases seen:  {[PHASE_NAMES.get(p, str(p)) for p in phases_seen]}")
    print(f"  max |q_cmd - q_meas| per joint: "
          f"{np.max(np.abs(q_err), axis=0).round(4).tolist()}")


def _plot(path: Path, attrs: dict, data: dict):
    import matplotlib.pyplot as plt
    t = data["t"]
    q_meas = data["q_meas"]
    q_cmd = data["q_cmd"]
    goal = data["goal_pose"]
    phase = data["phase"]

    fig = plt.figure(figsize=(15, 18))
    gs = fig.add_gridspec(9, 2, height_ratios=[4.0, 0.4] + [1.0] * 7,
                          width_ratios=[2.4, 1.0],
                          hspace=0.4, wspace=0.18)
    direction = _attr_str(attrs.get("direction", "?"))
    fig.suptitle(
        f"{path.name}  direction={direction}  ticks={len(t)}  "
        f"duration={t[-1]:.1f}s",
        fontsize=12, y=0.995,
    )

    # Row 0 left: 3D ee xyz trajectory, colored by phase
    ax_xyz = fig.add_subplot(gs[0, 0], projection="3d")
    A = np.asarray(attrs.get("A_xy", [np.nan, np.nan]))
    B = np.asarray(attrs.get("B_xy", [np.nan, np.nan]))
    # Color each segment of the trajectory by its phase
    for ph_int, t_s, t_e in _phase_segments(t, phase):
        mask = (t >= t_s) & (t <= t_e)
        seg = goal[mask]
        if len(seg) >= 2:
            color = PHASE_COLORS.get(ph_int, "#888888")
            ax_xyz.plot(seg[:, 0], seg[:, 1], seg[:, 2],
                        color=color, lw=2.0,
                        label=PHASE_NAMES.get(ph_int, "?"))
    z_floor = float(np.min(goal[:, 2]))
    ax_xyz.scatter([A[0]], [A[1]], [z_floor], marker="s", s=80,
                   c="green", label="A", depthshade=False)
    ax_xyz.scatter([B[0]], [B[1]], [z_floor], marker="s", s=80,
                   c="red", label="B", depthshade=False)
    ax_xyz.scatter([goal[0, 0]], [goal[0, 1]], [goal[0, 2]],
                   marker="o", s=60, c="black", label="t=0",
                   depthshade=False)
    ax_xyz.scatter([goal[-1, 0]], [goal[-1, 1]], [goal[-1, 2]],
                   marker="X", s=70, c="black", label="t=end",
                   depthshade=False)
    ax_xyz.set_xlabel("x [m]")
    ax_xyz.set_ylabel("y [m]")
    ax_xyz.set_zlabel("z [m]")
    ax_xyz.set_title("ee goal xyz (colored by phase)")
    # Make the 3D box use its allocated cell space
    ax_xyz.set_box_aspect((1.4, 1.4, 1.0))
    # Move legend outside the plot area so it doesn't cover the trajectory
    ax_xyz.legend(loc="upper left", bbox_to_anchor=(-0.18, 1.0),
                  fontsize=8, frameon=True)
    # A nice default viewing angle for franka workspace traces
    ax_xyz.view_init(elev=22, azim=-58)

    # Row 0 right: text summary panel
    ax_txt = fig.add_subplot(gs[0, 1])
    ax_txt.axis("off")
    q_err = data["q_cmd"] - data["q_meas"]
    max_err = np.max(np.abs(q_err), axis=0)
    summary_lines = [
        f"file:        {path.name}",
        f"direction:   {direction}",
        f"cycle_index: {_attr_str(attrs.get('cycle_index', '?'))}",
        f"ticks:       {len(t)}",
        f"duration:    {t[-1]:.2f} s",
        f"control_dt:  {_attr_str(attrs.get('control_dt', '?'))}",
        f"A_xy:        {_attr_str(attrs.get('A_xy', []))}",
        f"B_xy:        {_attr_str(attrs.get('B_xy', []))}",
        f"min_ticks:   {_attr_str(attrs.get('min_ticks', '?'))}",
        f"recorder:    v{_attr_str(attrs.get('recorder_version', '?'))}",
        "",
        "max |q_cmd - q_meas| per joint [rad]:",
    ] + [f"  q{i+1}: {max_err[i]:.4f}" for i in range(7)]
    ax_txt.text(0.0, 0.98, "\n".join(summary_lines),
                family="monospace", fontsize=10, va="top", ha="left",
                transform=ax_txt.transAxes)

    # Row 1 (full width): phase strip
    ax_phase = fig.add_subplot(gs[1, :])
    for ph_int, t_s, t_e in _phase_segments(t, phase):
        color = PHASE_COLORS.get(ph_int, "#cccccc")
        ax_phase.axvspan(t_s, t_e, color=color, alpha=0.95)
        if t_e - t_s > 0.5:
            ax_phase.text((t_s + t_e) / 2, 0.5,
                          PHASE_NAMES.get(ph_int, "?"),
                          ha="center", va="center", fontsize=8)
    ax_phase.set_xlim(float(t[0]), float(t[-1]))
    ax_phase.set_ylim(0, 1)
    ax_phase.set_yticks([])
    ax_phase.set_xticks([])
    ax_phase.set_ylabel("phase", fontsize=8)

    # Rows 2-8: per-joint q_meas vs q_cmd (full width)
    for j in range(7):
        ax = fig.add_subplot(gs[2 + j, :], sharex=ax_phase)
        for ph_int, t_s, t_e in _phase_segments(t, phase):
            color = PHASE_COLORS.get(ph_int, "#cccccc")
            ax.axvspan(t_s, t_e, color=color, alpha=0.18)
        ax.plot(t, q_meas[:, j], "-b", lw=1.0,
                label="q_meas" if j == 0 else None)
        ax.plot(t, q_cmd[:, j], "--r", lw=1.0,
                label="q_cmd" if j == 0 else None)
        ax.set_ylabel(f"q{j+1} [rad]", fontsize=9)
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(loc="upper right", fontsize=8)
        if j < 6:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("time [s]")

    return fig


def _save_html(path: Path, attrs: dict, data: dict, html_path: str) -> None:
    """Write a self-contained HTML with an interactive 3D xyz trajectory.

    Open in any browser; rotate / zoom / pan with the mouse.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as e:
        raise RuntimeError(
            "plotly is required for --html output. Install with: pip install plotly"
        ) from e

    t = data["t"]
    goal = data["goal_pose"]
    phase = data["phase"]

    fig = go.Figure()

    # Trajectory: one Scatter3d per phase segment so the legend shows phase names
    for ph_int, t_s, t_e in _phase_segments(t, phase):
        mask = (t >= t_s) & (t <= t_e)
        seg = goal[mask]
        if len(seg) >= 2:
            color = PHASE_COLORS.get(ph_int, "#888888")
            fig.add_trace(go.Scatter3d(
                x=seg[:, 0], y=seg[:, 1], z=seg[:, 2],
                mode="lines",
                line=dict(color=color, width=6),
                name=PHASE_NAMES.get(ph_int, "?"),
                hovertemplate="x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>",
            ))

    # A and B markers at the floor
    A = np.asarray(attrs.get("A_xy", [0.0, 0.0]))
    B = np.asarray(attrs.get("B_xy", [0.0, 0.0]))
    z_floor = float(np.min(goal[:, 2]))
    fig.add_trace(go.Scatter3d(
        x=[A[0]], y=[A[1]], z=[z_floor],
        mode="markers+text", marker=dict(size=8, color="green", symbol="square"),
        text=["A"], textposition="top center", name="A",
    ))
    fig.add_trace(go.Scatter3d(
        x=[B[0]], y=[B[1]], z=[z_floor],
        mode="markers+text", marker=dict(size=8, color="red", symbol="square"),
        text=["B"], textposition="top center", name="B",
    ))
    # start / end
    fig.add_trace(go.Scatter3d(
        x=[goal[0, 0]], y=[goal[0, 1]], z=[goal[0, 2]],
        mode="markers", marker=dict(size=6, color="black", symbol="circle"),
        name="t=0",
    ))
    fig.add_trace(go.Scatter3d(
        x=[goal[-1, 0]], y=[goal[-1, 1]], z=[goal[-1, 2]],
        mode="markers", marker=dict(size=7, color="black", symbol="x"),
        name="t=end",
    ))

    direction = _attr_str(attrs.get("direction", "?"))
    fig.update_layout(
        title=(f"{path.name}  direction={direction}  ticks={len(t)}  "
               f"duration={float(t[-1]):.1f}s"),
        scene=dict(
            xaxis_title="x [m]",
            yaxis_title="y [m]",
            zaxis_title="z [m]",
            aspectmode="data",  # respect actual data ranges
        ),
        height=800,
        legend=dict(itemsizing="constant"),
    )

    # include_plotlyjs=True embeds plotly.js (~3 MB) so the HTML works offline.
    fig.write_html(html_path, include_plotlyjs=True, full_html=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="Path to ep_NNNN.h5")
    p.add_argument("--save", default=None, metavar="PATH",
                   help="Save matplotlib figure to PATH (PNG)")
    p.add_argument("--html", default=None, metavar="PATH",
                   help="Save interactive 3D xyz to PATH (standalone HTML; "
                        "open in any browser to orbit/zoom)")
    p.add_argument("--no-show", action="store_true",
                   help="Do not open the matplotlib figure window")
    args = p.parse_args(argv)

    if not args.path.exists():
        print(f"file not found: {args.path}", file=sys.stderr)
        return 2

    has_display = bool(os.environ.get("DISPLAY"))
    headless = args.no_show or not has_display
    import matplotlib
    if headless:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    try:
        attrs, data = _load(args.path)
    except (OSError, RuntimeError) as e:
        print(f"cannot open as HDF5: {args.path}: {e}", file=sys.stderr)
        return 1

    _print_summary(args.path, attrs, data)

    if args.html:
        try:
            _save_html(args.path, attrs, data, args.html)
            print(f"saved interactive HTML to {args.html}")
        except RuntimeError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1

    fig = _plot(args.path, attrs, data)

    save_path = args.save
    if headless and not save_path and not args.html:
        save_path = str(args.path.with_suffix(".png"))
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"saved figure to {save_path}")
    if not args.no_show and has_display:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
