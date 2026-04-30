"""Composes the existing pick_place_sim_isaacsim demo with the recorder.

Usage:
  ros2 launch mppi_dataset_recorder collect.launch.py n_cycles:=1000

By default n_cycles=1000 (~ 4 h sim time at ~15 s/cycle); the recorder will
keep ~50% of cycles (A->B only) of which most should reach Phase.DONE without
timeout. See spec section 8 for volume estimates.
"""
from datetime import datetime, timezone
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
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

    recorder_params_yaml = PathJoinSubstitution([
        FindPackageShare("mppi_dataset_recorder"),
        "config", "recorder_params.yaml",
    ])
    recorder = Node(
        package="mppi_dataset_recorder",
        executable="recorder_node",
        name="mppi_dataset_recorder",
        output="screen",
        # YAML provides the base; inline dict overrides with launch-arg values.
        parameters=[
            recorder_params_yaml,
            {
                "output_dir": output_dir_str,
                "A_xy":       [float(x) for x in A_xy_str.strip("[] ").split(",")],
                "B_xy":       [float(x) for x in B_xy_str.strip("[] ").split(",")],
                "min_ticks":  int(min_ticks_str),
            },
        ],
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
