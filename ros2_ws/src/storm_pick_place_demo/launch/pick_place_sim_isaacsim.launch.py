from pathlib import Path

from launch import LaunchContext, LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    SetLaunchConfiguration,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_entity import LaunchDescriptionEntity
from launch.substitutions import Command, EnvironmentVariable, FindExecutable, LaunchConfiguration, PathJoinSubstitution, TextSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from agimus_demos_common.launch_utils import generate_default_franka_args, generate_include_launch
from agimus_demos_common.static_transform_publisher_node import static_transform_publisher_node

_TASK_TO_FILES: dict[str, tuple] = {
    "floor": (
        "object_manager_params.yaml",
        "pick_place_task_manager_params.yaml",
        "pick_place_world.yml",
    ),
    "shelf": (
        "object_manager_params_shelf.yaml",
        "pick_place_task_manager_params_shelf.yaml",
        "pick_place_world_shelf.yml",
    ),
    "shelf_mustard_retreat": (
        "object_manager_params_shelf_mustard.yaml",
        "pick_place_task_manager_params_shelf_mustard_retreat.yaml",
        "pick_place_world_shelf.yml",
    ),
    "shelf_mustard_direct": (
        "object_manager_params_shelf_mustard.yaml",
        "pick_place_task_manager_params_shelf_mustard_direct.yaml",
        "pick_place_world_shelf.yml",
    ),
    "shelf_tomato": (
        "object_manager_params_shelf_tomato.yaml",
        "pick_place_task_manager_params_shelf_tomato.yaml",
        "pick_place_world_shelf_tomato.yml",
        "franka_reacher_vanilla_tomato.yml",
        "storm_mppi_planner_params_diff_tomato.yaml",
    ),
}


def launch_setup(context: LaunchContext, *args, **kwargs) -> list[LaunchDescriptionEntity]:
    arm_id = LaunchConfiguration("arm_id")
    armed = LaunchConfiguration("armed")
    with_rviz = LaunchConfiguration("with_rviz")
    armed_param = ParameterValue(armed, value_type=bool)

    # Force simulation mode for this launch file (agimus uses Gazebo).
    set_sim_cfg = [
        SetLaunchConfiguration("use_gazebo", "true"),
        SetLaunchConfiguration("use_rviz", with_rviz),
        SetLaunchConfiguration("robot_ip", ""),
    ]

    rviz_cfg = PathJoinSubstitution([FindPackageShare("storm_pick_place_demo"), "rviz", "pick_place.rviz"])
    lfc_params = PathJoinSubstitution(
        [FindPackageShare("storm_pick_place_demo"), "config", "linear_feedback_controller_params.yaml"]
    )

    franka_robot_launch = generate_include_launch(
        "franka_common_lfc.launch.py",
        extra_launch_arguments={"rviz_config_path": rviz_cfg, "linear_feedback_controller_params": lfc_params},
    )

    env_xacro = PathJoinSubstitution(
        [FindPackageShare("storm_pick_place_demo"), "urdf", "environment.urdf.xacro"]
    )
    environment_description = ParameterValue(
        Command([PathJoinSubstitution([FindExecutable(name="xacro")]), " ", env_xacro]),
        value_type=str,
    )
    environment_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="environment_publisher",
        output="screen",
        remappings=[("robot_description", "environment_description")],
        parameters=[{"robot_description": environment_description, "use_sim_time": True}],
    )

    task_str = context.perform_substitution(LaunchConfiguration("task"))
    task_files = _TASK_TO_FILES[task_str]
    obj_basename, task_basename, world_basename = task_files[0], task_files[1], task_files[2]
    storm_task_file_override = task_files[3] if len(task_files) > 3 else None
    diff_bridge_override = task_files[4] if len(task_files) > 4 else None

    arm_id_str = context.perform_substitution(arm_id)
    base_frame = f"{arm_id_str}_link0"
    tf_env = static_transform_publisher_node(
        frame_id=base_frame,
        child_frame_id="robot_attachment_link",
        xyz=(0.0, 0.0, 0.0),
        rot_xyzw=(0.0, 0.0, 0.0, 1.0),
    )

    wait_for_non_zero_joints_node = Node(
        package="agimus_demos_common",
        executable="wait_for_non_zero_joints_node",
        parameters=[{"use_sim_time": True}],
        output="screen",
    )

    obj_yaml = PathJoinSubstitution(
        [FindPackageShare("storm_pick_place_demo"), "config", obj_basename]
    )
    object_manager_node = Node(
        package="storm_pick_place_demo",
        executable="object_manager_node",
        name="object_manager",
        parameters=[{"use_sim_time": True}, obj_yaml],
        output="screen",
    )

    diff_str = context.perform_substitution(LaunchConfiguration("diff"))
    pth_str = context.perform_substitution(LaunchConfiguration("pth"))
    controller_str = context.perform_substitution(LaunchConfiguration("controller"))
    if pth_str == "true" and diff_str != "true":
        raise RuntimeError("pth:=true requires diff:=true because PTH-MPPI scales diffusion-guided MPPI rollouts.")
    if controller_str == "diff_spline" and diff_str != "true":
        raise RuntimeError("controller:=diff_spline requires diff:=true.")
    if controller_str == "diff_spline" and pth_str == "true":
        raise RuntimeError("controller:=diff_spline executes the diffusion spline directly; pth:=true is meaningless.")
    if pth_str == "true":
        storm_task_file = "franka_reacher_pth.yml"
    elif diff_str == "true":
        storm_task_file = "franka_reacher_diff.yml"
    elif storm_task_file_override:
        storm_task_file = storm_task_file_override
    else:
        storm_task_file = "franka_reacher_vanilla.yml"
    bridge_yaml_basename = (
        "storm_mppi_planner_params_diff.yaml" if diff_str == "true"
        else "storm_mppi_planner_params.yaml"
    )
    storm_yaml = PathJoinSubstitution(
        [FindPackageShare("storm_agimus_bridge"), "config", bridge_yaml_basename]
    )
    viz_rollouts_str = context.perform_substitution(LaunchConfiguration("viz_rollouts"))
    viz_rollouts_param = {"viz_rollouts.enabled": viz_rollouts_str == "true"}
    pth_scale_mode = context.perform_substitution(LaunchConfiguration("pth_scale_mode"))
    pth_apply_to = context.perform_substitution(LaunchConfiguration("pth_apply_to"))
    pth_param = {
        "pth_mppi.enabled": pth_str == "true",
        "pth_mppi.scale_mode": pth_scale_mode,
        "pth_mppi.apply_to": pth_apply_to,
    }
    storm_planner_params = [
        {"use_sim_time": True},
        storm_yaml,
        {
            "armed": armed_param,
            "storm_world": world_basename,
            "storm_task_file": storm_task_file,
        },
        viz_rollouts_param,
        pth_param,
    ]
    if diff_str == "true" and diff_bridge_override:
        diff_override_yaml = PathJoinSubstitution(
            [FindPackageShare("storm_agimus_bridge"), "config", diff_bridge_override]
        )
        storm_planner_params.append(diff_override_yaml)
    planner_executable = (
        "diff_spline_executor_node" if controller_str == "diff_spline"
        else "storm_mppi_planner_node"
    )
    planner_name = (
        "diff_spline_executor" if controller_str == "diff_spline"
        else "storm_mppi_planner"
    )
    storm_planner_node = Node(
        package="storm_agimus_bridge",
        executable=planner_executable,
        name=planner_name,
        parameters=storm_planner_params,
        output="screen",
        remappings=[("robot_description", "robot_description_with_collision")],
    )

    task_yaml = PathJoinSubstitution(
        [FindPackageShare("storm_pick_place_demo"), "config", task_basename]
    )
    n_cycles_param = ParameterValue(LaunchConfiguration("n_cycles"), value_type=int)
    task_node = Node(
        package="storm_pick_place_demo",
        executable="pick_place_task_manager_node",
        name="pick_place_task_manager",
        parameters=[
            {"use_sim_time": True},
            task_yaml,
            {
                "armed": armed_param,
                "auto_start": armed_param,
                "loose_postgrasp_retreat": pth_str == "true",
            },
            {"n_cycles": n_cycles_param},
        ],
        output="screen",
    )

    start_stack_on_ready = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=wait_for_non_zero_joints_node,
            on_exit=[
                object_manager_node,
                storm_planner_node,
                task_node,
            ],
        )
    )

    # Ensure STORM is importable from ROS nodes and from STORM's spawned MPPI optimization process.
    # Always also include pb_diff paths so `import diffuser` works when diff_warmstart=true.
    storm_root = str(Path("/workspace/storm"))
    pb_diff_paths = "/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs"
    set_storm_env = [
        SetEnvironmentVariable("STORM_ROOT", storm_root),
        SetEnvironmentVariable(
            "PYTHONPATH",
            [
                TextSubstitution(text=storm_root + ":" + pb_diff_paths + ":"),
                EnvironmentVariable("PYTHONPATH"),
            ],
        ),
    ]

    return [
        *set_storm_env,
        *set_sim_cfg,
        franka_robot_launch,
        environment_publisher_node,
        tf_env,
        wait_for_non_zero_joints_node,
        start_stack_on_ready,
    ]


def generate_launch_description():
    declared_arguments = [
        DeclareLaunchArgument(
            "armed",
            default_value="true",
            description="Arm the demo (publish commands and operate gripper).",
            choices=["true", "false"],
        ),
        DeclareLaunchArgument(
            "with_rviz",
            default_value="true",
            description="Launch RViz2 (disable for headless smoke tests).",
            choices=["true", "false"],
        ),
        DeclareLaunchArgument(
            "task",
            default_value="floor",
            description="Goal selector: 'floor' (in front of shelf) or 'shelf' (middle-slab top).",
            choices=list(_TASK_TO_FILES.keys()),
        ),
        DeclareLaunchArgument(
            "n_cycles",
            default_value="-1",
            description="If > 0, finalize Phase.DONE after this many cycles. -1 = preserve loop_forever.",
        ),
        DeclareLaunchArgument(
            "diff",
            default_value="false",
            description="Enable diffusion warm-start of MPPI (intended for shelf_mustard tasks).",
            choices=["true", "false"],
        ),
        DeclareLaunchArgument(
            "controller",
            default_value="mppi",
            description="Arm controller: mppi=STORM MPPI, diff_spline=execute the diffusion spline directly (no MPPI).",
            choices=["mppi", "diff_spline"],
        ),
        DeclareLaunchArgument(
            "pth",
            default_value="false",
            description="Enable PTH-MPPI exploration scaling; requires diff:=true.",
            choices=["true", "false"],
        ),
        DeclareLaunchArgument(
            "pth_scale_mode",
            default_value="per_joint",
            description="PTH-MPPI scale mode: scalar=Phase 1, per_joint=Phase 2/3.",
            choices=["scalar", "per_joint"],
        ),
        DeclareLaunchArgument(
            "pth_apply_to",
            default_value="dense",
            description="PTH-MPPI application point: dense=Phase 2, knot=Phase 3B.",
            choices=["dense", "knot"],
        ),
        DeclareLaunchArgument(
            "viz_rollouts",
            default_value="false",
            description="Publish top-K MPPI rollouts as RViz line strips (debugging; ~10 Hz).",
            choices=["true", "false"],
        ),
    ]
    return LaunchDescription(declared_arguments + generate_default_franka_args() + [OpaqueFunction(function=launch_setup)])
