# Repository Guidelines

## Project Structure & Module Organization

This workspace combines ROS 2 pick-and-place code, STORM/MPPI integration, Isaac Lab, and diffusion-planning utilities.

- `ros2_ws/`: ROS 2 workspace sources and launchable packages such as `storm_pick_place_demo` and `storm_agimus_bridge`.
- `pb_diff/`: local diffusion integration. Source is in `pb_diff/diffuser/`, environment shims in `pb_diff/pb_diff_envs/`, and smoke tests in `pb_diff/scripts/`.
- `docs/`: architecture notes, implementation plans, and feature specs.
- `mesh-*/mesh/`: OBJ/MTL obstacle assets used by shelf-world scenarios.
- `data/`: generated datasets and rollout artifacts.
- `IsaacLab/`, `storm/`, and `arm-dp/`: vendored or upstream project trees. Keep changes here intentional and isolated.

## Build, Test, and Development Commands

Run work inside the Docker/ROS environment from `README.md` when possible.

```bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
```

Use these common commands:

- `colcon build --symlink-install` from `/workspace/ros2_ws`: rebuild ROS 2 packages.
- `ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py armed:=true with_rviz:=true gz_headless:=true`: run the default simulated demo.
- `ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py task:=shelf_mustard_retreat armed:=true with_rviz:=true gz_headless:=true`: run the shelf-mustard scenario.
- `cd /workspace/pb_diff && PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs python3 scripts/smoke_load_franka_ph.py`: verify diffusion and precision-head checkpoint loading.

## Coding Style & Naming Conventions

Python code uses 4-space indentation, `snake_case` modules/functions, and `PascalCase` classes. ROS launch/config files should use task names matching launch arguments, for example `shelf_mustard_retreat`. Prefer small, local patches, especially in vendored trees. Keep YAML parameters explicit and clearly named.

## Testing Guidelines

Use focused smoke tests before full simulation. For diffusion work, run the `pb_diff` smoke command above from `/workspace/pb_diff` because checkpoint config paths depend on that working directory. For ROS changes, rebuild, source the install setup, then run the affected `ros2 launch` path manually. Name new test scripts `test_*.py` or `smoke_*.py`.

## Commit & Pull Request Guidelines

Recent commits use short, scoped subjects such as `rviz: add diff warm-start cursor marker display`, `spec: ...`, and `storm_pick_place_demo: ...`. Follow `scope: imperative summary`, keep subjects under roughly 72 characters, and use the body for rationale or test notes.

Pull requests should include the changed subsystem, commands run, relevant launch arguments, linked specs/issues, and screenshots or RViz captures for visualization changes. Call out generated data, checkpoint, mesh, or vendored-tree changes explicitly.

## Security & Configuration Tips

Do not commit secrets, robot IP changes, private checkpoints, or large generated datasets unless they are required artifacts. For real-robot launches, keep `enable_motion:=false` for dry runs until hardware setup and shelf/object alignment are verified.
