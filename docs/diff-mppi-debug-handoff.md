# Diffusion MPPI Warm-Start Debug Handoff

Date: 2026-05-05

This document summarizes the changes made while debugging diffusion warm-start behavior for:

```bash
cd /workspace/ros2_ws
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true \
  task:=shelf_mustard_direct diff:=true viz_rollouts:=true
```

## Current Observations

- Diffusion reference path visualizes correctly.
- MPPI rollout visualization works, including a thick yellow chosen/mean command path.
- After fixing the command path, the robot can follow the yellow path, but motion is unstable: shaking left/right or up/down.
- A later stateless lookahead experiment caused collapse and was reverted.
- Warm-start gain reduction was also reverted.

## Files Changed

### `/workspace/storm/storm_kit/mpc/control/control_base.py`

Added support for applying a queued `mean_action_override` inside the MPPI child/controller process after the normal STORM shift/reset step:

```python
mean_action_override = getattr(self, "_mean_action_override", None)
if mean_action_override is not None:
    self.mean_action = mean_action_override
    self._mean_action_override = None
```

Reason: assigning `self._storm_task.controller.mean_action` in the ROS parent process did not affect the optimization subprocess.

### `/workspace/storm/storm_kit/mpc/utils/mpc_process_wrapper.py`

Plumbed `mean_action_override` through:

- `ControlProcess.get_command_debug(...)`
- `ControlProcess.get_command(...)`
- `opt_data` sent through `opt_queue`
- `optimize_process(...)`

The override is converted to a CPU tensor before queue transfer and moved to controller tensor args in the child process.

### `/workspace/storm/storm_kit/mpc/task/task_base.py`

Added:

- `self.last_command_buffer`
- `mean_action_override` argument to `get_command(...)`
- forwarding of the override to `ControlProcess`
- storage of returned command buffer for RViz chosen-path visualization

Current diffusion-mode command integration:

- Smooths `qdd_des` with `0.25 * new + 0.75 * previous`
- Slew-limits acceleration by `±0.06` per tick
- Integrates with `command_filter.integrate_acc(qdd_des)`
- Clamps desired state near measured state:
  - position: `q_meas ± 0.05 rad`
  - velocity: `dq_meas ± 0.25 rad/s`

Important history:

- Hard-resetting command state to measured state every tick made `|q_des-q|` about `0.001`, so the low-level LFC did not follow the MPPI yellow horizon.
- Letting command state lead the measured state made the robot follow yellow, but caused unstable shaking.
- A stateless short-lookahead target was tried and reverted because it collapsed motion.

### `/workspace/ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py`

Changed diffusion warm-start generation:

- `T_total` is slowed by `2.5x`.
- Spline boundary condition changed from natural to clamped zero endpoint velocity.
- Diffusion sampling now conditions start on current robot `q_current` instead of demo start.
- Cursor advancement changed from nearest-point projection to fixed clock-like tick advancement:

```python
return min(float(self._s_prev) + self._cfg.control_dt, float(self._t_total))
```

- Added PD+feedforward acceleration warm-start over the horizon:

```python
a = ddq_ref + kp * (q_ref - q) + kd * (dq_ref - dq)
```

Current reverted tuning:

```python
kp = 2.0
kd = 2.5
max_acc = 3.0
max_vel = 0.8
```

### `/workspace/ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py`

Main changes:

- Computes `mean_action_override = diff_warmstart.compute_a_nom(q, dq)` and passes it into `self._storm_task.get_command(...)`.
- Added diagnostic logging every 25 ticks:

```text
diff diag: s=.../... (...%), |q_des-q|=..., |dq_des|max=jN:..., |ddq_des|max=jN:...
```

- Throttled diffusion cursor marker to about 10 Hz.
- Changed rollout publish rate default from every 5 ticks to every 10 ticks.
- Added `/storm_pick_place/mppi_chosen_path` marker publisher.
- Added chosen/mean command path into existing `/storm_pick_place/mppi_rollouts` `MarkerArray` as a thick yellow line.
- Switched rollout visualization to read `control_process.top_trajs/top_values` because STORM runs MPPI in a subprocess.
- Added timestamps to static world markers.

### `/workspace/ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml`

Changed parameter root from:

```yaml
storm_mppi_planner:
```

to:

```yaml
/**:
```

Reason: make parameters apply regardless of the actual node name/namespace.

## Reverted Experiments

The following were tried and then reverted:

- Stateless short-lookahead command target in `task_base.py`.
- Reduced warm-start tracker gains:
  - `kp=0.8`
  - `kd=1.4`
  - `max_acc=1.2`
  - `max_vel=0.35`

## Verification Commands Used

```bash
python3 -m py_compile \
  /workspace/storm/storm_kit/mpc/task/task_base.py \
  /workspace/storm/storm_kit/mpc/utils/mpc_process_wrapper.py \
  /workspace/storm/storm_kit/mpc/control/control_base.py \
  /workspace/ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py \
  /workspace/ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py
```

## Process Cleanup Note

Stale Gazebo/ROS processes caused `/controller_manager/list_controllers` to be unavailable. Cleanup used targeted `pgrep` and `kill` for `ros2`, `ign/gz/gazebo`, `rviz2`, controller spawners, and pick-place nodes.

## Suggested Next Debug Direction

The current issue is no longer “MPPI warm-start not reaching child process.” The robot follows the yellow chosen path now, so the problem is downstream command stabilization.

Recommended next steps:

1. Add a separate marker or log for the one-step `q_des/dq_des/ddq_des` actually published to LFC, not just the full yellow horizon.
2. Inspect LFC torque output or `/linear_feedback_controller/*/effort` introspection to see whether shaking is driven by feedback error or inverse-dynamics feedforward.
3. Try reducing LFC gains in `storm_mppi_planner_params*.yaml` before changing MPPI again, for example `kp: [30.0]`, `kd: [8.0]`.
4. Test `feedforward_mode:=gravity` or `none` if exposed by params, because inverse dynamics with noisy `ddq_des` can inject oscillatory torques.
5. Consider making diffusion mode publish a bounded velocity target rather than acceleration-integrated position commands.

## Current Working Settings

Updated 2026-05-06 after reducing the remaining shake enough for the initial phase to behave better.

### Diffusion reference cost

Diffusion is now used both as a mean-action warm start and as an MPPI rollout cost. The rollout cost penalizes joint-position error against the current diffusion spline horizon:

```python
cost += diff_ref_weight * sum((q_rollout - q_ref) ** 2)
```

Current launch/config value:

```yaml
diff_warmstart.tracking_cost_weight: 10.0
```

The reference horizon is sampled from `DiffWarmstart.reference_horizon()` and passed through `ReacherTask.update_params(...)` into the MPPI child process. `ControlProcess.update_params(...)` now merges pending parameter updates so per-tick reference updates do not drop goal updates.

### Diffusion acceleration warm-start

Current `a_nom` uses PD tracking of spline position/velocity only, without the spline second-derivative feedforward term:

```python
a = kp * (q_ref - q) + kd * (dq_ref - dq)
```

Current tracker defaults:

```python
kp = 2.0
kd = 2.5
max_acc = 3.0
max_vel = 0.8
```

The prior pure spline-acceleration test was much worse, and a weaker PD tracker was also worse.

### MPPI smoothing parameters

Current `storm/content/configs/mpc/franka_reacher.yml` MPPI changes:

```yaml
mppi:
  init_cov: 0.02
  step_size_mean: 0.35
  kappa: 0.003
```

These replaced the earlier aggressive settings:

```yaml
init_cov: 0.05
step_size_mean: 0.98
kappa: 0.005
```

The working interpretation is that the remaining shake was mostly MPPI first-action jitter / trajectory switching. Reducing `step_size_mean`, reducing covariance, and adding the explicit diffusion reference cost aligned MPPI with the reference instead of letting the PD warm-start and MPPI objective fight.
