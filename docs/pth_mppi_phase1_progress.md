# PTH-MPPI Progress

## Status

Phase 1 scalar dense PTH-MPPI has been implemented as an opt-in path.
Phase 2 per-joint dense PTH-MPPI is now implemented behind the same
`pth_mppi.enabled` gate, with `pth_mppi.scale_mode` selecting behavior.

Mode behavior:

```text
Vanilla MPPI:   diff:=false pth:=false
Diff-MPPI:      diff:=true  pth:=false
PTH-MPPI P1:    diff:=true  pth:=true pth_mppi.scale_mode:=scalar
PTH-MPPI P2:    diff:=true  pth:=true pth_mppi.scale_mode:=per_joint
```

Vanilla MPPI and existing Diff-MPPI should remain behaviorally unchanged unless
`pth:=true` is explicitly enabled.

The diff config currently defaults `pth_mppi.scale_mode: per_joint`, so
`pth:=true` runs Phase 2 unless the parameter is overridden to `scalar`.

## Main Implementation

### Diff warm-start / PTH preparation

File:

```text
/workspace/ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/diff_warmstart.py
```

Added:

- Optional precision-head loading.
- Scalar waypoint variance computation:

```text
s_wp[i] = trace(Sigma_q_wp[i]) / 7
```

- Interpolation and smoothing onto dense control time.
- Horizon extraction from the current diffusion cursor.
- MPPI exploration scale:

```text
sigma_pth = clamp(
    sigma_base * sqrt(gamma_pth * s_norm),
    sigma_min,
    sigma_max
)

sigma_eff^2 =
    (1 - beta_trust) * sigma_base^2
    + beta_trust * sigma_pth^2
```

- Returned value is a dense horizon multiplier:

```text
pth_action_scale = sigma_eff / sigma_base
```

This remains a proposal-scale schedule, not an exact q-space to ddq-space
covariance conversion.

Phase 2 adds per-joint waypoint variance:

```text
s_wp_j[i, j] = Sigma_q_wp[i, j, j]
```

The implementation interpolates and smooths each joint independently onto the
dense control grid, then returns a horizon multiplier with shape:

```text
pth_action_scale[h, j] = sigma_eff[h, j] / sigma_base[j]
```

The first two waypoint uncertainties are replaced with the median of waypoints
2..7, matching the hard-conditioned start-state semantics and avoiding the
observed temporal-boundary spike.

### MPPI sampling scale

File:

```text
/workspace/storm/storm_kit/mpc/control/olgaussian_mpc.py
```

Added optional `_pth_action_scale` handling after STORM's existing dense sampled
noise is generated and scaled by the original covariance.

Phase 1/2 sampling is:

```text
Phase 1: delta = existing_dense_delta * pth_action_scale[h]
Phase 2: delta = existing_dense_delta * pth_action_scale[h, j]
U = mean_action + delta
```

Also added `pth_sampled_clamp_ratio` when PTH is active.

### Process boundary

Files:

```text
/workspace/storm/storm_kit/mpc/task/task_base.py
/workspace/storm/storm_kit/mpc/utils/mpc_process_wrapper.py
```

Added optional `pth_action_scale` forwarding through the MPPI subprocess.

### Planner node

File:

```text
/workspace/ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py
```

Added:

- `pth_mppi.*` ROS parameters.
- `pth_mppi.scale_mode`, with `scalar` for Phase 1 and `per_joint` for Phase 2.
- PTH config construction when enabled.
- Per-tick PTH scale computation and forwarding into MPPI.
- PTH clamp ratio in periodic diff diagnostics.
- File-based debug outputs:

```text
/workspace/data/pth_variance_plot_latest.png
/workspace/data/pth_variance_phase1_scalar_latest.png
/workspace/data/pth_variance_phase2_per_joint_latest.png
/workspace/data/pth_variance_latest.csv
/workspace/data/pth_variance_instability_latest.txt
```

### Config

File:

```text
/workspace/ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params_diff.yaml
```

Current PTH checkpoint paths:

```yaml
pth_mppi.precision_checkpoint: /workspace/pb_diff/logs/precision_head_franka7d_real_handeye_diff95k/2026-05-03_19-02-58/precision_head_epoch1999.pt
pth_mppi.precision_config: /workspace/pb_diff/logs/precision_head_franka7d_real_handeye_diff95k/2026-05-03_19-02-58/config.yaml
pth_mppi.scale_mode: per_joint
```

Diffusion checkpoint remains:

```yaml
diff_warmstart.diffusion_checkpoint: /workspace/pb_diff/logs/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100/state_95000.pt
diff_warmstart.diffusion_logdir: /workspace/pb_diff/logs/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100
```

### Launch

File:

```text
/workspace/ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py
```

Added launch argument:

```text
pth:=true
```

Constraint:

```text
pth:=true requires diff:=true
```

## Build And Run

Build only ROS packages, not from `/workspace` root:

```bash
cd /workspace/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select storm_agimus_bridge storm_pick_place_demo
source /workspace/ros2_ws/install/setup.bash
```

Run Phase 1 PTH-MPPI on mustard shelf task:

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true gz_headless:=true \
  task:=shelf_mustard_retreat diff:=true pth:=true
```

## Visualization / Debugging

RViz topic:

```text
/storm_pick_place/pth_variance_plot
```

This publishes a `visualization_msgs/msg/MarkerArray`, but RViz visibility was
unreliable during testing. Prefer file-based outputs for now.

After PTH arms, check:

```bash
ls -lh /workspace/data/pth_variance_plot_latest.png
cat /workspace/data/pth_variance_instability_latest.txt
```

The PNG contains:

- orange: dense smoothed scalar variance used by Phase 1
- blue: raw 64-waypoint scalar variance
- y-axis: variance divided by mean variance

Phase-specific PNGs are also emitted:

- `pth_variance_phase1_scalar_latest.png`: scalar trace only.
- `pth_variance_phase2_per_joint_latest.png`: one dense line per joint, with
  legend labels mapping `jN` to the ROS joint and child link, for example
  `j3: fer_joint3 -> fer_link3`.

The CSV and instability report include the same joint/link labels.

The instability report contains:

- dense max index/value
- raw waypoint max index/value
- ranges where normalized variance is greater than `1.5`
- ranges with sharp jumps

## Observations

The current precision-head variance shows a large spike at the beginning of the
trajectory.

Likely causes:

1. The diffusion sampler hard-conditions the first waypoint to the measured robot
   state, but the precision head is queried only with the trajectory and is not
   explicitly told that the first waypoint is fixed.
2. Precision-to-covariance inversion can inflate marginal covariance at the
   temporal boundary because the first block has fewer neighbors than middle
   blocks.
3. Plot normalization (`variance / mean variance`) exaggerates outliers.

This spike does not directly become unlimited exploration because Phase 1 uses
clamping and baseline mixture, but it can still over-scale the first few MPPI
timesteps.

Recommended next cleanup before or during the next phase:

```text
s_wp[0:2] = median(s_wp[2:8])
```

or on dense control variance:

```text
s_dense[0:5] = median(s_dense[5:20])
```

This matches the semantics that the start state is known and hard-conditioned.

## Verification Done

- Python compile checks passed for modified Python files.
- Precision-head load and scalar schedule smoke test passed on CPU.
- Checkpoint paths exist.
- Full ROS launch behavior still needs operator validation after rebuild.
