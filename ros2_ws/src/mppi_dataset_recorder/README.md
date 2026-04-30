# mppi_dataset_recorder

Passive ROS 2 node that records successful A→B pick-and-place trajectories
from `storm_pick_place_demo` into per-episode HDF5 files for diffuser
behavioral-cloning training.

See `docs/superpowers/specs/2026-04-27-mppi-diffuser-dataset-collection-design.md`
for the full design spec.

## Run a collection

The launch wrapper composes the existing pick-and-place demo (Gazebo backend,
launched by `pick_place_sim_isaacsim.launch.py` despite the filename) with a
passive recorder node.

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
colcon test-result --verbose --test-result-base build/mppi_dataset_recorder
```

## Run the smoke test (requires Gazebo + CUDA-capable GPU)

```bash
bash /workspace/ros2_ws/src/mppi_dataset_recorder/test/integration/test_collect_smoke.sh
```
The script launches the full demo for 2 cycles, waits up to 240 s for the
first `ep_*.h5` to appear, and runs the validator on it.
