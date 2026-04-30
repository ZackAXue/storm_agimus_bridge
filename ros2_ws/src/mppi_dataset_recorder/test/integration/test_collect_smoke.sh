#!/usr/bin/env bash
# Full-stack smoke test: launch the demo for 2 cycles, verify HDF5 output.
# This is NOT part of `colcon test` — it requires Gazebo to be installed and
# a CUDA-capable GPU (STORM uses PyTorch with CUDA).
set -eo pipefail
# NOTE: not using `-u` because /opt/ros/humble/setup.bash references
# AMENT_TRACE_SETUP_FILES without a default and would trip immediately.

OUT=${OUT:-/tmp/mppi_recorder_smoke}
rm -rf "$OUT"
mkdir -p "$OUT"

source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

# Launch in background; redirect to log
ros2 launch mppi_dataset_recorder collect.launch.py \
    n_cycles:=2 with_rviz:=false output_dir:="$OUT" \
    > "$OUT/launch.log" 2>&1 &
LAUNCH_PID=$!
trap 'kill -INT $LAUNCH_PID 2>/dev/null || true; wait $LAUNCH_PID 2>/dev/null || true' EXIT

# Wait for at least one episode file or 240s timeout
deadline=$(( $(date +%s) + 240 ))
while [ $(date +%s) -lt $deadline ]; do
    if compgen -G "$OUT/ep_*.h5" > /dev/null; then
        echo "Found episode file:"
        ls -la "$OUT"/ep_*.h5
        break
    fi
    sleep 5
done

if ! compgen -G "$OUT/ep_*.h5" > /dev/null; then
    echo "FAIL: no episode file produced within 240s. Tail of launch log:"
    tail -100 "$OUT/launch.log"
    exit 1
fi

# Validate the first file
FIRST=$(ls "$OUT"/ep_*.h5 | head -1)
ros2 run mppi_dataset_recorder validate "$FIRST"
echo "SMOKE PASSED: $FIRST"
