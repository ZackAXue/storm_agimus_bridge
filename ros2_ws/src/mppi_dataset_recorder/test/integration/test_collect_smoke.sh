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

N_CYCLES=${N_CYCLES:-4}

# n_cycles=4 gives us [A2B warm-up, B2A drop, A2B kept, B2A drop] so we get
# at least one kept A2B episode after STORM/bridge cold-start. Override with
# N_CYCLES=<n> if you want more headroom.

# Launch in background; redirect to log AND stream to terminal via tail -F
ros2 launch mppi_dataset_recorder collect.launch.py \
    n_cycles:="$N_CYCLES" with_rviz:=false output_dir:="$OUT" \
    > "$OUT/launch.log" 2>&1 &
LAUNCH_PID=$!
tail -F "$OUT/launch.log" 2>/dev/null &
TAIL_PID=$!
_cleanup() {
    kill -INT $LAUNCH_PID 2>/dev/null || true
    kill $TAIL_PID 2>/dev/null || true
    # Wait up to 10s for graceful shutdown, then escalate to SIGTERM
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        kill -0 $LAUNCH_PID 2>/dev/null || break
        sleep 1
    done
    if kill -0 $LAUNCH_PID 2>/dev/null; then
        echo "[smoke] launch did not exit on SIGINT; sending SIGTERM"
        kill -TERM $LAUNCH_PID 2>/dev/null || true
        wait $LAUNCH_PID 2>/dev/null || true
    fi
    # Reap any orphaned gazebo (ros2 launch sometimes leaks it)
    pkill -f "ign gazebo" 2>/dev/null || true
}
trap _cleanup EXIT

# Wait for at least one episode file or 240s timeout; heartbeat every 30s
start=$(date +%s)
deadline=$(( start + 240 ))
last_heartbeat=$start
while [ $(date +%s) -lt $deadline ]; do
    if compgen -G "$OUT/ep_*.h5" > /dev/null; then
        echo "[smoke] Found episode file:"
        ls -la "$OUT"/ep_*.h5
        break
    fi
    now=$(date +%s)
    if [ $(( now - last_heartbeat )) -ge 30 ]; then
        echo "[smoke] still waiting for ep_*.h5 ($((now - start))s elapsed)"
        last_heartbeat=$now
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
