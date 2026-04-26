#!/bin/bash
# COSMIK-MPPI demo launcher
# Usage: bash /workspace/ycheng/start_demo.sh
#
# What it does:
#   1. Cleans up any leftover processes
#   2. Sets up X11 display
#   3. Launches Gazebo + RViz + STORM MPPI in tmux session "sim"
#   4. Waits for planner to be ready
#   5. Opens interactive goal sender

set -e

echo "=== COSMIK-MPPI Demo ==="

# Step 1: cleanup
echo "[1/5] Cleaning up..."
bash /workspace/ycheng/cleanup.sh 2>/dev/null

# Step 2: X11
echo "[2/5] Setting up display..."
export DISPLAY=:1
xhost +local: 2>/dev/null || true

# Step 3: source ROS
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

# Step 4: launch sim in tmux
echo "[3/5] Launching Gazebo + RViz + STORM MPPI..."
tmux new-session -d -s sim "\
  export DISPLAY=:1 && \
  source /opt/ros/humble/setup.bash && \
  source /workspace/ros2_ws/install/setup.bash && \
  ros2 launch /workspace/ycheng/demo_launch.launch.py with_rviz:=true \
"

# Step 5: wait for planner
echo "[4/5] Waiting for planner to initialize (~30s)..."
for i in $(seq 1 60); do
  if ros2 node list 2>/dev/null | grep -q storm_mppi_planner; then
    echo "       Planner ready!"
    break
  fi
  sleep 2
  printf "\r       Waiting... (%ds)" $((i*2))
done
echo ""

if ! ros2 node list 2>/dev/null | grep -q storm_mppi_planner; then
  echo "[ERROR] Planner failed to start. Check: tmux attach -t sim"
  exit 1
fi

# Step 6: launch interactive goal sender in tmux
echo "[5/5] Starting goal sender in tmux..."
tmux new-session -d -s demo "\
  source /opt/ros/humble/setup.bash && \
  source /workspace/ros2_ws/install/setup.bash && \
  python3 /workspace/ycheng/demo_goal_sender.py \
"

echo ""
echo "============================================"
echo "  Demo ready!"
echo ""
echo "  Run this to control the robot:"
echo "    tmux attach -t demo"
echo ""
echo "  Commands inside:"
echo "    0.5 0.2 0.4    - go to position"
echo "    1-5             - preset positions"
echo "    obs 0.4 0 0.4   - add obstacle"
echo "    clear            - remove obstacles"
echo "    stop             - stop robot"
echo "    help             - all commands"
echo "    quit             - exit"
echo ""
echo "  Detach: Ctrl+B then D"
echo "  Cleanup: bash /workspace/ycheng/cleanup.sh"
echo "============================================"
