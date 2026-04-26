#!/bin/bash
# COSMIK-MPPI cleanup script
# Usage: bash /workspace/ycheng/cleanup.sh

echo "=== Cleaning up COSMIK-MPPI ==="

# Kill tmux sessions
tmux kill-session -t sim 2>/dev/null && echo "  Killed tmux 'sim'" || true
tmux kill-session -t demo 2>/dev/null && echo "  Killed tmux 'demo'" || true

# Kill all related processes
pkill -9 -f "ros2" 2>/dev/null || true
pkill -9 -f "ign" 2>/dev/null || true
pkill -9 -f "gz" 2>/dev/null || true
pkill -9 -f "rviz" 2>/dev/null || true
pkill -9 -f "storm_mppi" 2>/dev/null || true
pkill -9 -f "object_manager" 2>/dev/null || true
pkill -9 -f "robot_state_publisher" 2>/dev/null || true
pkill -9 -f "controller_manager" 2>/dev/null || true
pkill -9 -f "parameter_bridge" 2>/dev/null || true
pkill -9 -f "joint_state_pub" 2>/dev/null || true
pkill -9 -f "ruby" 2>/dev/null || true
pkill -9 -f "multiprocessing.spawn" 2>/dev/null || true
pkill -9 -f "multiprocessing.resource_tracker" 2>/dev/null || true

sleep 1

# Verify
remaining=$(ps aux | grep -E "ros2|ign|gz|rviz|storm|controller_manager|multiprocessing" | grep -v grep | wc -l)
if [ "$remaining" -eq 0 ]; then
  echo "  All clean. 0 remaining processes."
else
  echo "  $remaining processes remain. Force killing..."
  ps aux | grep -E "ros2|ign|gz|rviz|storm|controller_manager|multiprocessing" | grep -v grep | awk '{print $2}' | xargs kill -9 2>/dev/null || true
  sleep 1
  remaining=$(ps aux | grep -E "ros2|ign|gz|rviz|storm|controller_manager|multiprocessing" | grep -v grep | wc -l)
  echo "  Remaining: $remaining"
fi

echo "=== Cleanup done ==="
