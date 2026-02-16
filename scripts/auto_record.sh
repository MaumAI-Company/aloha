#!/bin/bash
set -euo pipefail

ROS_DISTRO=humble

ROS_SETUP_PATH=/opt/ros/$ROS_DISTRO/setup.bash
WORKSPACE_SETUP_PATH=$HOME/interbotix_ws/install/setup.bash
RECORD_EPISODES="$HOME/interbotix_ws/src/aloha/scripts/record_episodes.py"

source "$ROS_SETUP_PATH" || exit 1
source "$WORKSPACE_SETUP_PATH" || exit 1

print_usage() {
  echo "USAGE:"
  echo "  auto_record.sh <task_name> <num_episodes> [-b, --enable_base_torque] [-g, --gravity_compensation]"
}

nargs="$#"

if [ "$nargs" -lt 2 ]; then
  echo "Error: Passed incorrect number of arguments"
  print_usage
  exit 1
fi

if [ "$2" -lt 1 ]; then
  echo "Error: # of episodes must be >= 1"
  exit 1
fi

# Check available disk space (warn if < 10 GB)
avail_kb=$(df --output=avail "$HOME" 2>/dev/null | tail -1 || echo "0")
avail_gb=$(( avail_kb / 1024 / 1024 ))
if [ "$avail_gb" -lt 10 ]; then
  echo "WARNING: Only ${avail_gb} GB disk space available. Recording may fail."
fi

echo "Task: $1"
echo "Episodes to record: $2"
echo "Started at: $(date)"
for (( i=0; i<$2; i++ ))
do
  echo "---"
  echo "Starting episode $i at $(date)"
  python3 "$RECORD_EPISODES" --task_name "$1" $3 $4
  if [ $? -ne 0 ]; then
    echo "Failed to execute command at episode $i. Returning"
    exit 1
  fi
  echo "Completed episode $i at $(date)"
done
echo "==="
echo "All $2 episodes recorded successfully at $(date)"
