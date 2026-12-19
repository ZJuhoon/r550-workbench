#!/usr/bin/env bash
set -u

ssh -o BatchMode=yes -o ConnectTimeout=8 r550 '
  source /opt/ros/humble/setup.bash
  source "$HOME/wheeltec_ros2/install/setup.bash"
  export ROS_DOMAIN_ID=186 ROS_LOCALHOST_ONLY=1

  echo "=== DEPTH FILTER PROCESS ==="
  pgrep -af r550_depth_obstacle_filter.py || true
  echo "=== INPUT TOPIC ==="
  timeout 8 ros2 topic info -v /camera/depth/points 2>&1 || true
  echo "=== FILTERED TOPIC ==="
  timeout 8 ros2 topic info -v /r550/depth_obstacles 2>&1 || true
  echo "=== FILTERED HZ ==="
  timeout 10 ros2 topic hz /r550/depth_obstacles 2>&1 || true
  echo "=== FILTERED SAMPLE ==="
  timeout 8 ros2 topic echo /r550/depth_obstacles --once \
    --field width 2>&1 || true
  echo "=== COLLISION STATE ==="
  timeout 8 ros2 lifecycle get /collision_monitor 2>&1 || true
  echo "=== LOCAL COSTMAP PARAMS ==="
  timeout 8 ros2 param dump /local_costmap/local_costmap 2>&1 | \
    grep -E "depth_obstacles|observation_sources|min_obstacle_height|max_obstacle_height" || true
' >/tmp/r550_depth_obstacle_verify.txt 2>&1
