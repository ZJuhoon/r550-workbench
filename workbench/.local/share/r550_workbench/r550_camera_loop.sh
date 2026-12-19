#!/bin/bash
source /opt/ros/humble/setup.bash
source "$HOME/wheeltec_ros2/install/setup.bash"
export ROS_DOMAIN_ID=186
export ROS_LOCALHOST_ONLY=1

PIDFILE=/tmp/r550_camera_loop.pid
LOGFILE="$HOME/.local/state/r550/logs/camera_loop.log"
mkdir -p "$(dirname "$LOGFILE")"

running() {
  [[ -s "$PIDFILE" ]] || return 1
  pid=$(cat "$PIDFILE" 2>/dev/null || true)
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

stop_camera_children() {
  for pid in $(pgrep -f "^/usr/bin/python3 /opt/ros/humble/bin/ros2 launch turn_on_wheeltec_robot wheeltec_camera" 2>/dev/null || true); do
    kill -TERM "$pid" 2>/dev/null || true
  done
  for pid in $(pgrep -f "^/home/wheeltec/wheeltec_ros2/install/astra_camera/lib/astra_camera/astra_camera_node" 2>/dev/null || true); do
    kill -TERM "$pid" 2>/dev/null || true
  done
}

case "${1:-start}" in
  start)
    if running; then
      echo CAMERA_LOOP_ACTIVE
      exit 0
    fi
    stop_camera_children
    nohup "$0" run >>"$LOGFILE" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    sleep 1
    echo CAMERA_LOOP_STARTED
    ;;
  run)
    trap 'stop_camera_children; exit 0' INT TERM
    while true; do
      echo "===== $(date -Is) starting camera ====="
      ros2 launch turn_on_wheeltec_robot wheeltec_camera.launch.py tf_publish_rate:=0.0 &
      child=$!
      wait "$child"
      rc=$?
      echo "camera launch exited rc=$rc; restarting in 2s"
      sleep 2
    done
    ;;
  stop)
    if [[ -s "$PIDFILE" ]]; then
      pid=$(cat "$PIDFILE" 2>/dev/null || true)
      [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true
    fi
    rm -f "$PIDFILE"
    stop_camera_children
    echo CAMERA_LOOP_STOPPED
    ;;
  status)
    if running; then echo CAMERA_LOOP_ACTIVE; else echo CAMERA_LOOP_STOPPED; exit 1; fi
    ;;
  *)
    echo "usage: $0 start|stop|status" >&2
    exit 2
    ;;
esac
