#!/usr/bin/env bash
# Run only in a dedicated test domain, never alongside a real controller.
set -eo pipefail
out=${1:?Specify an unused directory}
: "${ROS_DOMAIN_ID:?Use a dedicated ROS domain}"
[[ $ROS_DOMAIN_ID =~ ^[1-9][0-9]*$ ]] || exit 2
mkdir "$out"
export GZ_PARTITION="fault_test_$$" GZ_IP=127.0.0.1
source tools/wait_test_groups.sh
groups=()
cleanup() {
  for pid in "${groups[@]}"; do kill -INT -- "-$pid" 2>/dev/null || true; done
  wait_test_groups "${groups[@]}"
}
trap cleanup EXIT
printf 'seed=%s\nstart_y_offset=%s\n' "${FIELD_SEED:-7}" "${START_Y_OFFSET:-0}" >"$out/settings.txt"
setsid ros2 launch training_control control.launch.py gui:=false sensors:=true \
  seed:="${FIELD_SEED:-7}" start_y_offset:="${START_Y_OFFSET:-0}" >"$out/sim.log" 2>&1 &
groups+=("$!")
for j in {1..90}; do
  grep -qi 'activated.*controller' "$out/sim.log" && break
  kill -0 "${groups[0]}"
  sleep 1
done
sleep 2
ros2 run training_control pickup --ros-args -p use_sim_time:=true -p mode:=stow
setsid ros2 run --prefix "$HOME/.venvs/training-yolo/bin/python" training_vision cargo_detector.py \
  --ros-args -p use_sim_time:=true -p device:="${DEVICE:-cuda:0}" -p target_class:=tool \
  -p weights:="$PWD/vision/runs/formal/fit/weights/best.pt" -p confidence:=0.3253253253253253 \
  -r /training/camera/image:=/fixture/image -r /training/camera/depth_image:=/fixture/depth_image \
  -r /training/camera/camera_info:=/fixture/camera_info >"$out/detector.log" 2>&1 &
groups+=("$!")
setsid ros2 run training_alignment align --ros-args -p use_sim_time:=true \
  -p search_from_entrance:=true -p drive:=true -r /base_controller/odom:=/fixture/odom \
  >"$out/states.txt" 2>&1 &
groups+=("$!")
python3 tools/check_live_faults.py "$out/trace.csv" >"$out/check.txt" 2>&1
