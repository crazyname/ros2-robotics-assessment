#!/usr/bin/env bash
# Run from training_ws with ROS and the workspace sourced. Use a fresh ROS domain.
set -eo pipefail
case "${1:-}" in
  food|medicine|tool|instrument) target=$1 ;;
  *) echo "Usage: $0 CLASS {-1|0|1} NEW_OUTPUT_DIRECTORY [TOLERANCE]" >&2; exit 2 ;;
esac
[[ $2 == 1 || $2 == -1 || $2 == 0 ]] || exit 2
out=${3:?Specify an unused output directory}
mkdir "$out"
out=$(realpath "$out")
printf 'target=%s\nside_search=%s\ntolerance=%s\n' "$target" "$2" "${4:-0.02}" >"$out/settings.txt"
sha256sum "$(ros2 pkg prefix training_alignment)/lib/training_alignment/align" vision/runs/formal/fit/weights/best.pt >>"$out/settings.txt"
export GZ_PARTITION="side_test_$$" GZ_IP=127.0.0.1
run=vision/runs/formal
conf=$(python3 -c "import json; print(json.load(open('$run/experiment.json'))['validation_operating_confidence'])")
printf 'confidence=%s\ntracking_confidence=%s\n' "$conf" "${TRACK_CONF:-$conf}" >>"$out/settings.txt"
printf 'seed=%s\nstart_y_offset=%s\n' "${FIELD_SEED:-7}" "${START_Y_OFFSET:-0}" >>"$out/settings.txt"
logs=$(mktemp -d)
echo "Simulation logs in $logs"
source tools/wait_test_groups.sh
groups=()
cleanup() {
  for pid in "${groups[@]}"; do kill -INT -- "-$pid" 2>/dev/null || true; done
  if [[ -n ${observer:-} ]]; then touch "$out/observer.stop"; fi
  for file in sim detector; do
    if [[ -f $logs/$file ]]; then tail -100 "$logs/$file" > "$out/$file.log"; fi
  done
  wait_test_groups "${groups[@]}"
}
trap cleanup EXIT
setsid ros2 launch training_control control.launch.py gui:=false sensors:=true seed:="${FIELD_SEED:-7}" start_y_offset:="${START_Y_OFFSET:-0}" >"$logs/sim" 2>&1 &
groups+=("$!")
for j in {1..90}; do
  grep -qi 'activated.*controller' "$logs/sim" && break
  kill -0 "${groups[0]}"
  sleep 1
done
sleep 2
ros2 run training_control pickup --ros-args -p use_sim_time:=true -p mode:=stow
setsid ros2 run --prefix "$HOME/.venvs/training-yolo/bin/python" training_vision cargo_detector.py \
  --ros-args -p use_sim_time:=true -p device:="${DEVICE:-cuda:0}" -p target_class:="$target" \
  -p confidence:="$conf" -p tracking_confidence:="${TRACK_CONF:-$conf}" \
  -p weights:="$PWD/$run/fit/weights/best.pt" >"$logs/detector" 2>&1 &
groups+=("$!")
setsid ros2 run training_alignment align --ros-args -p use_sim_time:=true \
  -p target_class:="$target" -p search_from_entrance:=true -p side_search:="$2" \
  -p tolerance:="${4:-0.02}" -p drive:=true >"$out/states.txt" 2>&1 &
groups+=("$!")
if [[ ${FAULT_DEMO:-0} == 1 ]]; then
  python3 tools/record_demo.py alignment "$out/observer.mp4" --seconds 100 >"$logs/observer" 2>&1 &
  observer=$!
  for j in {1..15}; do grep -q Recording "$logs/observer" && break; sleep 1; done
  grep -q Recording "$logs/observer"
  bash tools/interrupt_vision.sh "${groups[1]}" "$out/states.txt" >"$out/interruption.txt" &
fi
python3 tools/record_alignment.py "$out" --seconds 55
# Evaluation only, after the drive controller has already finished.
if [[ ${MEASURE_STOP:-0} == 1 ]]; then
  timeout 10 gz topic -e -t /world/training_room/pose/info -n 1 |
    grep -A 12 -E 'name: "(training_robot|cargo_[0-9])"' >"$out/stopped-pose.txt"
fi
ros2 run training_control pickup --ros-args -p use_sim_time:=true -p mode:=pickup \
  -p trace_file:="$out/joints.csv" >"$out/pickup.txt" 2>&1
# Offline verification only. No model state is sent to the detector or controller.
timeout 10 gz topic -e -t /world/training_room/pose/info -n 1 | grep -A 6 'name: "cargo_[0-9]"' >"$out/lifted-pose.txt"
cat "$out/result.json" "$out/lifted-pose.txt"
