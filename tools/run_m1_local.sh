#!/usr/bin/env bash
# Local Jazzy/Harmonic validation. Never shares a network with another ROS graph.
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
test "$(id -u)" != 0
case "${1:-}" in
  build)
    d=$(mktemp -d /tmp/m1.local.XXXXXXXX)
    echo "Build directory: $d"
    mkdir -p "$d"/{capture,fixture}
    export RUNNER_TEMP=/tmp
    # Copy the pinned dependency lock and resolver.
    cp -- tools/nav2.lock "$d/nav2.lock"
    cp -- tools/nav2_overlay.py "$d/nav2_overlay.py"
    python3 -I -B "$d/nav2_overlay.py" "$d" stage
    bash tools/build_m1_controller_clock.sh "$d"
    source /opt/ros/jazzy/setup.bash
    colcon --log-base "$d/log" build --base-paths src --build-base "$d/build" --install-base "$d/install" \
        --parallel-workers 3 --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
    echo "Ready: $d"
    exit ;;
  stationary|rack|search|dock|pick) host_timeout=400s ;;
  # Host watchdog permits 4-bay search + outer-bay delivery + tape sealing.
  deliver) host_timeout=1800s ;;
  deliver_all) host_timeout=5400s ;;
  *) echo "usage: $0 build | {stationary|rack|search|dock|pick|deliver|deliver_all} BUILD_DIR" >&2; exit 2 ;;
esac
d=$(realpath -e "${2:?supply build directory}")
[[ "$d" =~ ^/tmp/m1\.local\.[[:alnum:]]{8}$ && -O "$d" && -f "$d/install/local_setup.bash" ]]
test -f "$d/controller-clock/libcontroller_manager.so" || {
    echo 'Missing simulation controller clock build. Run tools/run_m1_local.sh build.' >&2
    exit 1
}
exec 9>"/tmp/m1-simulation-$(id -u).lock"
flock -n 9 || { echo 'local simulator busy'; exit 1; }
RUNNER_TEMP=/tmp python3 -I -B "$d/nav2_overlay.py" "$d" verify
dir=$(mktemp -d "$d/trial.XXXXXXXX")
echo "Evidence: $dir"
mkdir -p "$d/mesa"
extra=(--bind "$d/mesa" /mesa --setenv MESA_SHADER_CACHE_DIR /mesa)
if [[ $1 != stationary ]]; then
  yolo=${M1_VENV:-$HOME/.venvs/training-yolo}
  test -x "$yolo/bin/python"
  extra+=(--ro-bind "$yolo" /yolo --ro-bind "$PWD/vision/runs/formal" /work/mission/vision/runs/formal)
fi
exec timeout -k 12s "$host_timeout" bwrap --unshare-all --die-with-parent --new-session --clearenv \
  --ro-bind /usr /usr --ro-bind /opt/ros /opt/ros --ro-bind /etc /etc \
  --symlink usr/bin /bin --symlink usr/sbin /sbin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
  --dev /dev --proc /proc --tmpfs /tmp --tmpfs /dev/shm --ro-bind /sys /sys \
  --ro-bind "$d/install" "$d/install" --ro-bind "$d/overlay" "$d/overlay" \
  --ro-bind "$d/controller-clock" "$d/controller-clock" \
  --ro-bind "$PWD/tools" /work/mission/tools --ro-bind "$PWD/src" /work/mission/src \
  "${extra[@]}" --bind "$dir" /capture --chdir /work/mission \
  --setenv PATH /usr/bin:/bin --setenv HOME /tmp/home --setenv LC_ALL C.UTF-8 \
  --setenv M1_SPEED_PROFILE "${M1_SPEED_PROFILE-p3}" \
  --setenv LOCAL_BUILD "$d" --setenv M1_LOCAL_MODE "$1" --setenv M1_TARGET_CLASS "${M1_TARGET_CLASS:-tool}" --setenv M1_TARGET_CLASSES "${M1_TARGET_CLASSES:-tool,instrument,food,medicine}" --setenv M1_SEED "${M1_SEED:-7}" --setenv M1_BAR_GAP "${M1_BAR_GAP:-1.0}" --setenv GZ_PARTITION "p11-forward-$(basename "$dir")" \
  -- /bin/bash -ec '
    umask 077
    ulimit -c 0
    mkdir -p "$HOME" /tmp/xdg
    export XDG_RUNTIME_DIR=/tmp/xdg ROS_LOG_DIR=/capture/roslogs
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=6
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    source /opt/ros/jazzy/setup.bash
    o="$LOCAL_BUILD/overlay"; ov="$o/opt/ros/jazzy"
    export AMENT_PREFIX_PATH="$ov:$AMENT_PREFIX_PATH"
    export LD_LIBRARY_PATH="$ov/lib:$o/usr/lib/x86_64-linux-gnu:$o/usr/lib:$LD_LIBRARY_PATH"
    export PYTHONPATH="$ov/lib/python3.12/site-packages:$ov/local/lib/python3.12/dist-packages:$PYTHONPATH"
    source "$LOCAL_BUILD/install/local_setup.bash"
    export LD_LIBRARY_PATH="$LOCAL_BUILD/controller-clock:$LD_LIBRARY_PATH"
    export ROS_DOMAIN_ID=106 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    # This network has only loopback. Avoid hundreds of fragments per RGB-D pair.
    export CYCLONEDDS_URI="<CycloneDDS><Domain><General><MaxMessageSize>60000 B</MaxMessageSize><FragmentSize>30000 B</FragmentSize></General></Domain></CycloneDDS>"
    export GZ_IP=127.0.0.1 M1_OUTPUT=/capture/m1 M1_RACK_FRONT_VIEW=1 M1_PASSIVE_AMCL_OMNI=1
    export M1_PASSIVE_ODOM=1 M1_RACK_SEARCH=1 M1_VISUAL_ALIGN=1
    export M1_BOX_YAW=1 M1_YOLO_PYTHON=/yolo/bin/python YOLO_CONFIG_DIR=/capture/yolo-config YOLO_AUTOINSTALL=false
    if [[ "$M1_LOCAL_MODE" != stationary ]]; then
      # Page in the CPU runtime before the supervised detector startup timer.
      # No weights, ROS node, synthetic frames or Gazebo process are involved.
      mkdir -p "$YOLO_CONFIG_DIR"
      (cd /tmp && /yolo/bin/python -B -c "from ultralytics import YOLO; import torchvision")
    fi
    exec /usr/bin/python3 -B -u tools/m1_native_pose_audit.py
  '
