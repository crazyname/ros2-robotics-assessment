#!/usr/bin/env bash
# Build the local-only Gazebo controller clock fix against the Jazzy ABI.
set -eo pipefail
build=$(realpath -e "${1:?supply build directory}")
source /opt/ros/jazzy/setup.bash
installed=$(dpkg-query -W -f='${Version}' ros-jazzy-controller-manager)
[[ "$installed" == 4.50.0-* ]] || {
    echo "Unsupported controller_manager version: $installed (expected Jazzy 4.50.0)" >&2
    exit 1
}
url=https://codeload.github.com/ros-controls/ros2_control/tar.gz/refs/tags/4.50.0
archive="$build/ros2_control-4.50.0.tar.gz"
curl -fLsS "$url" -o "$archive"
printf '%s  %s\n' 9907d1e7a5d4e5ba19adc6866290fad909c272f5f37b3fd37c4300f535db0ed4 "$archive" | sha256sum --check
tar -xf "$archive" -C "$build"
src="$build/ros2_control-4.50.0/controller_manager"
patch --batch --fuzz=0 "$src/src/controller_manager.cpp" < "$(dirname "$0")/m1_controller_clock.patch"
cmake -S "$src" -B "$build/controller-clock-build" -DBUILD_TESTING=OFF \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$build/controller-clock-build" --target controller_manager --parallel 2
install -Dm755 "$build/controller-clock-build/libcontroller_manager.so" \
    "$build/controller-clock/libcontroller_manager.so"
