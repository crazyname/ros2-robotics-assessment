#!/usr/bin/env bash
# Used only by the isolated Gazebo demo. Stop the test-owned detector group
# briefly after alignment starts approaching and always resume it on exit.
set -eu
group=$1
states=$2
for i in {1..600}; do
  if grep -q 'approaching target' "$states"; then
    sleep 0.45
    trap 'kill -CONT -- "-$group" || true' EXIT
    kill -STOP -- "-$group"
    echo "detector paused $(date +%s.%N)"
    sleep 1.2
    echo "detector resuming $(date +%s.%N)"
    exit 0
  fi
  sleep 0.1
done
exit 1
