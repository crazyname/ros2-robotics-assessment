# Source from a test harness after sending SIGINT to its own setsid groups.
wait_test_groups() {
  local pid signal attempt running
  for signal in TERM KILL; do
    for attempt in {1..10}; do
      running=$(jobs -pr)
      [[ -n $running ]] || break
      sleep 1
    done
    for pid in "$@"; do
      if grep -qx "$pid" <<< "$running"; then
        echo "Cleanup: sending SIG$signal to test group $pid" >&2
        kill -"$signal" -- "-$pid" 2>/dev/null || true
      fi
    done
  done
  wait || true
}
