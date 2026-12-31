"""Run six independent 500 Hz physics trials and the G4 fault scenarios."""

import argparse
import json
import math
from pathlib import Path
import platform
from statistics import mean

from validate_physics import DT, Go2Sim, mujoco, np, run_case
from go2_b3.sim import DEADMAN


STOP_SPEED = .04  # Existing validate_physics full 3D hold-speed limit.


def advance(sim, seconds, command=None):
    for step in range(round(seconds / DT)):
        if command is not None and step % 25 == 0:
            sim.cmd_vel(*command)
        sim.step()


def moving_sim():
    sim = Go2Sim(loaded=True)
    sim.enable(True)
    advance(sim, 2.)
    advance(sim, 1., (.13, 0.))
    return sim


def verify_release():
    sim = Go2Sim(loaded=True)
    checks = {}

    def check_refusal(phase):
        accepted, message = sim.release()
        attached = sim.state()["attached"]
        checks[phase] = {
            "accepted": accepted,
            "message": message,
            "attached": attached,
            "pass": not accepted and attached,
        }

    advance(sim, .5)
    check_refusal("disabled")
    sim.enable(True)
    check_refusal("before_stand_ready")
    advance(sim, 2.)
    sim.cmd_vel(.13, 0.)
    check_refusal("pending_motion")
    advance(sim, 1., (.13, 0.))
    before_release = sim.state()
    check_refusal("moving")
    checks["moving"]["filtered"] = before_release["filtered"]
    checks["moving"]["speed_mps"] = math.hypot(*before_release["velocity"][:2])
    checks["moving"]["pass"] &= abs(before_release["filtered"][0]) > .01 and not before_release["fault"]
    return {"checks": checks, "pass": all(item["pass"] for item in checks.values())}


def verify_invalid_twist():
    sim = moving_sim()
    invalid = {
        "linear_y": ((.13, .01, 0.), (0., 0., 0.)),
        "linear_z": ((.13, 0., .01), (0., 0., 0.)),
        "angular_x": ((.13, 0., 0.), (.01, 0., 0.)),
        "angular_y": ((.13, 0., 0.), (0., .01, 0.)),
        "nan_linear_x": ((math.nan, 0., 0.), (0., 0., 0.)),
        "inf_angular_z": ((.13, 0., 0.), (0., 0., math.inf)),
        "nan_linear_y": ((.13, math.nan, 0.), (0., 0., 0.)),
    }
    checks = {}
    for name, twist in invalid.items():
        sim.cmd_vel(.13, .2)
        before = sim.state()
        rejected = False
        try:
            sim.cmd_twist(*twist)
        except ValueError:
            rejected = True
        after = sim.state()
        checks[name] = (not before["watchdog"] and before["cmd"] == [.13, .2]
                        and rejected and after["cmd"] == [0., 0.] and after["watchdog"]
                        and after["filtered"] == before["filtered"] and after["attached"])
    return {"checks": checks, "pass": all(checks.values())}


def verify_watchdog():
    sim = moving_sim()
    before = sim.state()
    last_command = sim.last_command
    first_timeout = None
    max_filter_step = 0.
    previous_vx = before["filtered"][0]
    first_timeout_vx = None
    for _ in range(round(2. / DT)):
        sim.step()
        current_vx = float(sim.filtered[0])
        max_filter_step = max(max_filter_step, abs(current_vx - previous_vx))
        previous_vx = current_vx
        if first_timeout is None and sim.now - last_command > DEADMAN:
            first_timeout = sim.now - last_command
            first_timeout_vx = current_vx
    end = sim.state()
    end_speed = math.hypot(*end["velocity"])
    checks = {
        "started_moving": not before["watchdog"] and before["filtered"][0] > .01,
        "deadline": first_timeout is not None and DEADMAN < first_timeout <= DEADMAN + DT + 1e-9,
        "rate_limited": first_timeout_vx is not None and first_timeout_vx > .01
        and max_filter_step <= .9 * DT + 1e-9,
        "stopped": end["watchdog"] and end["filtered"] == [0., 0.] and end_speed < STOP_SPEED,
        "stable_and_attached": not end["fault"] and all(end["foot_contacts"]) and end["attached"],
    }
    return {"checks": checks, "timeout_age_s": first_timeout, "end_speed_mps": end_speed,
            "max_vx_filter_step_mps": max_filter_step, "pass": all(checks.values())}


def verify_fault_reset():
    sim = moving_sim()
    # Apply a bounded-duration external roll torque through MuJoCo's force input.
    # The normal controller must observe the resulting fall and latch the fault.
    roll_torque_nm = 200.
    sim.data.xfrc_applied[sim.baseid, 3] = roll_torque_nm
    try:
        for _ in range(round(1. / DT)):
            sim.cmd_vel(.13, 0.)
            sim.step()
            if sim.fault:
                break
    finally:
        sim.data.xfrc_applied[sim.baseid, 3] = 0.
    faulted = sim.state()
    accepted, _ = sim.release()
    checks = {
        "fall_latched_with_old_command": bool(faulted["fault"]) and faulted["cmd"] == [.13, 0.],
        "rearm_rejected_before_reset": not sim.enable(True),
        "release_rejected_while_faulted": not accepted and sim.state()["attached"],
    }
    sim.reset()
    reset = sim.state()
    checks["reset_clears_latch_and_commands"] = (
        reset["t"] == 0. and not reset["enabled"] and not reset["fault"] and reset["attached"]
        and reset["watchdog"] and reset["cmd"] == reset["filtered"] == [0., 0.]
        and sim.last_command == -math.inf and sim.phase == 0.
    )
    checks["rearm_succeeds"] = sim.enable(True)
    advance(sim, 2.)
    stood = sim.state()
    checks["stood_without_stale_command"] = (
        stood["enabled"] and not stood["fault"] and stood["attached"] and stood["watchdog"]
        and stood["filtered"] == [0., 0.] and all(stood["foot_contacts"])
        and stood["position"][2] - reset["position"][2] > .025
        and math.hypot(*stood["velocity"]) < STOP_SPEED
    )
    advance(sim, 5., (.13, 0.))
    walked = sim.state()
    dx, dy = (walked["position"][i] - stood["position"][i] for i in (0, 1))
    checks["walked_after_reset"] = dx > .35 and abs(dy) < .15 and not walked["fault"] and walked["attached"]
    return {"checks": checks, "injected_roll_torque_nm": roll_torque_nm,
            "fault": faulted["fault"], "fault_rpy_rad": faulted["rpy"], "forward_after_reset_m": dx,
            "pass": all(checks.values())}


def repeat_trials(out, loaded):
    mode = "loaded" if loaded else "empty"
    trials = []
    for trial in range(1, 4):
        # run_case constructs a fresh MjModel and MjData, then performs its normal reset.
        route = run_case(out, f"{mode}_{trial}", loaded, turns=False)
        forward = route["phases"]["forward"]
        stop = route["phases"]["drop_cmd_stop"]
        checks = route["checks"] | {
            "drop_cmd_stable": stop["end_speed"] < STOP_SPEED and stop["end_foot_contacts"] == 4,
        }
        metrics = {
            "forward_displacement_m": forward["delta"][0],
            "lateral_displacement_m": forward["delta"][1],
            "roll_rms_rad": forward["attitude_rms_rad"][0],
            "pitch_rms_rad": forward["attitude_rms_rad"][1],
            "joint_tracking_rms_rad": forward["joint_tracking_rms_rad"],
            "drop_cmd_end_speed_mps": stop["end_speed"],
        }
        if loaded:
            metrics["release_landing_error_m"] = route["phases"]["payload_rest"]["error_xy"]
        trials.append({"trial": trial, "metrics": metrics, "checks": checks, "pass": all(checks.values())})

    stats = {}
    for name in trials[0]["metrics"]:
        values = [trial["metrics"][name] for trial in trials]
        worst = min if name == "forward_displacement_m" else lambda series: max(series, key=abs)
        stats[name] = {"mean": mean(values), "worst": worst(values), "min": min(values), "max": max(values)}
    return {"trials": trials, "statistics": stats, "pass": all(trial["pass"] for trial in trials)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new output directory")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    repeatability = {mode: repeat_trials(out, loaded) for mode, loaded in (("empty", False), ("loaded", True))}
    g4 = {"release": verify_release(), "invalid_twist": verify_invalid_twist(),
          "watchdog": verify_watchdog(), "fault_reset": verify_fault_reset()}
    passed = all(item["pass"] for item in (repeatability | g4).values())
    result = {"scope": "MuJoCo headless simulation", "dt_s": DT, "python": platform.python_version(),
              "mujoco": mujoco.__version__, "numpy": np.__version__,
              "repeatability": repeatability, "g4": g4, "pass": passed}
    summary = out / "summary.json"
    summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary, "pass:", passed)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
