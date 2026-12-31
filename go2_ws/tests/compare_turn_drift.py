"""Compare bounded body-velocity feedback against the baseline 500 Hz gait."""

import argparse
import json
from pathlib import Path
import platform

from validate_physics import DT, Go2Sim, mujoco, np, run_case


class TurnFeedbackSim(Go2Sim):
    """Pure-turn candidate, used only by this evaluation."""

    gain = .35
    max_correction_mps = .025

    def _foot_velocity(self, vx, wz):
        nominal = super()._foot_velocity(vx, wz)
        if vx != 0. or wz == 0.:
            return nominal
        # MuJoCo free-joint linear velocity is in world coordinates. Transform
        # to the base frame before opposing the measured planar translation.
        rotation = self.data.xmat[self.baseid].reshape(3, 3)
        body_velocity = (rotation.T @ self.data.qvel[:3])[:2]
        correction = -self.gain * body_velocity
        magnitude = np.linalg.norm(correction)
        # Fade the correction with the yaw envelope during start/stop ramps.
        limit = self.max_correction_mps * min(1., abs(wz) / .30)
        if magnitude > limit:
            correction *= limit / magnitude
        return nominal + correction


def compare(baseline, candidate):
    comparisons = {}

    def record(name, before, after, passed):
        comparisons[name] = {"baseline": before, "candidate": after, "pass": bool(passed)}

    # Use only a floating-point tolerance for the no-regression metrics.
    tolerance = 1e-10
    for name, reference in baseline.items():
        a, b = reference["phases"], candidate[name]["phases"]
        dx_a, dx_b = a["forward"]["delta"][0], b["forward"]["delta"][0]
        record(f"{name}.forward_m", dx_a, dx_b, dx_b >= dx_a - tolerance)
        for phase in a:
            if not isinstance(a[phase], dict) or "attitude_rms_rad" not in a[phase]:
                continue
            for index, axis in enumerate(("roll", "pitch")):
                rms_a = a[phase]["attitude_rms_rad"][index]
                rms_b = b[phase]["attitude_rms_rad"][index]
                record(f"{name}.{phase}.{axis}_rms_rad", rms_a, rms_b, rms_b <= rms_a + tolerance)
            q_a = a[phase]["joint_tracking_rms_rad"]
            q_b = b[phase]["joint_tracking_rms_rad"]
            record(f"{name}.{phase}.joint_rms_rad", q_a, q_b, q_b <= q_a + tolerance)
        for phase in ("left", "right"):
            if phase not in a:
                continue
            stop = f"{phase}_stop"
            peak_a, peak_b = (max(report[p]["peak_turn_drift_xy_m"] for p in (phase, stop)) for report in (a, b))
            record(f"{name}.{phase}.peak_drift_m", peak_a, peak_b,
                   peak_a - peak_b >= max(.005, .10 * peak_a))
            end_a, end_b = (report[stop]["end_turn_drift_xy_m"] for report in (a, b))
            record(f"{name}.{phase}.settled_drift_m", end_a, end_b, end_b <= end_a + tolerance)
        if "payload_rest" in a:
            error_a, error_b = (report["payload_rest"]["error_xy"] for report in (a, b))
            record(f"{name}.landing_error_m", error_a, error_b, error_b <= error_a + tolerance)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new output directory")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for variant, factory in (("baseline", Go2Sim), ("candidate", TurnFeedbackSim)):
        directory = out / variant
        directory.mkdir()
        results[variant] = {
            name: run_case(directory, name, loaded, turns, sim_factory=factory)
            for name, loaded, turns in (("empty_route", False, True), ("loaded_route", True, True),
                                        ("carry_release", True, False))
        }
    comparisons = compare(results["baseline"], results["candidate"])
    physics_pass = all(case["pass"] for cases in results.values() for case in cases.values())
    passed = physics_pass and all(item["pass"] for item in comparisons.values())
    summary = out / "summary.json"
    result = {"dt_s": DT, "python": platform.python_version(), "mujoco": mujoco.__version__,
              "numpy": np.__version__, "feedback_gain": TurnFeedbackSim.gain,
              "max_correction_mps": TurnFeedbackSim.max_correction_mps,
              "cases": results, "comparisons": comparisons, "physics_comparison_pass": passed}
    summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary, "physics comparison pass:", passed)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
