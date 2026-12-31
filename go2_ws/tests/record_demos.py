"""Record B3.1 (empty motion) and B3.2 (loaded carry & release) MP4 demo videos.

Usage from go2_ws:
    MUJOCO_GL=glfw python tests/record_demos.py docs/evidence/jazzy-001
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "go2_b3"))
from go2_b3.sim import DT, Go2Sim

WIDTH = 1280
HEIGHT = 720
FPS = 30
STEPS_PER_FRAME = round(1.0 / (FPS * DT))  # ~17 steps (0.034 s)


def record_scenario(
    out_mp4: Path,
    loaded: bool,
    phases: list,
    azimuth: float,
    elevation: float,
    distance: float,
    lookat_offset: tuple,
    snapshot_png: Path | None = None,
    snapshot_phase: str | None = None,
):
    sim = Go2Sim(loaded=loaded)
    renderer = mujoco.Renderer(sim.model, height=HEIGHT, width=WIDTH)
    # Show visual geoms (group 0, 1, 2); hide collision-only geoms (group 3)
    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[:] = 1
    scene_opt.geomgroup[3] = 0

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "22",
        "-preset", "medium",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    frame_count = 0
    saved_snap = False
    try:
        for phase, duration, cmd in phases:
            if phase == "stand":
                assert sim.enable(True)
            elif phase == "release_hold":
                ok, msg = sim.release()
                assert ok, f"release failed: {msg}"
            total_steps = round(duration / DT)
            for i in range(total_steps):
                if cmd is not None and i % 25 == 0:
                    sim.cmd_vel(*cmd)
                sim.step()
                if i % STEPS_PER_FRAME == 0:
                    pos = sim.data.xpos[sim.baseid]
                    cam.lookat[:] = [
                        float(pos[0]) + lookat_offset[0],
                        float(pos[1]) + lookat_offset[1],
                        lookat_offset[2],
                    ]
                    renderer.update_scene(sim.data, camera=cam, scene_option=scene_opt)
                    rgb = renderer.render()
                    proc.stdin.write(rgb.tobytes())
                    frame_count += 1
                    if (
                        snapshot_png is not None
                        and not saved_snap
                        and phase == snapshot_phase
                        and i >= total_steps // 2
                    ):
                        saved_snap = True
                        subprocess.run(
                            [
                                "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                "-s", f"{WIDTH}x{HEIGHT}", "-i", "-", "-frames:v", "1",
                                str(snapshot_png),
                            ],
                            input=rgb.tobytes(),
                            check=True,
                            stderr=subprocess.DEVNULL,
                        )
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        renderer.close()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret}): {stderr[-500:]}")
    print(f"Recorded {out_mp4} ({frame_count} frames, {out_mp4.stat().st_size / 1024:.1f} KiB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--snap-dir", type=Path, default=None)
    parser.add_argument("--only", choices=("all", "b3_1", "b3_2"), default="all")
    args = parser.parse_args()

    empty_phases = [
        ("disabled", 0.5, None),
        ("stand", 2.0, None),
        ("forward", 5.0, (0.13, 0.0)),
        ("drop_cmd_stop", 2.0, None),
        ("left", 4.0, (0.0, 0.35)),
        ("left_stop", 1.5, (0.0, 0.0)),
        ("right", 4.0, (0.0, -0.35)),
        ("right_stop", 1.5, (0.0, 0.0)),
    ]
    loaded_phases = [
        ("disabled", 0.5, None),
        ("stand", 2.0, None),
        ("forward", 5.0, (0.13, 0.0)),
        ("drop_cmd_stop", 2.0, None),
        ("hold", 0.8, None),
        ("release_hold", 2.5, None),
    ]

    snap1 = (args.snap_dir / "b3_1_preview.png") if args.snap_dir else None
    snap2 = (args.snap_dir / "b3_2_preview.png") if args.snap_dir else None
    if args.snap_dir:
        args.snap_dir.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "b3_1"):
        record_scenario(
            args.out_dir / "b3_1_empty_motion.mp4",
            loaded=False,
            phases=empty_phases,
            azimuth=135.0,
            elevation=-22.0,
            distance=1.40,
            lookat_offset=(0.0, 0.0, 0.24),
            snapshot_png=snap1,
            snapshot_phase="forward",
        )
    if args.only in ("all", "b3_2"):
        record_scenario(
            args.out_dir / "b3_2_loaded_carry_release.mp4",
            loaded=True,
            phases=loaded_phases,
            azimuth=-115.0,
            elevation=-24.0,
            distance=1.30,
            lookat_offset=(0.05, 0.14, 0.18),
            snapshot_png=snap2,
            snapshot_phase="release_hold",
        )


if __name__ == "__main__":
    main()
