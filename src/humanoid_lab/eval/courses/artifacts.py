"""Plots and videos from recorded course trajectories."""

import math
import sys
from pathlib import Path

import numpy as np

from humanoid_lab.eval.courses.spec import PathCourse


def course_frame(xy: np.ndarray, anchor) -> np.ndarray:
    """World points (N, 2) in the course frame laid out at `anchor` (x, y, yaw)."""
    x0, y0, yaw0 = (float(v) for v in anchor)
    c, s = math.cos(yaw0), math.sin(yaw0)
    d = np.asarray(xy, dtype=float) - (x0, y0)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=-1)


def path_figure(course: PathCourse, trails: list, seed_numbers: list[int]):
    """The overhead plot of a path row: the course and every seed's base
    trail, in the course frame, labelled by the seeds' own numbers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = np.asarray(course.waypoints)
    box = np.concatenate([path] + [t for t in trails if len(t)])
    span_x = max(float(np.ptp(box[:, 0])), 1.0)
    span_y = max(float(np.ptp(box[:, 1])), 1.0)
    # Equal aspect keeps the geometry honest, so the figure takes the data's
    # shape: a 10 x 1 m course in a square figure is mostly margin.
    width = 7.0
    height = float(np.clip(width * span_y / span_x + 1.4, 3.0, 9.0))
    fig, ax = plt.subplots(figsize=(width, height))
    ax.plot(path[:, 0], path[:, 1], "k--", lw=1.2, label="course")
    for seed, xy in zip(seed_numbers, trails):
        if len(xy):
            ax.plot(xy[:, 0], xy[:, 1], lw=1.0, alpha=0.8, label=f"seed {seed}")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m), along the settled heading")
    ax.set_ylabel("y (m)")
    ax.set_title(f"{course.name}: {course.isolates}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig


def write_path_plot(out_png: Path, course: PathCourse, trails: list, seed_numbers: list[int]):
    import matplotlib.pyplot as plt

    fig = path_figure(course, trails, seed_numbers)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def write_videos(env, clips: dict, out_dir: Path, size, overlay_torque: bool) -> None:
    """One MP4 per row from its recorded qpos (and tau for the overlay), on
    the calling thread. Frames stream into the writer, so one frame is held
    at a time. A Roboto lane that times out on straight_slow records 6350
    steps. A renderer that fails to start or write warns and leaves the
    numbers alone. A video it stopped partway is deleted."""
    from humanoid_lab.eval.render import SceneView
    from humanoid_lab.eval.video import _pick_camera
    from humanoid_lab.eval.writer import write_video

    every = max(1, round(1 / (30 * env.dt)))
    camera = _pick_camera(env.mj_model, env.robot_spec.eval_camera)
    path = None
    try:
        with SceneView(env, size=size, camera=camera, torque=overlay_torque) as view:
            for name, (qpos, tau) in clips.items():
                if not len(qpos):
                    print(f"courses: no video for {name}: its first seed recorded no course step")
                    continue
                frames = (
                    view.frame(qpos[i], torque=tau[i] if overlay_torque else None)
                    for i in range(0, len(qpos), every)
                )
                path = out_dir / f"{name}.mp4"
                write_video(path, frames, 1.0 / (env.dt * every))
                path = None
    except Exception as exc:  # noqa: BLE001 -- any GL or writer failure, same fallback
        if path is not None:
            path.unlink(missing_ok=True)
        print(f"courses: warning: videos stopped, renderer unavailable ({exc})", file=sys.stderr)
