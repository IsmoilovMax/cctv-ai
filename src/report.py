"""Pipeline'ni oynasiz ishlatib, 연구노트 uchun rasm va vaqt statistikasini yaratadi.

Ishlatish (repo ildizidan):
    python src/report.py --video videos/face-demographics-walking.mp4
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from pipeline import STAGES, Pipeline
from visualization import draw

REPORT_STAGES = STAGES + ["Draw"]


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline vaqt hisoboti")
    parser.add_argument("--video", default=str(config.DEFAULT_SOURCE))
    parser.add_argument("--out", default=str(config.ROOT / "docs" / "images"))
    parser.add_argument("--snapshots", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(args.video).stem

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError(f"Video could not be opened: {args.video}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        total_frames = min(total_frames, args.max_frames)

    pipeline = Pipeline()
    ok, first_frame = capture.read()
    if ok:
        pipeline.warmup(first_frame)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    snapshot_ids = set(np.linspace(0, total_frames - 1, args.snapshots + 2, dtype=int)[1:-1])

    timings = defaultdict(list)
    saved = []
    fall_saved = False
    frame_idx = 0
    run_start = time.perf_counter()

    while frame_idx < total_frames:
        ok, frame = capture.read()
        if not ok:
            break

        result = pipeline.process(frame, frame_idx / fps)

        start = time.perf_counter()
        canvas = draw(result)
        result.timings["Draw"] = (time.perf_counter() - start) * 1000
        result.timings["Total"] = sum(result.timings.values())

        for stage, value in result.timings.items():
            timings[stage].append(value)

        is_first_fall = result.any_fall and not fall_saved
        if frame_idx in snapshot_ids or is_first_fall:
            suffix = "fall" if is_first_fall else f"{frame_idx:05d}"
            path = out_dir / f"{name}_{suffix}.jpg"
            cv2.imwrite(str(path), add_timing_panel(canvas, result.timings, frame_idx))
            saved.append(path)
            fall_saved = fall_saved or result.any_fall

        frame_idx += 1

    capture.release()
    wall_time = time.perf_counter() - run_start

    demographics = [
        {"id": track_id, "gender": track.gender, "age": round(track.age, 1)}
        for track_id, track in sorted(pipeline.all_faces().items())
        if track.age is not None
    ]
    (out_dir / f"{name}_tracks.json").write_text(json.dumps(demographics, indent=2), encoding="utf-8")

    chart_path = out_dir / f"{name}_timing.png"
    save_timing_chart(timings, chart_path, name)

    summary = build_summary(
        name=name,
        video=args.video,
        resolution=f"{width}x{height}",
        frames=frame_idx,
        wall_time=wall_time,
        timings=timings,
        max_tracks=pipeline.face_tracker.next_track_id - 1,
        saved=saved,
        chart_path=chart_path,
    )
    (out_dir / f"{name}_timing.md").write_text(summary, encoding="utf-8")
    print(summary)


def add_timing_panel(frame, timings, frame_idx):
    scale = frame.shape[0] / 432
    line_h, font = int(30 * scale), 0.6 * scale
    thickness = max(1, int(scale))
    panel = np.full((frame.shape[0], int(300 * scale), 3), 30, dtype=np.uint8)

    rows = [(f"Frame {frame_idx}", "")]
    rows += [(stage, f"{timings[stage]:.1f} ms") for stage in REPORT_STAGES]
    rows += [("Total", f"{timings['Total']:.1f} ms"), ("FPS", f"{1000 / timings['Total']:.1f}")]

    for i, (key, value) in enumerate(rows):
        y = line_h * (i + 1)
        color = (0, 255, 255) if key in ("Total", "FPS") else (255, 255, 255)
        cv2.putText(panel, key, (int(15 * scale), y), cv2.FONT_HERSHEY_SIMPLEX, font, color, thickness)
        cv2.putText(panel, value, (int(160 * scale), y), cv2.FONT_HERSHEY_SIMPLEX, font, color, thickness)

    return np.hstack([frame, panel])


def save_timing_chart(timings, path, title):
    means = [np.mean(timings[stage]) for stage in REPORT_STAGES]

    fig, (ax_bar, ax_line) = plt.subplots(1, 2, figsize=(14, 5))

    bars = ax_bar.bar(REPORT_STAGES, means, color="tab:blue")
    ax_bar.bar_label(bars, fmt="%.1f")
    ax_bar.set_ylabel("ms / frame")
    ax_bar.set_title("Average time per stage")

    for stage in ["Total", "Pose", "Age/Gender"]:
        ax_line.plot(timings[stage], linewidth=0.8, label=stage)
    ax_line.set_xlabel("frame")
    ax_line.set_ylabel("ms")
    ax_line.set_title("Per-frame processing time")
    ax_line.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build_summary(name, video, resolution, frames, wall_time, timings, max_tracks, saved, chart_path):
    total_mean = np.mean(timings["Total"])
    rows = [
        f"| {stage} | {np.mean(timings[stage]):.2f} | {np.median(timings[stage]):.2f} | "
        f"{np.percentile(timings[stage], 95):.2f} | {np.max(timings[stage]):.2f} | "
        f"{np.mean(timings[stage]) / total_mean * 100:.1f}% |"
        for stage in REPORT_STAGES + ["Total"]
    ]
    images = "\n".join(f"- `{path.as_posix()}`" for path in saved)

    return f"""## {name}

- Video: `{video}` ({resolution})
- Ishlangan kadrlar: {frames}
- Umumiy vaqt: {wall_time:.1f} s (o'rtacha {frames / wall_time:.2f} FPS)
- Yaratilgan ID soni: {max_tracks}

| Bosqich | Mean (ms) | Median (ms) | P95 (ms) | Max (ms) | Ulush |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

Grafik: `{chart_path.as_posix()}`

Rasmlar:
{images}
"""


if __name__ == "__main__":
    main()
