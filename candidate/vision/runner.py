"""
runner.py — single CLI entry point for Level 3 (video file OR live stream, same core API).

Examples
  python candidate/vision/runner.py --prompt "the red coffee mug" --video clip.mp4
  python candidate/vision/runner.py --prompt "the person holding a backpack" --live 0            # webcam 0
  python candidate/vision/runner.py --prompt "the silver wrench" --live path/to/frames_dir       # image sequence
  python candidate/vision/runner.py --prompt "the red mug" --live http://host:8080/stream.mjpg   # MJPEG/RTSP/HTTP

Outputs (default candidate/vision/out/):
  tracks.jsonl    one JSON record per processed frame
  annotated.mp4   overlay video (mask, contour, centroid, orientation arrow, status, FPS)

The VLM backend is chosen from environment variables (see .env.example); without a key the
offline mock grounder is used automatically.
"""

from __future__ import annotations

import argparse
import json
import signal
import statistics
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grounder import make_grounder  # noqa: E402
from pipeline import VisionPipeline, draw_overlay  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


# -----------------------------------------------------------------------------
# Frame sources -> generator of (frame_bgr, timestamp_ms)
# -----------------------------------------------------------------------------

def video_source(path: str, pace: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    t_start, i = time.perf_counter(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts_ms = i * 1000.0 / fps
        if pace == "realtime":  # replay the file like a live camera so VLM latency is realistic
            delay = t_start + ts_ms / 1000.0 - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        yield frame, ts_ms
        i += 1
    cap.release()


def dir_source(path: Path, fps: float, pace: str):
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"No images found in {path}")
    t_start = time.perf_counter()
    for i, f in enumerate(files):
        frame = cv2.imread(str(f))
        if frame is None:
            continue
        ts_ms = i * 1000.0 / fps
        if pace == "realtime":
            delay = t_start + ts_ms / 1000.0 - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        yield frame, ts_ms


def live_source(spec: str):
    src = int(spec) if spec.isdigit() else spec
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open live source: {spec}")
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame, (time.perf_counter() - t0) * 1000.0  # wall-clock timestamps for live input
    cap.release()


def open_source(args):
    if args.video:
        return video_source(args.video, args.pace)
    p = Path(args.live)
    if p.is_dir():
        return dir_source(p, args.fps, args.pace)
    return live_source(args.live)


# -----------------------------------------------------------------------------

def run(args) -> dict:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    grounder = make_grounder(args.grounder, mock_latency_ms=args.mock_latency_ms, mock_json=args.mock_json)
    pipe = VisionPipeline(grounder, work_width=args.work_width, keyframe_s=args.keyframe_s, reground_s=args.reground_s)
    print(f"[runner] grounder={grounder.name} prompt={args.prompt!r} work_width={args.work_width}", flush=True)

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    writer = None
    latencies, statuses, loop_fps = [], {}, None
    t_prev = None
    with open(out_dir / "tracks.jsonl", "w", encoding="utf-8") as jf:
        for frame, ts_ms in open_source(args):
            rec = pipe.process_frame(frame, ts_ms, args.prompt)
            now = time.perf_counter()
            if t_prev is not None:
                inst = 1.0 / max(now - t_prev, 1e-6)
                loop_fps = inst if loop_fps is None else 0.9 * loop_fps + 0.1 * inst
            t_prev = now
            rec["loop_fps"] = None if loop_fps is None else round(loop_fps, 1)
            jf.write(json.dumps(rec) + "\n")
            latencies.append(rec["latency_ms"])
            statuses[rec["status"]] = statuses.get(rec["status"], 0) + 1

            if not args.no_video or args.show:
                vis = draw_overlay(pipe, rec, loop_fps)
                if not args.no_video:
                    if writer is None:
                        fps_out = args.fps if args.live else (cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FPS) or 30)
                        writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps_out, (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if args.show:
                    cv2.imshow("ATLAS L3 tracker", vis)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
            if stop["flag"] or (args.max_frames and rec["frame_idx"] + 1 >= args.max_frames):
                break
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    pipe.close()

    lat = sorted(latencies)
    summary = {
        "frames": len(lat),
        "status_counts": statuses,
        "proc_latency_ms_avg": round(statistics.fmean(lat), 2) if lat else None,
        "proc_latency_ms_p95": round(lat[int(0.95 * (len(lat) - 1))], 2) if lat else None,
        "proc_fps_avg": round(1000.0 / statistics.fmean(lat), 1) if lat else None,
        "vlm_requests": pipe.async_grounder.requests,
        "vlm_errors": pipe.async_grounder.errors,
        "events": pipe.events[-12:],
        "outputs": [str(out_dir / "tracks.jsonl")] + ([] if args.no_video else [str(out_dir / "annotated.mp4")]),
    }
    print(json.dumps(summary, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Live prompt-driven object segmentation & localization (Level 3)")
    ap.add_argument("--prompt", required=True, help='plain-English description, e.g. "the red coffee mug"')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="path to a complete video file")
    src.add_argument("--live", help="webcam index (0), image-sequence directory, or stream URL (http/rtsp)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"), help="output directory")
    ap.add_argument("--grounder", default="auto", choices=["auto", "openai", "gemini", "mock"])
    ap.add_argument("--mock-latency-ms", type=float, default=700.0, help="simulated VLM latency in mock mode")
    ap.add_argument("--mock-json", help="mock mode: file with a recorded/pasted VLM JSON reply (or list)")
    ap.add_argument("--work-width", type=int, default=640, help="working resolution width for the fast loop")
    ap.add_argument("--keyframe-s", type=float, default=2.5, help="VLM drift-check period while TRACKING")
    ap.add_argument("--reground-s", type=float, default=1.0, help="VLM retry period while LOST")
    ap.add_argument("--pace", choices=["realtime", "max"], default="realtime",
                    help="video/dir input: replay at native fps (realtime) or as fast as possible (max)")
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate for image-directory input / live output video")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="live preview window (q / Esc to quit)")
    ap.add_argument("--no-video", action="store_true", help="skip writing annotated.mp4")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
