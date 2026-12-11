"""
test_and_benchmark.py — automated verification for Level 3.

    python candidate/vision/test_and_benchmark.py            # all three parts (~20 s)
    python candidate/vision/test_and_benchmark.py --quick    # skip the realtime end-to-end run

Part 1  Mask-geometry unit tests on synthetic rotated shapes with exact ground truth
        (centroid, area, orientation, bbox) + mask-cleaning robustness + empty-mask LOST case.
Part 2  End-to-end run of the real CLI pipeline (mock VLM with 700 ms latency, realtime pacing)
        on the sample clip containing a full-occlusion segment. Verifies:
          - LOST -> REACQUIRING -> TRACKING sequence after the absence segment,
          - area_px == 0 on every frame where the object is fully hidden (no hallucinated mask),
          - centroid / area / orientation accuracy against per-frame ground truth,
          - writes out/tracks.jsonl and out/annotated.mp4.
Part 3  Sustained sampling-rate benchmark of process_frame (CPU only): avg / p95 latency and FPS
        at 640x480 and 1280x720 input, plus end-to-end incl. overlay rendering. Requires >= 15 FPS.

Part 4  Live-API adapter contract test against local fake OpenAI / Gemini servers (no key needed).

Exit code 0 = all checks passed. A JSON report is written to out/test_report.json.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import synthetic  # noqa: E402
from grounder import MockGrounder  # noqa: E402
from pipeline import VisionPipeline, draw_overlay  # noqa: E402
from runner import build_parser, run  # noqa: E402
from segmenter_tracker import LOST, REACQUIRING, TRACKING, clean_mask, mask_geometry  # noqa: E402

OUT = HERE / "out"
REPORT: dict = {"checks": []}
FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    REPORT["checks"].append({"name": name, "passed": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def ang_err(a: float, b: float) -> float:
    return abs((a - b + 90.0) % 180.0 - 90.0)


# -----------------------------------------------------------------------------
# Part 1 — geometry
# -----------------------------------------------------------------------------

def draw_rotated_rect(shape, cx, cy, w, h, angle_deg):
    """Exact pixel-centre rasterisation (unbiased): a pixel is ON iff its centre lies inside the rectangle."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    a = math.radians(angle_deg)
    dx, dy = xx - cx, -(yy - cy)                      # visual frame (y up)
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return np.where((np.abs(u) <= w / 2) & (np.abs(v) <= h / 2), 255, 0).astype(np.uint8)


def part1_geometry() -> None:
    print("\nPart 1 — mask geometry unit tests (exact ground truth)")
    shape = (480, 640)
    worst = {"centroid": 0.0, "area": 0.0, "angle": 0.0}
    for (cx, cy, w, h, ang) in [(320.0, 240.0, 200, 60, 30.0), (250.5, 300.25, 160, 40, -45.0),
                                (400.3, 200.2, 180, 50, 0.0), (300.0, 260.0, 150, 45, 89.0),
                                (330.0, 230.0, 220, 70, -72.5), (200.0, 150.0, 120, 30, 12.0)]:
        g = mask_geometry(draw_rotated_rect(shape, cx, cy, w, h, ang))
        ce = math.dist(g["centroid"], (cx, cy))
        ae = abs(g["area_px"] - w * h) / (w * h)
        oe = ang_err(g["orientation_deg"], ang)
        worst["centroid"] = max(worst["centroid"], ce)
        worst["area"] = max(worst["area"], ae)
        worst["angle"] = max(worst["angle"], oe)
        print(f"    rect {w}x{h} @ {ang:+.1f}deg: centroid err {ce:.3f}px, area err {100 * ae:.2f}%, angle err {oe:.3f}deg")
    check("rotated-rectangle centroid error < 0.5 px", worst["centroid"] < 0.5, f"worst {worst['centroid']:.3f} px")
    check("rotated-rectangle area error < 1 %", worst["area"] < 0.01, f"worst {100 * worst['area']:.2f} %")
    check("rotated-rectangle orientation error < 0.5 deg", worst["angle"] < 0.5, f"worst {worst['angle']:.3f} deg")

    # ellipse: analytical area pi*a*b
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, ((320.0, 240.0), (220.0, 90.0), -35.0), 255, -1)  # cv2 angle is clockwise (y-down) -> visual +35
    g = mask_geometry(m)
    ea = abs(g["area_px"] - math.pi * 110 * 45) / (math.pi * 110 * 45)
    check("rotated ellipse: centroid, area, axis, orientation",
          math.dist(g["centroid"], (320, 240)) < 0.5 and ea < 0.02 and ang_err(g["orientation_deg"], 35.0) < 0.5
          and abs(g["axis_major_px"] - 220) < 4 and abs(g["axis_minor_px"] - 90) < 4,
          f"angle {g['orientation_deg']:.2f} (gt 35), area err {100 * ea:.2f} %, axes {g['axis_major_px']:.1f}/{g['axis_minor_px']:.1f} (gt 220/90)")

    # tight bbox of an axis-aligned rectangle must be exact
    m = np.zeros(shape, np.uint8)
    m[100:160, 50:250] = 255
    g = mask_geometry(m)
    check("tight bbox exact on axis-aligned block", g["bbox"] == [50, 100, 200, 60], str(g["bbox"]))

    # cleaning: salt noise + a separate decoy blob + a hole must not bias geometry
    rng = np.random.default_rng(0)
    base = draw_rotated_rect(shape, 320.0, 240.0, 200, 60, 30.0)
    noisy = base.copy()
    noisy[rng.random(shape) < 0.01] = 255         # 1 % salt specks everywhere
    cv2.circle(noisy, (560, 80), 12, 255, -1)      # smaller separate blob
    cv2.circle(noisy, (320, 240), 6, 0, -1)        # hole inside the object
    g0, g1 = mask_geometry(base), mask_geometry(clean_mask(noisy))
    ok = (math.dist(g0["centroid"], g1["centroid"]) < 0.5 and abs(g1["area_px"] - g0["area_px"]) / g0["area_px"] < 0.02
          and ang_err(g0["orientation_deg"], g1["orientation_deg"]) < 0.5)
    check("morphological cleaning removes specks/decoy, fills hole", ok,
          f"centroid shift {math.dist(g0['centroid'], g1['centroid']):.3f}px, area diff {100 * abs(g1['area_px'] - g0['area_px']) / g0['area_px']:.2f}%")

    check("empty mask -> no geometry (LOST, area 0)", mask_geometry(np.zeros(shape, np.uint8)) is None)
    REPORT["geometry_worst"] = worst


# -----------------------------------------------------------------------------
# Part 2 — end-to-end on the sample clip (real CLI path, realtime pacing, mock VLM)
# -----------------------------------------------------------------------------

def part2_end_to_end() -> None:
    print("\nPart 2 — end-to-end run with absence/occlusion segment (realtime pacing, mock VLM 700 ms)")
    clip = OUT / "sample_clip.mp4"
    gts = synthetic.make_clip(clip)
    args = build_parser().parse_args(["--prompt", "the red coffee mug", "--video", str(clip),
                                      "--grounder", "mock", "--mock-latency-ms", "700", "--out", str(OUT)])
    summary = run(args)
    recs = [json.loads(l) for l in (OUT / "tracks.jsonl").read_text(encoding="utf-8").splitlines()]
    check("one tracks.jsonl record per frame with required fields",
          len(recs) == len(gts) and all(k in recs[0] for k in (
              "frame_idx", "timestamp_ms", "status", "centroid_px", "centroid_norm", "bbox", "orientation_deg",
              "area_px", "area_pct", "fps_instant", "vlm_sync_age_ms")), f"{len(recs)} records")

    hidden = [i for i, g in enumerate(gts) if g["visible_px"] == 0]
    h0, h1 = hidden[0], hidden[-1]
    halluc = [r["frame_idx"] for r in recs if gts[r["frame_idx"]]["visible_px"] == 0 and r["area_px"] > 0]
    check("no hallucinated mask while object is fully hidden", not halluc,
          f"hidden frames {h0}..{h1}, frames with area>0: {halluc[:5]}")
    lost_in_gap = [r["status"] for r in recs[h0:h1 + 1]].count(LOST)
    check("reports LOST during the absence segment", lost_in_gap >= (h1 - h0 + 1) - 2,
          f"{lost_in_gap}/{h1 - h0 + 1} hidden frames LOST")

    # status transitions after the gap
    seq = []
    for r in recs[h0:]:
        if not seq or seq[-1] != r["status"]:
            seq.append(r["status"])
    ok_seq = False
    for i in range(len(seq) - 2):
        if seq[i] == LOST and seq[i + 1] == REACQUIRING and seq[i + 2] == TRACKING:
            ok_seq = True
    check("LOST -> REACQUIRING -> TRACKING after re-entry", ok_seq, " -> ".join(seq))
    reappear = next(i for i in range(h1 + 1, len(gts)) if gts[i]["visible_px"] >= 0.5 * gts[i]["full_px"])
    retrack = next((r["frame_idx"] for r in recs[reappear:] if r["status"] == TRACKING), None)
    check("re-acquired TRACKING within 1.5 s of re-entry", retrack is not None and retrack - reappear <= 45,
          f"object >=50% visible at f{reappear}, TRACKING at f{retrack}")

    ce, ae, oe = [], [], []
    for r in recs:
        g = gts[r["frame_idx"]]
        if r["status"] == TRACKING and g["inside_frame"] and g["visible_px"] >= 0.95 * g["full_px"]:
            ce.append(math.dist(r["centroid_px"], g["centroid"]))
            ae.append(abs(r["area_px"] - g["visible_px"]) / g["visible_px"])
            oe.append(ang_err(r["orientation_deg"], g["angle_deg"]))
    acc = {"frames": len(ce), "centroid_mean_px": round(statistics.fmean(ce), 3), "centroid_p95_px": round(float(np.percentile(ce, 95)), 3),
           "area_mean_rel": round(statistics.fmean(ae), 4), "orientation_mean_deg": round(statistics.fmean(oe), 3),
           "orientation_p95_deg": round(float(np.percentile(oe, 95)), 3)}
    REPORT["tracking_accuracy"] = acc
    check("tracking accuracy vs ground truth (centroid < 2 px, area < 8 %, angle < 3 deg mean)",
          acc["centroid_mean_px"] < 2 and acc["area_mean_rel"] < 0.08 and acc["orientation_mean_deg"] < 3, json.dumps(acc))
    check("annotated.mp4 written", (OUT / "annotated.mp4").stat().st_size > 10_000)
    REPORT["end_to_end_summary"] = {k: v for k, v in summary.items() if k != "events"}


# -----------------------------------------------------------------------------
# Part 3 — sampling-rate benchmark
# -----------------------------------------------------------------------------

def bench(frames, label, with_overlay=False) -> dict:
    pipe = VisionPipeline(MockGrounder(latency_ms=700))
    desc = "the red coffee mug"
    # Prime: submit the first grounding and wait for it OUTSIDE the timed loop, so every timed frame
    # runs the full tracking path (back-projection, cleaning, components, geometry), not an idle LOST.
    pipe.process_frame(frames[0], 0.0, desc)
    while pipe.async_grounder.busy:
        time.sleep(0.01)
    lat, lat_mask, statuses = [], [], {}
    t_all = time.perf_counter()
    for i, f in enumerate(frames, start=1):
        t0 = time.perf_counter()
        rec = pipe.process_frame(f, i * 1000.0 / 30.0, desc)
        if with_overlay:
            draw_overlay(pipe, rec)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lat.append(dt_ms)
        if rec["area_px"] > 0:
            lat_mask.append(dt_ms)          # frames that ran the full mask + geometry path
        statuses[rec["status"]] = statuses.get(rec["status"], 0) + 1
    wall = time.perf_counter() - t_all
    pipe.close()
    lat_s = sorted(lat)
    res = {"label": label, "frames": len(lat), "avg_ms": round(statistics.fmean(lat_s), 2),
           "p95_ms": round(lat_s[int(0.95 * (len(lat_s) - 1))], 2), "max_ms": round(lat_s[-1], 2),
           "avg_fps": round(1000.0 / statistics.fmean(lat_s), 1), "sustained_fps": round(len(lat) / wall, 1),
           "status_counts": statuses, "mask_frames": len(lat_mask),
           "mask_frames_avg_ms": round(statistics.fmean(lat_mask), 2) if lat_mask else None,
           "mask_frames_p95_ms": round(sorted(lat_mask)[int(0.95 * (len(lat_mask) - 1))], 2) if lat_mask else None}
    print(f"    {label:<52} avg {res['avg_ms']:6.2f} ms | p95 {res['p95_ms']:6.2f} ms | {res['avg_fps']:6.1f} FPS | mask-frame p95 {res['mask_frames_p95_ms']} ms | {statuses}")
    return res


def part3_benchmark() -> None:
    print("\nPart 3 — CPU sampling-rate benchmark (process_frame; mock VLM runs async in background)")
    base = [f for f, _ in synthetic.iter_clip()]
    frames_480 = base * 3                                                   # 720 frames
    frames_720 = [cv2.resize(f, (1280, 720), interpolation=cv2.INTER_LINEAR) for f in base] * 2
    results = [bench(frames_480, "640x480 input, process_frame"),
               bench(frames_720, "1280x720 input (640 px working res), process_frame"),
               bench(frames_480, "640x480 input, process_frame + overlay", with_overlay=True)]
    REPORT["benchmark"] = results
    for r in results:
        share = r["mask_frames"] / r["frames"]
        ok = (r["avg_fps"] >= 15 and r["p95_ms"] <= 66.7 and share >= 0.4
              and r["mask_frames_p95_ms"] is not None and r["mask_frames_p95_ms"] <= 66.7)
        check(f"{r['label']}: >= 15 FPS, p95 <= 66.7 ms (all frames and mask frames)", ok,
              f"{r['avg_fps']} FPS, p95 {r['p95_ms']} ms; mask frames {100 * share:.0f}% with p95 {r['mask_frames_p95_ms']} ms")


# -----------------------------------------------------------------------------
# Part 4 — live-API adapter contract test (local fake OpenAI / Gemini servers)
# -----------------------------------------------------------------------------

def part4_api_contract() -> None:
    """
    Exercises the REAL HTTP adapters end-to-end (env vars -> request -> JSON reply -> bbox) against
    local fake servers speaking the OpenAI /chat/completions and Gemini :generateContent formats.
    The fake servers answer like a VLM would (colour-based box), so no paid key is needed.
    """
    import base64
    import os
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from grounder import make_grounder

    print("\nPart 4 — live API adapter contract (local fake OpenAI + Gemini endpoints)")
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.endswith("/chat/completions"):
                seen["openai_auth"] = self.headers.get("Authorization")
                parts = body["messages"][1]["content"]
                text = next(p["text"] for p in parts if p["type"] == "text")
                b64 = next(p["image_url"]["url"] for p in parts if p["type"] == "image_url").split(",", 1)[1]
            else:
                seen["gemini_key"] = self.headers.get("x-goog-api-key")
                parts = body["contents"][0]["parts"]
                text = next(p["text"] for p in parts if "text" in p)
                b64 = next(p["inline_data"]["data"] for p in parts if "inline_data" in p)
            img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
            desc = text.split('"')[1]
            g = MockGrounder(latency_ms=0).ground(img, desc)
            h, w = img.shape[:2]
            if self.path.endswith("/chat/completions"):
                x, y, bw, bh = g.bbox
                reply = {"found": True, "label": "mug", "bbox_norm": [x / w, y / h, (x + bw) / w, (y + bh) / h], "confidence": 0.9}
                out = {"choices": [{"message": {"content": "```json\n" + json.dumps(reply) + "\n```"}}]}
            else:  # Gemini-native box_2d [ymin, xmin, ymax, xmax] on a 0..1000 grid
                x, y, bw, bh = g.bbox
                reply = {"found": True, "label": "mug", "box_2d": [1000 * y / h, 1000 * x / w, 1000 * (y + bh) / h, 1000 * (x + bw) / w]}
                out = {"candidates": [{"content": {"parts": [{"text": json.dumps(reply)}]}}]}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    frame, gt = synthetic.render_frame(30, np.random.default_rng(1))
    expected = MockGrounder(latency_ms=0).ground(frame, "the red coffee mug").bbox
    saved = {k: os.environ.get(k) for k in ("VISION_API_URL", "VISION_API_KEY", "VISION_MODEL", "VISION_API_FORMAT")}
    try:
        for fmt, url in (("openai", f"http://127.0.0.1:{port}/v1"), ("gemini", f"http://127.0.0.1:{port}/v1beta")):
            os.environ.update({"VISION_API_URL": url, "VISION_API_KEY": "test-key-123", "VISION_MODEL": "fake-vlm", "VISION_API_FORMAT": fmt})
            backend = make_grounder("auto")
            res = backend.ground(frame, "the red coffee mug")
            err = max(abs(a - b) for a, b in zip(res.bbox, expected)) if res.bbox else None
            check(f"{fmt} adapter: env-configured request -> parsed bbox", res.found is True and err is not None and err < 2.0,
                  f"backend={backend.name}, bbox={None if not res.bbox else [round(v, 1) for v in res.bbox]}, max err {err if err is None else round(err, 2)} px")
        check("API keys sent in the right headers", seen.get("openai_auth") == "Bearer test-key-123" and seen.get("gemini_key") == "test-key-123")
        os.environ.pop("VISION_API_KEY")
        os.environ.pop("VISION_API_FORMAT")
        check("no key -> automatic offline mock mode", make_grounder("auto").name == "mock")
    finally:
        srv.shutdown()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip the realtime end-to-end run (Part 2)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT["environment"] = {"python": sys.version.split()[0], "opencv": cv2.__version__, "numpy": np.__version__}
    part1_geometry()
    if not a.quick:
        part2_end_to_end()
    part3_benchmark()
    part4_api_contract()
    (OUT / "test_report.json").write_text(json.dumps(REPORT, indent=2), encoding="utf-8")
    n = len(REPORT["checks"])
    print(f"\nRESULT: {n - len(FAILED)}/{n} checks passed" + (f" — FAILED: {FAILED}" if FAILED else " — ALL PASS"))
    print(f"Report: {OUT / 'test_report.json'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
