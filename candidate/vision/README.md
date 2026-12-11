# Level 3: Live Prompt-Driven Object Segmentation & Localization

You describe an object in plain English, for example *"the red coffee mug"*. The pipeline then finds that object in a video file or a live stream, segments it pixel by pixel, and reports its geometry on every frame:
- centroid (in pixels and normalized)
- axis-aligned box and oriented box
- principal-axis angle
- area
- velocity
- status: `TRACKING` / `REACQUIRING` / `LOST`

It needs only Python, OpenCV and NumPy, and runs on CPU. The VLM is pluggable through environment variables.

## Quick start (under 2 minutes)

```bash
pip install -r candidate/vision/requirements.txt          # opencv-python, numpy

# 1) Offline self-test: geometry unit tests, occlusion run, FPS benchmark, API contract (~20 s)
python candidate/vision/test_and_benchmark.py

# 2) Run on a video file (offline mock VLM if no key is set)
python candidate/vision/runner.py --prompt "the red coffee mug" --video candidate/vision/out/sample_clip.mp4
```

Outputs go to `candidate/vision/out/`: `tracks.jsonl` (one record per frame) and `annotated.mp4` (overlay).

## Plugging in the evaluator's live API (zero code edits)

Either set environment variables, or copy `.env.example` to `candidate/vision/.env` and fill it in.

| Variable | OpenAI-compatible | Gemini |
|---|---|---|
| `VISION_API_URL` | `https://api.openai.com/v1` (or any `/chat/completions` server) | `https://generativelanguage.googleapis.com/v1beta` |
| `VISION_API_KEY` | your key | your key |
| `VISION_MODEL` | e.g. `gpt-4o-mini`, `gpt-4o` | e.g. `gemini-2.0-flash` |
| `VISION_API_FORMAT` *(optional)* | `openai` | `gemini` |

The format is auto-detected: a Gemini URL or a `gemini*` model selects the Gemini adapter, anything else uses the OpenAI adapter. With no key, the offline mock is used. You can also force a backend with `--grounder openai|gemini|mock`.

PowerShell:
```powershell
$env:VISION_API_URL="https://api.openai.com/v1"; $env:VISION_API_KEY="sk-..."; $env:VISION_MODEL="gpt-4o-mini"
python candidate/vision/runner.py --prompt "the person holding a backpack" --video path\to\unseen.mp4
```
bash:
```bash
export VISION_API_URL=https://api.openai.com/v1 VISION_API_KEY=sk-... VISION_MODEL=gpt-4o-mini
python candidate/vision/runner.py --prompt "the silver wrench" --video path/to/unseen.mp4
```

## Input modes (same core `process_frame` API)

```bash
# complete video file (replayed at native fps so VLM latency is realistic; --pace max = as fast as possible)
python candidate/vision/runner.py --prompt "..." --video clip.mp4

# live webcam (index), with on-screen preview (q / Esc to quit)
python candidate/vision/runner.py --prompt "..." --live 0 --show

# live image-sequence directory (frame_00001.jpg, ...) or a network stream (MJPEG / RTSP / HTTP)
python candidate/vision/runner.py --prompt "..." --live path/to/frames_dir --fps 30
python candidate/vision/runner.py --prompt "..." --live rtsp://host/stream
```

Using it from Python:
```python
from grounder import make_grounder
from pipeline import VisionPipeline
pipe = VisionPipeline(make_grounder())               # env-configured backend
rec = pipe.process_frame(frame_bgr, timestamp_ms, "the red coffee mug")   # never blocks on the VLM
```

Useful flags:

| Flag | Effect |
|---|---|
| `--work-width 640` | Working resolution of the fast loop |
| `--keyframe-s 2.5` | How often the VLM re-checks for drift while tracking |
| `--reground-s 1.0` | How often the VLM is retried while lost |
| `--mock-latency-ms 700` | Simulated VLM latency in mock mode |
| `--mock-json reply.json` | Mock mode: use a pasted web-chat VLM reply |
| `--max-frames N` | Stop after N frames |
| `--no-video` | Don't write `annotated.mp4` |

## Architecture

```
 frame ─► process_frame (main thread, never waits)                  AsyncGrounder (background thread)
          1. resize to 640 px wide, BGR→HSV                    ┌──► VLM call (OpenAI / Gemini / mock)
          2. poll finished VLM results ◄───────────────────────┤      → bbox of "the <description>"
          3. back-project colour model → P(object|pixel)       │    GrabCut inside bbox → seed mask
          4. threshold P>0.5 → OPEN 3×3 → CLOSE 7×7            │    HSV likelihood-ratio model
          5. connected components, gated by area ratio,        │      P = h_obj / (h_obj + h_bg)
             mean probability and max jump → fill holes        │
          6. moments/PCA/minAreaRect → geometry                │
          7. state machine + schedule next VLM request ────────┘  (startup, LOST every 1 s,
          8. JSON record (original-resolution pixels)               unconfirmed candidate, keyframe 2.5 s)
```

| File | Role |
|---|---|
| `grounder.py` | `VisionGrounder` adapters (OpenAI-compatible, Gemini, Mock), structured grounding prompt, robust JSON parsing (fences, Gemini `box_2d`, pixel or normalized boxes), `AsyncGrounder` worker, GrabCut seeding |
| `segmenter_tracker.py` | Mask cleaning, `mask_geometry` (moments / PCA / minAreaRect), `AppearanceModel`, `SegmenterTracker` state machine |
| `pipeline.py` | `VisionPipeline.process_frame`: VLM scheduling, drift and veto logic, output record, overlay drawing |
| `runner.py` | CLI: `--video` / `--live`, writes `tracks.jsonl` and `annotated.mp4` |
| `synthetic.py` | Sample clip with exact per-frame ground truth: occlusion, same-colour decoy, distractors, noise |
| `test_and_benchmark.py` | Automated verification (see below) |

**Status logic:**
- **`TRACKING`**: a gated mask was found this frame, on a track the VLM has confirmed.
- **`REACQUIRING`**: one of two things:
  - up to 6 missed frames after a track (area 0; no mask is invented), or
  - a new local candidate that is waiting for VLM confirmation.
- **`LOST`**: more than 6 consecutive misses, or the VLM said "not found". Area is 0 and the VLM is retried every second.

A VLM "not found" also blocks local promotion until the VLM finds the object again, so the tracker can't lock onto a lookalike. A periodic VLM keyframe that disagrees with the local mask re-seeds the tracker (drift correction).

## Output record (`out/tracks.jsonl`)

```json
{"frame_idx": 100, "timestamp_ms": 3333.333, "status": "TRACKING", "description": "the red coffee mug", "centroid_px": [210.09, 260.08], "centroid_norm": [0.32826, 0.54183], "bbox": [156.0, 218.0, 109.0, 86.0], "obb": {"center": [210.02, 260.29], "size": [98.6, 55.52], "angle_deg": -21.8}, "orientation_deg": 21.96, "orientation_reliable": true, "area_px": 5347, "area_pct": 1.7406, "displacement_px": [2.97, -1.96], "velocity_px_s": [89.0, -58.8], "centroid_smoothed_px": [205.44, 263.1], "reject_reason": null, "latency_ms": 12.671, "fps_instant": 78.9, "vlm_sync_age_ms": 833.3, "vlm_pending": false, "vlm_backend": "mock", "loop_fps": 30.0}
```

All pixel values are in original input resolution. Field conventions:
- `orientation_deg`: the major axis, counter-clockwise from +x as seen on screen, in (−90°, 90°].
- `fps_instant`: processing throughput of that frame.
- `loop_fps`: the actual input rate.
- `vlm_sync_age_ms`: stream time since the frame that the last applied VLM answer looked at.

## Verification (`python candidate/vision/test_and_benchmark.py`)

1. **Geometry unit tests** on exactly rasterized rotated rectangles and an ellipse: centroid error < 0.5 px, area error < 1 %, angle error < 0.5°. Also tests exact bbox, cleaning (specks, decoy blob, hole) and empty mask → `LOST`.
2. **End-to-end run** of the real CLI on `out/sample_clip.mp4`. Mock VLM, 700 ms latency, realtime pacing. The object is fully hidden for frames 145–181. The test checks:
   - no mask on any hidden frame
   - `LOST` throughout the absence
   - `LOST → REACQUIRING → TRACKING` on re-entry
   - accuracy against ground truth
3. **CPU benchmark** of `process_frame` while actually tracking (VLM runs in the background): avg / p95 latency at 640×480 and 1280×720 input, and with overlay. Requires ≥ 15 FPS and p95 ≤ 66.7 ms.
4. **Live-API contract test**: local fake OpenAI and Gemini servers. Exercises env vars → HTTP request → reply parsing → bbox, plus key headers and the no-key → mock fallback.

Measured on the development laptop (Python 3.14, OpenCV 5.1, CPU only). Full report in `out/test_report.json`.

| Metric | Result over repeated runs (varies with laptop load) |
|---|---|
| `process_frame`, 640×480 input | 9–10 ms avg, 11–13 ms p95 → **~97–110 FPS** |
| `process_frame`, 1280×720 input | 7–10 ms avg, 8–18 ms p95 → **~99–146 FPS** |
| `process_frame` + overlay rendering | 12–15 ms avg, 15–23 ms p95 → **~66–84 FPS** |
| Requirement | ≥ 15 FPS, p95 ≤ 66.7 ms ✔ (worst observed p95: 23 ms) |
| Tracking accuracy vs ground truth | centroid 0.31 px mean (0.51 p95), area 3.4 % mean, angle 0.43° mean (1.1° p95) |

## Known limits

- **Colour-only appearance.** The fast loop tracks by colour appearance. An object with almost no colour difference from its surroundings (grey on grey, strong white-balance change) can be lost; the VLM keyframes then re-seed it.
- **Same-colour twins.** Two same-colour instances right next to each other can merge into one mask; the area gate and VLM drift check limit how long that lasts.
- **One target at a time.** A new `--prompt`, or a new description passed to `process_frame`, resets the tracker.
