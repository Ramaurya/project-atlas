# Level 3 — Engineering Answers

## 1. Hybrid Architecture & Sampling Rate

The slow semantic step runs entirely in a background `AsyncGrounder` thread:
1. The VLM call (OpenAI-compatible or Gemini, configured through env vars) returns a bounding box for the plain-English description.
2. GrabCut then segments the object inside that box.
3. From that segment, the thread builds an HSV likelihood-ratio colour model.

`process_frame` never waits. It only polls for finished results and swaps in the ready model. It then runs the fast loop: back-projection, morphological cleaning, gated connected components, and geometry from moments. At most one VLM request is in flight. Requests are sent at startup, every 1 s while LOST, immediately for an unconfirmed re-entry candidate, and as a 2.5 s keyframe while TRACKING.

Measured on a CPU-only laptop over repeated runs, with the VLM latency simulated at 700 ms:
- 640×480: **~97–110 FPS**, p95 11–13 ms
- 1280×720 input: ~99–146 FPS
- with overlay rendering: ~66–84 FPS, worst p95 23 ms

All are far above the 15 FPS / 66.7 ms target.

## 2. Mask Image Processing

Every frame:
1. The per-pixel P(object | colour) map is blurred, thresholded at P > 0.5, then cleaned with **OPEN 3×3** (removes specks) and **CLOSE 7×7** (fills gaps).
2. **Connected components** are filtered by area ratio to the reference area, mean probability, and a max-jump gate. The gate rejects teleports and noise spikes.
3. The chosen component has its **holes filled** via its external contour.

Geometry comes from the mask itself:
- centroid = m10/m00, m01/m00
- area = pixel count
- orientation = principal axis from the central-moment covariance, i.e. PCA
- `boundingRect` and `minAreaRect` give the axis-aligned and oriented boxes
- displacement and velocity come from consecutive centroids, plus an EMA-smoothed centroid as the jitter filter

**Verification:**
- Unit tests on exactly rasterized rotated rectangles and an ellipse: worst centroid error 0.36 px, area 0.64 %, angle 0.11°.
- Against per-frame ground truth on the noisy sample clip: centroid 0.31 px mean, area 3.4 %, angle 0.43°.
- Cleaning with 1 % salt noise, a decoy blob and a hole shifted the centroid by only 0.008 px.

## 3. Failure & Re-Acquisition Handling

**Drift and absence are detected locally:**
- A frame with no component passing the gates (area 35–280 % of reference, enough mean probability, plausible jump from the predicted position) counts as a miss.
- After 6 consecutive misses the status becomes `LOST`. While `LOST` and `REACQUIRING`, `area_px = 0` and no mask is invented: on the sample clip, all 37 fully hidden frames are `LOST` with area 0.

**A VLM "not found" is a veto.** Local candidates can then only be reported as `REACQUIRING`, never `TRACKING`, so the tracker can't lock onto a same-coloured lookalike. The small red decoy dot is never tracked.

**Re-entry:**
1. A new local candidate becomes `REACQUIRING` immediately.
2. It triggers an immediate VLM check.
3. It is promoted to `TRACKING` only when the VLM confirms the object. On the clip this took 0.7 s after re-entry.

A periodic keyframe whose VLM box disagrees with the local mask re-seeds the model (drift correction).

## 4. Live API Readiness

The evaluator sets three env vars, or fills `candidate/vision/.env` from `.env.example`, then runs:
- `VISION_API_URL` (e.g. `https://api.openai.com/v1`, or the Gemini `v1beta` URL)
- `VISION_API_KEY`
- `VISION_MODEL`

```
python candidate/vision/runner.py --prompt "<description>" --video <file>
python candidate/vision/runner.py --prompt "<description>" --live <0 | frames_dir | stream URL>
```

The adapter format is auto-detected. No code edits are needed. Both HTTP adapters are covered by a contract test against local fake OpenAI and Gemini servers.

**Edge case that could still be hard:** the fast loop tracks by colour appearance. So these can lose the mask or merge it until the next VLM keyframe re-seeds it (about 2.5 s):
- a low-saturation target on a similar background, e.g. "the silver wrench" on a grey bench
- a sudden lighting or white-balance change
- two identical same-coloured objects touching each other
