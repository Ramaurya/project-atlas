"""
pipeline.py — the single frame-processing API shared by video-file and live-stream modes:

    pipeline = VisionPipeline(make_grounder())
    result   = pipeline.process_frame(frame_bgr, timestamp_ms, "the red coffee mug")

`process_frame` never waits for the VLM. Each call:
  1. downsizes the frame to the working resolution (default 640 px wide) and converts to HSV;
  2. drains finished async grounding results and applies them (seed / confirm / drift-correct / veto);
  3. runs the fast local tracker step (back-projection -> clean mask -> gated component -> geometry);
  4. schedules a new background grounding request when needed (startup, LOST/unconfirmed every
     `reground_s`, or a periodic keyframe every `keyframe_s` while TRACKING);
  5. returns a JSON-serialisable record in ORIGINAL frame pixel coordinates.
"""

from __future__ import annotations

import math
import time
from collections import deque

import cv2
import numpy as np

from grounder import AsyncGrounder, GroundingResult, VisionGrounder
from segmenter_tracker import LOST, REACQUIRING, TRACKING, SegmenterTracker, TrackerConfig


def _iou(a, b) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class VisionPipeline:
    def __init__(self, grounder: VisionGrounder, work_width: int = 640, keyframe_s: float = 2.5,
                 reground_s: float = 1.0, tracker_cfg: TrackerConfig | None = None):
        self.async_grounder = AsyncGrounder(grounder)
        self.backend_name = grounder.name
        self.work_width = work_width
        self.keyframe_s = keyframe_s
        self.reground_s = reground_s
        self.tracker = SegmenterTracker(tracker_cfg)
        self.description: str | None = None
        self.generation = 0
        self.frame_idx = -1
        self.last_submit_ts: float | None = None
        self.last_sync_ts: float | None = None        # stream ts of the frame the last applied VLM result saw
        self.last_grounding: GroundingResult | None = None
        self.bbox_history: deque = deque(maxlen=600)   # (frame_idx, bbox_work | None)
        self.prev_centroid_px = None
        self.prev_ts = None
        self.smooth_centroid = None
        self.events: list[str] = []
        # last frame artefacts for overlay (working resolution)
        self.last_work_frame = None
        self.last_mask = None
        self.last_geom = None
        self.scale = 1.0

    def close(self) -> None:
        self.async_grounder.close()

    # ------------------------------------------------------------------
    def _reset_for_description(self, description: str) -> None:
        self.description = description
        self.generation += 1
        self.tracker.reset()
        self.last_submit_ts = None
        self.last_sync_ts = None
        self.bbox_history.clear()
        self.prev_centroid_px = None
        self.smooth_centroid = None

    def _bbox_at(self, frame_idx: int):
        for idx, bb in reversed(self.bbox_history):
            if idx == frame_idx:
                return bb
            if idx < frame_idx:
                break
        return None

    def _apply_grounding(self, res: GroundingResult, ts: float) -> None:
        if res.generation != self.generation:
            return  # stale result for an old description
        self.last_grounding = res
        tr = self.tracker
        if res.found is None:
            self.events.append(f"f{self.frame_idx}: VLM error ({res.error})")
            return
        self.last_sync_ts = res.ts
        if res.found is False:
            if tr.status == TRACKING and not getattr(self, "_veto_pending", False):
                self._veto_pending = True          # first "not found" while tracking: re-check quickly
                self.last_submit_ts = None
                self.events.append(f"f{self.frame_idx}: VLM not-found while TRACKING -> immediate re-check")
            else:
                self._veto_pending = False
                tr.veto()
                self.events.append(f"f{self.frame_idx}: VLM not-found -> LOST (veto local re-acquisition)")
            return
        self._veto_pending = False
        ours = self._bbox_at(res.frame_idx)
        agrees = ours is not None and (
            _iou(ours, res.bbox) >= 0.15
            or (res.bbox[0] <= ours[0] + ours[2] / 2 <= res.bbox[0] + res.bbox[2]
                and res.bbox[1] <= ours[1] + ours[3] / 2 <= res.bbox[1] + res.bbox[3])
        )
        if tr.model is None or not agrees:
            tr.apply_grounding(res.model, res.bbox, res.ts, replace_model=True)
            why = "seed" if ours is None else "drift/re-acquire: VLM box disagrees with local mask"
            self.events.append(f"f{self.frame_idx}: VLM found ({why}) -> re-seed")
        else:
            tr.apply_grounding(res.model, res.bbox, res.ts, replace_model=False)
            self.events.append(f"f{self.frame_idx}: VLM confirms track")

    def _maybe_submit(self, work_bgr: np.ndarray, ts: float) -> None:
        if self.async_grounder.busy:
            return
        tr = self.tracker
        since = math.inf if self.last_submit_ts is None else ts - self.last_submit_ts
        need = False
        if tr.model is None or tr.status == LOST:
            need = since >= self.reground_s
        elif tr.status == REACQUIRING and not tr.vlm_confirmed:
            need = since >= self.reground_s * 0.25         # unconfirmed local candidate: verify semantically now
        elif tr.status == TRACKING:
            need = since >= self.keyframe_s                # periodic drift check
        if need and self.async_grounder.submit(work_bgr, self.description, self.frame_idx, ts, self.generation):
            self.last_submit_ts = ts

    # ------------------------------------------------------------------
    def process_frame(self, frame: np.ndarray, timestamp_ms: float, description: str) -> dict:
        t0 = time.perf_counter()
        self.frame_idx += 1
        ts = timestamp_ms / 1000.0
        if description != self.description:
            self._reset_for_description(description)

        H, W = frame.shape[:2]
        scale = min(1.0, self.work_width / float(W))
        work = cv2.resize(frame, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else frame
        self.scale = scale
        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)

        for res in self.async_grounder.poll():
            self._apply_grounding(res, ts)

        mask, geom = self.tracker.step(hsv, ts)
        status = self.tracker.status
        self.bbox_history.append((self.frame_idx, geom["bbox"] if geom else None))
        self._maybe_submit(work, ts)

        inv = 1.0 / scale
        rec = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(float(timestamp_ms), 3),
            "status": status,
            "description": description,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "obb": None,
            "orientation_deg": None,
            "orientation_reliable": None,
            "area_px": 0,
            "area_pct": 0.0,
            "displacement_px": None,
            "velocity_px_s": None,
            "centroid_smoothed_px": None,
            "reject_reason": None if geom is not None else self.tracker.last_reject,
        }
        if geom is not None:
            cx, cy = geom["centroid"][0] * inv, geom["centroid"][1] * inv
            x, y, w, h = geom["bbox"]
            area = geom["area_px"] * inv * inv
            (ox, oy), (ow, oh), oang = geom["obb"]["center"], geom["obb"]["size"], geom["obb"]["angle_deg"]
            rec.update({
                "centroid_px": [round(cx, 2), round(cy, 2)],
                "centroid_norm": [round(cx / W, 5), round(cy / H, 5)],
                "bbox": [round(x * inv, 1), round(y * inv, 1), round(w * inv, 1), round(h * inv, 1)],
                "obb": {"center": [round(ox * inv, 2), round(oy * inv, 2)], "size": [round(ow * inv, 2), round(oh * inv, 2)], "angle_deg": round(oang, 2)},
                "orientation_deg": round(geom["orientation_deg"], 2),
                "orientation_reliable": geom["orientation_reliable"],
                "area_px": int(round(area)),
                "area_pct": round(100.0 * area / (W * H), 4),
            })
            # displacement / velocity (frame-to-frame, only across consecutive detections)
            c = np.array([cx, cy])
            if self.prev_centroid_px is not None and self.prev_ts is not None and ts > self.prev_ts:
                d = c - self.prev_centroid_px
                rec["displacement_px"] = [round(float(d[0]), 2), round(float(d[1]), 2)]
                rec["velocity_px_s"] = [round(float(d[0] / (ts - self.prev_ts)), 1), round(float(d[1] / (ts - self.prev_ts)), 1)]
            # jitter filter: exponential smoothing of the centroid for downstream consumers
            self.smooth_centroid = c if self.smooth_centroid is None else 0.6 * self.smooth_centroid + 0.4 * c
            rec["centroid_smoothed_px"] = [round(float(self.smooth_centroid[0]), 2), round(float(self.smooth_centroid[1]), 2)]
            self.prev_centroid_px, self.prev_ts = c, ts
        else:
            self.prev_centroid_px, self.prev_ts, self.smooth_centroid = None, None, None

        latency_ms = (time.perf_counter() - t0) * 1000.0
        rec["latency_ms"] = round(latency_ms, 3)
        rec["fps_instant"] = round(1000.0 / max(latency_ms, 1e-3), 1)
        rec["vlm_sync_age_ms"] = None if self.last_sync_ts is None else round((ts - self.last_sync_ts) * 1000.0, 1)
        rec["vlm_pending"] = self.async_grounder.busy
        rec["vlm_backend"] = self.backend_name

        self.last_work_frame, self.last_mask, self.last_geom = work, mask, geom
        return rec


# -----------------------------------------------------------------------------
# Overlay
# -----------------------------------------------------------------------------

_STATUS_COLOURS = {TRACKING: (60, 200, 60), REACQUIRING: (0, 190, 255), LOST: (60, 60, 230)}


def draw_overlay(pipeline: VisionPipeline, rec: dict, loop_fps: float | None = None) -> np.ndarray:
    """Semi-transparent mask, cleaned contour, centroid crosshair, principal-axis arrow, status, FPS."""
    img = pipeline.last_work_frame.copy()
    mask, geom = pipeline.last_mask, pipeline.last_geom
    if mask is not None and geom is not None:
        tint = np.zeros_like(img)
        tint[:] = (255, 80, 0)
        sel = mask > 0
        img[sel] = cv2.addWeighted(img, 0.55, tint, 0.45, 0)[sel]
        cv2.drawContours(img, [geom["contour"]], -1, (0, 255, 255), 2)
        cv2.polylines(img, [np.int32(geom["obb"]["points"])], True, (255, 0, 255), 1)
        x, y, w, h = geom["bbox"]
        cv2.rectangle(img, (x, y), (x + w, y + h), (200, 200, 200), 1)
        cx, cy = geom["centroid"]
        c = (int(round(cx)), int(round(cy)))
        cv2.drawMarker(img, c, (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
        ang = math.radians(geom["orientation_deg"])
        L = max(20.0, 0.5 * geom["axis_major_px"])
        tip = (int(round(cx + L * math.cos(ang))), int(round(cy - L * math.sin(ang))))
        cv2.arrowedLine(img, c, tip, (0, 0, 255), 2, tipLength=0.25)
    status = rec["status"]
    col = _STATUS_COLOURS[status]
    (tw, _), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(img, (8, 8), (8 + tw + 16, 38), col, -1)
    cv2.putText(img, status, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    fps_txt = f"proc {rec['fps_instant']:.0f} fps"
    if loop_fps:
        fps_txt += f" | loop {loop_fps:.1f} fps"
    vlm = rec["vlm_sync_age_ms"]
    vlm_txt = f"VLM[{rec['vlm_backend']}] sync {vlm / 1000:.1f}s ago" if vlm is not None else f"VLM[{rec['vlm_backend']}] waiting"
    if rec["vlm_pending"]:
        vlm_txt += " (request in flight)"
    lines = [fps_txt, vlm_txt, f'prompt: "{rec["description"][:48]}"']
    if rec["centroid_px"]:
        lines.append(f"c=({rec['centroid_px'][0]:.0f},{rec['centroid_px'][1]:.0f}) th={rec['orientation_deg']:.1f}deg A={rec['area_pct']:.2f}%")
    # text panel: dark translucent box + single-stroke white text (thick "outline" strokes do not
    # align with thin strokes in OpenCV 5's font renderer)
    font, fs = cv2.FONT_HERSHEY_SIMPLEX, 0.5
    sizes = [cv2.getTextSize(t, font, fs, 1)[0] for t in lines]
    box_w = max(w for w, _ in sizes) + 16
    box_h = 20 * len(lines) + 10
    y0 = img.shape[0] - box_h - 4
    panel = img[y0:y0 + box_h, 4:4 + box_w]
    panel[:] = (panel * 0.35).astype(np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (12, y0 + 20 * (i + 1)), font, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return img
