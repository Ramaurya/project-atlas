"""
segmenter_tracker.py — fast local segmentation, mask propagation, mask cleaning and
spatial geometry extraction (Level 3).

Everything in this module is CPU-cheap (a few ms per 640 px frame) and runs in the
per-frame loop. The slow semantic step (VLM grounding + GrabCut seeding) lives in
grounder.py and runs in a background thread; it hands this module an
`AppearanceModel` + a bounding box via `SegmenterTracker.apply_grounding()`.

Per-frame pipeline (SegmenterTracker.step):
    HSV frame --(appearance model back-projection)--> P(object | colour) map
      --(blur + threshold at P > 0.5)--> raw binary mask
      --(morph OPEN 3x3: remove specks, morph CLOSE 7x7: fill gaps)--> clean mask
      --(connected components, gated by area ratio / mean probability / max jump)--> one component
      --(fill holes via external contour)--> final binary mask
      --(image moments, PCA, minAreaRect)--> centroid, bbox, orientation, area, OBB
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

TRACKING = "TRACKING"
REACQUIRING = "REACQUIRING"
LOST = "LOST"

_K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


# -----------------------------------------------------------------------------
# Mask cleaning
# -----------------------------------------------------------------------------

def morph_clean(mask: np.ndarray) -> np.ndarray:
    """Morphological denoising: OPEN removes isolated specks, CLOSE fills small gaps/holes."""
    m = np.where(mask > 0, 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _K_OPEN)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _K_CLOSE)
    return m


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes of every blob by redrawing its external contour filled."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    if contours:
        cv2.drawContours(out, contours, -1, 255, thickness=cv2.FILLED)
    return out


def clean_mask(mask: np.ndarray, min_area: int = 30) -> np.ndarray:
    """Full cleaning for a stand-alone mask: morphology + keep the LARGEST component + fill holes."""
    m = morph_clean(mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(m)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    if stats[best, cv2.CC_STAT_AREA] < min_area:
        return np.zeros_like(m)
    return fill_holes(np.where(labels == best, 255, 0).astype(np.uint8))


# -----------------------------------------------------------------------------
# Geometry from a binary mask
# -----------------------------------------------------------------------------

def mask_geometry(mask: np.ndarray) -> dict | None:
    """
    Exact spatial geometry computed directly from a binary mask (image coords: x right, y down).

    Returns None for an empty mask. Keys:
      area_px          number of foreground pixels
      centroid         (cx, cy) from first-order moments m10/m00, m01/m00
      bbox             tight axis-aligned [x, y, w, h] of foreground pixels
      orientation_deg  principal (major) axis angle from second-order central moments,
                       measured counter-clockwise from +x as seen on screen, in (-90, 90]
      orientation_reliable  False when the shape is nearly isotropic (angle undefined)
      axis_major_px / axis_minor_px  equivalent-ellipse full axis lengths (4*sqrt(eigenvalue))
      obb              min-area rotated rectangle {center, size, angle_deg, points}
      contour          largest external contour (for drawing)
    """
    m = (mask > 0).astype(np.uint8)
    area = int(cv2.countNonZero(m))
    if area == 0:
        return None
    M = cv2.moments(m, binaryImage=True)
    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    mu20 = M["mu20"] / M["m00"]
    mu02 = M["mu02"] / M["m00"]
    mu11 = M["mu11"] / M["m00"]

    # PCA of the pixel distribution: eigen-decomposition of the 2x2 covariance matrix
    common = math.sqrt(((mu20 - mu02) / 2.0) ** 2 + mu11 ** 2)
    lam1 = (mu20 + mu02) / 2.0 + common
    lam2 = max((mu20 + mu02) / 2.0 - common, 0.0)
    theta_img = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)  # y-down image convention
    orientation = -math.degrees(theta_img)                 # visual CCW-positive convention
    if orientation <= -90.0:
        orientation += 180.0
    elif orientation > 90.0:
        orientation -= 180.0
    reliable = lam2 <= 0 or math.sqrt(lam1 / lam2) > 1.08

    x, y, w, h = cv2.boundingRect(m)

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    (ox, oy), (ow, oh), oang = cv2.minAreaRect(contour)
    obb_pts = cv2.boxPoints(((ox, oy), (ow, oh), oang))

    return {
        "area_px": area,
        "centroid": (cx, cy),
        "bbox": [int(x), int(y), int(w), int(h)],
        "orientation_deg": orientation,
        "orientation_reliable": bool(reliable),
        "axis_major_px": 4.0 * math.sqrt(lam1),
        "axis_minor_px": 4.0 * math.sqrt(lam2),
        "obb": {
            "center": (float(ox), float(oy)),
            "size": (float(ow), float(oh)),
            "angle_deg": float(oang),
            "points": obb_pts,
        },
        "contour": contour,
    }


# -----------------------------------------------------------------------------
# Appearance model (built off the frame loop, used inside it)
# -----------------------------------------------------------------------------

_BINS = [18, 16, 8]
_RANGES = [0, 180, 0, 256, 0, 256]


class AppearanceModel:
    """
    Colour likelihood-ratio model:  P(object | HSV colour) = h_obj / (h_obj + h_bg),
    where h_obj is the HSV histogram of the seed mask and h_bg the histogram of the
    surrounding ring + rest of the frame. Back-projecting it gives a per-pixel object
    probability map in one OpenCV call (~1 ms at 640x480).
    """

    def __init__(self, hsv: np.ndarray, obj_mask: np.ndarray):
        obj = np.where(obj_mask > 0, 255, 0).astype(np.uint8)
        self.ref_area = float(cv2.countNonZero(obj))
        dil = cv2.dilate(obj, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        x, y, w, h = cv2.boundingRect(obj)
        H, W = obj.shape
        ring = np.zeros_like(obj)
        cv2.rectangle(ring, (max(0, x - w), max(0, y - h)), (min(W - 1, x + 2 * w), min(H - 1, y + 2 * h)), 255, -1)
        ring[dil > 0] = 0
        rest = np.full_like(obj, 255)
        rest[dil > 0] = 0

        h_obj = self._hist(hsv, obj)
        h_ring = self._hist(hsv, ring)
        h_rest = self._hist(hsv, rest)
        h_bg = 0.5 * h_ring + 0.5 * h_rest
        self.h_obj = h_obj
        self.h_bg = h_bg
        self._build_lut()

    @staticmethod
    def _hist(hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
        h = cv2.calcHist([hsv], [0, 1, 2], mask, _BINS, _RANGES).astype(np.float32)
        s = float(h.sum())
        return h / s if s > 0 else h

    def _build_lut(self) -> None:
        ratio = self.h_obj / (self.h_obj + self.h_bg + 1e-6)
        ratio[self.h_obj < 1e-4] = 0.0  # ignore colours almost never seen on the object
        self.lut = (ratio * 255.0).astype(np.float32)
        self._flat_lut = np.round(self.lut).astype(np.uint8).ravel()

    def backproject(self, hsv: np.ndarray) -> np.ndarray:
        """
        Per-pixel P(object|colour) * 255 via a direct 3-D histogram-bin lookup.
        (Implemented with NumPy instead of cv2.calcBackProject: 3-channel back-projection
        returns all zeros on some OpenCV 5.x builds; this path is version-independent.)
        """
        h = hsv[..., 0].astype(np.uint16)
        s = hsv[..., 1].astype(np.uint16)
        v = hsv[..., 2].astype(np.uint16)
        hb = np.minimum(h * _BINS[0] // 180, _BINS[0] - 1)
        idx = (hb * _BINS[1] + (s * _BINS[1] >> 8)) * _BINS[2] + (v * _BINS[2] >> 8)
        return self._flat_lut[idx]

    def adapt(self, hsv: np.ndarray, mask: np.ndarray, rate: float) -> None:
        """Slowly blend the object histogram towards the current (confirmed) mask."""
        h_now = self._hist(hsv, mask)
        if h_now.sum() > 0:
            self.h_obj = (1.0 - rate) * self.h_obj + rate * h_now
            self._build_lut()


# -----------------------------------------------------------------------------
# Tracker state machine
# -----------------------------------------------------------------------------

@dataclass
class TrackerConfig:
    prob_threshold: int = 128          # P(object|colour) > 0.5
    min_area_px: int = 40
    area_ratio_min: float = 0.35       # reject masks < 35 % of reference area (occlusion / noise)
    area_ratio_max: float = 2.8        # reject masks > 2.8x reference area (merged with background)
    min_mean_prob: float = 140.0       # mean P inside the component (0-255)
    confirm_frames: int = 3            # consecutive accepted frames before REACQUIRING -> TRACKING
    lost_after_misses: int = 6         # consecutive misses before REACQUIRING -> LOST
    max_accel_frac: float = 0.35       # unexplained motion allowed per second (fraction of frame diagonal)
    model_adapt_rate: float = 0.03
    max_components: int = 8


class SegmenterTracker:
    """Fast per-frame mask propagation with temporal gating and a TRACKING/REACQUIRING/LOST state machine."""

    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.reset()

    def reset(self) -> None:
        self.model: AppearanceModel | None = None
        self.status = LOST
        self.ref_area = 0.0
        self.last_centroid: np.ndarray | None = None
        self.velocity = np.zeros(2)
        self.last_ts: float | None = None
        self.misses = 0
        self.streak = 0
        self.anchor: dict | None = None        # VLM-provided search anchor {center, radius, ts}
        self.vlm_confirmed = False             # current candidate/track confirmed semantically
        self.vlm_veto = False                  # VLM said "not found": do not self-re-acquire
        self.last_reject = None

    # --- semantic updates from the (async) grounder --------------------------------
    def apply_grounding(self, model: AppearanceModel | None, bbox: list[float] | None, ts: float,
                        replace_model: bool) -> None:
        """Seed / re-seed from a VLM result. `bbox` is in working-frame pixels of the grounded frame."""
        if model is not None and (self.model is None or replace_model):
            self.model = model
            self.ref_area = model.ref_area
        elif model is not None:
            # agreeing keyframe: gently refresh the colour model
            self.model.h_obj = 0.8 * self.model.h_obj + 0.2 * model.h_obj
            self.model.h_bg = 0.8 * self.model.h_bg + 0.2 * model.h_bg
            self.model._build_lut()
        if bbox is not None:
            x, y, w, h = bbox
            self.anchor = {"center": np.array([x + w / 2.0, y + h / 2.0]), "radius": 0.75 * math.hypot(w, h), "ts": ts}
        self.vlm_confirmed = True
        self.vlm_veto = False
        if replace_model:
            self.status = REACQUIRING if self.status != LOST else LOST
            self.streak = 0
            self.last_centroid = None
            self.velocity[:] = 0

    def veto(self) -> None:
        """VLM reports the object is NOT visible: drop to LOST and refuse local re-acquisition."""
        self.status = LOST
        self.streak = 0
        self.misses = self.cfg.lost_after_misses + 1
        self.last_centroid = None
        self.velocity[:] = 0
        self.anchor = None
        self.vlm_confirmed = False
        self.vlm_veto = True

    # --- per-frame step --------------------------------------------------------------
    def step(self, hsv: np.ndarray, ts: float):
        """
        Returns (mask | None, geometry | None). Updates self.status.
        `ts` is the stream timestamp in seconds.
        """
        cfg = self.cfg
        self.last_reject = None
        if self.model is None:
            self.status = LOST
            return None, None

        H, W = hsv.shape[:2]
        diag = math.hypot(W, H)
        prob = self.model.backproject(hsv)
        prob = cv2.GaussianBlur(prob, (5, 5), 0)
        raw = np.where(prob > cfg.prob_threshold, 255, 0).astype(np.uint8)
        clean = morph_clean(raw)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(clean, connectivity=8)

        dt = (ts - self.last_ts) if self.last_ts is not None else 0.0
        dt = max(dt, 0.0)
        size_ref = math.sqrt(max(self.ref_area, 1.0))
        predicted = None
        if self.last_centroid is not None and self.status != LOST:
            predicted = self.last_centroid + self.velocity * dt
        anchor = self.anchor

        order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[: cfg.max_components]
        best, best_score = None, -1.0
        for i in order:
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < cfg.min_area_px:
                continue
            ratio = area / max(self.ref_area, 1.0)
            if not (cfg.area_ratio_min <= ratio <= cfg.area_ratio_max):
                self.last_reject = self.last_reject or "area_spike"
                continue
            x, y, w, h = stats[i, :4]
            sub_lab = labels[y:y + h, x:x + w] == i
            mean_p = float(prob[y:y + h, x:x + w][sub_lab].mean())
            if mean_p < cfg.min_mean_prob:
                self.last_reject = self.last_reject or "low_confidence"
                continue
            c = cents[i]
            if predicted is not None:
                max_jump = 1.0 * size_ref + 1.5 * float(np.linalg.norm(self.velocity)) * dt + cfg.max_accel_frac * diag * max(dt, 1 / 30)
                dist = float(np.linalg.norm(c - predicted))
                if dist > max_jump:
                    self.last_reject = "teleport"
                    continue
                prox = math.exp(-((dist / (2.0 * size_ref)) ** 2))
            elif anchor is not None:
                age = max(ts - anchor["ts"], 0.0)
                radius = anchor["radius"] + cfg.max_accel_frac * diag * age * 2.0
                dist = float(np.linalg.norm(c - anchor["center"]))
                if dist > radius:
                    self.last_reject = "outside_vlm_anchor"
                    continue
                prox = math.exp(-((dist / max(radius, 1.0)) ** 2))
            else:
                # blind local re-acquisition (object re-entering): stricter gates. The candidate is
                # only reported as REACQUIRING; promotion to TRACKING needs VLM confirmation
                # (vlm_confirmed), which the pipeline requests immediately.
                if not (0.5 <= ratio <= 2.0) or mean_p < cfg.min_mean_prob + 30:
                    continue
                prox = 1.0
            score = mean_p * prox * max(0.05, 1.0 - abs(math.log(ratio)) / 2.0)
            if score > best_score:
                best, best_score = i, score

        if best is None:
            self.misses += 1
            self.streak = 0
            if self.status in (TRACKING, REACQUIRING) and self.misses <= cfg.lost_after_misses and self.last_centroid is not None:
                self.status = REACQUIRING
            else:
                self.status = LOST
                self.last_centroid = None
                self.velocity[:] = 0
                self.last_ts = ts
                if self.misses > cfg.lost_after_misses + 1:
                    self.vlm_confirmed = False
            return None, None

        x, y, w, h = stats[best, :4]
        mask = np.zeros((H, W), np.uint8)
        mask[y:y + h, x:x + w][labels[y:y + h, x:x + w] == best] = 255
        mask = fill_holes(mask)
        geom = mask_geometry(mask)

        c = np.array(geom["centroid"])
        if self.last_centroid is not None and dt > 0:
            v_new = (c - self.last_centroid) / dt
            self.velocity = 0.5 * self.velocity + 0.5 * v_new
        else:
            self.velocity[:] = 0
        self.last_centroid = c
        self.last_ts = ts
        self.misses = 0
        self.streak += 1

        if (self.status == TRACKING and not self.vlm_veto) or (self.streak >= cfg.confirm_frames and self.vlm_confirmed):
            self.status = TRACKING
            self.anchor = None
            self.ref_area = 0.9 * self.ref_area + 0.1 * geom["area_px"]
            self.model.adapt(hsv, mask, cfg.model_adapt_rate)
        else:
            self.status = REACQUIRING
        return mask, geom
