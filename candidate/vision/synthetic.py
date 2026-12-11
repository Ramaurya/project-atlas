"""
synthetic.py — deterministic sample clip with exact per-frame ground truth (Level 3 tests).

Scene (640x480 @ 30 fps, 8 s): textured background, static distractors of other colours
(blue disc, green block, yellow triangle), a SMALL red decoy dot (same colour as the target,
far too small to be "the red mug"), a grey occluding panel, and the target: a red 96x52 px
"mug" with a dark stripe, moving on a smooth path and rotating. Between ~t=3.6 s and ~5.0 s the
target passes fully behind the panel (absence segment -> must go LOST with area 0, then
REACQUIRING -> TRACKING when it re-emerges). Sensor noise and brightness flicker are added.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, N_FRAMES = 640, 480, 30, 240
TARGET_SIZE = (96, 52)
PANEL = (300, 60, 520, 420)      # x0, y0, x1, y1 occluder (wider than the target's diagonal)


def target_pose(i: int):
    t = i / FPS
    # left -> behind panel -> right, with gentle vertical bob
    if t < 2.4:
        cx = 120 + 60 * math.sin(t * 1.3)
    else:
        cx = 120 + 60 * math.sin(2.4 * 1.3) + 95 * (t - 2.4)
    cy = 250 + 70 * math.sin(t * 0.9)
    angle = 25.0 * math.sin(t * 0.8) + 10.0          # visual CCW degrees
    return cx, cy, angle


def _rect_points(cx, cy, w, h, angle_deg):
    a = math.radians(-angle_deg)                      # image y points down
    c, s = math.cos(a), math.sin(a)
    pts = []
    for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        pts.append((cx + dx * c - dy * s, cy + dx * s + dy * c))
    return np.array(pts)


def render_frame(i: int, rng: np.random.Generator):
    yy, xx = np.mgrid[0:H, 0:W]
    bg = np.empty((H, W, 3), np.float32)
    bg[..., 0] = 150 + 30 * np.sin(xx / 53.0)          # B
    bg[..., 1] = 140 + 25 * np.cos(yy / 41.0)          # G
    bg[..., 2] = 130 + 20 * np.sin((xx + yy) / 67.0)   # R
    img = bg.astype(np.uint8)
    # distractors (other colours)
    cv2.circle(img, (560, 90), 34, (200, 60, 20), -1)                 # blue disc
    cv2.rectangle(img, (40, 380), (120, 450), (40, 170, 40), -1)      # green block
    cv2.fillPoly(img, [np.array([[520, 420], [600, 420], [560, 350]])], (30, 210, 230))  # yellow
    cv2.circle(img, (590, 300), 7, (30, 30, 210), -1)                 # small red decoy dot

    cx, cy, ang = target_pose(i)
    pts = _rect_points(cx, cy, *TARGET_SIZE, ang)
    full = np.zeros((H, W), np.uint8)
    cv2.fillPoly(full, [np.int32(np.round(pts * 256))], 255, lineType=cv2.LINE_8, shift=8)
    obj = img.copy()
    cv2.fillPoly(obj, [np.int32(np.round(pts * 256))], (35, 35, 205), lineType=cv2.LINE_8, shift=8)
    # dark stripe across the mug (texture inside the object)
    sp = _rect_points(cx, cy, TARGET_SIZE[0] * 0.15, TARGET_SIZE[1], ang)
    cv2.fillPoly(obj, [np.int32(np.round(sp * 256))], (25, 25, 150), lineType=cv2.LINE_8, shift=8)
    img[full > 0] = obj[full > 0]

    # occluding panel drawn on top
    x0, y0, x1, y1 = PANEL
    cv2.rectangle(img, (x0, y0), (x1, y1), (110, 110, 110), -1)
    visible = full.copy()
    visible[y0:y1 + 1, x0:x1 + 1] = 0

    # sensor noise + flicker
    noisy = img.astype(np.float32) * (1.0 + 0.03 * math.sin(i * 0.7)) + rng.normal(0, 4.0, img.shape)
    frame = np.clip(noisy, 0, 255).astype(np.uint8)

    vis_px = int(cv2.countNonZero(visible))
    inside = bool(((pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)).all())
    gt = {"frame_idx": i, "visible_px": vis_px, "full_px": int(cv2.countNonZero(full)),
          "inside_frame": inside, "angle_deg": ang, "centroid": None}
    if vis_px:
        M = cv2.moments(visible, binaryImage=True)
        gt["centroid"] = (M["m10"] / M["m00"], M["m01"] / M["m00"])
    return frame, gt


def make_clip(path: str | Path, n_frames: int = N_FRAMES, seed: int = 7):
    """Write the sample clip (mp4) and return the list of per-frame ground-truth dicts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rng = np.random.default_rng(seed)
    gts = []
    for i in range(n_frames):
        frame, gt = render_frame(i, rng)
        writer.write(frame)
        gts.append(gt)
    writer.release()
    return gts


def iter_clip(n_frames: int = N_FRAMES, seed: int = 7):
    """Yield (frame, ground_truth) in memory (no codec loss) for exact accuracy tests."""
    rng = np.random.default_rng(seed)
    for i in range(n_frames):
        yield render_frame(i, rng)


if __name__ == "__main__":
    out = Path(__file__).with_name("out") / "sample_clip.mp4"
    gts = make_clip(out)
    hidden = [g["frame_idx"] for g in gts if g["visible_px"] == 0]
    print(f"wrote {out} ({len(gts)} frames); fully hidden frames: {hidden[0]}..{hidden[-1]}" if hidden else f"wrote {out}")
