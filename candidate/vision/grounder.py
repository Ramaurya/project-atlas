"""
grounder.py — pluggable, asynchronous plain-English grounding (Level 3).

A `VisionGrounder` turns (frame, "plain English description") into a bounding box of the
described object (or found=False). Backends:

  * OpenAICompatibleGrounder  — any /chat/completions endpoint with image input
                                (OpenAI, Azure OpenAI, OpenRouter, vLLM, Ollama, LM Studio, ...)
  * GeminiGrounder            — Google Gemini REST `:generateContent`
  * MockGrounder              — offline: colour-word grounding ("red mug") or a pasted/recorded
                                JSON response; simulates VLM latency to prove non-blocking design

Configuration comes ONLY from environment variables (or a `.env` file next to this module /
in the CWD), so an evaluator can drop in a key with zero code edits:

    VISION_API_URL     e.g. https://api.openai.com/v1   or   https://generativelanguage.googleapis.com/v1beta
    VISION_API_KEY     secret key (never commit it)
    VISION_MODEL       e.g. gpt-4o-mini  /  gemini-2.0-flash
    VISION_API_FORMAT  optional: openai | gemini | mock   (auto-detected if unset)

`AsyncGrounder` wraps any backend in a background worker thread: `submit()` never blocks the
frame loop (it is dropped if a request is already in flight) and `poll()` returns finished
results. The worker also performs the expensive seeding — GrabCut segmentation inside the VLM
box and the colour appearance model — so the per-frame loop only swaps in a ready model.
"""

from __future__ import annotations

import base64
import json
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from segmenter_tracker import AppearanceModel, clean_mask

GROUNDING_SYSTEM_PROMPT = (
    "You are a precise visual grounding engine for a robot camera. "
    "You locate exactly one object described in plain English and answer with strict JSON only."
)

GROUNDING_USER_PROMPT = (
    'Locate the single object that best matches this description: "{description}".\n'
    "Use spatial words in the description (left/right/near/on/holding...) to pick the right instance.\n"
    "Respond with ONLY a JSON object, no prose, no markdown:\n"
    '{{"found": true|false, "label": "<short name>", '
    '"bbox_norm": [x_min, y_min, x_max, y_max], "confidence": <0..1>, "reason": "<max 12 words>"}}\n'
    "bbox_norm uses floats in [0,1] relative to image width/height and must tightly enclose the object.\n"
    "If the described object is not clearly visible, return found=false and bbox_norm=null. Never guess."
)


# -----------------------------------------------------------------------------
# Config / .env
# -----------------------------------------------------------------------------

def load_env_file() -> None:
    """Minimal .env loader (no extra dependency). Existing environment variables win."""
    for candidate in (Path.cwd() / ".env", Path(__file__).with_name(".env")):
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class GroundingResult:
    found: bool | None                    # None = unknown (API error) -> do not treat as absent
    bbox: list[float] | None = None       # [x, y, w, h] in pixels of the submitted frame
    confidence: float = 0.0
    label: str = ""
    reason: str = ""
    backend: str = ""
    latency_ms: float = 0.0
    error: str | None = None
    raw: str = ""
    # filled in by AsyncGrounder:
    frame_idx: int = -1
    ts: float = 0.0
    generation: int = 0
    model: AppearanceModel | None = field(default=None, repr=False)
    seed_mask_area: int = 0


def parse_grounding_json(text: str, width: int, height: int) -> GroundingResult:
    """Robustly parse a VLM reply into a GroundingResult (handles ```json fences, Gemini box_2d)."""
    raw = text
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return GroundingResult(found=None, error="no JSON object in reply", raw=raw)
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        return GroundingResult(found=None, error=f"bad JSON: {exc}", raw=raw)

    found = bool(data.get("found", True))
    box = data.get("bbox_norm") or data.get("bbox") or data.get("box_2d")
    if not found or not box:
        return GroundingResult(found=False, label=str(data.get("label", "")), reason=str(data.get("reason", "")), raw=raw)

    box = [float(v) for v in box][:4]
    if "box_2d" in data and "bbox_norm" not in data:
        # Gemini convention: [ymin, xmin, ymax, xmax] on a 0..1000 grid
        ymin, xmin, ymax, xmax = box
        box = [xmin / 1000.0, ymin / 1000.0, xmax / 1000.0, ymax / 1000.0]
    elif max(box) > 1.5:
        # pixel or 0..1000 coordinates
        scale = 1000.0 if max(box) <= 1000 and (max(box[0], box[2]) > width or max(box[1], box[3]) > height) else None
        if scale:
            box = [v / scale for v in box]
        else:
            box = [box[0] / width, box[1] / height, box[2] / width, box[3] / height]
    x0, y0, x1, y1 = (min(max(v, 0.0), 1.0) for v in box)
    if x1 <= x0 or y1 <= y0:
        return GroundingResult(found=None, error=f"degenerate box {box}", raw=raw)
    return GroundingResult(
        found=True,
        bbox=[x0 * width, y0 * height, (x1 - x0) * width, (y1 - y0) * height],
        confidence=float(data.get("confidence", 0.5) or 0.5),
        label=str(data.get("label", "")),
        reason=str(data.get("reason", "")),
        raw=raw,
    )


def _encode_jpeg(frame: np.ndarray, max_side: int = 768) -> tuple[str, int, int]:
    h, w = frame.shape[:2]
    s = min(1.0, max_side / max(h, w))
    img = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii"), w, h


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


# -----------------------------------------------------------------------------
# Backends
# -----------------------------------------------------------------------------

class VisionGrounder:
    name = "base"

    def ground(self, frame_bgr: np.ndarray, description: str) -> GroundingResult:  # pragma: no cover
        raise NotImplementedError


class OpenAICompatibleGrounder(VisionGrounder):
    name = "openai"

    def __init__(self, url: str, key: str, model: str, timeout: float = 30.0):
        url = url.rstrip("/")
        self.url = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
        self.key, self.model, self.timeout = key, model, timeout

    def ground(self, frame_bgr, description):
        b64, w, h = _encode_jpeg(frame_bgr)
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 300,
            "messages": [
                {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": GROUNDING_USER_PROMPT.format(description=description)},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ]},
            ],
        }
        data = _post_json(self.url, payload, {"Authorization": f"Bearer {self.key}"}, self.timeout)
        text = data["choices"][0]["message"]["content"]
        if isinstance(text, list):  # some servers return content parts
            text = " ".join(p.get("text", "") for p in text if isinstance(p, dict))
        return parse_grounding_json(text, w, h)


class GeminiGrounder(VisionGrounder):
    name = "gemini"

    def __init__(self, url: str, key: str, model: str, timeout: float = 30.0):
        url = (url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        if ":generateContent" in url:
            self.url = url.replace("{model}", model)
        else:
            self.url = f"{url}/models/{model}:generateContent"
        self.key, self.model, self.timeout = key, model, timeout

    def ground(self, frame_bgr, description):
        b64, w, h = _encode_jpeg(frame_bgr)
        payload = {
            "system_instruction": {"parts": [{"text": GROUNDING_SYSTEM_PROMPT}]},
            "contents": [{"parts": [
                {"text": GROUNDING_USER_PROMPT.format(description=description)},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
            ]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
        }
        data = _post_json(self.url, payload, {"x-goog-api-key": self.key}, self.timeout)
        text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        return parse_grounding_json(text, w, h)


# HSV ranges for colour words (OpenCV H in 0..179)
_COLOR_RANGES = {
    "red": [((0, 90, 60), (8, 255, 255)), ((170, 90, 60), (179, 255, 255))],
    "orange": [((9, 110, 90), (20, 255, 255))],
    "yellow": [((21, 90, 90), (34, 255, 255))],
    "green": [((35, 70, 50), (85, 255, 255))],
    "cyan": [((86, 70, 50), (99, 255, 255))],
    "blue": [((100, 90, 50), (130, 255, 255))],
    "purple": [((131, 60, 50), (160, 255, 255))],
    "pink": [((161, 50, 90), (169, 255, 255))],
    "white": [((0, 0, 200), (179, 40, 255))],
    "black": [((0, 0, 0), (179, 255, 45))],
}


class MockGrounder(VisionGrounder):
    """
    Offline grounding for development / CI (no API key needed).

    Mode 1 — colour words: "the red mug" -> largest blob of that colour (must cover >= min_area_frac
             of the frame, otherwise found=false, like a VLM refusing to guess).
    Mode 2 — recorded/pasted reply: VISION_MOCK_RESPONSE='{"found":true,"bbox_norm":[...]}'
             or --mock-json file (a single reply, or a list of {"from_frame": N, ...reply} entries).
    `latency_ms` sleeps to emulate a real VLM round-trip so the async design is exercised.
    """

    name = "mock"

    def __init__(self, latency_ms: float = 700.0, mock_json: str | None = None, min_area_frac: float = 0.003):
        self.latency_s = latency_ms / 1000.0
        self.min_area_frac = min_area_frac
        self.replies = None
        text = None
        if mock_json and Path(mock_json).is_file():
            text = Path(mock_json).read_text(encoding="utf-8")
        elif os.environ.get("VISION_MOCK_RESPONSE"):
            text = os.environ["VISION_MOCK_RESPONSE"]
        self.single_use = False
        self.used = False
        if text:
            data = json.loads(text)
            # A single pasted reply describes ONE moment: use it once as the seed only, otherwise
            # periodic drift checks would keep snapping the track back to a stale box.
            self.single_use = not isinstance(data, list)
            self.replies = data if isinstance(data, list) else [dict(data, from_frame=0)]
        self.current_frame_idx = 0

    def ground(self, frame_bgr, description):
        time.sleep(self.latency_s)
        h, w = frame_bgr.shape[:2]
        if self.replies is not None:
            if self.single_use and self.used:
                return GroundingResult(found=None, error="static pasted reply already used for seeding (no live re-grounding)")
            self.used = True
            reply = None
            for r in sorted(self.replies, key=lambda r: r.get("from_frame", 0)):
                if r.get("from_frame", 0) <= self.current_frame_idx:
                    reply = r
            return parse_grounding_json(json.dumps(reply or {"found": False}), w, h)

        words = re.findall(r"[a-z]+", description.lower())
        colours = [c for c in words if c in _COLOR_RANGES]
        if not colours:
            return GroundingResult(found=None, error="mock grounder needs a colour word (red, blue, ...) or VISION_MOCK_RESPONSE / --mock-json")
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        m = np.zeros((h, w), np.uint8)
        for lo, hi in _COLOR_RANGES[colours[0]]:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        m = clean_mask(m)
        area = cv2.countNonZero(m)
        if area < self.min_area_frac * w * h:
            return GroundingResult(found=False, label=colours[0], reason="no sufficiently large blob of that colour")
        x, y, bw, bh = cv2.boundingRect(m)
        pad = 0.06
        x0, y0 = max(0, x - pad * bw), max(0, y - pad * bh)
        x1, y1 = min(w, x + bw * (1 + pad)), min(h, y + bh * (1 + pad))
        return GroundingResult(found=True, bbox=[x0, y0, x1 - x0, y1 - y0], confidence=0.9, label=f"{colours[0]} object")


def make_grounder(kind: str = "auto", mock_latency_ms: float = 700.0, mock_json: str | None = None) -> VisionGrounder:
    """Create a backend from environment variables. kind: auto | openai | gemini | mock."""
    load_env_file()
    url = os.environ.get("VISION_API_URL", "").strip()
    key = os.environ.get("VISION_API_KEY", "").strip()
    model = os.environ.get("VISION_MODEL", "").strip()
    fmt = (os.environ.get("VISION_API_FORMAT", "") or "").strip().lower()
    if kind == "auto":
        if fmt in ("openai", "gemini", "mock"):
            kind = fmt
        elif not key:
            kind = "mock"
        elif "generativelanguage" in url or model.startswith("gemini"):
            kind = "gemini"
        else:
            kind = "openai"
    if kind == "mock":
        return MockGrounder(latency_ms=mock_latency_ms, mock_json=mock_json)
    if not key:
        raise SystemExit("VISION_API_KEY is not set (use --grounder mock for offline mode).")
    if kind == "gemini":
        return GeminiGrounder(url, key, model or "gemini-2.0-flash")
    return OpenAICompatibleGrounder(url or "https://api.openai.com/v1", key, model or "gpt-4o-mini")


# -----------------------------------------------------------------------------
# Seeding: VLM box -> GrabCut mask -> appearance model (runs in the worker thread)
# -----------------------------------------------------------------------------

def seed_from_box(frame_bgr: np.ndarray, bbox: list[float]) -> tuple[AppearanceModel | None, np.ndarray | None]:
    """Segment the object inside the VLM box with GrabCut and build its colour model."""
    H, W = frame_bgr.shape[:2]
    x, y, w, h = bbox
    x0, y0 = int(max(0, x)), int(max(0, y))
    x1, y1 = int(min(W, x + w)), int(min(H, y + h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None, None
    mx, my = int(0.3 * (x1 - x0)) + 4, int(0.3 * (y1 - y0)) + 4
    rx0, ry0, rx1, ry1 = max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)
    roi = frame_bgr[ry0:ry1, rx0:rx1]
    gc_mask = np.zeros(roi.shape[:2], np.uint8)
    rect = (x0 - rx0, y0 - ry0, x1 - x0, y1 - y0)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    seed = np.zeros((H, W), np.uint8)
    try:
        cv2.grabCut(roi, gc_mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        seed[ry0:ry1, rx0:rx1] = fg
        seed = clean_mask(seed)
    except cv2.error:
        pass
    box_area = (x1 - x0) * (y1 - y0)
    area = cv2.countNonZero(seed)
    if area < 0.12 * box_area or area > 0.97 * box_area:
        # GrabCut failed: fall back to the inscribed ellipse of the box as the colour sample
        seed[:] = 0
        cv2.ellipse(seed, (((x0 + x1) / 2.0, (y0 + y1) / 2.0), (0.6 * (x1 - x0), 0.6 * (y1 - y0)), 0.0), 255, -1)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    return AppearanceModel(hsv, seed), seed


# -----------------------------------------------------------------------------
# Async wrapper
# -----------------------------------------------------------------------------

class AsyncGrounder:
    """Background worker: at most one grounding request in flight; never blocks the caller."""

    def __init__(self, backend: VisionGrounder):
        self.backend = backend
        self._jobs: queue.Queue = queue.Queue(maxsize=1)
        self._results: queue.Queue = queue.Queue()
        self._busy = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="vlm-grounder", daemon=True)
        self._thread.start()
        self.requests = 0
        self.errors = 0

    @property
    def busy(self) -> bool:
        return self._busy.is_set()

    def submit(self, frame_bgr: np.ndarray, description: str, frame_idx: int, ts: float, generation: int) -> bool:
        if self._busy.is_set():
            return False
        self._busy.set()
        self.requests += 1
        self._jobs.put((frame_bgr.copy(), description, frame_idx, ts, generation))
        return True

    def poll(self) -> list[GroundingResult]:
        out = []
        while True:
            try:
                out.append(self._results.get_nowait())
            except queue.Empty:
                return out

    def close(self) -> None:
        self._stop.set()
        try:
            self._jobs.put_nowait(None)
        except queue.Full:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self._jobs.get()
            if job is None:
                break
            frame, description, frame_idx, ts, generation = job
            t0 = time.perf_counter()
            try:
                if isinstance(self.backend, MockGrounder):
                    self.backend.current_frame_idx = frame_idx
                res = self.backend.ground(frame, description)
                if res.found and res.bbox:
                    res.model, seed = seed_from_box(frame, res.bbox)
                    res.seed_mask_area = int(cv2.countNonZero(seed)) if seed is not None else 0
                    if res.model is None:
                        res.found = None
                        res.error = "box too small to seed"
            except Exception as exc:  # network / quota / parsing / seeding errors must never kill the worker
                res = GroundingResult(found=None, error=f"{type(exc).__name__}: {exc}")
            if res.error:
                self.errors += 1
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            res.backend = self.backend.name
            res.frame_idx, res.ts, res.generation = frame_idx, ts, generation
            self._results.put(res)
            self._busy.clear()
