"""
core/hand_tracker.py  —  GestureMouse 3.0

Runs MediaPipe hand detection in a BACKGROUND THREAD.
The main loop never blocks waiting for detection results —
it always reads the most recent result instantly.

Handedness stability: each hand slot uses a majority-vote ring buffer
over the last N frames so "Left" / "Right" labels never flicker.

Auto-detects MediaPipe API version:
  0.10+  →  Tasks API  (downloads hand_landmarker.task once)
  0.9.x  →  Solutions API  (no model file needed)
"""

import os
import math
import time
import threading
import urllib.request
from collections import deque

# ── Landmark indices ──────────────────────────────────────────────────────────
TIPS = [4, 8, 12, 16, 20]
PIPS = [3, 7, 11, 15, 19]

# Model path for Tasks API (stored next to this file)
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "hand_landmarker.task")
_MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
               "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
_MODEL_URLS = [
    _MODEL_URL,
    "https://github.com/google-ai-edge/mediapipe/releases/download/v0.10.14/hand_landmarker.task",
    "https://huggingface.co/Xenova/mediapipe-hand-landmarker/resolve/main/hand_landmarker.task",
]
_MIN_MODEL_BYTES = 5_000_000
_CHUNK           = 65_536
_TIMEOUT         = 30


# ── HandData ──────────────────────────────────────────────────────────────────

class HandData:
    """One hand's worth of normalised landmark data."""
    __slots__ = ("detected", "handedness", "landmarks", "fingertips",
                 "fingers_up", "pinch_index", "pinch_middle",
                 "index_tip", "wrist")

    def __init__(self):
        self.detected      = False
        self.handedness    = "Right"
        self.landmarks     = []
        self.fingertips    = []
        self.fingers_up    = [False] * 5
        self.pinch_index   = 1.0
        self.pinch_middle  = 1.0
        self.index_tip     = (0.5, 0.5)
        self.wrist         = (0.5, 0.9)


def _build(lm_list, label: str) -> HandData:
    hd            = HandData()
    hd.detected   = True
    hd.handedness = label
    lm            = lm_list

    hd.landmarks  = [(p.x, p.y, p.z) for p in lm]
    hd.fingertips = [(lm[i].x, lm[i].y) for i in TIPS]
    hd.index_tip  = (lm[8].x,  lm[8].y)
    hd.wrist      = (lm[0].x,  lm[0].y)

    fu    = [False] * 5
    fu[0] = lm[4].x < lm[3].x if label == "Right" else lm[4].x > lm[3].x
    for i in range(1, 5):
        fu[i] = lm[TIPS[i]].y < lm[PIPS[i]].y
    hd.fingers_up = fu

    def d(a, b):
        return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y)

    hd.pinch_index  = d(4, 8)
    hd.pinch_middle = d(4, 12)
    return hd


# ── Handedness stabiliser ─────────────────────────────────────────────────────

class _HandednessVoter:
    """
    Majority vote over a ring buffer of recent labels.
    Prevents Left/Right flickering when MediaPipe is uncertain.
    """
    def __init__(self, history: int):
        self._buf = deque(maxlen=history)
        self._current = "Right"

    def update(self, label: str) -> str:
        self._buf.append(label)
        rights = self._buf.count("Right")
        lefts  = self._buf.count("Left")
        self._current = "Right" if rights >= lefts else "Left"
        return self._current

    def reset(self):
        self._buf.clear()


# ── Model download ────────────────────────────────────────────────────────────

def _model_valid() -> bool:
    if not os.path.exists(_MODEL_PATH):
        return False
    if os.path.getsize(_MODEL_PATH) < _MIN_MODEL_BYTES:
        os.remove(_MODEL_PATH)
        return False
    return True


def _download_model() -> bool:
    tmp = _MODEL_PATH + ".tmp"
    print("\n" + "=" * 60)
    print("  GestureMouse 3.0 — downloading hand model (~10 MB)")
    print(f"  To: {_MODEL_PATH}")
    print("=" * 60)

    for i, url in enumerate(_MODEL_URLS, 1):
        print(f"\n  Source {i}/{len(_MODEL_URLS)}: {url[:68]}")
        try:
            req = urllib.request.Request(url,
                      headers={"User-Agent": "GestureMouse/3.0"})
            with urllib.request.urlopen(req, timeout=_TIMEOUT) as r:
                total = int(r.headers.get("Content-Length", 0))
                done  = 0
                with open(tmp, "wb") as f:
                    while True:
                        chunk = r.read(_CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            pct = min(100, done * 100 // total)
                            bar = "#" * (pct // 5) + "-" * (20 - pct // 5)
                            print(f"\r  [{bar}] {pct:3d}%  {done/1e6:.1f} MB",
                                  end="", flush=True)
            print()
            if os.path.getsize(tmp) < _MIN_MODEL_BYTES:
                os.remove(tmp)
                continue
            if os.path.exists(_MODEL_PATH):
                os.remove(_MODEL_PATH)
            os.rename(tmp, _MODEL_PATH)
            print(f"  Saved OK ({os.path.getsize(_MODEL_PATH)//1_000_000} MB)\n")
            return True
        except Exception as e:
            print(f"\n  Failed: {e}")
            if os.path.exists(tmp):
                os.remove(tmp)

    print("\n" + "=" * 60)
    print("  All sources failed. Manual download:")
    print(f"  {_MODEL_URLS[0]}")
    print(f"  Save as: {_MODEL_PATH}")
    print("  Or downgrade:  pip install mediapipe==0.9.3  (Python ≤3.10 only)")
    print("=" * 60 + "\n")
    return False


# ── MediaPipe backends ────────────────────────────────────────────────────────

class _TasksBackend:
    """MediaPipe 0.10+ Tasks API."""

    def __init__(self, settings):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks        import python as mpp

        if not (_model_valid() or _download_model()):
            raise RuntimeError("Model unavailable.")

        opts = vision.HandLandmarkerOptions(
            base_options = mpp.BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode                  = vision.RunningMode.IMAGE,
            num_hands                     = 2,
            min_hand_detection_confidence = settings.MIN_DETECTION_CONF,
            min_hand_presence_confidence  = settings.MIN_TRACKING_CONF,
            min_tracking_confidence       = settings.MIN_TRACKING_CONF,
        )
        self._det = vision.HandLandmarker.create_from_options(opts)
        self._mp  = mp

    def detect(self, rgb_small):
        img    = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                data=rgb_small)
        result = self._det.detect(img)
        out    = []
        for lm, hd in zip(result.hand_landmarks, result.handedness):
            out.append((lm, hd[0].category_name))
        return out


class _SolutionsBackend:
    """MediaPipe 0.9.x Solutions API."""

    def __init__(self, settings):
        import mediapipe as mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode        = False,
            max_num_hands            = 2,
            min_detection_confidence = settings.MIN_DETECTION_CONF,
            min_tracking_confidence  = settings.MIN_TRACKING_CONF,
        )

    def detect(self, rgb_small):
        result = self._hands.process(rgb_small)
        out    = []
        if result.multi_hand_landmarks:
            for lm, cls in zip(result.multi_hand_landmarks,
                               result.multi_handedness):
                out.append((lm.landmark, cls.classification[0].label))
        return out


# ── Threaded HandTracker ──────────────────────────────────────────────────────

class HandTracker:
    """
    Runs MediaPipe in a background daemon thread.
    Main loop calls .get_hands() which returns instantly — no blocking.
    """

    def __init__(self, settings):
        self._settings = settings
        self._scale    = settings.DETECT_SCALE
        self._backend  = None
        self._lock     = threading.Lock()
        self._result   = []          # latest list[HandData]
        self._frame_q  = None        # latest BGR frame to process
        self._running  = False

        # One voter per hand slot (index 0 = first detected, 1 = second)
        self._voters = [
            _HandednessVoter(settings.HANDEDNESS_HISTORY),
            _HandednessVoter(settings.HANDEDNESS_HISTORY),
        ]

        self._init_backend()

        if self._backend:
            self._running = True
            t = threading.Thread(target=self._worker, daemon=True)
            t.start()
            print("[HandTracker] Background detection thread started.")

    def _init_backend(self):
        try:
            import mediapipe as mp
        except ImportError:
            print("[ERROR] mediapipe not installed — pip install mediapipe")
            return

        if hasattr(mp, "tasks"):
            try:
                self._backend = _TasksBackend(self._settings)
                print("[HandTracker] Using Tasks API (0.10+)")
                return
            except Exception as e:
                print(f"[HandTracker] Tasks API failed: {e}")

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._backend = _SolutionsBackend(self._settings)
            print("[HandTracker] Using Solutions API (0.9.x)")
        else:
            print("[ERROR] No working MediaPipe backend found.")

    def _worker(self):
        """Background thread — detects hands on latest frame continuously."""
        import cv2
        while self._running:
            frame = self._frame_q
            if frame is None:
                time.sleep(0.001)
                continue

            self._frame_q = None   # consumed

            # Scale down for faster detection
            h, w = frame.shape[:2]
            small = cv2.resize(frame,
                               (int(w * self._scale), int(h * self._scale)),
                               interpolation=cv2.INTER_LINEAR)
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

            try:
                raw = self._backend.detect(rgb)
            except Exception as e:
                print(f"[HandTracker] detect error: {e}")
                continue

            hands = []
            for i, (lm, label) in enumerate(raw):
                # Scale landmark coords back to full-resolution space
                if hasattr(lm[0], 'x'):
                    # Tasks API returns NormalizedLandmark objects directly
                    # coordinates are already 0-1 normalised — no scaling needed
                    stable_label = self._voters[i].update(label) if i < 2 else label
                    hands.append(_build(lm, stable_label))
                else:
                    stable_label = self._voters[i].update(label) if i < 2 else label
                    hands.append(_build(lm, stable_label))

            # Reset voters for slots that had no detection this frame
            for i in range(len(raw), 2):
                self._voters[i].reset()

            with self._lock:
                self._result = hands

    def submit_frame(self, frame):
        """Call once per main-loop iteration to feed a new frame to the detector."""
        self._frame_q = frame

    def get_hands(self):
        """Returns latest list[HandData] — always instant, never blocks."""
        with self._lock:
            return list(self._result)

    def stop(self):
        self._running = False
