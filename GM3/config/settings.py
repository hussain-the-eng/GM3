"""
config/settings.py  —  GestureMouse 3.0
All tunable parameters in one place.
"""

try:
    from screeninfo import get_monitors
    _m = get_monitors()[0]
    _SW, _SH = _m.width, _m.height
except Exception:
    _SW, _SH = 1920, 1080


class Settings:
    # ── Camera ────────────────────────────────────────────────────────
    CAMERA_INDEX  = 0
    FRAME_WIDTH   = 1280
    FRAME_HEIGHT  = 720
    CAMERA_FPS    = 60      # request max from webcam

    # ── Detection ─────────────────────────────────────────────────────
    # Frame is scaled down before MediaPipe to reduce CPU load.
    # 0.5 = half resolution sent to detector, coords mapped back up.
    DETECT_SCALE          = 0.5
    MIN_DETECTION_CONF    = 0.70
    MIN_TRACKING_CONF     = 0.60

    # ── Cursor ────────────────────────────────────────────────────────
    SMOOTHING_FACTOR      = 0.20   # exponential smooth — lower = faster response
    MARGIN_LEFT           = 0.12
    MARGIN_RIGHT          = 0.12
    MARGIN_TOP            = 0.12
    MARGIN_BOTTOM         = 0.12

    # ── Gesture thresholds ────────────────────────────────────────────
    PINCH_THRESHOLD       = 0.045  # normalised thumb-index distance
    PINCH_MIDDLE_THRESHOLD= 0.045  # normalised thumb-middle distance
    DRAG_DWELL_FRAMES     = 8      # frames held before drag activates
    CLICK_COOLDOWN_FRAMES = 14     # min frames between clicks

    # ── Hand label stability ──────────────────────────────────────────
    # Majority vote over last N frames — stops Left/Right flipping
    HANDEDNESS_HISTORY    = 10

    # ── Drawing board ─────────────────────────────────────────────────
    DRAW_BRUSH_SIZE       = 8
    DRAW_DWELL_TIME       = 0.9    # seconds to hover toolbar for auto-click
    PEACE_HOLD_FRAMES     = 45     # frames (~0.75s at 60fps) to hold peace sign

    # ── Screen ────────────────────────────────────────────────────────
    SCREEN_W = _SW
    SCREEN_H = _SH
