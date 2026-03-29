"""
core/gesture_engine.py  —  GestureMouse 3.0
Rule-based gesture classifier. Reads HandData, outputs GestureState.

Gesture priority order (highest → lowest):
  FIST  →  RIGHT_CLICK  →  DRAG  →  LEFT_CLICK  →  SCROLL  →  PEACE  →  MOVE  →  NONE
"""


class Gesture:
    NONE        = "NONE"
    MOVE        = "MOVE"
    LEFT_CLICK  = "LEFT_CLICK"
    RIGHT_CLICK = "RIGHT_CLICK"
    DRAG        = "DRAG"
    SCROLL      = "SCROLL"
    FIST        = "FIST"
    PEACE       = "PEACE"


class GestureState:
    __slots__ = ("gesture", "label", "scroll_delta")

    def __init__(self):
        self.gesture      = Gesture.NONE
        self.label        = ""
        self.scroll_delta = 0.0


class GestureEngine:
    def __init__(self, settings):
        self._pt   = settings.PINCH_THRESHOLD
        self._pm   = settings.PINCH_MIDDLE_THRESHOLD
        self._drag = settings.DRAG_DWELL_FRAMES
        self._pinch_frames  = 0
        self._prev_index_y  = None

    def classify(self, hd) -> GestureState:
        s = GestureState()
        if not hd.detected:
            return s

        fu = hd.fingers_up
        pi = hd.pinch_index
        pm = hd.pinch_middle

        # ── Fist ──────────────────────────────────────────────────────
        if not any(fu):
            s.gesture          = Gesture.FIST
            s.label            = "Fist ✊"
            self._pinch_frames = 0
            self._prev_index_y = None
            return s

        # ── Two-finger gestures ───────────────────────────────────────
        if fu[1] and fu[2] and not fu[3] and not fu[4]:
            if self._prev_index_y is not None:
                delta = self._prev_index_y - hd.index_tip[1]
                if abs(delta) > 0.004:
                    s.gesture          = Gesture.SCROLL
                    s.label            = "Scroll 📜"
                    s.scroll_delta     = delta * 20
                    self._prev_index_y = hd.index_tip[1]
                    self._pinch_frames = 0
                    return s
            self._prev_index_y = hd.index_tip[1]
            s.gesture          = Gesture.PEACE
            s.label            = "Peace ✌️"
            self._pinch_frames = 0
            return s

        self._prev_index_y = None

        # ── Right click — thumb ↔ middle pinch ────────────────────────
        if pm < self._pm and pi >= self._pt:
            s.gesture          = Gesture.RIGHT_CLICK
            s.label            = "Right Click 🖱️"
            self._pinch_frames = 0
            return s

        # ── Left click / drag — thumb ↔ index pinch ──────────────────
        if pi < self._pt:
            self._pinch_frames += 1
            if self._pinch_frames >= self._drag:
                s.gesture = Gesture.DRAG
                s.label   = "Drag 🤌"
            else:
                s.gesture = Gesture.LEFT_CLICK
                s.label   = "Click 👆"
            return s

        self._pinch_frames = 0

        # ── Move — index only ─────────────────────────────────────────
        if fu[1] and not fu[2] and not fu[3] and not fu[4]:
            s.gesture = Gesture.MOVE
            s.label   = "Move ☝️"
            return s

        s.gesture = Gesture.NONE
        s.label   = "Open 🖐"
        return s
