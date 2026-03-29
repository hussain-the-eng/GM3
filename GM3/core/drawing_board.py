"""
core/drawing_board.py  —  GestureMouse 3.0

Full-screen two-hand drawing canvas.

Activation
──────────
  A key          → toggle instantly
  ✌️ Peace sign  → hold PEACE_HOLD_FRAMES frames (no accidental trigger)

Two hands
─────────
  Right hand  → Red   (default)
  Left  hand  → Green (default)
  Colours are per-hand and changed from toolbar independently.

Drawing gesture
───────────────
  ☝ Index finger only up  → draw / erase / fill
  Anything else            → pen lifted

Toolbar (64px strip at top)
───────────────────────────
  Hover index tip over button for DRAW_DWELL_TIME seconds → auto-click
  Pinch (thumb ↔ index) while hovering                    → instant click

Keyboard shortcuts (when board active)
──────────────────────────────────────
  A / ESC  → exit
  Z        → undo
"""

import os
import time
import datetime
from collections import deque
from typing import Optional, Tuple, List

import cv2
import numpy as np


# ── Constants ─────────────────────────────────────────────────────────────────

TOOLBAR_H = 68
BTN_PAD   = 6

PALETTE = {
    "Red":    (0,   0,   220),
    "Green":  (0,   180,  60),
    "Blue":   (210,  70,   0),
    "Yellow": (0,   210, 220),
    "White":  (240, 240, 240),
    "Cyan":   (200, 200,   0),
    "Purple": (170,   0, 170),
    "Orange": (0,   130, 255),
    "Black":  (10,   10,  10),
}


class _Btn:
    __slots__ = ("label", "x", "y", "w", "h", "swatch", "action",
                 "hovered", "hover_start")

    def __init__(self, label, x, y, w, h, swatch=None, action=""):
        self.label       = label
        self.x, self.y   = x, y
        self.w, self.h   = w, h
        self.swatch      = swatch
        self.action      = action
        self.hovered     = False
        self.hover_start = 0.0


# ── Drawing Board ─────────────────────────────────────────────────────────────

class DrawingBoard:
    """
    Self-contained drawing board.
    Call .process(frame, all_hands) every frame — returns modified frame.
    Returns original frame unchanged when not active.
    """

    def __init__(self, settings):
        self._s      = settings
        self.active  = False

        self._W = settings.FRAME_WIDTH
        self._H = settings.FRAME_HEIGHT

        self._canvas     = np.zeros((self._H, self._W, 3), dtype=np.uint8)
        self._mode       = "draw"
        self._brush      = settings.DRAW_BRUSH_SIZE
        self._col_r      = PALETTE["Red"]
        self._col_l      = PALETTE["Green"]

        self._prev_r: Optional[Tuple[int,int]] = None
        self._prev_l: Optional[Tuple[int,int]] = None
        self._pinch_r    = False
        self._pinch_l    = False

        self._undo: deque = deque(maxlen=25)

        self._buttons: List[_Btn] = []
        self._build_toolbar()

        # Peace-sign hold counter
        self._peace_frames   = 0
        self._peace_hold     = settings.PEACE_HOLD_FRAMES
        self._dwell          = settings.DRAW_DWELL_TIME

        self._save_dir = os.path.join(os.path.expanduser("~"),
                                      "Pictures", "GestureMouse")

        self._status_text = ""
        self._status_time = 0.0

    # ── Toolbar ───────────────────────────────────────────────────────────────

    def _build_toolbar(self):
        self._buttons.clear()
        bh = TOOLBAR_H - BTN_PAD * 2
        x  = BTN_PAD
        y  = BTN_PAD

        def add(label, action, swatch=None, w=76):
            nonlocal x
            self._buttons.append(
                _Btn(label, x, y, w, bh, swatch=swatch, action=action))
            x += w + BTN_PAD

        add("✏ Draw",  "draw",  w=80)
        add("🪣 Fill",  "fill",  w=72)
        add("⬜ Erase", "erase", w=80)
        add("─",       "sz_dn", w=40)
        add("Size",    "_sz",   w=54)
        add("+",       "sz_up", w=40)
        x += 10
        for name, bgr in PALETTE.items():
            add(name, f"col:{name}", swatch=bgr, w=44)
        x += 10
        add("Undo",  "undo",  w=58)
        add("Clear", "clear", w=58)
        add("Save",  "save",  w=58)
        add("✕ Exit","exit",  w=64)

    # ── Activation ────────────────────────────────────────────────────────────

    def enter(self):
        if not self.active:
            self._push_undo()
            self.active = True
            self._status("✏  Drawing Board  —  index finger draws  |  pinch or hover toolbar")

    def exit_board(self):
        self.active       = False
        self._peace_frames = 0

    def toggle(self):
        self.exit_board() if self.active else self.enter()

    # ── Main process ──────────────────────────────────────────────────────────

    def process(self, frame: np.ndarray, all_hands: list,
                primary_gesture_label: str) -> np.ndarray:
        """
        Call every frame.
        all_hands        : list[HandData]
        primary_gesture  : GestureState.label string
        Returns frame (modified if active, original if not).
        """
        # ── Peace-sign hold to open ───────────────────────────────────
        primary = all_hands[0] if all_hands else None
        if primary and primary.detected:
            fu = primary.fingers_up
            is_peace = (fu[1] and fu[2]
                        and not fu[3] and not fu[4] and not fu[0])
            if is_peace and not self.active:
                self._peace_frames += 1
                # Draw a small progress arc on the frame to show hold progress
                if self._peace_frames > 0:
                    fh, fw = frame.shape[:2]
                    cx = int(primary.index_tip[0] * fw)
                    cy = int(primary.index_tip[1] * fh)
                    pct = self._peace_frames / self._peace_hold
                    angle = int(360 * pct)
                    cv2.ellipse(frame, (cx, cy), (28, 28), -90,
                                0, angle, (0, 200, 255), 3, cv2.LINE_AA)
                if self._peace_frames >= self._peace_hold:
                    self.enter()
                    self._peace_frames = 0
            else:
                self._peace_frames = 0
        else:
            self._peace_frames = 0

        if not self.active:
            return frame

        fh, fw = frame.shape[:2]

        # Resize canvas if needed
        if self._canvas.shape[:2] != (fh, fw):
            self._W, self._H = fw, fh
            self._canvas = np.zeros((fh, fw, 3), dtype=np.uint8)
            self._build_toolbar()

        # Sort hands by handedness
        right_hd = left_hd = None
        for hd in all_hands:
            if hd.detected:
                if hd.handedness == "Right" and right_hd is None:
                    right_hd = hd
                elif hd.handedness == "Left" and left_hd is None:
                    left_hd = hd

        # Fallback — use primary as right if no sorting possible
        if right_hd is None and left_hd is None and primary and primary.detected:
            right_hd = primary

        r_tip = self._process_hand(right_hd, "right", fw, fh)
        l_tip = self._process_hand(left_hd,  "left",  fw, fh)

        return self._render(frame, fw, fh, r_tip, l_tip)

    # ── Per-hand logic ────────────────────────────────────────────────────────

    def _process_hand(self, hd, side: str, fw: int, fh: int):
        pa = "_prev_r"  if side == "right" else "_prev_l"
        qa = "_pinch_r" if side == "right" else "_pinch_l"
        col = self._col_r if side == "right" else self._col_l

        if hd is None or not hd.detected:
            setattr(self, pa, None)
            return None

        tip      = (int(hd.index_tip[0] * fw), int(hd.index_tip[1] * fh))
        pinching = hd.pinch_index < self._s.PINCH_THRESHOLD * 1.1

        # ── Toolbar zone ──────────────────────────────────────────────
        if tip[1] < TOOLBAR_H:
            btn = self._hit(tip[0])
            if btn:
                if not btn.hovered:
                    btn.hovered     = True
                    btn.hover_start = time.time()
                elapsed = time.time() - btn.hover_start
                if pinching or elapsed >= self._dwell:
                    self._fire(btn, side)
                    btn.hovered     = False
                    btn.hover_start = 0.0
            else:
                self._clear_hover()
            setattr(self, pa, None)
            setattr(self, qa, pinching)
            return tip

        self._clear_hover()

        # ── Drawing zone ──────────────────────────────────────────────
        fu       = hd.fingers_up
        # Only index up and all others down = drawing intent
        index_up = fu[1] and not fu[2] and not fu[3] and not fu[4]
        prev     = getattr(self, pa)
        was_pinch= getattr(self, qa)

        if index_up:
            if self._mode == "erase":
                cv2.circle(self._canvas, tip, self._brush * 4, (0,0,0), -1)
                setattr(self, pa, tip)

            elif self._mode == "fill":
                if pinching and not was_pinch:
                    self._fill(tip, col)
                setattr(self, pa, tip)

            else:  # draw
                if prev is not None:
                    # Interpolate between prev and tip for smooth strokes
                    # even when FPS is high and distance between points is large
                    steps = max(1, int(
                        ((tip[0]-prev[0])**2 + (tip[1]-prev[1])**2) ** 0.5
                        // max(1, self._brush // 2)
                    ))
                    for i in range(1, steps + 1):
                        t = i / steps
                        ix = int(prev[0] + (tip[0] - prev[0]) * t)
                        iy = int(prev[1] + (tip[1] - prev[1]) * t)
                        cv2.circle(self._canvas, (ix, iy),
                                   max(1, self._brush // 2), col, -1)
                else:
                    cv2.circle(self._canvas, tip,
                               max(1, self._brush // 2), col, -1)
                setattr(self, pa, tip)
        else:
            setattr(self, pa, None)

        setattr(self, qa, pinching)
        return tip

    # ── Toolbar helpers ───────────────────────────────────────────────────────

    def _hit(self, x: int) -> Optional[_Btn]:
        for b in self._buttons:
            if b.x <= x <= b.x + b.w:
                return b
        return None

    def _clear_hover(self):
        for b in self._buttons:
            b.hovered     = False
            b.hover_start = 0.0

    def _fire(self, btn: _Btn, side: str):
        a = btn.action
        if   a == "draw":    self._mode = "draw"
        elif a == "erase":   self._mode = "erase"
        elif a == "fill":    self._mode = "fill"
        elif a == "sz_up":   self._brush = min(80, self._brush + 3)
        elif a == "sz_dn":   self._brush = max(2,  self._brush - 3)
        elif a == "undo":    self._pop_undo()
        elif a == "clear":
            self._push_undo()
            self._canvas[:] = 0
            self._status("Canvas cleared")
        elif a == "save":    self._save()
        elif a == "exit":    self.exit_board()
        elif a.startswith("col:"):
            name = a[4:]
            if side == "right":
                self._col_r = PALETTE[name]
                self._status(f"Right hand → {name}")
            else:
                self._col_l = PALETTE[name]
                self._status(f"Left hand → {name}")

    # ── Undo / fill / save ────────────────────────────────────────────────────

    def _push_undo(self):
        self._undo.append(self._canvas.copy())

    def _pop_undo(self):
        if self._undo:
            self._canvas = self._undo.pop()
            self._status("Undo")

    def _fill(self, pt, col):
        self._push_undo()
        h, w = self._canvas.shape[:2]
        mask = np.zeros((h+2, w+2), np.uint8)
        cv2.floodFill(self._canvas, mask, pt,
                      (int(col[0]), int(col[1]), int(col[2])),
                      loDiff=(25,25,25), upDiff=(25,25,25))

    def _save(self):
        os.makedirs(self._save_dir, exist_ok=True)
        ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self._save_dir, f"drawing_{ts}.png")
        cv2.imwrite(path, self._canvas)
        self._status(f"Saved → {path}")

    def _status(self, msg: str):
        self._status_text = msg
        self._status_time = time.time()

    # ── Render ────────────────────────────────────────────────────────────────

    def _render(self, frame, fw, fh, r_tip, l_tip) -> np.ndarray:
        # Dim camera feed, overlay canvas strokes
        out  = (frame * 0.30).astype(np.uint8)
        mask = cv2.cvtColor(self._canvas, cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(mask, 5, 255, cv2.THRESH_BINARY)
        m3   = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
        out  = (out.astype(np.float32) * (1 - m3) +
                self._canvas.astype(np.float32) * m3).astype(np.uint8)

        # ── Toolbar background ────────────────────────────────────────
        out[:TOOLBAR_H] = (out[:TOOLBAR_H].astype(np.float32) * 0.15 +
                           np.full((TOOLBAR_H, fw, 3), 25,
                                   dtype=np.float32) * 0.85).astype(np.uint8)

        # ── Buttons ───────────────────────────────────────────────────
        for b in self._buttons:
            bx, by, bw, bh = b.x, b.y, b.w, b.h

            if b.action == "_sz":
                bg = (40, 40, 40)
            elif b.swatch is not None:
                bg = b.swatch
            elif b.action == self._mode:
                bg = (50, 110, 200)
            elif b.hovered:
                bg = (80, 80, 80)
            else:
                bg = (50, 50, 50)

            cv2.rectangle(out, (bx, by), (bx+bw, by+bh), bg, -1)

            # Dwell progress bar
            if b.hovered and b.hover_start > 0:
                p    = min(1.0, (time.time() - b.hover_start) / self._dwell)
                bpx  = int(bw * p)
                cv2.rectangle(out, (bx, by+bh-5),
                              (bx+bpx, by+bh), (0, 200, 255), -1)

            cv2.rectangle(out, (bx, by), (bx+bw, by+bh),
                          (0,200,255) if b.hovered else (65,65,65), 1)

            # Label
            if b.action == "_sz":
                lbl = f"S:{self._brush}"
            elif b.swatch is not None:
                lbl = ""
            else:
                lbl = b.label

            if lbl:
                fs = 0.36
                (tw, th), _ = cv2.getTextSize(lbl,
                                cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
                cv2.putText(out, lbl,
                            (bx + (bw-tw)//2, by + (bh+th)//2),
                            cv2.FONT_HERSHEY_SIMPLEX, fs,
                            (215, 215, 215), 1, cv2.LINE_AA)

        # ── Cursor rings ──────────────────────────────────────────────
        for tip, col in [(r_tip, self._col_r), (l_tip, self._col_l)]:
            if tip is None:
                continue
            r = self._brush * 4 if self._mode == "erase" else self._brush + 8
            cv2.circle(out, tip, r, col, 2, cv2.LINE_AA)
            cv2.circle(out, tip, 3, (255,255,255), -1)

        # ── Hand legend ───────────────────────────────────────────────
        lx = fw - 150
        ly = TOOLBAR_H + 22
        cv2.circle(out, (lx, ly), 8, self._col_r, -1)
        cv2.putText(out, "Right", (lx+14, ly+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190,190,190), 1)
        cv2.circle(out, (lx, ly+22), 8, self._col_l, -1)
        cv2.putText(out, "Left",  (lx+14, ly+27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190,190,190), 1)

        # ── Status message ────────────────────────────────────────────
        if self._status_text and time.time() - self._status_time < 3.5:
            fade = min(1.0, (3.5 - (time.time()-self._status_time)) / 0.4)
            col  = tuple(int(c*fade) for c in (0, 200, 255))
            cv2.putText(out, self._status_text, (16, fh-16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

        # ── Corner hint ───────────────────────────────────────────────
        cv2.putText(out, "DRAWING BOARD  [A]/[ESC] exit  [Z] undo",
                    (fw-370, fh-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90,90,90), 1)

        return out

    # ── Keyboard ──────────────────────────────────────────────────────────────

    def on_key(self, key: int) -> bool:
        if key in (ord('a'), ord('A')):
            self.toggle()
            return True
        if self.active:
            if key == 27:
                self.exit_board()
                return True
            if key in (ord('z'), ord('Z')):
                self._pop_undo()
                return True
        return False
