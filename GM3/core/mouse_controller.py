"""
core/mouse_controller.py  —  GestureMouse 3.0
Maps GestureState + HandData → OS mouse events via pyautogui.
"""

try:
    import pyautogui
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE    = 0
    _PA = True
except ImportError:
    print("[WARN] pyautogui not installed — mouse control disabled.")
    _PA = False

from core.gesture_engine import Gesture


class MouseAction:
    __slots__ = ("moved", "left_click", "right_click", "drag_active", "screen_pos")

    def __init__(self):
        self.moved       = False
        self.left_click  = False
        self.right_click = False
        self.drag_active = False
        self.screen_pos  = (0, 0)


class MouseController:
    def __init__(self, settings):
        self._sw   = settings.SCREEN_W
        self._sh   = settings.SCREEN_H
        self._ml   = settings.MARGIN_LEFT
        self._mr   = settings.MARGIN_RIGHT
        self._mt   = settings.MARGIN_TOP
        self._mb   = settings.MARGIN_BOTTOM
        self._sf   = settings.SMOOTHING_FACTOR
        self._cool = settings.CLICK_COOLDOWN_FRAMES

        self._sx           = 0.0
        self._sy           = 0.0
        self._cooldown     = 0
        self._drag_active  = False
        self.last_pos      = (0, 0)

    def execute(self, gesture, hd) -> MouseAction:
        a = MouseAction()
        if not hd.detected:
            return a

        # Map normalised tip → screen with dead-zone margins
        nx = (hd.index_tip[0] - self._ml) / max(1e-6, 1 - self._ml - self._mr)
        ny = (hd.index_tip[1] - self._mt) / max(1e-6, 1 - self._mt - self._mb)
        nx = max(0.0, min(1.0, nx))
        ny = max(0.0, min(1.0, ny))

        # Exponential smoothing
        self._sx += self._sf * (nx - self._sx)
        self._sy += self._sf * (ny - self._sy)

        sx = int(self._sx * self._sw)
        sy = int(self._sy * self._sh)
        self.last_pos   = (sx, sy)
        a.screen_pos    = (sx, sy)

        g = gesture.gesture

        # Move cursor
        if g in (Gesture.MOVE, Gesture.LEFT_CLICK, Gesture.DRAG,
                 Gesture.RIGHT_CLICK, Gesture.SCROLL):
            if _PA:
                pyautogui.moveTo(sx, sy)
            a.moved = True

        if self._cooldown > 0:
            self._cooldown -= 1

        # Left click
        if g == Gesture.LEFT_CLICK and self._cooldown == 0:
            if self._drag_active:
                if _PA: pyautogui.mouseUp()
                self._drag_active = False
            if _PA: pyautogui.click()
            a.left_click   = True
            self._cooldown = self._cool

        # Right click
        elif g == Gesture.RIGHT_CLICK and self._cooldown == 0:
            if _PA: pyautogui.rightClick()
            a.right_click  = True
            self._cooldown = self._cool

        # Drag
        elif g == Gesture.DRAG:
            if not self._drag_active:
                if _PA: pyautogui.mouseDown()
                self._drag_active = True
            a.drag_active = True

        # Release drag
        else:
            if self._drag_active:
                if _PA: pyautogui.mouseUp()
                self._drag_active = False

        # Scroll
        if g == Gesture.SCROLL and abs(gesture.scroll_delta) > 0.5:
            if _PA: pyautogui.scroll(int(gesture.scroll_delta))

        return a
