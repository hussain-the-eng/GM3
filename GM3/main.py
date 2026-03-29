"""
GestureMouse 3.0  —  Real-Time Webcam Mouse Controller
Run:  python main.py

What's new vs 2.0
─────────────────
  • MediaPipe runs in a background thread — main loop never blocks
  • Detection runs on a 50%-scaled frame — ~2x faster
  • No visual effects — clean camera feed, maximum FPS
  • Left/Right hand labels stabilised with majority-vote buffer
  • Drawing board: peace sign requires a deliberate hold (no accidents)
  • Drawing board: smooth interpolated strokes, fixed toolbar hit zones
  • All paths use os.path.join (Windows safe)

Controls
────────
  Q        Quit
  A        Toggle Drawing Board
  ESC      Exit Drawing Board
  Z        Undo  (Drawing Board)
"""

import cv2
import time

from config.settings       import Settings
from core.hand_tracker     import HandTracker, HandData
from core.gesture_engine   import GestureEngine
from core.mouse_controller import MouseController, MouseAction
from core.drawing_board    import DrawingBoard


def main():
    s = Settings()

    # ── Camera ────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(s.CAMERA_INDEX, cv2.CAP_DSHOW)   # CAP_DSHOW = faster on Windows
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  s.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          s.CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # never read stale frames

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {s.CAMERA_INDEX}")
        print("        Change CAMERA_INDEX in config/settings.py")
        return

    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    actual_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ── Components ────────────────────────────────────────────────────
    tracker = HandTracker(s)
    engine  = GestureEngine(s)
    mouse   = MouseController(s)
    board   = DrawingBoard(s)

    win = "GestureMouse 3.0"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    # ── FPS counter ───────────────────────────────────────────────────
    fps_t    = time.perf_counter()
    fps_cnt  = 0
    fps_disp = 0.0

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║         GestureMouse 3.0  —  started 🖐           ║")
    print("╠══════════════════════════════════════════════════╣")
    print(f"║  Camera  {actual_w}×{actual_h} @ {actual_fps:.0f} FPS".ljust(51) + "║")
    print("║  Q          Quit                                 ║")
    print("║  A          Open / close Drawing Board           ║")
    print("║  ✌️  Peace (hold)  →  open Drawing Board          ║")
    print("╚══════════════════════════════════════════════════╝")
    print()

    # ── Main loop ─────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)   # mirror — makes gestures feel natural

        # Feed frame to background detector (non-blocking)
        tracker.submit_frame(frame)

        # Get latest detection result (always instant)
        all_hands  = tracker.get_hands()
        primary    = all_hands[0] if all_hands else HandData()

        # Gesture classification on primary hand
        gesture    = engine.classify(primary)

        # Mouse control (suppressed when drawing board is open)
        if board.active:
            action = MouseAction()
        else:
            action = mouse.execute(gesture, primary)

        # Drawing board (handles its own render when active)
        frame = board.process(frame, all_hands, gesture.label)

        # ── FPS overlay ───────────────────────────────────────────────
        fps_cnt += 1
        now = time.perf_counter()
        if now - fps_t >= 0.5:
            fps_disp = fps_cnt / (now - fps_t)
            fps_cnt  = 0
            fps_t    = now

        # Gesture label + FPS — minimal, always visible
        label_txt = gesture.label if not board.active else "Drawing Board ✏"
        cv2.putText(frame, f"{label_txt}",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"{fps_disp:.0f} FPS",
                    (12, 58), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (160, 160, 160), 1, cv2.LINE_AA)

        cv2.imshow(win, frame)

        # ── Keys ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif board.on_key(key):
            pass   # consumed by drawing board

    tracker.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("GestureMouse 3.0 stopped.")


if __name__ == "__main__":
    main()
