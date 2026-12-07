"""
facekeys_app.py — FaceKeys Option B: a system-wide floating keyboard.

The keyboard floats above other applications and NEVER takes focus.
When a letter is confirmed by gesture, a real keystroke is sent to
whatever window the user is actually working in — Notepad, Word,
Google Docs, any text field. This is the same trick the Windows
on-screen keyboard uses:

  * the window is topmost (always visible), and
  * on Windows it gets the WS_EX_NOACTIVATE extended style, so even
    clicking its buttons does not activate it — the document keeps
    keyboard focus the whole time;
  * keystrokes are injected with pynput (Win32 SendInput underneath).

Architecture (threading matters — Tkinter owns the main thread):

    worker thread:  webcam -> MediaPipe -> compute_features()
                    -> GestureStream.update() -> event queue
    main thread:    Tkinter mainloop; every 50 ms it drains the event
                    queue, advances the letter scan, updates the UI,
                    and sends keystrokes. The worker never touches a
                    Tk widget.

Interaction model (team design):
  * ROW_1 / ROW_2 / ROW_3 gestures jump straight to that row;
  * inside a row, the highlight auto-scans letter by letter;
  * SELECT (lean in) confirms the highlighted item and sends its
    keystroke, then scanning continues in the same row (so typing
    several letters from one row needs no new row gesture);
  * Row 3 items: SPACE, BACKSPACE, DONE (= Enter: sends the message
    in a chat app, new line in a document), then T-Z.
  * Buttons are also mouse-clickable (handy for testing) — thanks to
    NOACTIVATE, clicking them does not steal the document's focus.

Safety: the app starts PAUSED. Click into your document first, then
click Resume (clicking FaceKeys never moves focus). While PAUSED,
gestures still move rows/highlights but SELECT sends nothing.

Run from the FaceKeys folder (expects models/face_landmarker.task,
build_upna_features.py, live_predictor.py alongside):
    pip install pynput
    python facekeys_app.py [--model facekeys_rf_startup3.joblib] [--camera 0]
                           [--calib-seconds 3] [--scan-ms 1500] [--first-ms 3000]
                           [--no-preview] [--alpha 0.75]
                           [--select lean|mouth|both]
The diagnostic preview window (camera feed, probabilities, stream
state) opens by default; --no-preview hides it for discreet use. It is
drawn by Tk on the main thread (works on macOS and with headless
OpenCV builds). --alpha sets keyboard opacity; --select picks how the
highlighted key is typed: lean in, open your mouth, or either.

Known OS limit (true for every virtual keyboard): a non-elevated
process cannot inject keystrokes into an elevated (admin) window,
and nothing types on the secure desktop (UAC prompts, lock screen).
"""

# Standard library: flags, Windows API access, queues, threads, timing, paths.
import argparse
import ctypes
import queue
import sys
import threading
import time
from pathlib import Path

# Tkinter draws the keyboard window.
import tkinter as tk

# pynput sends keystrokes to whichever app has focus.
try:
    from pynput.keyboard import Controller, Key
except ImportError:
    raise SystemExit("pynput is required for Option B:  pip install pynput")

# FaceKeys modules: features, gesture predictor, mouth-open detector.
from build_upna_features import compute_features
from live_predictor import GestureStream
from mouth_select import MouthOpenDetector, jaw_open_score

# MediaPipe face-landmark model file.
MODEL_PATH = "models/face_landmarker.task"
# Keyboard layout: three rows of keys.
ROWS = [
    list("ABCDEFGHIJ"),
    list("KLMNOPQRS"),
    ["SPACE", "BACKSPACE", "DONE"] + list("TUVWXYZ"),
]
# Which keyboard row each row gesture jumps to.
ROW_OF_GESTURE = {"ROW_1": 0, "ROW_2": 1, "ROW_3": 2}

# ------------------------------------------------------------ keystrokes
# Keystroke sender shared by the whole app.
_keyboard = Controller()


def send_item(item: str) -> None:
    """Send one confirmed keyboard item to the focused application."""
    # Special keys are pressed and released explicitly.
    if item == "SPACE":
        _keyboard.press(Key.space)
        _keyboard.release(Key.space)
    elif item == "BACKSPACE":
        _keyboard.press(Key.backspace)
        _keyboard.release(Key.backspace)
    elif item == "DONE":
        _keyboard.press(Key.enter)
        _keyboard.release(Key.enter)
    else:  # a letter — typed lowercase, like a keyboard with no Shift held
        _keyboard.type(item.lower())


# ------------------------------------------------------------ focus guard
def make_no_activate(root: tk.Tk) -> None:
    """Windows only: keep this window from ever taking keyboard focus,
    and keep it out of the taskbar / Alt-Tab (tool-window style)."""
    if sys.platform != "win32":
        return
    # Use the Windows API to change the window's extended style.
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
        GWL_EXSTYLE = -20
        WS_EX_NOACTIVATE = 0x08000000
        WS_EX_TOOLWINDOW = 0x00000080
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE,
                              style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
    except Exception as exc:  # never let styling kill the app
        print(f"Note: could not set no-activate style ({exc}). "
              "The keyboard will still work, but clicking it may "
              "move focus away from your document.")


# ------------------------------------------------------------ webcam side
class GestureWorker(threading.Thread):
    """Owns the camera, MediaPipe, and GestureStream. Communicates with
    the UI only through the event queue and plain attributes."""

    def __init__(self, model_path, camera, calib_seconds,
                 event_queue: "queue.Queue[str]", preview=False,
                 select_mode="both"):
        super().__init__(daemon=True)
        self.model_path = model_path
        self.camera = camera
        self.calib_seconds = calib_seconds
        self.event_queue = event_queue
        self.preview = preview
        # How SELECT can be triggered: "lean", "mouth", or "both".
        self.select_mode = select_mode
        self.preview_frame = None   # latest annotated BGR frame (--preview)
        self.status = "Starting camera…"
        self.probs = {}
        self.face_seen = False
        self.recalibrate_requested = False
        self.stop_requested = False

    # Camera thread: read frames, detect the face, and turn gestures into events.
    def run(self) -> None:
        # Heavy imports happen in this thread so the window appears quickly.
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        # Gesture predictor, which select methods are on, and the mouth detector.
        stream = GestureStream(self.model_path)
        use_lean = self.select_mode in ("lean", "both")
        use_mouth = self.select_mode in ("mouth", "both")
        mouth = MouthOpenDetector()
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            # Defaults are 0.5; at normal typing distance the detector was
            # intermittently dropping the face ("no face seen" while the
            # user sat in frame), so accept weaker detections/tracking.
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3,
            # Needed for the jawOpen score (mouth-open SELECT).
            output_face_blendshapes=use_mouth,
        )
        # Create the face detector and open the webcam.
        detector = vision.FaceLandmarker.create_from_options(options)
        cap = cv2.VideoCapture(self.camera)
        if not cap.isOpened():
            self.status = f"Could not open camera {self.camera}"
            return

        # Calibration buffers and timing state.
        calib_feats, calib_jaw, calib_start = [], [], None
        calibrated = False
        last_ts_ms = 0

        def draw_preview(frame, landmarks, w, h):
            # Temporary diagnostic (--preview): show what the camera and
            # the model actually see — face box/dots, the smoothed class
            # probabilities with their fire thresholds, and the recovery
            # gate — in a side window.
            if landmarks:
                xs = [lm.x * w for lm in landmarks]
                ys = [lm.y * h for lm in landmarks]
                cv2.rectangle(frame, (int(min(xs)), int(min(ys))),
                              (int(max(xs)), int(max(ys))), (0, 255, 0), 2)
                for lm in landmarks[::12]:
                    cv2.circle(frame, (int(lm.x * w), int(lm.y * h)),
                               1, (0, 255, 0), -1)
                lines = ["FACE: YES"]
            else:
                lines = ["FACE: NO"]
            probs = stream.last_smoothed or {}
            lines.append("NEUTRAL %.2f  ROW_1 %.2f  ROW_2 %.2f"
                         % (probs.get("NEUTRAL", 0.0),
                            probs.get("ROW_1", 0.0), probs.get("ROW_2", 0.0)))
            lines.append("ROW_3 %.2f (fires at %.2f)  SELECT %.2f (fires at %.2f)"
                         % (probs.get("ROW_3", 0.0),
                            stream.class_thresholds.get("ROW_3", 0.70),
                            probs.get("SELECT", 0.0),
                            stream.class_thresholds.get("SELECT", 0.70)))
            if use_mouth:
                lines.append("MOUTH %+.2f above rest (fires at +%.2f held %.1f s)"
                             % (mouth.level, mouth.open_delta,
                                mouth.hold_seconds))
            if not calibrated:
                lines.append("CALIBRATING / WAITING FOR FACE")
            elif stream.state == "ARMED":
                lines.append("STATE: ARMED - ready to fire")
            elif stream.state == "LOCKOUT":
                lines.append("STATE: LOCKOUT - 1 s pause after a pick")
            elif stream.state == "REARM":
                lines.append("STATE: REARM - sit neutral to re-arm")
            else:
                lines.append("STATE: RECOVERING - sit neutral to re-arm")
            y = 24
            for ln in lines:
                cv2.putText(frame, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 255), 2)
                y += 26
            # No cv2.imshow here: on macOS, GUI windows may only be
            # created on the main thread (imshow from this worker raises
            # "Unknown C++ exception"). Hand the frame to the Tk side,
            # which displays it from its main-thread poll loop.
            self.preview_frame = cv2.resize(frame, (640, 360))

        # Main loop: one iteration per webcam frame, until Quit.
        try:
            while not self.stop_requested:
                # Grab a frame; stop if the camera stops delivering.
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                # MediaPipe expects RGB; OpenCV gives BGR.
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                # Timestamps must strictly increase in MediaPipe's VIDEO mode.
                ts_ms = int(time.monotonic() * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms
                # Detect the face (landmarks and, if on, blendshapes).
                result = detector.detect_for_video(mp_image, ts_ms)
                # Recalibrate is honoured even while the face is lost:
                # this check must not sit behind the landmarks test, or
                # the button appears dead during a long tracking loss.
                if self.recalibrate_requested:
                    self.recalibrate_requested = False
                    calibrated, calib_feats, calib_start = False, [], None
                    calib_jaw = []
                if not result.face_landmarks:
                    self.face_seen = False
                    mouth.reset()   # a returning face must close first
                    self.status = ("Calibrated — no face seen"
                                   if calibrated else "Waiting for your face…")
                    if self.preview:
                        draw_preview(frame, None, w, h)
                    continue
                # Face found: compute features and the mouth score for this frame.
                self.face_seen = True
                feats = compute_features(result.face_landmarks[0], w, h)
                now = time.monotonic()
                jaw = jaw_open_score(result) if use_mouth else None

                # Phase 1: calibrate on the first seconds of neutral sitting.
                if not calibrated:
                    if calib_start is None:
                        calib_start = now
                    calib_feats.append(feats)
                    if jaw is not None:
                        calib_jaw.append(jaw)
                    # Seconds of calibration left.
                    left = max(0.0, self.calib_seconds - (now - calib_start))
                    self.status = (f"CALIBRATING — sit neutral, look at the "
                                   f"screen… {left:.1f} s")
                    # Time is up and enough frames collected: set the user's baselines.
                    if left <= 0 and len(calib_feats) >= 30:
                        stream.calibrate(calib_feats)
                        if use_mouth:
                            mouth.calibrate(calib_jaw)
                        calibrated = True
                        self.status = "Calibrated — gestures are live"
                # Phase 2: feed the frame to the gesture predictor.
                else:
                    event = stream.update(feats, timestamp=now)
                    self.probs = stream.last_smoothed or {}
                    if event == "SELECT" and not use_lean:
                        # Mouth-only mode: a lean does not type. (The
                        # stream still took its 1 s lockout, which is
                        # harmless.)
                        event = None
                    # Check whether a held mouth-open is ready to type.
                    mouth_ready = use_mouth and mouth.update(jaw, now)
                    if (event is None and mouth_ready
                            and stream.state == "ARMED"):
                        # Same lockout/re-arm as every other gesture.
                        mouth.consume()
                        stream.register_external_event(now)
                        event = "SELECT"
                    if event:
                        self.event_queue.put(event)
                    # Keep the status honest every frame: the no-face
                    # branch writes "no face seen", so the face-present
                    # path must write back — otherwise a single dropped
                    # frame leaves a stale "no face seen" on screen while
                    # gestures are in fact live (exactly what the preview
                    # window exposed: FACE: YES, stuck status line).
                    # The stream's state names WHICH gate is closed, so
                    # the user can tell lockout from re-arm from recovery.
                    self.status = {
                        "ARMED": "Calibrated — gestures are live",
                        "LOCKOUT": "Calibrated — lockout (just fired, 1 s)",
                        "REARM": "Calibrated — re-arming: sit neutral",
                        "RECOVERING": "Recovering from a tracking loss — "
                                      "sit neutral to re-arm",
                    }[stream.state]
                # Update the preview with this frame's annotations.
                if self.preview:
                    draw_preview(frame, result.face_landmarks[0], w, h)
        # Always release the camera and detector when the thread ends.
        finally:
            cap.release()
            detector.close()


# ------------------------------------------------------------ the app
KEY_BG = "#e8e8e8"        # idle key
HIGHLIGHT_BG = "#ffd54f"  # key under the scan highlight


# The keyboard window: shows the rows, runs the scan, and types the selected key.
class FaceKeysApp:
    def __init__(self, root: tk.Tk, worker: GestureWorker,
                 scan_ms: int = 1500, first_ms: int = 3000,
                 alpha: float = 0.75):
        # Scan timing, current row and key, and pause state.
        self.root = root
        self.worker = worker
        self.scan_ms = scan_ms
        self.first_ms = first_ms
        self.current_row = 0
        self.scan_index = 0
        self.in_row = False          # True once a row gesture picks a row
        self.paused = True           # start safe; Resume when doc focused
        self._scan_after = None

        # Window settings: title, always on top, see-through, fixed size.
        root.title("FaceKeys")
        root.attributes("-topmost", True)
        root.attributes("-alpha", alpha)  # translucent: see the doc behind
        root.resizable(False, False)
        root.after(100, lambda: make_no_activate(root))

        # Top status lines: camera/calibration status and paused/live state.
        self.status_var = tk.StringVar(value="Starting…")
        tk.Label(root, textvariable=self.status_var, anchor="w",
                 font=("Segoe UI", 10)).pack(fill="x", padx=8, pady=(6, 0))
        self.state_var = tk.StringVar(value="PAUSED — click Resume when "
                                            "your document is focused")
        tk.Label(root, textvariable=self.state_var, anchor="w",
                 font=("Segoe UI", 10, "bold")).pack(fill="x", padx=8)

        # Build the three rows of keys.
        self.buttons = []
        grid = tk.Frame(root)
        grid.pack(padx=8, pady=6)
        for r, row in enumerate(ROWS):
            # One frame per row: a shared grid let Row 3's wide buttons
            # stretch the letter columns into ragged gaps.
            row_frame = tk.Frame(grid)
            row_frame.pack(pady=2)
            row_btns = []
            for item in row:
                # Clickable Labels, not tk.Button: macOS's native (aqua)
                # buttons ignore `bg`, so the scan highlight was invisible
                # there. Labels honour bg on every platform.
                b = tk.Label(row_frame, text=item,
                             width=5 if len(item) == 1 else 11,
                             font=("Segoe UI", 12, "bold"),
                             relief="raised", bd=2, padx=2, pady=4,
                             bg=KEY_BG, fg="black")
                b.bind("<Button-1>",
                       lambda _e, it=item: self._mouse_pick(it))
                b.pack(side="left", padx=2)
                row_btns.append(b)
            self.buttons.append(row_btns)

        # Bottom controls: Pause/Resume, Recalibrate, Quit, and the last key sent.
        controls = tk.Frame(root)
        controls.pack(fill="x", padx=8, pady=(0, 8))
        self.pause_btn = tk.Button(controls, text="Resume",
                                   command=self._toggle_pause)
        self.pause_btn.pack(side="left")
        tk.Button(controls, text="Recalibrate",
                  command=self._recalibrate).pack(side="left", padx=6)
        tk.Button(controls, text="Quit",
                  command=self._quit).pack(side="right")
        self.last_var = tk.StringVar(value="")
        tk.Label(controls, textvariable=self.last_var,
                 font=("Segoe UI", 10)).pack(side="right", padx=8)

        # --preview window, drawn by Tk on the main thread (see
        # GestureWorker.draw_preview for why the worker can't do it).
        self._preview_label = None
        self._preview_shown = None
        # Open a second window for the camera preview if enabled.
        if worker.preview:
            win = tk.Toplevel(root)
            win.title("FaceKeys preview")
            self._preview_label = tk.Label(win)
            self._preview_label.pack()

        # Start the 50 ms update loop.
        self._poll()

    # ---------------------------------------------------------- events
    # Every 50 ms: handle new gesture events, refresh the status, show the newest preview frame.
    def _poll(self) -> None:
        # Handle every event the camera thread has queued since the last poll.
        try:
            while True:
                self._handle_event(self.worker.event_queue.get_nowait())
        except queue.Empty:
            pass
        # Refresh the status line and preview, then schedule the next poll.
        self.status_var.set(self.worker.status)
        self._show_preview()
        self.root.after(50, self._poll)

    # Show the newest annotated camera frame in the preview window.
    def _show_preview(self) -> None:
        frame = self.worker.preview_frame
        # Nothing to do if the preview is off, has no frame yet, or the frame is unchanged.
        if (self._preview_label is None or frame is None
                or frame is self._preview_shown):
            return
        import base64
        import cv2
        # Encode the frame as PNG, which Tk can display directly.
        ok, png = cv2.imencode(".png", frame)
        if not ok:
            return
        img = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
        try:
            self._preview_label.configure(image=img)
        except tk.TclError:          # preview window was closed
            self._preview_label = None
            return
        self._preview_label.image = img   # keep a reference alive
        self._preview_shown = frame

    # React to one gesture: jump to a row, or type the highlighted key.
    def _handle_event(self, label: str) -> None:
        # Row gesture: jump to that row and start scanning from its first key.
        if label in ROW_OF_GESTURE:
            self.current_row = ROW_OF_GESTURE[label]
            self.in_row = True
            self.scan_index = 0
            self._highlight()
            self._restart_scan(first=True)
            self.state_var.set(f"Row {self.current_row + 1} — scanning…"
                               + ("  (PAUSED)" if self.paused else ""))
        # SELECT: type the key under the highlight (only once a row is chosen).
        elif label == "SELECT" and self.in_row:
            item = ROWS[self.current_row][self.scan_index]
            self._pick(item)

    def _mouse_pick(self, item: str) -> None:
        # Clicking a letter/control sends it directly (test + fallback).
        # Find the clicked key's row and position, highlight it, and type it.
        for r, row in enumerate(ROWS):
            if item in row:
                self.current_row, self.in_row = r, True
                self.scan_index = row.index(item)
        self._highlight()
        self._pick(item)

    # Type one key, unless the keyboard is paused.
    def _pick(self, item: str) -> None:
        if self.paused:
            self.last_var.set(f"(paused) {item} not sent")
            return
        send_item(item)
        self.last_var.set(f"sent: {item}")
        self._restart_scan(first=True)   # rescan this row from the top

    # ---------------------------------------------------------- scanning
    # Colour the highlighted key yellow (pressed in) and all others grey.
    def _highlight(self) -> None:
        for r, row_btns in enumerate(self.buttons):
            for c, b in enumerate(row_btns):
                active = (self.in_row and r == self.current_row
                          and c == self.scan_index)
                b.configure(bg=HIGHLIGHT_BG if active else KEY_BG,
                            relief="sunken" if active else "raised")

    def _restart_scan(self, first: bool = False) -> None:
        # `first` gives the row's first item a longer dwell: reaching it
        # takes TWO gestures back to back (the row gesture, then the
        # lean for SELECT), and between them sit the stream's 1.0 s
        # lockout, the return-to-neutral rearm, and SELECT's own
        # build-up — together ~2 s, longer than one scan step. Without
        # the grace, the highlight always steps past the first letter
        # before the lean can land (reported Nov 30).
        # Cancel any pending scan step, then schedule the next one.
        if self._scan_after is not None:
            self.root.after_cancel(self._scan_after)
        delay = self.first_ms if first else self.scan_ms
        self._scan_after = self.root.after(delay, self._advance)

    # Move the highlight one key to the right, wrapping at the end of the row.
    def _advance(self) -> None:
        # The highlight only advances while the camera actually sees a
        # face — a covered or lost camera must not look "live".
        if self.in_row and self.worker.face_seen:
            self.scan_index = (self.scan_index + 1) % len(ROWS[self.current_row])
            self._highlight()
        self._scan_after = self.root.after(self.scan_ms, self._advance)

    # ---------------------------------------------------------- controls
    # Switch between PAUSED (nothing typed) and LIVE.
    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.pause_btn.configure(text="Pause" if not self.paused else "Resume")
        self.state_var.set("LIVE — gestures type into the focused window"
                           if not self.paused else
                           "PAUSED — gestures move the highlight only")

    # Ask the camera thread to recalibrate on its next frame.
    def _recalibrate(self) -> None:
        self.worker.recalibrate_requested = True

    # Stop the camera thread and close the window.
    def _quit(self) -> None:
        self.worker.stop_requested = True
        self.root.destroy()


# Parse options, start the camera thread, and run the keyboard window.
def main() -> None:
    # Command-line options.
    ap = argparse.ArgumentParser(description="FaceKeys system-wide keyboard.")
    ap.add_argument("--model", type=Path, default=Path("facekeys_rf_startup3.joblib"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--calib-seconds", type=float, default=3.0)
    ap.add_argument("--scan-ms", type=int, default=1500,
                    help="Letter scan interval inside a row (ms).")
    ap.add_argument("--preview", dest="preview", action="store_true",
                    default=True,
                    help="Show the diagnostic camera window: face box, "
                         "smoothed probabilities, stream state (default).")
    ap.add_argument("--no-preview", dest="preview", action="store_false",
                    help="Hide the diagnostic camera window — keyboard "
                         "only, for discreet use.")
    ap.add_argument("--first-ms", type=int, default=3000,
                    help="Dwell on a row's first item after a row jump "
                         "or a pick (ms) — covers the row-gesture + "
                         "lockout + lean transition.")
    ap.add_argument("--select", choices=["lean", "mouth", "both"],
                    default="both",
                    help="How to type the highlighted key: lean in, "
                         "open your mouth (held ~0.4 s), or either.")
    ap.add_argument("--alpha", type=float, default=0.75,
                    help="Keyboard window opacity, 0.2 (very see-through) "
                         "to 1.0 (solid).")
    args = ap.parse_args()
    # Keep opacity between 0.2 and 1.0 so the window never disappears.
    args.alpha = min(1.0, max(0.2, args.alpha))

    # Queue that carries gesture events from the camera thread to the window.
    events: "queue.Queue[str]" = queue.Queue()
    worker = GestureWorker(str(args.model), args.camera,
                           args.calib_seconds, events, preview=args.preview,
                           select_mode=args.select)
    worker.start()

    # Create the window and run Tk's event loop (blocks until Quit).
    root = tk.Tk()
    FaceKeysApp(root, worker, scan_ms=args.scan_ms, first_ms=args.first_ms,
                alpha=args.alpha)
    root.mainloop()


if __name__ == "__main__":
    main()
