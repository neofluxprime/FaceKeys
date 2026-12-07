"""Mouth-open SELECT — an alternative to leaning in.

Uses MediaPipe FaceLandmarker's `jawOpen` blendshape (0 = closed,
1 = wide open), so no dataset or retraining is needed. The signal is
read relative to each user's resting jaw value, measured during the
same startup calibration as the gesture model (some people rest with
their lips slightly apart).

Firing rules:
  * the jaw must sit at least `open_delta` above the resting value for
    `hold_seconds` continuously. This hold is what filters out talking,
    laughing and quick yawns-in-progress, whose openings are short;
  * after a fire (or a face loss) the mouth must close again — drop
    below `close_delta` above rest — before it can fire again, so one
    long open types one letter, not several;
  * the caller only accepts a fire while the gesture stream is ARMED,
    and puts the stream into its normal lockout afterwards (see
    GestureStream.register_external_event), so lean and mouth share
    one lockout and cannot double-type.
"""

# NumPy, for the median of the calibration frames.
import numpy as np


# Read the jawOpen score (0 = closed, 1 = wide open) from a MediaPipe result.
def jaw_open_score(result) -> float | None:
    """Pull the jawOpen blendshape out of a FaceLandmarker result, or
    None when blendshapes are missing (face lost / not enabled)."""
    # No blendshapes means no face this frame (or blendshapes are switched off).
    if not getattr(result, "face_blendshapes", None):
        return None
    # Find the jawOpen entry among MediaPipe's ~50 facial blendshapes.
    for cat in result.face_blendshapes[0]:
        if cat.category_name == "jawOpen":
            return float(cat.score)
    return None


# Detects a deliberate, held mouth-open that should type the highlighted key.
class MouthOpenDetector:
    # open_delta: how far above rest counts as open; close_delta: as closed; hold_seconds: how long to hold.
    def __init__(self, open_delta=0.35, close_delta=0.15, hold_seconds=0.4):
        # The "closed" level must sit below the "open" level.
        if not 0 < close_delta < open_delta:
            raise ValueError("Need 0 < close_delta < open_delta.")
        self.open_delta = open_delta
        self.close_delta = close_delta
        self.hold_seconds = hold_seconds
        # Resting jawOpen value, measured during calibration.
        self.baseline = None
        self.level = 0.0            # jaw value above rest (for readouts)
        # When the current open started (None = mouth not open).
        self._open_since = None
        self._armed = False         # must see a closed mouth first

    # Set the user's resting jaw value from the calibration frames.
    def calibrate(self, jaw_values) -> float:
        # Ignore frames where no score was available.
        values = [v for v in jaw_values if v is not None]
        if len(values) < 10:
            raise ValueError("Mouth calibration needs at least 10 frames.")
        # Median is robust to a blink or a brief twitch during calibration.
        self.baseline = float(np.median(values))
        self.reset()
        return self.baseline

    # Clear any in-progress open; the mouth must close before the next fire.
    def reset(self) -> None:
        """Forget any open in progress and require a closed mouth before
        the next fire. Call on face loss and after recalibration."""
        self._open_since = None
        self._armed = False

    # True while a held open is in progress and allowed to fire.
    @property
    def ready(self) -> bool:
        return self._open_since is not None and self._armed

    # Process one frame's jaw score; True once an open has been held long enough.
    def update(self, jaw: float | None, timestamp: float) -> bool:
        """Feed one frame. Returns True while a qualifying open is being
        held (closed first, above open_delta for hold_seconds). The
        caller decides whether to act on it and then calls consume()."""
        # No calibration or no face this frame: start over.
        if self.baseline is None or jaw is None:
            self.reset()
            return False
        # How far the jaw is open compared with this user's rest.
        self.level = jaw - self.baseline
        # Mouth closed: allow the next open to fire.
        if self.level < self.close_delta:
            self._armed = True
        # Mouth open: remember when the open started.
        if self.level >= self.open_delta:
            if self._open_since is None:
                self._open_since = timestamp
        # Mouth not (or no longer) open: reset the hold timer.
        else:
            self._open_since = None
        # Fire only if armed and the open has lasted at least hold_seconds.
        return (self._armed and self._open_since is not None
                and timestamp - self._open_since >= self.hold_seconds)

    # Called after the open typed a letter: wait for a close before the next one.
    def consume(self) -> None:
        """The open was used to type a letter: require a close before the
        next one."""
        self._open_since = None
        self._armed = False
