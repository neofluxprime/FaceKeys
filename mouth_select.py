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

import numpy as np


def jaw_open_score(result) -> float | None:
    """Pull the jawOpen blendshape out of a FaceLandmarker result, or
    None when blendshapes are missing (face lost / not enabled)."""
    if not getattr(result, "face_blendshapes", None):
        return None
    for cat in result.face_blendshapes[0]:
        if cat.category_name == "jawOpen":
            return float(cat.score)
    return None


class MouthOpenDetector:
    def __init__(self, open_delta=0.35, close_delta=0.15, hold_seconds=0.4):
        if not 0 < close_delta < open_delta:
            raise ValueError("Need 0 < close_delta < open_delta.")
        self.open_delta = open_delta
        self.close_delta = close_delta
        self.hold_seconds = hold_seconds
        self.baseline = None
        self.level = 0.0            # jaw value above rest (for readouts)
        self._open_since = None
        self._armed = False         # must see a closed mouth first

    def calibrate(self, jaw_values) -> float:
        values = [v for v in jaw_values if v is not None]
        if len(values) < 10:
            raise ValueError("Mouth calibration needs at least 10 frames.")
        self.baseline = float(np.median(values))
        self.reset()
        return self.baseline

    def reset(self) -> None:
        """Forget any open in progress and require a closed mouth before
        the next fire. Call on face loss and after recalibration."""
        self._open_since = None
        self._armed = False

    @property
    def ready(self) -> bool:
        return self._open_since is not None and self._armed

    def update(self, jaw: float | None, timestamp: float) -> bool:
        """Feed one frame. Returns True while a qualifying open is being
        held (closed first, above open_delta for hold_seconds). The
        caller decides whether to act on it and then calls consume()."""
        if self.baseline is None or jaw is None:
            self.reset()
            return False
        self.level = jaw - self.baseline
        if self.level < self.close_delta:
            self._armed = True
        if self.level >= self.open_delta:
            if self._open_since is None:
                self._open_since = timestamp
        else:
            self._open_since = None
        return (self._armed and self._open_since is not None
                and timestamp - self._open_since >= self.hold_seconds)

    def consume(self) -> None:
        """The open was used to type a letter: require a close before the
        next one."""
        self._open_since = None
        self._armed = False
