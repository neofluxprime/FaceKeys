"""
live_predictor.py — FaceKeys: turn the trained Random Forest into a live
gesture stream for the scanning keyboard.

The offline model answers "what does THIS frame look like?" — per-frame,
no memory. A keyboard needs "the user just DID a gesture": one event per
intentional gesture, nothing for a held pose, nothing while the user is
returning to neutral. That temporal layer lives here, plus the piece
that makes the ratio model work live: per-user calibration.

Pipeline per frame (your webcam loop supplies the landmarks):
    landmarks -> compute_features()          (from build_upna_features.py)
              -> GestureStream.update(feats) (this file)
              -> "ROW_1" / "ROW_2" / "ROW_3" / "SELECT" event, or None

Calibration (do this once at startup, ~3 s): the user sits in their
normal posture looking at the screen while you collect compute_features
dicts and pass them to calibrate(). Their median inter-eye / face width
/ face height become the baseline, and every later frame's scale is
expressed as a ratio to it — exactly the conversion add_scale_ratios.py
applied to the training data (inter_eye_ratio, face_width_ratio,
face_height_ratio, face_area_ratio; the absolute pixel columns are
dropped, because the saved model was trained without them).

Firing rules (starting values, tune on the real webcam):
  * probabilities are averaged over the last `hold_seconds` (0.45 s) —
    a gesture must be SUSTAINED, single-frame noise cannot fire;
  * an event fires when the top non-NEUTRAL class's smoothed
    probability reaches its threshold — `prob_threshold` (0.70) by
    default, with per-class overrides in `class_thresholds` for
    ROW_3 (0.45) and SELECT (0.38): transient, low-count classes whose
    smoothed vote share peaks lower even when argmax is right
    (Nov 16 live test);
  * SELECT has one additional, guarded path (Nov 30): if SELECT
    clears its threshold, beats every row class, and trails NEUTRAL
    by at most `select_neutral_margin` (0.15), it fires without
    winning argmax — live, a real lean repeatedly crossed 0.38 while
    NEUTRAL stayed on top, a case no threshold can fix (NEUTRAL is
    ~79% of training rows and the training leans were >= 80 mm, so
    subtler live leans split the vote). The sustain, lockout and
    recovery gates apply unchanged;
  * after firing, the stream LOCKS: nothing fires again until
    `lockout_seconds` (1.0 s) have passed AND the smoothed prediction
    is NEUTRAL again (return-to-neutral rearm) — a held lean is one
    SELECT, not five;
  * tracking loss: if update() sees a gap longer than
    `loss_gap_seconds` (0.5 s) since the previous frame, the face was
    gone — the smoothing buffer and the lockout are wiped and the
    stream enters recovery: nothing fires until the smoothed
    prediction has been NEUTRAL (>= 0.5) for
    `recovery_neutral_seconds` (0.3 s) of fresh frames. Pre-loss
    probabilities must never mix into post-loss decisions, and a
    lockout earned before an absence must not govern the return —
    above all for SELECT, which types a letter into another app.

Usage sketch (mirrors demo_landmarks.py's loop):
    stream = GestureStream("facekeys_rf_startup3.joblib")
    # ... collect ~90 neutral frames' feature dicts into calib ...
    stream.calibrate(calib)
    # per frame:
    feats = compute_features(landmarks, frame_w, frame_h)
    event = stream.update(feats)          # timestamp optional
    if event: keyboard.handle(event)      # your scanning UI
    probs = stream.last_smoothed          # for a confidence readout

Requires the facekeys_rf_startup3.joblib produced by training on the
features_startup3 data (58 features) — the deployable startup-
calibrated model. (features_ratio was the oracle upper bound, kept
for the report, not for live use.) An absolute-feature model (57
features) will fail the feature check loudly rather than predict
garbage — retrain with --features-dir features_startup3 if you see
that.
"""

# Fixed-length history of recent predictions.
from collections import deque

# Loading the saved model, and numerics.
import joblib
import numpy as np

# Absolute face-size features and the names of their ratio versions.
SCALE_COLS = ["inter_eye_px", "face_width_px", "face_height_px"]
RATIO_OF = {"inter_eye_px": "inter_eye_ratio",
            "face_width_px": "face_width_ratio",
            "face_height_px": "face_height_ratio"}
# The five gesture classes.
CLASSES = ["NEUTRAL", "ROW_1", "ROW_2", "ROW_3", "SELECT"]


# Turns per-frame model predictions into one event per intentional gesture.
class GestureStream:
    def __init__(self, model_path, hold_seconds=0.45, prob_threshold=0.70,
                 lockout_seconds=1.0, class_thresholds=None,
                 loss_gap_seconds=0.5, recovery_neutral_seconds=0.3,
                 select_neutral_margin=0.15):
        # Load the saved model bundle: the forest and its feature column order.
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.feature_cols = list(bundle["feature_cols"])
        self.classes = list(self.model.classes_)
        # Refuse an old model that was trained on absolute pixel sizes.
        if "inter_eye_ratio" not in self.feature_cols:
            raise ValueError(
                "This model was not trained on ratio features "
                f"({len(self.feature_cols)} features). Retrain with: "
                "python train_facekeys.py --features-dir features_startup3")
        # How long a gesture must be held (s) and the default confidence needed to fire.
        self.hold_seconds = hold_seconds
        self.prob_threshold = prob_threshold
        # Per-class fire thresholds (Nov 16 live test): ROW_3 and SELECT
        # are transient gestures trained on far fewer rows (229 / 423 vs
        # 6,189 NEUTRAL), so their smoothed vote share peaks near 0.50
        # even when argmax is correct — a single 0.70 gate blocked every
        # true fire while ROW_1/ROW_2 (holdable poses, more data) crossed
        # it easily. ROW_3 gets the lowest bar: a false ROW_3 only moves
        # the highlight. SELECT stays higher: a false SELECT types a
        # letter, the costly error. Classes not listed use prob_threshold.
        self.class_thresholds = {"ROW_3": 0.45, "SELECT": 0.38}
        # Nov 30 live tuning: SELECT was 0.50, but in the app her real
        # leans peak at 0.45-0.46 smoothed — close, never firing —
        # while her rest state reads ~0.08. First lowered to 0.42,
        # which fired but only ~0.03 under her peaks, so firing was
        # intermittent (any shallower or shorter lean fell short);
        # 0.38 restores a working margin while the false-fire gap to
        # her ~0.08 rest state stays wide. The 0.36 s span gate, the
        # lockout/rearm, and the tracking-loss recovery gate are
        # unchanged. (0.50 did fire on Nov 16 in facekeys_live.py
        # after she calibrated sitting farther back — calibration
        # distance is the other lever on the same ratio signal.)
        if class_thresholds:
            self.class_thresholds.update(class_thresholds)
        self.lockout_seconds = lockout_seconds
        self.loss_gap_seconds = loss_gap_seconds
        self.recovery_neutral_seconds = recovery_neutral_seconds
        # SELECT-vs-NEUTRAL competitive margin (Nov 30, see the firing
        # rules in update()): how far SELECT's smoothed probability may
        # trail NEUTRAL's and still fire, provided it clears its own
        # threshold and beats every row class.
        self.select_neutral_margin = select_neutral_margin
        self.baseline = None            # set by calibrate()
        self._buffer = deque()          # (timestamp, prob vector)
        self._locked_since = None       # timestamp of last fired event
        self.last_smoothed = None       # {class: prob} for UI readouts
        self._t = 0.0                   # internal clock if none supplied
        self._last_update_ts = None     # timestamp of previous update()
        self._recovering = False        # True after a tracking loss
        self._recovery_neutral_since = None
        # Public, human-readable stream state, refreshed every update():
        # "ARMED" (ready to fire), "LOCKOUT" (inside the post-fire
        # lockout_seconds), "REARM" (lockout time served, waiting for
        # NEUTRAL >= 0.5), "RECOVERING" (post-tracking-loss gate).
        self.state = "ARMED"

    # ---------------------------------------------------------- calibration
    def calibrate(self, feature_dicts):
        """feature_dicts: compute_features() outputs captured while the
        user sits neutral. Sets the scale baseline; returns it."""
        if len(feature_dicts) < 10:
            raise ValueError("Calibration needs at least 10 neutral frames.")
        self.baseline = {c: float(np.median([f[c] for f in feature_dicts]))
                         for c in SCALE_COLS}
        # Same safeguard add_scale_ratios.py applies to its baselines:
        # every later frame divides by these medians, so a zero / NaN /
        # negative baseline would silently corrupt every ratio feature.
        # Fail loudly at calibration time instead.
        for name, value in self.baseline.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    f"Invalid calibration baseline: {name} = {value}")
        self._buffer.clear()
        self._locked_since = None
        # Calibration is a supervised fresh start — the user is present
        # and neutral by construction — so no recovery period, and the
        # loss clock restarts from the first post-calibration frame.
        self._recovering = False
        self._recovery_neutral_since = None
        self._last_update_ts = None
        self.state = "ARMED"
        return self.baseline

    def reset_prediction_state(self):
        """Forget everything the temporal layer was carrying — smoothing
        buffer, lockout, last readout — and enter recovery: no event
        fires until fresh frames have read steadily NEUTRAL (see
        update()). Called automatically when a tracking loss is
        detected; also safe to call on recalibration."""
        self._buffer.clear()
        self._locked_since = None
        self.last_smoothed = None
        self._recovering = True
        self._recovery_neutral_since = None
        self.state = "RECOVERING"

    def register_external_event(self, timestamp):
        """An event fired from outside the model (e.g. mouth-open SELECT,
        see mouth_select.py): enter the same post-fire lockout and
        re-arm cycle, so the two select paths share one lockout and a
        lean right after a mouth-open cannot type a second letter."""
        self._locked_since = timestamp
        self.state = "LOCKOUT"

    @property
    def recovering(self):
        """True while the post-loss recovery gate is closed — no events
        fire until fresh frames have read steadily NEUTRAL."""
        return self._recovering

    # ---------------------------------------------------------- per frame
    # Build the model's input row: raw features plus ratios to the calibration baseline.
    def _model_row(self, feats):
        row = dict(feats)
        for c in SCALE_COLS:
            row[RATIO_OF[c]] = feats[c] / self.baseline[c]
        row["face_area_ratio"] = (
            (feats["face_width_px"] * feats["face_height_px"])
            / (self.baseline["face_width_px"] * self.baseline["face_height_px"]))
        # Fail clearly if any feature the model needs is missing.
        missing = [c for c in self.feature_cols if c not in row]
        if missing:
            raise KeyError(f"Feature dict is missing model features: {missing}")
        return np.array([[row[c] for c in self.feature_cols]], dtype=float)

    def update(self, feats, timestamp=None):
        """Feed one frame's compute_features() dict. Returns an event
        label ('ROW_1'...'SELECT') at the moment a gesture fires, else
        None."""
        # calibrate() must run before any prediction.
        if self.baseline is None:
            raise RuntimeError("Call calibrate() with neutral frames first.")
        # No timestamp given: advance an internal clock by one 30 fps frame.
        if timestamp is None:
            self._t += 1.0 / 30.0       # assume ~30 fps webcam
            timestamp = self._t
        if (self._last_update_ts is not None
                and timestamp - self._last_update_ts > self.loss_gap_seconds):
            # The face was gone for a significant stretch. Whatever the
            # buffer and lockout were carrying describes a user who may
            # no longer be in that pose — wipe both and make the stream
            # re-earn the right to fire through the recovery gate below.
            self.reset_prediction_state()
        self._last_update_ts = timestamp
        # Class probabilities for this frame.
        probs = self.model.predict_proba(self._model_row(feats))[0]
        # Keep only the last hold_seconds of predictions.
        self._buffer.append((timestamp, probs))
        while self._buffer and self._buffer[0][0] < timestamp - self.hold_seconds:
            self._buffer.popleft()
        # Average them to smooth out single-frame noise.
        smoothed = np.mean([p for _, p in self._buffer], axis=0)
        self.last_smoothed = {c: float(smoothed[self.classes.index(c)])
                              for c in self.classes}
        # Most likely class, its probability, and how much time the buffer covers.
        top = self.classes[int(np.argmax(smoothed))]
        top_p = float(np.max(smoothed))
        span = timestamp - self._buffer[0][0] if self._buffer else 0.0

        if self._recovering:
            # No events — above all no SELECT — until the face has been
            # back and steadily NEUTRAL for the recovery window, on
            # fresh frames only (the buffer was wiped at the loss).
            if top == "NEUTRAL" and top_p >= 0.5:
                if self._recovery_neutral_since is None:
                    self._recovery_neutral_since = timestamp
                elif (timestamp - self._recovery_neutral_since
                        >= self.recovery_neutral_seconds):
                    self._recovering = False
                    self._recovery_neutral_since = None
            else:
                self._recovery_neutral_since = None
            self.state = "RECOVERING" if self._recovering else "ARMED"
            return None

        # After a fire: wait out the lockout, then wait for a return to neutral.
        if self._locked_since is not None:
            locked_long_enough = timestamp - self._locked_since >= self.lockout_seconds
            back_to_neutral = self.last_smoothed.get("NEUTRAL", 0.0) >= 0.5
            if locked_long_enough and back_to_neutral:
                self._locked_since = None
                self._buffer.clear()
                self.state = "ARMED"
            elif not locked_long_enough:
                self.state = "LOCKOUT"   # the 1 s timer is the gate
            else:
                self.state = "REARM"     # timer served; neutral is the gate
            return None

        # Ready: fire if the top class is a gesture, confident enough, and held long enough.
        self.state = "ARMED"
        threshold = self.class_thresholds.get(top, self.prob_threshold)
        if (top != "NEUTRAL" and top_p >= threshold
                and span >= 0.8 * self.hold_seconds):
            self._locked_since = timestamp
            self.state = "LOCKOUT"
            return top

        # SELECT competitive rule (Nov 30): on the real user, a genuine
        # lean can push SELECT's smoothed probability past its threshold
        # while NEUTRAL still edges it out — so the argmax rule above
        # never fires, at ANY threshold. Two structural reasons: NEUTRAL
        # is ~79% of the training rows, so the forest's vote leans
        # NEUTRAL on ambiguous frames; and the model's SELECT examples
        # were leans of >= 80 mm (scale ratio ~1.10-1.15), while a
        # comfortable live lean is subtler and lands partway there.
        # SELECT's evidence is a magnitude (how far the ratios moved),
        # not a direction, so it is the one class allowed to fire
        # without winning argmax outright — under all of these guards:
        #   * SELECT clears its own per-class threshold (the floor);
        #   * SELECT trails NEUTRAL by at most select_neutral_margin;
        #   * SELECT beats every row class (a nod/tilt is never
        #     reinterpreted as a lean);
        #   * the same sustain (span), lockout and recovery gates.
        # Rest state (NEUTRAL ~0.69, SELECT ~0.08) fails the floor by a
        # wide margin, so the false-fire profile is unchanged there.
        sel_p = self.last_smoothed.get("SELECT", 0.0)
        neu_p = self.last_smoothed.get("NEUTRAL", 0.0)
        row_max = max(self.last_smoothed.get(c, 0.0)
                      for c in ("ROW_1", "ROW_2", "ROW_3"))
        if (sel_p >= self.class_thresholds.get("SELECT", self.prob_threshold)
                and sel_p >= neu_p - self.select_neutral_margin
                and sel_p >= row_max
                and span >= 0.8 * self.hold_seconds):
            self._locked_since = timestamp
            self.state = "LOCKOUT"
            return "SELECT"
        return None
