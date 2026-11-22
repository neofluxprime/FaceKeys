"""
facekeys_live.py — FaceKeys: the full live pipeline in one runnable file.

    webcam -> MediaPipe Face Landmarker (same setup as demo_landmarks.py
              and build_upna_features.py)
           -> compute_features()          (imported from build_upna_features)
           -> GestureStream               (live_predictor.py: calibration,
              ratio conversion, probability smoothing, fire-once logic)
           -> on_event(label)             (the integration point — see below)

Run it standalone first: it opens the webcam, asks for ~3 s of neutral
sitting (the startup calibration validated on Nov 4 2026 — label-free,
matching how the deployable model was trained), then prints every fired
gesture to the console and flashes it on the video window. When the
gestures feel right on your webcam, connect the keyboard:

    =======================  INTEGRATION POINT  =======================
    on_event(label) is called exactly once per intentional gesture,
    with label in {"ROW_1", "ROW_2", "ROW_3", "SELECT"}. The Tkinter
    scanning UI should be driven from there (jump to row / confirm
    selection). Nothing else in this file needs to change.
    ===================================================================

Keys:  q = quit,  c = recalibrate (new user / moved chair / new laptop).

Before running, build the deployable model (train and live MUST use the
same calibration procedure — startup ratios, not oracle ratios):
    python add_scale_ratios.py --mode startup
    python train_facekeys.py --features-dir features_startup3 \
        --report-out training_report_startup3.txt
(Keep the oracle model/report under renamed files first if you want
them preserved: facekeys_rf_oracle.joblib, training_report_oracle.txt.)

Usage:  python facekeys_live.py [--model facekeys_rf_startup3.joblib]
                                [--camera 0] [--calib-seconds 3]
Run from the FaceKeys folder (expects models/face_landmarker.task,
build_upna_features.py and live_predictor.py alongside).
"""

import argparse
import time
from pathlib import Path

import cv2

from build_upna_features import compute_features
from live_predictor import GestureStream

MODEL_PATH = "models/face_landmarker.task"


def on_event(label: str) -> None:
    """Called exactly once per fired gesture. INTEGRATION POINT:
    the scanning keyboard UI hooks in here."""
    print(f"  >>> GESTURE: {label}")


def draw_overlay(frame, lines, highlight=False):
    y = 28
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65 if i == 0 else 0.55,
                    (0, 255, 255) if highlight and i == 0 else (255, 255, 255),
                    2 if highlight and i == 0 else 1, cv2.LINE_AA)
        y += 26
    return frame


def main() -> None:
    ap = argparse.ArgumentParser(description="FaceKeys live gesture pipeline.")
    ap.add_argument("--model", type=Path, default=Path("facekeys_rf_startup3.joblib"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--calib-seconds", type=float, default=3.0)
    args = ap.parse_args()

    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    stream = GestureStream(str(args.model))  # fails loudly on a non-ratio model
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    print("FaceKeys live. Phase 1: sit neutral, look at the screen — "
          f"calibrating for ~{args.calib_seconds:.0f} s once your face is seen.")
    print("Phase 2: tilt left / tilt right / nod down / lean in.  q = quit, c = recalibrate.")

    calib_feats = []
    calib_start = None
    calibrated = False
    last_event, last_event_t = None, 0.0
    last_ts_ms = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(time.monotonic() * 1000)
            if ts_ms <= last_ts_ms:      # VIDEO mode needs strictly increasing
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms
            result = detector.detect_for_video(mp_image, ts_ms)

            if not result.face_landmarks:
                draw_overlay(frame, ["No face detected"])
                cv2.imshow("FaceKeys live", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            feats = compute_features(result.face_landmarks[0], w, h)
            now = time.monotonic()

            if not calibrated:
                if calib_start is None:
                    calib_start = now
                calib_feats.append(feats)
                remaining = max(0.0, args.calib_seconds - (now - calib_start))
                draw_overlay(frame, [
                    f"CALIBRATING — sit neutral, look at the screen… {remaining:.1f} s",
                    f"({len(calib_feats)} frames captured)"])
                if remaining <= 0 and len(calib_feats) >= 30:
                    baseline = stream.calibrate(calib_feats)
                    calibrated = True
                    print(f"Calibrated. Baselines (px): "
                          f"inter-eye {baseline['inter_eye_px']:.0f}, "
                          f"face w {baseline['face_width_px']:.0f}, "
                          f"face h {baseline['face_height_px']:.0f}")
                    print("Live — make a gesture.")
            else:
                event = stream.update(feats, timestamp=now)
                if event:
                    last_event, last_event_t = event, now
                    on_event(event)
                probs = stream.last_smoothed or {}
                top = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
                lines = ["LIVE — tilt L/R, nod down, lean in  (c = recalibrate, q = quit)",
                         "  ".join(f"{k} {v:.2f}" for k, v in top)]
                if last_event and now - last_event_t < 1.2:
                    lines.insert(0, f">>> {last_event}")
                draw_overlay(frame, lines,
                             highlight=bool(last_event and now - last_event_t < 1.2))

            cv2.imshow("FaceKeys live", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                calibrated, calib_feats, calib_start = False, [], None
                print("Recalibrating — sit neutral.")
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
