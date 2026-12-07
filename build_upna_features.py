"""
build_upna_features.py — FaceKeys: build a labelled feature CSV from UPNA.

For one UPNA user, this script:
  1. Walks that user's 12 videos.
  2. Samples every Nth frame and runs MediaPipe Face Landmarker on it
     (same Tasks-API / VIDEO-mode setup as demo_landmarks.py, adapted for
     offline files: timestamps come from the frame index, not the clock,
     and keep increasing across videos, as VIDEO mode requires).
  3. Computes a compact feature vector from the landmarks.
  4. Labels the frame from the UPNA ground truth using the binning rules
     below — signs verified visually on User_01 on 2026-11-04:
       Roll + = tilt to the subject's left,  Roll - = tilt to subject's right
       Pitch + = nod down,                   Pitch - = look up
       Tz is distance from the camera in mm: a DROP in Tz = leaning in.
  5. Writes features_userXX.csv with one row per kept frame, and prints
     per-class counts plus MediaPipe's face-detection failure rate.

Frames whose ground truth matches no clean rule are DISCARDED (not in the
CSV). That is deliberate: transition/mixed frames would teach the model
noise. The printed counts show how many were discarded and why that is OK.

Binning rules (starting values — tune later on validation subjects, then
freeze and report them):
  NEUTRAL : |Roll| < 7 and |Pitch| < 7 and |Yaw| < 7 and dTz > -40
  ROW_1   : Roll >= +15 (tilt left),  |Pitch| <= 15, |Yaw| <= 15
  ROW_2   : Roll <= -15 (tilt right), |Pitch| <= 15, |Yaw| <= 15
  ROW_3   : Pitch >= +12 (nod down),  |Roll| <= 15, |Yaw| <= 15
            (12 deg, frozen Nov 4 2026 — see PITCH_ENTER below; known
            dataset limitation: User_02's pitch sequence peaks at
            +7.8 deg nod-down vs -19.2 deg look-up, so User_02 has no
            ROW_3 frames at any defensible threshold)
  SELECT  : dTz <= -80 (leaned in),   |Roll| <= 10, |Pitch| <= 10
  where dTz = Tz - (the video's POSTURE baseline: median Tz over its
  low-rotation frames, all |angles| < 7 deg; first-30-frames median as
  fallback). SELECT uses a RELATIVE drop because absolute Tz differs
  between videos and users (User_01 starts at 723-763 mm).

  The ROW rules deliberately have NO Tz condition (changed Nov 4 after the
  first full-dataset count): rotating the head pivots it on the neck, so
  Tz moves WITH the gesture — a nod down drops Tz by well over 50 mm.
  An earlier version required dTz > -50 for rows and it discarded almost
  every real nod (ROW_3 came out at 29 frames in 36,000). Rows are decided
  by rotations alone; SELECT keeps rotations <= 10 deg, so the classes
  cannot overlap.

Usage:
  python build_upna_features.py                    # User_01, every 5th frame
  python build_upna_features.py --user 2 --sample-every 5
Run it from the FaceKeys folder (it expects models/face_landmarker.task,
same relative path as demo_landmarks.py).

Requires: opencv, mediapipe, numpy.
"""

# Standard library: flags, CSV writing, maths, counting, paths.
import argparse
import csv
import math
from collections import Counter
from pathlib import Path

# OpenCV reads the videos; NumPy handles the numbers.
import cv2
import numpy as np

# ------------------------------------------------------------------ config

# Where the UPNA dataset is expected by default.
DEFAULT_DATA_DIR = (
    Path.home() / "Downloads" / "CV Proj" / "Datasets" / "Head_Pose_Database_UPNA"
)
# MediaPipe face-landmark model file.
MODEL_PATH = "models/face_landmarker.task"  # same relative path as demo_landmarks.py

# Labelling thresholds (must match analyze_upna_labels.py):
NEUTRAL_BAND = 7.0        # degrees
ENTER_ANGLE = 15.0        # degrees, Roll command threshold
PITCH_ENTER = 12.0        # degrees, Pitch (nod) threshold — FROZEN Nov 4, 2026:
                          # UPNA nods are brief (only 456 frames >= +15 deg in the
                          # whole dataset); 12 deg gives 694 ROW_3 frames and keeps
                          # a 5 deg discard moat above the 7 deg neutral band.
CROSS_MAX = 15.0          # degrees, other rotations must stay below this
SELECT_TZ_DROP = -80.0    # mm, Tz drop vs the video baseline that means "leaned in"
SELECT_ROT_MAX = 10.0     # degrees, rotations must be small for SELECT
NEUTRAL_TZ_DROP = -40.0   # mm, NEUTRAL tolerates at most this much lean
BASELINE_FRAMES = 30      # first frames of each video define its Tz baseline

# Landmark indices used for named features (MediaPipe Face Landmarker, 478 pts)
# Named landmarks: index of each point in MediaPipe's 478-point face mesh.
LM = {
    "eye_left_outer": 33,    # the same two landmarks demo_head_tilt.py uses
    "eye_right_outer": 263,
    "eye_left_inner": 133,
    "eye_right_inner": 362,
    "nose_tip": 1,
    "forehead": 10,
    "chin": 152,
    "mouth_left": 61,
    "mouth_right": 291,
    "lip_upper": 13,
    "lip_lower": 14,
    "face_left": 234,        # cheek/face outline points (image-space sides)
    "face_right": 454,
}

# Extra points stored as nose-relative, inter-eye-normalised coordinates
# Landmark indices whose coordinates become individual features.
SUBSET = [33, 263, 133, 362, 1, 6, 10, 152, 61, 291, 234, 454, 13, 14, 70, 300]


# ------------------------------------------------------------------ labels

def label_for_frame(roll: float, yaw: float, pitch: float, d_tz: float):
    """Return the FaceKeys class for one frame, or None to discard it."""
    # Lean in: moved forward enough while staying mostly upright.
    if d_tz <= SELECT_TZ_DROP and abs(roll) <= SELECT_ROT_MAX and abs(pitch) <= SELECT_ROT_MAX:
        return "SELECT"
    # Tilt left (positive roll): ROW_1.
    if roll >= ENTER_ANGLE and abs(pitch) <= CROSS_MAX and abs(yaw) <= CROSS_MAX:
        return "ROW_1"
    # Tilt right (negative roll): ROW_2.
    if roll <= -ENTER_ANGLE and abs(pitch) <= CROSS_MAX and abs(yaw) <= CROSS_MAX:
        return "ROW_2"
    # Nod down (positive pitch): ROW_3.
    if pitch >= PITCH_ENTER and abs(roll) <= CROSS_MAX and abs(yaw) <= CROSS_MAX:
        return "ROW_3"
    # Still and upright: NEUTRAL.
    if abs(roll) < NEUTRAL_BAND and abs(pitch) < NEUTRAL_BAND and abs(yaw) < NEUTRAL_BAND \
            and d_tz > NEUTRAL_TZ_DROP:
        return "NEUTRAL"
    # Anything else is ambiguous and gets discarded.
    return None


# ------------------------------------------------------------------ features

# One landmark as an (x, y, z) array in normalised image coordinates.
def _pt(landmarks, idx):
    lm = landmarks[idx]
    return np.array([lm.x, lm.y, lm.z], dtype=float)


# Straight-line distance between two landmarks (normalised coordinates).
def _dist(landmarks, a, b):
    return float(np.linalg.norm(_pt(landmarks, a) - _pt(landmarks, b)))


def compute_features(landmarks, width: int, height: int) -> dict:
    """Feature vector from one frame's landmarks (normalised coords).

    Two families, deliberately:
      * normalised geometry (position/scale removed) for tilt/nod shape
      * UN-normalised pixel scale features — lean-forward lives in these;
        if you normalise scale away, SELECT becomes unlearnable.
    """
    # Helper: one landmark's position in pixels.
    px = lambda idx: np.array([landmarks[idx].x * width, landmarks[idx].y * height])

    # Face size in pixels: eye distance, face width and face height (these grow when you lean in).
    eye_l, eye_r = px(LM["eye_left_outer"]), px(LM["eye_right_outer"])
    inter_eye_px = float(np.linalg.norm(eye_r - eye_l))
    face_w_px = float(np.linalg.norm(px(LM["face_right"]) - px(LM["face_left"])))
    face_h_px = float(np.linalg.norm(px(LM["chin"]) - px(LM["forehead"])))
    # Angle of the line between the eyes: the head's tilt (roll).
    roll_eye_deg = math.degrees(math.atan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0]))

    # Nose, face centre, and eye distance, used to normalise the shape features.
    nose = _pt(landmarks, LM["nose_tip"])
    mid_face = (_pt(landmarks, LM["face_left"]) + _pt(landmarks, LM["face_right"])) / 2
    inter_eye_norm = _dist(landmarks, LM["eye_left_outer"], LM["eye_right_outer"]) or 1e-9

    # Assemble the named features.
    feats = {
        # --- scale / lean features (keep un-normalised, in pixels) ---
        "inter_eye_px": inter_eye_px,
        "face_width_px": face_w_px,
        "face_height_px": face_h_px,
        # --- geometric summaries (normalised) ---
        "roll_eye_deg": roll_eye_deg,
        "nose_offset_x": float((nose[0] - mid_face[0]) * width / (face_w_px or 1e-9)),
        "nose_offset_y": float((nose[1] - mid_face[1]) * height / (face_h_px or 1e-9)),
        "mouth_width_ratio": _dist(landmarks, LM["mouth_left"], LM["mouth_right"]) / inter_eye_norm,
        "mouth_open_ratio": _dist(landmarks, LM["lip_upper"], LM["lip_lower"]) / inter_eye_norm,
        "face_aspect": face_w_px / (face_h_px or 1e-9),
    }
    # --- subset of landmarks, nose-relative and inter-eye normalised ---
    # Add each subset landmark's position relative to the nose, scaled by eye distance.
    for idx in SUBSET:
        p = _pt(landmarks, idx)
        feats[f"lm{idx}_x"] = float((p[0] - nose[0]) / inter_eye_norm)
        feats[f"lm{idx}_y"] = float((p[1] - nose[1]) / inter_eye_norm)
        feats[f"lm{idx}_z"] = float(p[2] / inter_eye_norm)
    return feats


# ------------------------------------------------------------------ main

def main() -> None:
    # Parse command-line options.
    ap = argparse.ArgumentParser(description="Build a labelled feature CSV from UPNA.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--user", type=int, default=1)
    ap.add_argument("--sample-every", type=int, default=3,
                    help="Process every Nth frame (3 -> 100 frames per video; "
                         "the thinner classes, ROW_3 especially, need the density)")
    ap.add_argument("--output", type=Path, default=None,
                    help="Default: features_userXX.csv in the current folder")
    args = ap.parse_args()

    # Locate this user's folder and choose the output file name.
    user_dir = args.data_dir / f"User_{args.user:02d}"
    if not user_dir.is_dir():
        raise SystemExit(f"User folder not found: {user_dir}")
    out_path = args.output or Path(f"features_user{args.user:02d}.csv")

    # MediaPipe setup — same as demo_landmarks.py, plus a frame-based clock.
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    # Configure the face-landmark detector for video frames, one face.
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    # Show which version of the labelling rules is running.
    print("Label rules: v4 FROZEN (Nov 4, 2026) — roll 15 deg, pitch 12 deg, "
          "SELECT 80 mm vs posture baseline")
    # Output rows, per-class counts, and processing counters.
    rows = []
    class_counts = Counter()
    sampled = labelled = detected = discarded = 0
    timestamp_ms = 0  # VIDEO mode: must strictly increase, across all videos

    # Process each of the user's 12 videos.
    for video_no in range(1, 13):
        stem = f"user_{args.user:02d}_video_{video_no:02d}"
        video_path = user_dir / f"{stem}.mp4"
        gt_path = user_dir / f"{stem}_groundtruth3D.txt"
        if not video_path.exists() or not gt_path.exists():
            # Skip videos whose files are missing.
            print(f"  video {video_no:02d}: missing files, skipped")
            continue

        # Load the per-frame head-pose ground truth.
        gt = np.loadtxt(gt_path)
        # Posture baseline: median Tz over the video's low-rotation frames
        # (the person's distance whenever they sit neutrally). Fallback:
        # median Tz of the first BASELINE_FRAMES frames.
        neutral_mask = (np.abs(gt[:, 3]) < 7) & (np.abs(gt[:, 4]) < 7) & (np.abs(gt[:, 5]) < 7)
        if neutral_mask.any():
            tz_baseline = float(np.median(gt[neutral_mask, 2]))
        else:
            tz_baseline = float(np.median(gt[:BASELINE_FRAMES, 2]))

        # Open the video and read its frame rate (assume 30 if unknown).
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx = 0
        v_sampled = v_labelled = v_detected = 0
        # Read every frame; only every Nth one is processed.
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Process sampled frames that have ground truth.
            if frame_idx % args.sample_every == 0 and frame_idx < gt.shape[0]:
                v_sampled += 1
                # Ground-truth pose for this frame, and its distance change from the baseline.
                tx, ty, tz, roll, yaw, pitch = (float(v) for v in gt[frame_idx])
                d_tz = tz - tz_baseline
                # Decide this frame's label from the ground truth.
                label = label_for_frame(roll, yaw, pitch, d_tz)

                if label is None:
                    # Ambiguous frame: never sent to MediaPipe at all.
                    # (Saves ~36% of the processing — the discard share
                    # measured by analyze_upna_labels.py.)
                    discarded += 1
                    frame_idx += 1
                    continue
                v_labelled += 1

                # Convert to RGB and wrap the frame for MediaPipe.
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                # Frame-based timestamp (demo_landmarks.py uses the wall clock
                # because it is live; offline we use the video's own timeline)
                timestamp_ms += int(1000 / fps)
                result = detector.detect_for_video(mp_image, timestamp_ms)

                # Face found: compute features and save a row with labels and ground truth.
                if result.face_landmarks:
                    v_detected += 1
                    h, w = frame.shape[:2]
                    feats = compute_features(result.face_landmarks[0], w, h)
                    rows.append({
                        "user": args.user, "video": video_no, "frame": frame_idx,
                        "Tx": tx, "Ty": ty, "Tz": tz, "dTz": d_tz,
                        "Roll": roll, "Yaw": yaw, "Pitch": pitch,
                        "label": label, **feats,
                    })
                    class_counts[label] += 1
                # if no face detected on a labelled frame, it is lost data —
                # the summary's detection % is exactly this failure rate
            frame_idx += 1
        cap.release()
        # Add this video's counters to the totals and print a summary line.
        sampled += v_sampled
        labelled += v_labelled
        detected += v_detected
        print(f"  video {video_no:02d}: sampled {v_sampled}, labelled {v_labelled}, "
              f"face found {v_detected}, Tz baseline {tz_baseline:.0f} mm")

    # Release the face detector.
    detector.close()

    # Stop if nothing was produced (usually a wrong path).
    if not rows:
        raise SystemExit("No labelled rows produced — check the data path and model path.")

    # Write all rows to the CSV file.
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Print per-class counts and processing statistics.
    print(f"\nWrote {len(rows)} rows -> {out_path}")
    print("Per-class counts:")
    for cls in ["NEUTRAL", "ROW_1", "ROW_2", "ROW_3", "SELECT"]:
        print(f"  {cls:>8}: {class_counts.get(cls, 0)}")
    print(f"Sampled frames: {sampled}, labelled: {labelled}, "
          f"face detected on labelled frames: {detected} "
          f"({100.0 * detected / max(labelled, 1):.1f}%), "
          f"kept rows: {len(rows)}, discarded as ambiguous (never processed): {discarded}")
    print("Next step is training a Random Forest on this CSV with a by-video "
          "split — not yet, check the class counts first: every class needs "
          "a usable number of rows, and NEUTRAL will dominate.")


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    main()
