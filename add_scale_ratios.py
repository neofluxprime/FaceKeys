"""
add_scale_ratios.py — FaceKeys: make the lean (SELECT) signal learnable
across people by expressing face scale RELATIVE to each video's own
neutral baseline, instead of as absolute pixels.

Why this exists (first LOSO training run, Nov 4 2026):
  ROW_1 F1 0.991, ROW_2 F1 0.995, ROW_3 F1 0.806 — but SELECT F1 0.092.
  The SELECT label is relative by definition (Tz drop >= 80 mm vs the
  video's posture baseline), while the features feeding the model were
  absolute (inter_eye_px, face_width_px, face_height_px). Absolute face
  size varies more BETWEEN people (face size, habitual distance) than a
  lean changes it WITHIN a person, so no cross-user threshold exists:
  377 of 423 true SELECTs were called NEUTRAL and 444 NEUTRAL frames
  were called SELECT. User_10's fold collapsed entirely (accuracy
  0.245) — consistent with their absolute scale sitting outside the
  other nine users' range.

The fix mirrors what the live system does anyway: FaceKeys calibrates
to the user's neutral posture at startup. Here, each (user, video)
gets a baseline = the median scale over that video's NEUTRAL rows, and
the absolute columns are REPLACED by ratios:

  inter_eye_ratio   = inter_eye_px  / baseline_inter_eye_px
  face_width_ratio  = face_width_px / baseline_face_width_px
  face_height_ratio = face_height_px/ baseline_face_height_px
  face_area_ratio   = (w*h) / (baseline_w * baseline_h)

A lean of 80 mm from ~720 mm predicts a scale ratio of ~720/640 = 1.125,
the same number for every user. All other columns (geometry, normalised
landmark features, ground truth, labels) pass through unchanged.

Sanity output: median ratio of SELECT rows vs NEUTRAL rows per file —
expect ~1.10-1.15 vs ~1.00. If SELECT's median ratio is near 1.00, the
lean signal is not in the scale features at all and ratios won't save it.

Two baseline modes:
  oracle   (default) baseline = median scale over the video's
           GT-labelled NEUTRAL rows. Uses labels; an evaluation upper
           bound only (see diagnose_row3_calibration.py).
  startup  baseline = median scale over the video's first --seconds
           of frames BY FRAME INDEX, label-free — the same procedure
           the live system runs at startup. This is the mode to build
           the DEPLOYABLE model with, so training matches deployment.
           (Diagnosis, Nov 4 2026: 3 s label-free startup calibration
           matched oracle overall in LOSO — accuracy 0.957, macro-F1
           0.896 vs 0.887 — with SELECT F1 0.860 vs the oracle's 0.916.)

Usage:
  python add_scale_ratios.py                      # oracle  -> features_ratio/
  python add_scale_ratios.py --mode startup       # startup -> features_startup3/
  python add_scale_ratios.py --mode startup --seconds 3 --out-dir features_startup3
Then retrain into the new folder:
  python train_facekeys.py --features-dir features_startup3
"""

# Standard library: command-line flags, file globbing, paths.
import argparse
import glob
from pathlib import Path

# Numerical and table libraries.
import numpy as np
import pandas as pd

# Absolute face-size columns (pixels) that get turned into ratios.
SCALE_COLS = ["inter_eye_px", "face_width_px", "face_height_px"]
# Maps each absolute column to the name of its ratio column.
RATIO_OF = {"inter_eye_px": "inter_eye_ratio",
            "face_width_px": "face_width_ratio",
            "face_height_px": "face_height_ratio"}


# Replace absolute face-size columns with ratios to a per-video baseline.
def convert(df: pd.DataFrame, mode: str = "oracle", seconds: float = 3.0) -> pd.DataFrame:
    # Work on a copy so the caller's DataFrame is untouched.
    df = df.copy()
    # Create the empty ratio columns up front; they are filled per video below.
    for c in SCALE_COLS:
        df[RATIO_OF[c]] = np.nan
    df["face_area_ratio"] = np.nan
    # Startup mode uses the first `seconds` of video, assuming ~30 fps.
    frame_limit = seconds * 30  # frame index threshold for startup mode
    # Process each (user, video) separately: every video gets its own baseline.
    for (user_id, video_id), idx in df.groupby(["user", "video"]).groups.items():
        grp = df.loc[idx]
        # Startup mode: label-free baseline from the first few seconds of frames.
        if mode == "startup":
            base_rows = grp[grp["frame"] <= frame_limit]
            if len(base_rows) < 5:  # fallback: earliest 5 rows by frame
                base_rows = grp.sort_values("frame").head(5)
        # Oracle mode: baseline from the frames labelled NEUTRAL.
        else:  # oracle
            neutral = grp[grp["label"] == "NEUTRAL"]
            base_rows = neutral if len(neutral) >= 5 else grp
        # Baseline = median of each size column over the chosen rows.
        base = {c: float(base_rows[c].median()) for c in SCALE_COLS}
        # Refuse to divide by a zero, negative or NaN baseline.
        for c, v in base.items():
            if not np.isfinite(v) or v <= 0:
                raise SystemExit(
                    f"Invalid baseline for user {user_id}, video {video_id}: "
                    f"{c} median = {v} (must be positive and finite) — "
                    "check that video's scale columns before rerunning.")
        # Divide each size column by its baseline to get a ratio (~1.0 at rest).
        for c in SCALE_COLS:
            df.loc[idx, RATIO_OF[c]] = grp[c] / base[c]
        # Face area ratio = width x height relative to the baseline area.
        df.loc[idx, "face_area_ratio"] = (
            (grp["face_width_px"] * grp["face_height_px"])
            / (base["face_width_px"] * base["face_height_px"]))
    # Drop the absolute pixel columns so the model only sees the ratios.
    return df.drop(columns=SCALE_COLS)


# Command-line entry point: convert every features_user*.csv file.
def main() -> None:
    # Parse command-line options.
    ap = argparse.ArgumentParser(description="Add per-video scale-ratio features.")
    ap.add_argument("--features-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: features_ratio (oracle) or "
                         "features_startup<seconds> (startup)")
    ap.add_argument("--mode", choices=["oracle", "startup"], default="oracle")
    ap.add_argument("--seconds", type=float, default=3.0,
                    help="startup mode: baseline window length in seconds")
    args = ap.parse_args()
    # Pick a default output folder based on the baseline mode.
    if args.out_dir is None:
        args.out_dir = (Path("features_ratio") if args.mode == "oracle"
                        else Path(f"features_startup{args.seconds:g}"))
    # Tell the user which baseline mode is running.
    print(f"Baseline mode: {args.mode}"
          + (f" (first {args.seconds:g} s by frame index, label-free)"
             if args.mode == "startup" else " (GT-NEUTRAL medians)"))

    # Find all per-user feature files; stop if there are none.
    files = sorted(glob.glob(str(args.features_dir / "features_user*.csv")))
    if not files:
        raise SystemExit(f"No features_user*.csv found in {args.features_dir}")
    # Create the output folder if needed.
    args.out_dir.mkdir(exist_ok=True)

    # Convert each feature file in turn.
    for f in files:
        df = pd.read_csv(f)
        # Check the file has every column the conversion needs.
        required = SCALE_COLS + ["user", "video", "label"]
        if args.mode == "startup":
            required += ["frame"]  # startup baselines are chosen by frame index
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise SystemExit(f"{f}: missing columns {missing}")
        # Convert, then save under the same file name in the output folder.
        out = convert(df, mode=args.mode, seconds=args.seconds)
        dest = args.out_dir / Path(f).name
        if dest.exists():
            print(f"  note: {dest} already exists and will be overwritten "
                  "(generated file — the input CSVs are never modified)")
        out.to_csv(dest, index=False)
        # Sanity check: SELECT (lean) rows should have a higher ratio than NEUTRAL.
        med = out.groupby("label")["inter_eye_ratio"].median()
        n_med = med.get("NEUTRAL", float("nan"))
        s_med = med.get("SELECT", float("nan"))
        print(f"{Path(f).name}: {len(out)} rows -> {dest}   "
              f"median inter_eye_ratio  NEUTRAL {n_med:.3f}   SELECT {s_med:.3f}")
    # Remind the user what to expect and how to retrain.
    print("\nExpect SELECT median ratio ~1.10-1.15 vs NEUTRAL ~1.000.")
    print("Retrain with:  python train_facekeys.py --features-dir "
          f"{args.out_dir}")


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    main()
