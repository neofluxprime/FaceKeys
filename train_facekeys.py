"""
train_facekeys.py — FaceKeys: train and honestly evaluate the gesture model.

Reads every features_userXX.csv produced by build_upna_features.py, trains a
Random Forest, and evaluates it the hard way: LEAVE-ONE-SUBJECT-OUT (LOSO).
For each of the 10 UPNA users, the model trains on the other 9 and is tested
on the held-out person it has never seen. That is the number that predicts
how FaceKeys will behave for a NEW live user (you, your teammate, a demo
volunteer) — a random train/test split mixes frames of the same person into
both sides and flatters the score, so it is printed only as a labelled
reference, never as the headline.

LEAKAGE RULE (important): the CSVs carry the UPNA ground-truth columns
(Tx, Ty, Tz, dTz, Roll, Yaw, Pitch) because build_upna_features.py stored
them for traceability. They are NOT used as features — the labels were
DERIVED from them, so training on them would be circular (and a live
webcam has no ground truth to feed the model anyway). Only MediaPipe
landmark features go in.

Class imbalance: NEUTRAL is ~75% of rows. The forest uses
class_weight="balanced_subsample" so the thin classes (ROW_3 especially)
still get heard. Per-class precision/recall/F1 and the confusion matrix
matter more than overall accuracy here — a model that always says NEUTRAL
would score ~75% accuracy and be useless.

Known data limitation (frozen rules v4, Nov 4 2026): User_02 has no ROW_3
frames (their pitch sequence peaks at +7.8 deg nod-down), so that fold has
no ROW_3 test cases. The aggregate confusion matrix handles this naturally.

Outputs (current folder):
  facekeys_rf.joblib   — final model trained on ALL users (for the live demo)
  training_report.txt  — everything printed, saved for your writeup

Usage:
  python train_facekeys.py                 # reads features_user*.csv here
  python train_facekeys.py --features-dir path/to/csvs
  python train_facekeys.py --features-dir features_startup3 \
      --calib-exclude-seconds 3            # match the diagnosis protocol:
                                           # the held-out user's calibration
                                           # window is not scored (see flag)
Requires: pandas, scikit-learn, joblib (all standard with the project stack).
"""

# Standard library: command-line flags, file globbing, paths.
import argparse
import glob
from pathlib import Path

# Model saving, numerics, and tables.
import joblib
import numpy as np
import pandas as pd
# scikit-learn: the classifier, scoring metrics, and a random split helper.
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split

# The five gesture classes the model predicts.
CLASSES = ["NEUTRAL", "ROW_1", "ROW_2", "ROW_3", "SELECT"]
# Columns that are identifiers or ground truth, never fed to the model.
META_COLS = ["user", "video", "frame", "Tx", "Ty", "Tz", "dTz",
             "Roll", "Yaw", "Pitch", "label"]  # never features (see docstring)


# Build the Random Forest used everywhere in this script (same settings each time).
def make_model() -> RandomForestClassifier:
    # 300 trees; class weights rebalance the rare classes (ROW_3, SELECT); fixed seed for repeatability.
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )


# Load features, evaluate with leave-one-subject-out, then train and save the final model.
def main() -> None:
    # Parse command-line options.
    ap = argparse.ArgumentParser(description="Train the FaceKeys Random Forest (LOSO).")
    ap.add_argument("--features-dir", type=Path, default=Path("."))
    ap.add_argument("--model-out", type=Path, default=Path("facekeys_rf.joblib"))
    ap.add_argument("--report-out", type=Path, default=Path("training_report.txt"))
    ap.add_argument("--calib-exclude-seconds", type=float, default=0.0,
                    help="if >0, exclude each held-out user's first N seconds "
                         "(rows with frame <= N*30) from LOSO SCORING only — "
                         "training rows are unchanged. Use 3 with "
                         "features_startup3 so the scores are comparable to "
                         "diagnose_row3_calibration.py's START3s protocol, "
                         "which never scores the calibration window.")
    args = ap.parse_args()

    # Load every per-user feature file into one table.
    files = sorted(glob.glob(str(args.features_dir / "features_user*.csv")))
    if not files:
        raise SystemExit(f"No features_user*.csv found in {args.features_dir}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    # Every column that is not metadata is a model feature.
    feature_cols = [c for c in df.columns if c not in META_COLS]
    # X = feature matrix, y = labels, users = which person each row came from.
    X, y, users = df[feature_cols].to_numpy(), df["label"].to_numpy(), df["user"].to_numpy()
    # Excluding the calibration window needs frame numbers.
    if args.calib_exclude_seconds > 0 and "frame" not in df.columns:
        raise SystemExit("--calib-exclude-seconds needs a 'frame' column "
                         "in the feature CSVs")
    # Frame numbers (or zeros if absent) and the excluded-frame cutoff (~30 fps).
    frames = (df["frame"].to_numpy() if "frame" in df.columns
              else np.zeros(len(df)))
    frame_limit = args.calib_exclude_seconds * 30

    # Collect report lines; out() prints a line and also saves it for the report file.
    lines = []
    def out(s=""):
        print(s)
        lines.append(s)

    # Summarise the dataset: rows, features, class counts, users.
    out(f"Loaded {len(files)} CSVs, {len(df)} rows, {len(feature_cols)} features")
    out("Rows per class: " + ", ".join(f"{c}={int((y == c).sum())}" for c in CLASSES))
    out(f"Users present: {sorted(df['user'].unique())}")
    out("")

    # ------------------------------------------------ LOSO evaluation
    # Report header.
    out("=" * 68)
    out("LEAVE-ONE-SUBJECT-OUT (train on 9 users, test on the held-out user)")
    out("=" * 68)
    # Explain the calibration-window exclusion when it is on.
    if frame_limit > 0:
        out(f"Calibration-window exclusion ON: each held-out user's rows with "
            f"frame <= {frame_limit:g} (their first "
            f"{args.calib_exclude_seconds:g} s) are excluded from scoring, "
            "matching diagnose_row3_calibration.py — a real startup session "
            "never scores the frames its baseline came from. Training rows "
            "are unchanged.")
        out("")
    # Running confusion matrix summed over all held-out users.
    agg_cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    fold_scores = []
    # For each user: train on everyone else, test on that user.
    for u in sorted(df["user"].unique()):
        # Rows belonging to the held-out user.
        test = users == u
        # Rows actually scored (optionally skipping their first seconds).
        scored = test if frame_limit <= 0 else test & (frames > frame_limit)
        # Train on the other users only.
        model = make_model().fit(X[~test], y[~test])
        pred = model.predict(X[scored])
        # Accuracy and macro-F1 for this held-out user.
        acc = accuracy_score(y[scored], pred)
        mf1 = f1_score(y[scored], pred, labels=CLASSES, average="macro", zero_division=0)
        # Save the fold's scores and add its confusions to the total.
        fold_scores.append((u, acc, mf1, int(scored.sum())))
        agg_cm += confusion_matrix(y[scored], pred, labels=CLASSES)
        # Number of calibration-window rows that were skipped.
        excl = int(test.sum() - scored.sum())
        out(f"  held-out User_{u:02d}: {int(scored.sum()):>5} rows scored"
            + (f" ({excl} calibration-window rows excluded)" if excl else "")
            + f"   accuracy {acc:.3f}   macro-F1 {mf1:.3f}")

    # Average the per-user scores.
    mean_acc = np.mean([s[1] for s in fold_scores])
    mean_f1 = np.mean([s[2] for s in fold_scores])
    out(f"\n  LOSO mean accuracy {mean_acc:.3f}   mean macro-F1 {mean_f1:.3f}")
    # Print the aggregate confusion matrix.
    out("\nAggregate confusion matrix (rows = true, cols = predicted):")
    out("             " + "".join(f"{c:>9}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        out(f"  {c:>9}  " + "".join(f"{agg_cm[i, j]:>9}" for j in range(len(CLASSES))))
    # Per-class precision/recall/F1, rebuilt from the aggregate matrix.
    out("\nPer-class scores from the aggregate matrix:")
    out(classification_report(
        np.repeat(CLASSES, agg_cm.sum(axis=1)), np.concatenate(
            [np.repeat(CLASSES[j], agg_cm[i, j])
             for i in range(len(CLASSES)) for j in range(len(CLASSES))]),
        labels=CLASSES, zero_division=0, digits=3))

    # ------------------------------------------------ reference split (optimistic)
    # Random 80/20 split: same users in train and test, so this score is optimistic.
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42,
                                          stratify=y)
    ref = make_model().fit(Xtr, ytr)
    out("Reference only — random 80/20 split (same users on both sides, "
        f"OPTIMISTIC): accuracy {accuracy_score(yte, ref.predict(Xte)):.3f}")
    out("")

    # ------------------------------------------------ final model + importances
    # Train the final model on all users and save it with its feature list.
    final = make_model().fit(X, y)
    joblib.dump({"model": final, "feature_cols": feature_cols,
                 "classes": CLASSES}, args.model_out)
    out(f"Final model (trained on all users) saved -> {args.model_out}")
    # Rank features by how much the forest relied on them.
    importances = sorted(zip(feature_cols, final.feature_importances_),
                         key=lambda t: -t[1])
    out("\nTop 15 features by importance:")
    for name, imp in importances[:15]:
        out(f"  {name:>18}: {imp:.4f}")
    # Short guide to reading the report.
    out("\nHow to read this: LOSO macro-F1 is your headline number. Check the")
    out("confusion matrix for WHERE errors go — gestures confused with NEUTRAL")
    out("cost a retry; gestures confused with each other cost wrong rows;")
    out("anything predicted as SELECT when it wasn't is the expensive error.")

    # Write the report to disk.
    args.report_out.write_text("\n".join(lines) + "\n")
    print(f"\nReport saved -> {args.report_out}")


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    main()
