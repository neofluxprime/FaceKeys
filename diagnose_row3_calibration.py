"""
diagnose_row3_calibration.py — FaceKeys: diagnose, don't guess.

Two open questions after the ratio retrain (Nov 4 2026), investigated
WITHOUT changing the model, the CSVs, or any saved report:

Q1  Did the ratio features cause the ROW_3 regression
    (NEUTRAL -> ROW_3 errors 44 with absolute features, 203 with ratios)?
    Method: identical LOSO harness, three feature sets —
      ABS          the original 57 (absolute scale included)
      RATIO        the current 58 (scale replaced by ratios)
      GEOMETRY     54: no scale information at all (ablation control)
    If GEOMETRY restores ROW_3 precision while SELECT collapses, the
    ratio features are implicated specifically. If GEOMETRY shows the
    same NEUTRAL -> ROW_3 problem, the cause is elsewhere (e.g. losing
    the absolute columns changed the trees, or boundary frames).
    Plus a mechanism check on the RATIO run's own errors: the NEUTRAL
    frames it calls ROW_3 — what are their stored ground-truth Pitch
    values, their ratio features, and which videos do they come from?
    Boundary frames (GT Pitch near +7 deg) and feature artefacts
    (GT Pitch near 0 but nod-like face_height_ratio) need different
    fixes, and this distinguishes them. (GT is used for ANALYSIS only,
    never as a feature — same leakage rule as training.)

Q2  Is the current evaluation honest about calibration?
    add_scale_ratios.py picks each video's baseline from that video's
    ground-truth-labelled NEUTRAL frames — including the held-out
    user's. A live system gets no labels; it gets a short neutral
    startup segment. So the SELECT F1 0.916 is an ORACLE-calibration
    number. This script re-evaluates with label-free baselines: the
    median scale over each video's first ~1 s / ~3 s BY FRAME INDEX
    (frame <= 30 / frame <= 90), with only those in-window rows
    EXCLUDED from the held-out user's test scoring — the live user
    "spends" them on calibration.
    If startup calibration roughly matches oracle calibration, the
    live procedure is validated and the startup numbers are the ones
    to quote. If it collapses, calibration length/robustness becomes
    the problem to solve before integration.

    v2 NOTE (Nov 4 2026): v1 selected the startup segment by RANK
    among labelled rows (first K rows of each video's CSV). Because
    the CSVs hold only labelled frames, K labelled rows can span
    most of a video and swallowed entire gesture classes for some
    users (User_05's SELECT support hit 0 at K=30) — those per-user
    v1 startup matrices are partly artefact. v2 selects by TIME
    (frame index), which is what a live startup segment actually is.
    The v1 AGGREGATE startup numbers remain a fair rough read; the
    v2 numbers supersede them.

Also prints per-participant confusion matrices (ratio/oracle and
ratio/startup-30), with User_10 called out in the summary.

READ-ONLY: this script never writes a model, a CSV, or an existing
report. Its only output file is diagnosis_report_v2.txt (the v1
report is left untouched).

Usage:  python diagnose_row3_calibration.py [--features-dir .]
Runtime: 5 LOSO configurations x 10 folds — a few minutes.
"""

# Standard library: command-line flags, file globbing, paths.
import argparse
import glob
from pathlib import Path

# Numerics, tables, the classifier and scoring metrics.
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# The five gesture classes.
CLASSES = ["NEUTRAL", "ROW_1", "ROW_2", "ROW_3", "SELECT"]
# Identifier / ground-truth columns that are never model features.
META_COLS = ["user", "video", "frame", "Tx", "Ty", "Tz", "dTz",
             "Roll", "Yaw", "Pitch", "label"]
# Absolute face-size columns and the names of their ratio versions.
SCALE_COLS = ["inter_eye_px", "face_width_px", "face_height_px"]
RATIO_OF = {"inter_eye_px": "inter_eye_ratio",
            "face_width_px": "face_width_ratio",
            "face_height_px": "face_height_ratio"}
# All ratio columns, including the face-area ratio.
RATIO_COLS = list(RATIO_OF.values()) + ["face_area_ratio"]

# Report lines; out() prints a line and saves it for the report file.
LINES = []
def out(s=""):
    print(s)
    LINES.append(s)


# Same Random Forest settings as train_facekeys.py, so results are comparable.
def make_model():
    return RandomForestClassifier(n_estimators=300,
                                  class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=42)


def compute_ratios(df, method, k=30):
    """Add ratio columns using either GT-NEUTRAL medians (oracle) or a
    label-free startup window. For method="startup", k is a FRAME-INDEX
    threshold: baseline rows are the video's rows with frame <= k
    (k=30 ~ first 1 s, k=90 ~ first 3 s at 30 fps)."""
    # Work on a copy and start with empty ratio columns.
    df = df.copy()
    for c in RATIO_COLS:
        df[c] = np.nan
    # Each (user, video) gets its own baseline.
    for _, idx in df.groupby(["user", "video"]).groups.items():
        grp = df.loc[idx].sort_values("frame")
        # Oracle: baseline from NEUTRAL-labelled rows (uses labels; an upper bound).
        if method == "oracle":
            base_rows = grp[grp["label"] == "NEUTRAL"]
            if len(base_rows) < 5:
                base_rows = grp
        else:  # startup — by time, not by labelled-row rank
            # Startup: baseline from the video's first k frames (no labels needed).
            base_rows = grp[grp["frame"] <= k]
            if len(base_rows) < 5:
                base_rows = grp.head(5)
        # Divide each size column by its baseline median.
        base = {c: float(base_rows[c].median()) for c in SCALE_COLS}
        for c in SCALE_COLS:
            df.loc[idx, RATIO_OF[c]] = grp[c] / base[c]
        df.loc[idx, "face_area_ratio"] = (
            (grp["face_width_px"] * grp["face_height_px"])
            / (base["face_width_px"] * base["face_height_px"]))
    return df


def loso(df, feature_cols, exclude_frame_le=None):
    """Returns (aggregate_cm, per_user_cms, predictions_df). When
    exclude_frame_le is set (startup configs), the held-out user's
    in-window rows (frame <= threshold) are calibration, not test."""
    # Pull out features, labels, user ids and frame numbers as arrays.
    X = df[feature_cols].to_numpy()
    y = df["label"].to_numpy()
    users = df["user"].to_numpy()
    frames = df["frame"].to_numpy()
    # Running total confusion matrix, per-user matrices, and all predictions.
    agg = np.zeros((5, 5), dtype=int)
    per_user = {}
    preds = []
    # Leave-one-subject-out: hold each user out in turn.
    for u in sorted(df["user"].unique()):
        test = users == u
        # Skip the held-out user's calibration-window rows when asked.
        if exclude_frame_le is not None:
            test = test & (frames > exclude_frame_le)
        # Train on everyone except the held-out user, then predict their rows.
        model = make_model().fit(X[users != u], y[users != u])
        p = model.predict(X[test])
        # Record this user's confusion matrix and add it to the total.
        cm = confusion_matrix(y[test], p, labels=CLASSES)
        per_user[u] = cm
        agg += cm
        # Keep the predictions with context columns for the error analysis below.
        sub = df.loc[test, ["user", "video", "frame", "label", "Pitch"]].copy()
        sub["pred"] = p
        for c in RATIO_COLS:
            if c in df.columns:
                sub[c] = df.loc[test, c]
        preds.append(sub)
    return agg, per_user, pd.concat(preds, ignore_index=True)


# Print a confusion matrix with a title.
def cm_block(cm, title):
    out(f"  {title}")
    out("               " + "".join(f"{c:>9}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        out(f"    {c:>9}  " + "".join(f"{cm[i, j]:>9}" for j in range(5)))


# F1 score for one class, computed from a confusion matrix.
def class_f1(cm, cls):
    i = CLASSES.index(cls)
    tp = cm[i, i]
    prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
    rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0


# Print and return headline scores for one configuration.
def summarise(name, agg):
    acc = np.trace(agg) / agg.sum()
    mf1 = np.mean([class_f1(agg, c) for c in CLASSES])
    n_r3 = agg[0, 3]      # NEUTRAL -> ROW_3
    n_sel = agg[0, 4]     # NEUTRAL -> SELECT
    out(f"{name}")
    out(f"    accuracy {acc:.3f}   macro-F1 {mf1:.3f}   "
        f"SELECT F1 {class_f1(agg, 'SELECT'):.3f}   "
        f"ROW_3 F1 {class_f1(agg, 'ROW_3'):.3f}   "
        f"NEUTRAL->ROW_3 {n_r3}   NEUTRAL->SELECT {n_sel}")
    return dict(acc=acc, mf1=mf1, sel=class_f1(agg, "SELECT"),
                r3=class_f1(agg, "ROW_3"), n_r3=int(n_r3), n_sel=int(n_sel))


def main():
    # Parse command-line options.
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", type=Path, default=Path("."))
    ap.add_argument("--report-out", type=Path, default=Path("diagnosis_report_v2.txt"))
    args = ap.parse_args()

    # Load all per-user feature files (the original absolute-pixel versions).
    files = sorted(glob.glob(str(args.features_dir / "features_user*.csv")))
    if not files:
        raise SystemExit(f"No features_user*.csv in {args.features_dir} "
                         "(point at the ORIGINAL absolute-feature CSVs, "
                         "not features_ratio/)")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    # Three feature sets: absolute sizes, geometry only, and geometry + ratios.
    abs_cols = [c for c in df.columns if c not in META_COLS]
    geom_cols = [c for c in abs_cols if c not in SCALE_COLS]
    ratio_cols = geom_cols + RATIO_COLS
    out(f"Loaded {len(files)} CSVs, {len(df)} rows. "
        f"ABS {len(abs_cols)} feats, RATIO {len(ratio_cols)}, GEOMETRY {len(geom_cols)}")
    out("")

    # Headline scores for each configuration, for the summary table.
    results = {}

    # ------------------------------------------------ Q1: feature-set ablation
    # Q1: same evaluation, three different feature sets.
    out("=" * 70)
    out("Q1 — WHICH FEATURES COST ROW_3? (identical LOSO harness)")
    out("=" * 70)
    agg_abs, _, _ = loso(df, abs_cols)
    results["ABS"] = summarise("ABS (original 57, absolute scale):", agg_abs)
    out("")
    df_oracle = compute_ratios(df, "oracle")
    agg_ratio, per_user_ratio, preds = loso(df_oracle, ratio_cols)
    results["RATIO"] = summarise("RATIO (58, oracle NEUTRAL-median baseline):", agg_ratio)
    out("")
    agg_geom, _, _ = loso(df_oracle, geom_cols)
    results["GEOM"] = summarise("GEOMETRY ONLY (54, no scale at all):", agg_geom)
    out("")

    # --------------------------------------- Q1b: mechanism of N -> ROW_3
    out("-" * 70)
    out("Q1b — ANATOMY OF THE RATIO MODEL'S NEUTRAL -> ROW_3 ERRORS")
    out("-" * 70)
    # Q1b: compare correct NEUTRAL, wrongly-ROW_3 NEUTRAL, and real ROW_3 frames.
    groups = {
        "NEUTRAL correctly called NEUTRAL": preds[(preds.label == "NEUTRAL") & (preds.pred == "NEUTRAL")],
        "NEUTRAL wrongly called ROW_3":     preds[(preds.label == "NEUTRAL") & (preds.pred == "ROW_3")],
        "ROW_3 correctly called ROW_3":     preds[(preds.label == "ROW_3") & (preds.pred == "ROW_3")],
    }
    # For each group, show the head pitch and the size ratios.
    for name, g in groups.items():
        if len(g) == 0:
            out(f"  {name}: none")
            continue
        out(f"  {name}: n={len(g)}")
        out(f"      GT Pitch (deg):  median {g['Pitch'].median():+.1f}   "
            f"10-90 pct [{g['Pitch'].quantile(0.1):+.1f}, {g['Pitch'].quantile(0.9):+.1f}]")
        for c in ["face_height_ratio", "inter_eye_ratio", "face_area_ratio"]:
            if c in g.columns:
                out(f"      {c:<18} median {g[c].median():.3f}")
    # Show which users and videos produce most of the false ROW_3s.
    bad = groups["NEUTRAL wrongly called ROW_3"]
    if len(bad):
        by_user = bad.groupby("user").size().sort_values(ascending=False)
        worst_u, worst_n = by_user.index[0], int(by_user.iloc[0])
        out(f"      Concentration: User_{worst_u:02d} alone accounts for "
            f"{worst_n} of {len(bad)} errors ({100 * worst_n / len(bad):.0f}%)")
        top_videos = (bad.groupby(["user", "video"]).size()
                        .sort_values(ascending=False).head(8))
        out("      Worst (user, video) sources of these errors:")
        for (u, v), n in top_videos.items():
            out(f"        User_{u:02d} video_{v:02d}: {n}")
    # How to interpret the numbers above.
    out("  Read: GT Pitch medians near +7 for the errors = boundary frames")
    out("  (labels end at 7 deg, ROW_3 begins at 12). Pitch near 0 with")
    out("  nod-like height ratios = a feature artefact. Different fixes.")
    out("")

    # ------------------------------------------------ Q2: startup calibration
    # Q2: does a label-free startup baseline (first 1 s or 3 s) work as well as the oracle?
    out("=" * 70)
    out("Q2 — LABEL-FREE STARTUP CALIBRATION (baseline = each video's")
    out("     first ~1 s / ~3 s BY FRAME INDEX; in-window rows excluded")
    out("     from the held-out user's test scoring)")
    out("=" * 70)
    startup = {}
    for secs, frame_le in ((1, 30), (3, 90)):
        df_s = compute_ratios(df, "startup", k=frame_le)
        agg_s, per_user_s, _ = loso(df_s, ratio_cols, exclude_frame_le=frame_le)
        startup[frame_le] = (agg_s, per_user_s)
        results[f"START{secs}s"] = summarise(
            f"RATIO + startup baseline, first ~{secs} s (frame <= {frame_le}):",
            agg_s)
        out("")
    out("Compare against RATIO-oracle above: SELECT F1 holding up means the")
    out("live calibration procedure is validated and THESE are the numbers")
    out("to quote; a collapse means calibration is the next problem to solve.")
    out("")

    # ------------------------------------------------ per-user matrices
    # Per-user confusion matrices for the oracle and 3-second startup setups.
    out("=" * 70)
    out("PER-PARTICIPANT CONFUSION MATRICES")
    out("=" * 70)
    for label, per_user in [("RATIO / oracle baseline", per_user_ratio),
                            ("RATIO / startup baseline, first ~3 s", startup[90][1])]:
        out(f"-- {label} --")
        # For each user: accuracy, macro-F1, and their confusion matrix.
        for u in sorted(per_user):
            cm = per_user[u]
            acc = np.trace(cm) / cm.sum() if cm.sum() else 0.0
            mf1 = f1_score(
                np.repeat(CLASSES, cm.sum(axis=1)),
                np.concatenate([np.repeat(CLASSES[j], cm[i, j])
                                for i in range(5) for j in range(5)]),
                labels=CLASSES, average="macro", zero_division=0)
            out(f"  User_{u:02d}: accuracy {acc:.3f}  macro-F1 {mf1:.3f}  "
                f"(rows: {int(cm.sum())})")
            cm_block(cm, f"User_{u:02d}")
        out("")

    # One-line summary per configuration.
    out("=" * 70)
    out("SUMMARY TABLE")
    out("=" * 70)
    for name, r in results.items():
        out(f"  {name:<8} acc {r['acc']:.3f}  macroF1 {r['mf1']:.3f}  "
            f"SELECT F1 {r['sel']:.3f}  ROW_3 F1 {r['r3']:.3f}  "
            f"N->ROW_3 {r['n_r3']}  N->SELECT {r['n_sel']}")
    # Save the report.
    args.report_out.write_text("\n".join(LINES) + "\n")
    print(f"\nReport saved -> {args.report_out} "
          "(no models, CSVs, or earlier reports were modified)")


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    main()
