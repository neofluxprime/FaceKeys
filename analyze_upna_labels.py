"""
analyze_upna_labels.py — FaceKeys: are the UPNA binning labels practical?

Counts, across ALL 10 UPNA users and all 120 videos, how many ground-truth
frames fall into each proposed class — NEUTRAL, ROW_1, ROW_2, ROW_3, SELECT —
and how many are AMBIGUOUS (match no clean rule and would be discarded).

This reads ONLY the ground-truth text files: no video decoding, no
MediaPipe. All 36,000 frames take a few seconds. Run this BEFORE running
build_upna_features.py for all users: if a class turns out to have almost
no frames, or one user has almost no frames of some class, we want to know
now — not after hours of feature extraction.

The rules are IDENTICAL to build_upna_features.py (it imports label_for_frame
from that file when it sits in the same folder, and falls back to an identical
local copy otherwise — keep the two in sync if you ever change a threshold).

THE SELECT BASELINE — read this before trusting the SELECT counts.
SELECT = "Tz drops a lot relative to the video's neutral distance", because
absolute Tz differs between videos and users. Two baselines are computed and
cross-checked:

  A) start baseline   : median Tz of the video's first 30 frames.
                        (UPNA videos start frontal/neutral, so this is the
                        person's resting distance for that recording.)
  B) posture baseline : median Tz over the video's low-rotation frames
                        (|Roll|, |Pitch|, |Yaw| all < 7 degrees) — the
                        person's distance whenever they sit neutrally,
                        independent of how the video happens to start.

UPDATE (Nov 4, after the first real run): the first run's headline used
baseline A and SELECT swung hard between baselines (2,087 vs 1,265 at
80 mm) while ROW_3 came out at 29 frames total — because nodding pivots
the head on the neck and drags Tz down, so the old "rows need dTz > -50"
guard discarded real nods. Fixes applied: headline counts now use
baseline B (the posture baseline, the more honest definition of neutral
distance), and the ROW rules no longer carry any Tz condition. The
sensitivity table still prints BOTH baselines at 60 / 80 / 100 mm so the
robustness check stays visible. build_upna_features.py was patched to
match (same baseline, same rules).

Outputs:
  * per-user table + grand totals with percentages
  * SELECT sensitivity table (baseline x threshold)
  * label_counts_by_video.csv — one row per video, for a closer look

Usage:
  python analyze_upna_labels.py
Requires: numpy only.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_DATA_DIR = (
    Path.home() / "Downloads" / "CV Proj" / "Datasets" / "Head_Pose_Database_UPNA"
)
BASELINE_FRAMES = 30
CLASSES = ["NEUTRAL", "ROW_1", "ROW_2", "ROW_3", "SELECT", "AMBIGUOUS"]
SELECT_THRESHOLDS = [60.0, 80.0, 100.0]

# --- labeling rules ---------------------------------------------------------
# SELF-CONTAINED on purpose (v3, Nov 4): an earlier version imported
# label_for_frame from build_upna_features.py when that file was nearby.
# When the copy in the project folder was still the OLD version, this
# script silently ran the old rules and produced a plausible-looking but
# wrong table (ROW_3 fell from 29 to 8 after a fix that could only add
# frames). Lesson: never borrow rules across files the user replaces by
# hand. These rules must MATCH build_upna_features.py — if you change a
# threshold, change it in both files, deliberately.
RULES_VERSION = "v4 FROZEN (Nov 4, 2026) — roll 15 deg, pitch 12 deg, SELECT 80 mm vs posture baseline"

NEUTRAL_BAND = 7.0
ENTER_ANGLE = 15.0
PITCH_ENTER = 12.0  # nod threshold, frozen Nov 4 (15 deg starved ROW_3: brief nods)
CROSS_MAX = 15.0
SELECT_TZ_DROP = -80.0
SELECT_ROT_MAX = 10.0
NEUTRAL_TZ_DROP = -40.0


def _label_rules(roll, yaw, pitch, d_tz):
    # NOTE (Nov 4): ROW rules have no Tz condition — head rotation pivots
    # on the neck and drags Tz with it; requiring dTz > -50 discarded
    # almost every genuine nod in the first full-dataset count.
    if d_tz <= SELECT_TZ_DROP and abs(roll) <= SELECT_ROT_MAX and abs(pitch) <= SELECT_ROT_MAX:
        return "SELECT"
    if roll >= ENTER_ANGLE and abs(pitch) <= CROSS_MAX and abs(yaw) <= CROSS_MAX:
        return "ROW_1"
    if roll <= -ENTER_ANGLE and abs(pitch) <= CROSS_MAX and abs(yaw) <= CROSS_MAX:
        return "ROW_2"
    if pitch >= PITCH_ENTER and abs(roll) <= CROSS_MAX and abs(yaw) <= CROSS_MAX:
        return "ROW_3"
    if abs(roll) < NEUTRAL_BAND and abs(pitch) < NEUTRAL_BAND and abs(yaw) < NEUTRAL_BAND \
            and d_tz > NEUTRAL_TZ_DROP:
        return "NEUTRAL"
    return None


def label(roll, yaw, pitch, d_tz):
    return _label_rules(roll, yaw, pitch, d_tz) or "AMBIGUOUS"


def baselines(gt):
    """Return (start_baseline, posture_baseline) Tz values for one video."""
    tz = gt[:, 2]
    start = float(np.median(tz[:BASELINE_FRAMES]))
    neutral_mask = (np.abs(gt[:, 3]) < NEUTRAL_BAND) & (np.abs(gt[:, 4]) < NEUTRAL_BAND) \
        & (np.abs(gt[:, 5]) < NEUTRAL_BAND)
    posture = float(np.median(tz[neutral_mask])) if neutral_mask.any() else start
    return start, posture


def main() -> None:
    ap = argparse.ArgumentParser(description="Count UPNA binning labels across all users.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--output", type=Path, default=Path("label_counts_by_video.csv"))
    args = ap.parse_args()

    print(f"Label rules: {RULES_VERSION}")
    per_user = {}
    video_rows = []
    funnel = Counter()  # raw axis counts, to see exactly where frames drop out
    row3_alt = {15.0: Counter(), 10.0: Counter()}  # per-user ROW_3 counts at other pitch thresholds (reference)
    # sensitivity[baseline_name][threshold] = total SELECT frames
    sensitivity = {"A_start": Counter(), "B_posture": Counter()}
    grand = Counter()
    total_frames = 0

    for user in range(1, 11):
        user_dir = args.data_dir / f"User_{user:02d}"
        if not user_dir.is_dir():
            print(f"User_{user:02d}: folder not found, skipped")
            continue
        counts = Counter()
        for video in range(1, 13):
            gt_path = user_dir / f"user_{user:02d}_video_{video:02d}_groundtruth3D.txt"
            if not gt_path.exists():
                print(f"  missing: {gt_path.name}")
                continue
            gt = np.loadtxt(gt_path)
            base_a, base_b = baselines(gt)
            roll, yaw, pitch, tz = gt[:, 3], gt[:, 4], gt[:, 5], gt[:, 2]

            funnel["pitch_down_raw"] += int((pitch >= PITCH_ENTER).sum())
            funnel["pitch_down_cross_ok"] += int(((pitch >= PITCH_ENTER)
                                                  & (np.abs(roll) <= CROSS_MAX)
                                                  & (np.abs(yaw) <= CROSS_MAX)).sum())
            funnel["roll_left_raw"] += int((roll >= ENTER_ANGLE).sum())
            funnel["roll_left_cross_ok"] += int(((roll >= ENTER_ANGLE)
                                                 & (np.abs(pitch) <= CROSS_MAX)
                                                 & (np.abs(yaw) <= CROSS_MAX)).sum())
            funnel["roll_right_raw"] += int((roll <= -ENTER_ANGLE).sum())
            funnel["roll_right_cross_ok"] += int(((roll <= -ENTER_ANGLE)
                                                  & (np.abs(pitch) <= CROSS_MAX)
                                                  & (np.abs(yaw) <= CROSS_MAX)).sum())
            for alt in row3_alt:
                row3_alt[alt][user] += int(((pitch >= alt)
                                            & (np.abs(roll) <= CROSS_MAX)
                                            & (np.abs(yaw) <= CROSS_MAX)).sum())

            v_counts = Counter()
            for i in range(gt.shape[0]):
                lab = label(float(roll[i]), float(yaw[i]), float(pitch[i]),
                            float(tz[i] - base_b))
                v_counts[lab] += 1
            counts.update(v_counts)
            video_rows.append({
                "user": user, "video": video,
                "baseline_start_mm": round(base_a, 1),
                "baseline_posture_mm": round(base_b, 1),
                **{c: v_counts.get(c, 0) for c in CLASSES},
            })

            for name, base in (("A_start", base_a), ("B_posture", base_b)):
                d_tz = tz - base
                select_rot_ok = (np.abs(roll) <= SELECT_ROT_MAX) & (np.abs(pitch) <= SELECT_ROT_MAX)
                for t in SELECT_THRESHOLDS:
                    sensitivity[name][t] += int(((d_tz <= -t) & select_rot_ok).sum())

        per_user[user] = counts
        grand.update(counts)
        total_frames += sum(counts.values())

    # ------------------------------------------------------------- report
    print("\nPer-user frame counts (baseline B posture, drop >= 80 mm for SELECT)")
    header = f"{'user':>5} " + " ".join(f"{c:>9}" for c in CLASSES) + f" {'total':>8}"
    print(header)
    for user, counts in sorted(per_user.items()):
        print(f"{user:>5} " + " ".join(f"{counts.get(c, 0):>9}" for c in CLASSES)
              + f" {sum(counts.values()):>8}")

    print(f"\nGRAND TOTAL over {total_frames} frames:")
    for c in CLASSES:
        n = grand.get(c, 0)
        print(f"  {c:>9}: {n:>7}  ({100.0 * n / max(total_frames, 1):5.1f}%)")

    print("\nRaw axis funnel (frames passing each stage; rows have NO Tz condition,")
    print("so each 'cross_ok' number should exactly equal that class's total above):")
    print(f"  Pitch >= +12 raw: {funnel['pitch_down_raw']:>6}   with cross-axis ok: "
          f"{funnel['pitch_down_cross_ok']:>6}   (= ROW_3 total)")
    print(f"  Roll  >= +15 raw: {funnel['roll_left_raw']:>6}   with cross-axis ok: "
          f"{funnel['roll_left_cross_ok']:>6}   (= ROW_1 total)")
    print(f"  Roll  <= -15 raw: {funnel['roll_right_raw']:>6}   with cross-axis ok: "
          f"{funnel['roll_right_cross_ok']:>6}   (= ROW_2 total)")

    print("\nROW_3 sensitivity — ROW_3 counts at other pitch thresholds, for reference")
    print("(the frozen rules use 12 degrees; User_02 is zero at every threshold —")
    print("their pitch sequence peaks at +7.8 deg nod-down vs -19.2 deg look-up):")
    for alt in (15.0, 10.0):
        per = row3_alt[alt]
        zeros = [u for u in range(1, 11) if per.get(u, 0) == 0]
        print(f"  Pitch >= {alt:>4.0f} deg: total {sum(per.values()):>5}   "
              f"per-user min {min(per.get(u, 0) for u in range(1, 11)):>4}   "
              f"users with zero: {zeros if zeros else 'none'}")

    print("\nSELECT sensitivity — total SELECT frames by baseline and Tz-drop threshold:")
    print(f"{'baseline':>10} " + " ".join(f"{int(t):>7}mm" for t in SELECT_THRESHOLDS))
    for name in ("A_start", "B_posture"):
        print(f"{name:>10} " + " ".join(f"{sensitivity[name][t]:>8}" for t in SELECT_THRESHOLDS))
    print("Counts that stay in the same ballpark across the row = robust labels.")
    print("Counts that swing hard = the threshold choice matters more than the data; "
          "decide it on purpose.")

    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(video_rows[0].keys()))
        writer.writeheader()
        writer.writerows(video_rows)
    print(f"\nPer-video detail written to {args.output}")
    print("\nHow to read this:")
    print("  * Every class needs a solid count for EVERY user — subject-independent")
    print("    evaluation fails for a user who has ~0 frames of a class.")
    print("  * NEUTRAL will dominate; that is expected and handled later with")
    print("    class weights / subsampling, not by loosening the NEUTRAL band now.")
    print("  * A large AMBIGUOUS share is fine — those are transitions and mixed")
    print("    movements we deliberately refuse to label.")


if __name__ == "__main__":
    main()
