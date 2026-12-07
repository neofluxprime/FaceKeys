"""
inspect_upna.py — FaceKeys Week 1 inspection for the UPNA Head Pose Database.

What this does (and nothing more — no training yet):
  1. Loads one video + its ground-truth files for one user.
  2. Checks the frame count of the video against the ground-truth row count
     (they must match, 300 = 300, or frame<->label alignment is broken).
  3. Prints the range (min/max) of every ground-truth column, and scans ALL
     of that user's videos to show which axis actually moves in each video
     (this is how we learn which video number = roll / pitch / Z-translation,
     and what the sign conventions are, instead of assuming them).
  4. Plots translations and rotations over time for the chosen video.
  5. Saves a few check frames (first, middle, last, and the frames where
     each rotation/translation reaches its extreme) with the ground-truth
     values in the filenames, so you can eyeball "does this picture match
     these numbers?"

Expected dataset layout (confirmed from the extracted ZIP):
  Head_Pose_Database_UPNA/
    User_01/
      user_01_video_01.mp4
      user_01_video_01_groundtruth2D.txt      (300 rows x 108 cols: 54 x,y points)
      user_01_video_01_groundtruth3D.txt      (300 rows x 6 cols)
      user_01_video_01_groundtruth3D_zeroed.txt (same, first frame re-zeroed)
      user_01_video_01_model3D.txt

Ground-truth 3D column order, per the dataset's own readme.txt
(confirmed 2026-11-04):
  Tx, Ty, Tz (mm), then Roll, Yaw, Pitch (degrees).
Still verify with the plots: a plot must match the video it came from
before you trust any label built on these columns.

Usage:
  python inspect_upna.py                      # defaults: User_01, video 01
  python inspect_upna.py --user 10 --video 6  # any user / video
  python inspect_upna.py --data-dir "D:\\somewhere\\Head_Pose_Database_UPNA"

Requires: numpy, opencv-python, matplotlib  (pip install numpy opencv-python matplotlib)
"""

# Standard library: command-line flags and paths.
import argparse
from pathlib import Path

# NumPy for loading and summarising the ground-truth tables.
import numpy as np

# ---------------------------------------------------------------- config

# Where the UPNA dataset is expected by default.
DEFAULT_DATA_DIR = (
    Path.home() / "Downloads" / "CV Proj" / "Datasets" / "Head_Pose_Database_UPNA"
)

# Column order of the UPNA 3D ground-truth files: position (mm) then rotation (degrees).
GT3D_COLUMNS = ["Tx_mm", "Ty_mm", "Tz_mm", "Roll_deg", "Yaw_deg", "Pitch_deg"]


# ---------------------------------------------------------------- helpers

def load_txt(path: Path) -> np.ndarray:
    """Load a whitespace/tab separated numeric text file into a 2D array."""
    # Try whitespace-separated first, then tab-separated.
    try:
        arr = np.loadtxt(path)
    except ValueError:
        arr = np.loadtxt(path, delimiter="\t")
    # A one-row file loads as 1D; make it 2D so callers can index rows and columns.
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


# Return the first file in `folder` matching `pattern`, or raise if none.
def find_one(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matching {pattern!r} in {folder}")
    return matches[0]


# Print min / max / range / first value for each named column.
def describe_columns(arr: np.ndarray, names: list[str]) -> None:
    for i, name in enumerate(names):
        col = arr[:, i]
        print(f"    {name:>18}: min {col.min():9.2f}   max {col.max():9.2f}   "
              f"range {col.max() - col.min():9.2f}   first {col[0]:9.2f}")


# ---------------------------------------------------------------- main

def main() -> None:
    # Parse command-line options: dataset folder, user, video, output folder.
    ap = argparse.ArgumentParser(description="Inspect one UPNA user/video.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help="Path to the extracted Head_Pose_Database_UPNA folder")
    ap.add_argument("--user", type=int, default=1, help="User number 1-10")
    ap.add_argument("--video", type=int, default=1, help="Video number 1-12")
    ap.add_argument("--output", type=Path, default=Path("upna_inspection_output"),
                    help="Folder for plots and check frames")
    args = ap.parse_args()

    # Folder for the chosen user; stop with a hint if it is missing.
    user_dir = args.data_dir / f"User_{args.user:02d}"
    if not user_dir.is_dir():
        raise SystemExit(f"User folder not found: {user_dir}\n"
                         f"Check --data-dir (currently: {args.data_dir})")

    # Locate the video and its 3D / 2D ground-truth files.
    stem = f"user_{args.user:02d}_video_{args.video:02d}"
    video_path = find_one(user_dir, f"{stem}.mp4")
    gt3d_path = find_one(user_dir, f"{stem}_groundtruth3D.txt")
    gt2d_path = find_one(user_dir, f"{stem}_groundtruth2D.txt")

    # Create the output folder for plots and frames.
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"== Inspecting {stem} ==")
    print(f"  video : {video_path.name}")
    print(f"  gt3D  : {gt3d_path.name}")
    print(f"  gt2D  : {gt2d_path.name}")

    # ---- ground truth -------------------------------------------------
    # Load the ground truth and check its shape and value ranges.
    gt3d = load_txt(gt3d_path)
    gt2d = load_txt(gt2d_path)
    print(f"\n  groundtruth3D shape: {gt3d.shape}  (expect 300 rows x 6 cols)")
    print(f"  groundtruth2D shape: {gt2d.shape}  (expect 300 rows x 108 cols)")
    print("  groundtruth3D column ranges (order per readme.txt: Tx Ty Tz Roll Yaw Pitch):")
    describe_columns(gt3d, GT3D_COLUMNS)

    # If there is a "zeroed" ground-truth version, check it too.
    zero_matches = sorted(user_dir.glob(f"{stem}_groundtruth3D_zero*.txt"))
    if zero_matches:
        gtz = load_txt(zero_matches[0])
        # Per the UPNA paper, the zeroed file re-zeros only the ROTATION of
        # the initial frame — translations keep their original values, so
        # the first row is NOT all zeros. Check the rotation columns only.
        rot_zeroed = np.allclose(gtz[0, 3:6], 0, atol=1e-6)
        print(f"  zero version      : {zero_matches[0].name} shape {gtz.shape}, "
              f"first-row rotation ~0? {rot_zeroed} "
              f"(translations are not zeroed, by design)")

    # ---- video ---------------------------------------------------------
    # Open the video and read its frame count, frame rate and size.
    import cv2  # imported here so GT inspection still works without OpenCV

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"OpenCV could not open the video: {video_path}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\n  video: {n_frames} frames, {fps:.0f} fps, {width}x{height}")
    # The video and ground truth must have one row per frame, or labels will be misaligned.
    if n_frames == gt3d.shape[0]:
        print("  ✓ ALIGNMENT CHECK PASSED: video frames == ground-truth rows")
    else:
        print(f"  ✗ ALIGNMENT WARNING: video has {n_frames} frames but "
              f"ground truth has {gt3d.shape[0]} rows — do NOT train until resolved")

    # ---- check frames ---------------------------------------------------
    # Save one video frame as a JPEG so it can be checked by eye.
    def save_frame(idx: int, tag: str) -> None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            name = f"{stem}_frame{idx:03d}_{tag}.jpg"
            cv2.imwrite(str(args.output / name), frame)
            print(f"    saved {name}")

    # Save the first, middle and last frames.
    last = min(n_frames, gt3d.shape[0]) - 1
    print("\n  check frames:")
    save_frame(0, "first")
    save_frame(last // 2, "middle")
    save_frame(last, "last")
    # Save the frames with the biggest tilt, biggest nod and closest lean.
    for col, tag in [(3, "max_roll"), (5, "max_pitch"), (2, "min_Tz_lean")]:
        idx = int(np.argmax(np.abs(gt3d[:, col]))) if col != 2 else int(np.argmin(gt3d[:, col]))
        save_frame(idx, f"{tag}_{GT3D_COLUMNS[col]}={gt3d[idx, col]:.1f}")
    # Done with the video file.
    cap.release()

    # ---- plots -----------------------------------------------------------
    # Plotting without a display: use the non-interactive Agg backend.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Frame numbers for the x-axis.
    t = np.arange(gt3d.shape[0])
    # Top plot: head position over time; bottom plot: head rotation over time.
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for i in range(3):
        axes[0].plot(t, gt3d[:, i], label=GT3D_COLUMNS[i])
    axes[0].set_ylabel("translation (mm)")
    axes[0].set_title(f"{stem} — translation over time")
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.3)
    for i in range(3, 6):
        axes[1].plot(t, gt3d[:, i], label=GT3D_COLUMNS[i])
    axes[1].set_ylabel("rotation (deg)")
    axes[1].set_xlabel("frame")
    axes[1].set_title(f"{stem} — rotation over time")
    axes[1].legend(loc="best")
    axes[1].grid(alpha=0.3)
    # Save the plot.
    fig.tight_layout()
    plot_path = args.output / f"{stem}_groundtruth_plot.png"
    fig.savefig(plot_path, dpi=130)
    print(f"\n  plot saved: {plot_path}")

    # ---- scan all of this user's videos: which axis moves where? ---------
    # For every video of this user, find which movement axis dominates.
    print(f"\n== Axis scan for User_{args.user:02d} (range per column, all videos) ==")
    print("  A guided video should have ONE dominant column — that tells you")
    print("  which video number is which movement, from the data itself.")
    header = "video  " + "  ".join(f"{n:>16}" for n in GT3D_COLUMNS)
    print("  " + header)
    for v in range(1, 13):
        # Skip videos whose ground truth is missing.
        try:
            p = find_one(user_dir, f"user_{args.user:02d}_video_{v:02d}_groundtruth3D.txt")
        except FileNotFoundError:
            continue
        a = load_txt(p)
        # Range of each column across the video; the biggest is the dominant movement.
        ranges = [a[:, i].max() - a[:, i].min() for i in range(6)]
        dominant = GT3D_COLUMNS[int(np.argmax(ranges))]
        # Rotating the head also moves the head centre, so translations can
        # dominate a rotation video. Report the dominant ROTATION separately
        # — it is the reliable signature for the roll/yaw/pitch videos.
        dom_rot = GT3D_COLUMNS[3 + int(np.argmax(ranges[3:6]))]
        # Print one row per video.
        row = "  ".join(f"{r:16.1f}" for r in ranges)
        print(f"   {v:02d}   {row}   -> dominant: {dominant} | dominant rotation: {dom_rot}")

    # Next steps for the person running the script.
    print("\nDone. Next: open the plot + check frames side by side.")
    print("If the max_roll frame really shows the biggest tilt and the plot's")
    print("dominant axis matches the video you watched, alignment + signs are")
    print("verified for this user and the pipeline is safe to build on.")


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    main()
