import sys
import argparse
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

# Make src importable when running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import (
    FRAMES_DIR,
    METADATA_DIR,
    RANDOM_SEED,
)
from src.utils import ensure_dir, print_section, set_seed


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    sample_every: int = 1,
    max_frames: int = -1,
    jpeg_quality: int = 95,
):
    """
    Extract frames from a single video.

    Args:
        video_path: Path to input video.
        output_dir: Directory where extracted frames will be saved.
        sample_every: Save every Nth frame. sample_every=1 means save all frames.
        max_frames: Maximum number of saved frames per video. -1 means no limit.
        jpeg_quality: JPEG quality for saved frames.

    Returns:
        dict with extraction stats
    """
    ensure_dir(output_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "success": False,
            "video_path": str(video_path),
            "saved_frames": 0,
            "total_frames_read": 0,
            "error": "Could not open video",
        }

    frame_idx = 0
    saved_idx = 0
    total_frames_read = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames_read += 1

        if frame_idx % sample_every == 0:
            frame_name = f"frame_{saved_idx:06d}.jpg"
            frame_path = output_dir / frame_name

            cv2.imwrite(
                str(frame_path),
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
            )
            saved_idx += 1

            if max_frames > 0 and saved_idx >= max_frames:
                break

        frame_idx += 1

    cap.release()

    return {
        "success": True,
        "video_path": str(video_path),
        "saved_frames": saved_idx,
        "total_frames_read": total_frames_read,
        "error": "",
    }


def build_frame_output_path(source_folder: str, video_name: str) -> Path:
    """
    Output folder for extracted frames of one video.
    """
    return FRAMES_DIR / source_folder / video_name


def main(args):
    set_seed(RANDOM_SEED)

    print_section("Loading metadata")
    metadata_path = METADATA_DIR / "all_videos_metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}\n"
            f"Run scripts/prepare_data.py first."
        )

    df = pd.read_csv(metadata_path)
    print(f"Loaded metadata rows: {len(df)}")

    if args.only_class is not None:
        if args.only_class not in df["source_folder"].unique():
            raise ValueError(
                f"Invalid --only_class value: {args.only_class}\n"
                f"Available: {sorted(df['source_folder'].unique())}"
            )
        df = df[df["source_folder"] == args.only_class].reset_index(drop=True)
        print(f"Filtered to class '{args.only_class}' -> {len(df)} videos")

    if args.limit > 0:
        df = df.head(args.limit).reset_index(drop=True)
        print(f"Using only first {len(df)} videos due to --limit")

    print_section("Starting frame extraction")
    ensure_dir(FRAMES_DIR)

    extraction_logs = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting videos"):
        video_path = Path(row["absolute_path"])
        source_folder = row["source_folder"]
        video_name = row["video_name"]

        output_dir = build_frame_output_path(source_folder, video_name)

        if output_dir.exists() and not args.overwrite:
            existing_frames = list(output_dir.glob("*.jpg"))
            extraction_logs.append(
                {
                    "video_name": video_name,
                    "source_folder": source_folder,
                    "video_path": str(video_path),
                    "output_dir": str(output_dir),
                    "saved_frames": len(existing_frames),
                    "status": "skipped_exists",
                    "error": "",
                }
            )
            continue

        if output_dir.exists() and args.overwrite:
            for frame_file in output_dir.glob("*.jpg"):
                frame_file.unlink()

        result = extract_video_frames(
            video_path=video_path,
            output_dir=output_dir,
            sample_every=args.sample_every,
            max_frames=args.max_frames,
            jpeg_quality=args.jpeg_quality,
        )

        extraction_logs.append(
            {
                "video_name": video_name,
                "source_folder": source_folder,
                "video_path": str(video_path),
                "output_dir": str(output_dir),
                "saved_frames": result["saved_frames"],
                "status": "done" if result["success"] else "failed",
                "error": result["error"],
            }
        )

    print_section("Saving extraction log")
    logs_df = pd.DataFrame(extraction_logs)

    log_name = "frame_extraction_log.csv"
    if args.only_class is not None:
        log_name = f"frame_extraction_log_{args.only_class}.csv"

    log_path = METADATA_DIR / log_name
    logs_df.to_csv(log_path, index=False)

    print(f"Saved extraction log: {log_path}")

    print_section("Summary")
    total_videos = len(logs_df)
    done_videos = (logs_df["status"] == "done").sum()
    skipped_videos = (logs_df["status"] == "skipped_exists").sum()
    failed_videos = (logs_df["status"] == "failed").sum()
    total_saved_frames = logs_df["saved_frames"].sum()

    print(f"Total videos processed : {total_videos}")
    print(f"Done                 : {done_videos}")
    print(f"Skipped              : {skipped_videos}")
    print(f"Failed               : {failed_videos}")
    print(f"Total saved frames   : {total_saved_frames}")

    print_section("Finished")
    print("Frame extraction completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract frames from FaceForensics++ videos.")
    parser.add_argument(
        "--sample_every",
        type=int,
        default=10,
        help="Save every Nth frame. Default: 10",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=30,
        help="Maximum saved frames per video. -1 means no limit. Default: 30",
    )
    parser.add_argument(
        "--jpeg_quality",
        type=int,
        default=95,
        help="JPEG quality for saved frames. Default: 95",
    )
    parser.add_argument(
        "--only_class",
        type=str,
        default=None,
        help="Extract frames only for one class folder, e.g. original",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=-1,
        help="Limit number of videos for debugging. Default: -1",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing extracted frames",
    )

    args = parser.parse_args()
    main(args)