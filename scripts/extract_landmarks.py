import sys
import argparse
from pathlib import Path

import cv2
import dlib
import numpy as np
import pandas as pd
from tqdm import tqdm

# Make src importable when running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import (
    DLIB_81_LANDMARK_PATH,
    FACES_DIR,
    LANDMARKS_DIR,
    METADATA_DIR,
    RANDOM_SEED,
)
from src.utils import ensure_dir, print_section, set_seed


def shape_to_np(shape: dlib.full_object_detection) -> np.ndarray:
    """
    Convert dlib shape object to numpy array of shape (81, 2).
    """
    coords = np.zeros((shape.num_parts, 2), dtype=np.float32)
    for i in range(shape.num_parts):
        coords[i, 0] = shape.part(i).x
        coords[i, 1] = shape.part(i).y
    return coords


def get_predictor(predictor_path: Path):
    """
    Load dlib 81-point shape predictor.
    """
    if not predictor_path.exists():
        raise FileNotFoundError(
            f"81-point predictor not found: {predictor_path}\n"
            f"Place shape_predictor_81_face_landmarks.dat inside the pretrained/ folder."
        )
    return dlib.shape_predictor(str(predictor_path))


def collect_face_folders(only_class=None, limit=-1) -> pd.DataFrame:
    """
    Collect all face folders:
    data/processed/faces/<class_name>/<video_name>/
    """
    if not FACES_DIR.exists():
        raise FileNotFoundError(
            f"Faces directory not found: {FACES_DIR}\n"
            f"Run face extraction first."
        )

    records = []
    class_dirs = sorted([p for p in FACES_DIR.iterdir() if p.is_dir()])

    if only_class is not None:
        class_dirs = [p for p in class_dirs if p.name == only_class]

    for class_dir in class_dirs:
        for video_dir in sorted([p for p in class_dir.iterdir() if p.is_dir()]):
            records.append(
                {
                    "source_folder": class_dir.name,
                    "video_name": video_dir.name,
                    "face_dir": str(video_dir),
                }
            )

    if limit > 0:
        records = records[:limit]

    return pd.DataFrame(records)


def detect_landmarks_for_face(image_path: Path, predictor) -> tuple[np.ndarray | None, str]:
    """
    Detect 81 landmarks from a cropped face image.

    Since these are already face crops, we use the whole image as one face rectangle.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        return None, "Could not read image"

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    if h < 10 or w < 10:
        return None, "Image too small"

    rect = dlib.rectangle(left=0, top=0, right=w - 1, bottom=h - 1)

    try:
        shape = predictor(gray, rect)
    except Exception as e:
        return None, f"Predictor failed: {e}"

    landmarks = shape_to_np(shape)

    if landmarks.shape != (81, 2):
        return None, f"Unexpected landmark shape: {landmarks.shape}"

    return landmarks, ""


def process_video_face_folder(
    face_dir: Path,
    output_dir: Path,
    predictor,
    overwrite: bool = False,
):
    """
    Extract landmarks for all face crops in one video folder.

    Saves each frame's landmarks as:
    data/processed/landmarks/<class>/<video>/frame_xxxxxx.npy
    """
    ensure_dir(output_dir)

    face_paths = sorted(face_dir.glob("*.jpg"))
    if len(face_paths) == 0:
        return {
            "status": "failed",
            "num_faces": 0,
            "saved_landmarks": 0,
            "missed_landmarks": 0,
            "error": "No face crops found",
        }

    saved_landmarks = 0
    missed_landmarks = 0

    for face_path in face_paths:
        out_path = output_dir / f"{face_path.stem}.npy"

        if out_path.exists() and not overwrite:
            saved_landmarks += 1
            continue

        landmarks, error_msg = detect_landmarks_for_face(face_path, predictor)

        if landmarks is None:
            missed_landmarks += 1
            continue

        np.save(out_path, landmarks)
        saved_landmarks += 1

    return {
        "status": "done",
        "num_faces": len(face_paths),
        "saved_landmarks": saved_landmarks,
        "missed_landmarks": missed_landmarks,
        "error": "",
    }


def main(args):
    set_seed(RANDOM_SEED)

    print_section("Loading 81-point landmark predictor")
    predictor = get_predictor(Path(args.predictor_path))
    print(f"Predictor path: {args.predictor_path}")

    print_section("Collecting face folders")
    df = collect_face_folders(only_class=args.only_class, limit=args.limit)
    if len(df) == 0:
        raise RuntimeError("No face folders found to process.")

    print(f"Total face folders found: {len(df)}")
    if args.only_class is not None:
        print(f"Filtered class: {args.only_class}")

    print_section("Starting landmark extraction")
    ensure_dir(LANDMARKS_DIR)

    logs = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting landmarks"):
        source_folder = row["source_folder"]
        video_name = row["video_name"]
        face_dir = Path(row["face_dir"])

        output_dir = LANDMARKS_DIR / source_folder / video_name
        ensure_dir(output_dir)

        result = process_video_face_folder(
            face_dir=face_dir,
            output_dir=output_dir,
            predictor=predictor,
            overwrite=args.overwrite,
        )

        logs.append(
            {
                "source_folder": source_folder,
                "video_name": video_name,
                "face_dir": str(face_dir),
                "landmark_dir": str(output_dir),
                "num_faces": result["num_faces"],
                "saved_landmarks": result["saved_landmarks"],
                "missed_landmarks": result["missed_landmarks"],
                "status": result["status"],
                "error": result["error"],
            }
        )

    print_section("Saving log")
    logs_df = pd.DataFrame(logs)

    log_name = "landmark_extraction_log.csv"
    if args.only_class is not None:
        log_name = f"landmark_extraction_log_{args.only_class}.csv"

    log_path = METADATA_DIR / log_name
    logs_df.to_csv(log_path, index=False)
    print(f"Saved log: {log_path}")

    print_section("Summary")
    total_videos = len(logs_df)
    total_faces = int(logs_df["num_faces"].sum())
    total_saved = int(logs_df["saved_landmarks"].sum())
    total_missed = int(logs_df["missed_landmarks"].sum())
    failed = int((logs_df["status"] == "failed").sum())

    print(f"Total video folders : {total_videos}")
    print(f"Total face crops    : {total_faces}")
    print(f"Saved landmarks     : {total_saved}")
    print(f"Missed landmarks    : {total_missed}")
    print(f"Failed folders      : {failed}")

    if total_faces > 0:
        print(f"Landmark success rate: {100.0 * total_saved / total_faces:.2f}%")

    print_section("Finished")
    print("Landmark extraction completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract 81-point landmarks from cropped faces.")
    parser.add_argument(
        "--only_class",
        type=str,
        default=None,
        help="Process only one class, e.g. original",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=-1,
        help="Limit number of video folders for debugging",
    )
    parser.add_argument(
        "--predictor_path",
        type=str,
        default=str(DLIB_81_LANDMARK_PATH),
        help="Path to 81-point dlib predictor",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing landmark .npy files",
    )

    args = parser.parse_args()
    main(args)