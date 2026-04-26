import sys
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# Make src importable when running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import (
    FACES_DIR,
    LANDMARKS_DIR,
    MASKS_DIR,
    METADATA_DIR,
    RANDOM_SEED,
)
from src.utils import ensure_dir, print_section, set_seed


LEFT_EYE_IDXS = list(range(36, 42))
RIGHT_EYE_IDXS = list(range(42, 48))
MOUTH_IDXS = list(range(48, 68))
EYEBROW_IDXS = list(range(17, 27))
FOREHEAD_IDXS = list(range(68, 81))


def load_landmarks(landmark_path: Path) -> np.ndarray:
    landmarks = np.load(landmark_path)
    if landmarks.shape != (81, 2):
        raise ValueError(f"Expected landmark shape (81, 2), got {landmarks.shape}")
    return landmarks.astype(np.float32)


def make_blank_mask(height: int, width: int) -> np.ndarray:
    return np.zeros((height, width), dtype=np.uint8)


def polygon_to_mask(points: np.ndarray, height: int, width: int) -> np.ndarray:
    mask = make_blank_mask(height, width)
    pts = np.round(points).astype(np.int32)

    if len(pts) < 3:
        return mask

    hull = cv2.convexHull(pts)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def smooth_mask(mask: np.ndarray, ksize: int) -> np.ndarray:
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(mask, (ksize, ksize), 0)


def random_odd_kernel(min_k: int = 3, max_k: int = 15) -> int:
    k = random.randint(min_k, max_k)
    if k % 2 == 0:
        k += 1
    return k


def normalize_mask(mask: np.ndarray) -> np.ndarray:
    return np.clip(mask, 0, 255).astype(np.uint8)


def mask_area(mask: np.ndarray) -> int:
    return int((mask > 0).sum())


def build_macro_mask_81(landmarks: np.ndarray, height: int, width: int) -> np.ndarray:
    return polygon_to_mask(landmarks, height, width)


def build_macro_mask_4(landmarks: np.ndarray, height: int, width: int) -> np.ndarray:
    """
    4-keypoint rectangular approximation using tighter inner-face anchors:
    left   -> point 3
    right  -> point 13
    top    -> minimum y among eyebrow + forehead points
    bottom -> point 8 (chin)
    """
    left_x = landmarks[3, 0]
    right_x = landmarks[13, 0]
    top_y = landmarks[EYEBROW_IDXS + FOREHEAD_IDXS, 1].min()
    bottom_y = landmarks[8, 1]

    pts = np.array([
        [left_x, top_y],
        [right_x, top_y],
        [right_x, bottom_y],
        [left_x, bottom_y],
    ], dtype=np.float32)

    return polygon_to_mask(pts, height, width)


def build_micro_eye_mask(landmarks: np.ndarray, height: int, width: int) -> np.ndarray:
    left_eye = landmarks[LEFT_EYE_IDXS]
    right_eye = landmarks[RIGHT_EYE_IDXS]

    left_mask = polygon_to_mask(left_eye, height, width)
    right_mask = polygon_to_mask(right_eye, height, width)

    return np.maximum(left_mask, right_mask).astype(np.uint8)


def build_micro_mouth_mask(landmarks: np.ndarray, height: int, width: int) -> np.ndarray:
    mouth = landmarks[MOUTH_IDXS]
    return polygon_to_mask(mouth, height, width)


def build_micro_eye_mouth_mask(landmarks: np.ndarray, height: int, width: int) -> np.ndarray:
    eye_mask = build_micro_eye_mask(landmarks, height, width)
    mouth_mask = build_micro_mouth_mask(landmarks, height, width)
    return np.maximum(eye_mask, mouth_mask).astype(np.uint8)


def perturb_macro_mask(mask: np.ndarray) -> np.ndarray:
    """
    Stronger perturbation for macro masks:
    random erosion/dilation + blur.
    """
    op = random.choice(["erode", "dilate"])
    k = random_odd_kernel(3, 11)
    kernel = np.ones((k, k), np.uint8)

    if op == "erode":
        out = cv2.erode(mask, kernel, iterations=1)
    else:
        out = cv2.dilate(mask, kernel, iterations=1)

    blur_k = random_odd_kernel(7, 17)
    out = smooth_mask(out, blur_k)
    return normalize_mask(out)


def perturb_micro_mask(mask: np.ndarray) -> np.ndarray:
    """
    Safer perturbation for micro masks:
    tiny optional dilation + mild blur only.
    Avoid erosion because small masks can vanish.
    """
    out = mask.copy()

    # Optional tiny dilation to soften/expand slightly without destroying shape
    if random.random() < 0.5:
        k = random.choice([1, 3])
        if k > 1:
            kernel = np.ones((k, k), np.uint8)
            out = cv2.dilate(out, kernel, iterations=1)

    blur_k = random.choice([3, 5, 7])
    out = smooth_mask(out, blur_k)
    out = normalize_mask(out)

    return out


def build_all_masks(landmarks: np.ndarray, height: int, width: int) -> dict:
    masks = {}

    m_macro_81 = build_macro_mask_81(landmarks, height, width)
    m_macro_4 = build_macro_mask_4(landmarks, height, width)
    m_eye = build_micro_eye_mask(landmarks, height, width)
    m_mouth = build_micro_mouth_mask(landmarks, height, width)
    m_eye_mouth = build_micro_eye_mouth_mask(landmarks, height, width)

    masks["macro_81"] = perturb_macro_mask(m_macro_81)
    masks["macro_4"] = perturb_macro_mask(m_macro_4)

    # Safer handling for small local masks
    masks["micro_eye"] = perturb_micro_mask(m_eye)
    masks["micro_mouth"] = perturb_micro_mask(m_mouth)
    masks["micro_eye_mouth"] = perturb_micro_mask(m_eye_mouth)

    return masks


def process_video_folder(source_folder: str, video_name: str, overwrite: bool = False):
    face_dir = FACES_DIR / source_folder / video_name
    landmark_dir = LANDMARKS_DIR / source_folder / video_name

    if not face_dir.exists():
        return {
            "status": "failed",
            "num_faces": 0,
            "num_masks_saved": 0,
            "error": f"Face dir missing: {face_dir}",
        }

    if not landmark_dir.exists():
        return {
            "status": "failed",
            "num_faces": 0,
            "num_masks_saved": 0,
            "error": f"Landmark dir missing: {landmark_dir}",
        }

    face_paths = sorted(face_dir.glob("*.jpg"))
    if len(face_paths) == 0:
        return {
            "status": "failed",
            "num_faces": 0,
            "num_masks_saved": 0,
            "error": "No face images found",
        }

    num_masks_saved = 0

    for face_path in face_paths:
        frame_stem = face_path.stem
        landmark_path = landmark_dir / f"{frame_stem}.npy"

        if not landmark_path.exists():
            continue

        img = cv2.imread(str(face_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        landmarks = load_landmarks(landmark_path)

        target_check = MASKS_DIR / "macro_81" / source_folder / video_name / f"{frame_stem}.png"
        if target_check.exists() and not overwrite:
            num_masks_saved += 5
            continue

        masks = build_all_masks(landmarks, h, w)

        for mask_type, mask in masks.items():
            out_dir = MASKS_DIR / mask_type / source_folder / video_name
            ensure_dir(out_dir)
            out_path = out_dir / f"{frame_stem}.png"
            cv2.imwrite(str(out_path), mask)

        num_masks_saved += len(masks)

    return {
        "status": "done",
        "num_faces": len(face_paths),
        "num_masks_saved": num_masks_saved,
        "error": "",
    }


def collect_video_folders(only_class=None, limit=-1) -> pd.DataFrame:
    if not FACES_DIR.exists():
        raise FileNotFoundError(f"Faces directory not found: {FACES_DIR}")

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
                }
            )

    if limit > 0:
        records = records[:limit]

    return pd.DataFrame(records)


def main(args):
    set_seed(RANDOM_SEED)

    print_section("Collecting folders")
    df = collect_video_folders(only_class=args.only_class, limit=args.limit)
    if len(df) == 0:
        raise RuntimeError("No video folders found for mask generation.")

    print(f"Total video folders: {len(df)}")
    if args.only_class is not None:
        print(f"Filtered class: {args.only_class}")

    print_section("Generating masks")
    ensure_dir(MASKS_DIR)

    logs = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Generating masks"):
        result = process_video_folder(
            source_folder=row["source_folder"],
            video_name=row["video_name"],
            overwrite=args.overwrite,
        )

        logs.append(
            {
                "source_folder": row["source_folder"],
                "video_name": row["video_name"],
                "num_faces": result["num_faces"],
                "num_masks_saved": result["num_masks_saved"],
                "status": result["status"],
                "error": result["error"],
            }
        )

    logs_df = pd.DataFrame(logs)

    print_section("Saving log")
    log_name = "mask_generation_log.csv"
    if args.only_class is not None:
        log_name = f"mask_generation_log_{args.only_class}.csv"

    log_path = METADATA_DIR / log_name
    logs_df.to_csv(log_path, index=False)
    print(f"Saved log: {log_path}")

    print_section("Summary")
    total_videos = len(logs_df)
    total_faces = int(logs_df["num_faces"].sum())
    total_masks = int(logs_df["num_masks_saved"].sum())
    failed = int((logs_df["status"] == "failed").sum())

    print(f"Total video folders : {total_videos}")
    print(f"Total face crops    : {total_faces}")
    print(f"Total masks saved   : {total_masks}")
    print(f"Failed folders      : {failed}")

    print_section("Finished")
    print("Mask generation completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate FIA-USA masks from 81-point landmarks.")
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
        "--overwrite",
        action="store_true",
        help="Overwrite existing mask files",
    )

    args = parser.parse_args()
    main(args)