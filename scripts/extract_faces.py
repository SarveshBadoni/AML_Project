import sys
import argparse
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
from facenet_pytorch import MTCNN

# Make src importable when running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import FACES_DIR, FRAMES_DIR, METADATA_DIR, RANDOM_SEED
from src.utils import ensure_dir, print_section, set_seed


def get_mtcnn(device: str = "cuda", image_size: int = 224, margin: int = 20):
    """
    Create MTCNN detector.
    keep_all=False means we detect one face per frame.
    We will still choose the largest detected face manually where needed.
    """
    device = device if torch.cuda.is_available() and device == "cuda" else "cpu"

    detector = MTCNN(
        image_size=image_size,
        margin=margin,
        keep_all=True,
        post_process=False,
        device=device,
    )
    return detector, device


def load_image_pil(image_path: Path):
    """
    Load image as PIL RGB.
    """
    return Image.open(image_path).convert("RGB")


def clamp_box(box, width, height):
    x1, y1, x2, y2 = box
    x1 = max(0, int(round(x1)))
    y1 = max(0, int(round(y1)))
    x2 = min(width - 1, int(round(x2)))
    y2 = min(height - 1, int(round(y2)))
    return x1, y1, x2, y2


def select_largest_face(boxes):
    """
    Select the largest detected face by area.
    """
    if boxes is None or len(boxes) == 0:
        return None

    best_box = None
    best_area = -1

    for box in boxes:
        x1, y1, x2, y2 = box
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area > best_area:
            best_area = area
            best_box = box

    return best_box


def crop_face_from_box(image_bgr, box, margin_ratio=0.15):
    """
    Crop face from BGR image using bounding box with extra margin.
    """
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = box

    bw = x2 - x1
    bh = y2 - y1

    mx = int(bw * margin_ratio)
    my = int(bh * margin_ratio)

    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(w - 1, x2 + mx)
    y2 = min(h - 1, y2 + my)

    if x2 <= x1 or y2 <= y1:
        return None

    return image_bgr[y1:y2, x1:x2]


def detect_and_crop_face(frame_path: Path, detector):
    """
    Detect largest face and return cropped BGR face image plus bbox.
    """
    pil_img = load_image_pil(frame_path)
    boxes, _ = detector.detect(pil_img)

    if boxes is None or len(boxes) == 0:
        return None, None

    best_box = select_largest_face(boxes)
    if best_box is None:
        return None, None

    image_bgr = cv2.imread(str(frame_path))
    if image_bgr is None:
        return None, None

    h, w = image_bgr.shape[:2]
    best_box = clamp_box(best_box, width=w, height=h)

    face_crop = crop_face_from_box(image_bgr, best_box, margin_ratio=0.15)
    if face_crop is None or face_crop.size == 0:
        return None, None

    return face_crop, best_box


def process_video_frame_folder(
    frame_dir: Path,
    output_dir: Path,
    detector,
    min_face_size: int = 40,
    overwrite: bool = False,
):
    """
    Process all frames inside one video folder.
    Saves cropped faces with the same frame file name.
    """
    ensure_dir(output_dir)

    frame_paths = sorted(frame_dir.glob("*.jpg"))
    if len(frame_paths) == 0:
        return {
            "status": "failed",
            "num_frames": 0,
            "saved_faces": 0,
            "missed_faces": 0,
            "error": "No frames found",
        }

    saved_faces = 0
    missed_faces = 0

    for frame_path in frame_paths:
        out_path = output_dir / frame_path.name

        if out_path.exists() and not overwrite:
            saved_faces += 1
            continue

        face_crop, box = detect_and_crop_face(frame_path, detector)

        if face_crop is None or box is None:
            missed_faces += 1
            continue

        if face_crop.shape[0] < min_face_size or face_crop.shape[1] < min_face_size:
            missed_faces += 1
            continue

        cv2.imwrite(str(out_path), face_crop)
        saved_faces += 1

    return {
        "status": "done",
        "num_frames": len(frame_paths),
        "saved_faces": saved_faces,
        "missed_faces": missed_faces,
        "error": "",
    }


def collect_frame_folders(only_class=None, limit=-1):
    """
    Collect all extracted frame folders:
    data/processed/frames/<class_name>/<video_name>/
    """
    if not FRAMES_DIR.exists():
        raise FileNotFoundError(
            f"Frames directory not found: {FRAMES_DIR}\n"
            f"Run frame extraction first."
        )

    records = []

    class_dirs = sorted([p for p in FRAMES_DIR.iterdir() if p.is_dir()])
    if only_class is not None:
        class_dirs = [p for p in class_dirs if p.name == only_class]

    for class_dir in class_dirs:
        for video_dir in sorted([p for p in class_dir.iterdir() if p.is_dir()]):
            records.append(
                {
                    "source_folder": class_dir.name,
                    "video_name": video_dir.name,
                    "frame_dir": str(video_dir),
                }
            )

    if limit > 0:
        records = records[:limit]

    return pd.DataFrame(records)


def main(args):
    set_seed(RANDOM_SEED)

    print_section("Initializing face detector")
    detector, actual_device = get_mtcnn(
        device=args.device,
        image_size=args.image_size,
        margin=args.margin,
    )
    print(f"Requested device : {args.device}")
    print(f"Using device     : {actual_device}")

    print_section("Collecting frame folders")
    df = collect_frame_folders(only_class=args.only_class, limit=args.limit)
    if len(df) == 0:
        raise RuntimeError("No frame folders found to process.")

    print(f"Total video frame folders found: {len(df)}")
    if args.only_class is not None:
        print(f"Filtered class: {args.only_class}")

    print_section("Starting face extraction")
    ensure_dir(FACES_DIR)

    logs = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting faces"):
        source_folder = row["source_folder"]
        video_name = row["video_name"]
        frame_dir = Path(row["frame_dir"])

        output_dir = FACES_DIR / source_folder / video_name
        ensure_dir(output_dir)

        result = process_video_frame_folder(
            frame_dir=frame_dir,
            output_dir=output_dir,
            detector=detector,
            min_face_size=args.min_face_size,
            overwrite=args.overwrite,
        )

        logs.append(
            {
                "source_folder": source_folder,
                "video_name": video_name,
                "frame_dir": str(frame_dir),
                "face_dir": str(output_dir),
                "num_frames": result["num_frames"],
                "saved_faces": result["saved_faces"],
                "missed_faces": result["missed_faces"],
                "status": result["status"],
                "error": result["error"],
            }
        )

    print_section("Saving log")
    logs_df = pd.DataFrame(logs)

    log_name = "face_extraction_log.csv"
    if args.only_class is not None:
        log_name = f"face_extraction_log_{args.only_class}.csv"

    log_path = METADATA_DIR / log_name
    logs_df.to_csv(log_path, index=False)
    print(f"Saved log: {log_path}")

    print_section("Summary")
    total_videos = len(logs_df)
    total_frames = int(logs_df["num_frames"].sum())
    total_faces = int(logs_df["saved_faces"].sum())
    total_missed = int(logs_df["missed_faces"].sum())
    failed = int((logs_df["status"] == "failed").sum())

    print(f"Total video folders : {total_videos}")
    print(f"Total frames        : {total_frames}")
    print(f"Saved face crops    : {total_faces}")
    print(f"Missed detections   : {total_missed}")
    print(f"Failed folders      : {failed}")

    if total_frames > 0:
        print(f"Detection rate      : {100.0 * total_faces / total_frames:.2f}%")

    print_section("Finished")
    print("Face extraction completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract face crops from extracted frames.")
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
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for face detector",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Internal detector image size",
    )
    parser.add_argument(
        "--margin",
        type=int,
        default=20,
        help="Internal MTCNN margin",
    )
    parser.add_argument(
        "--min_face_size",
        type=int,
        default=40,
        help="Minimum cropped face size to keep",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing face crops",
    )

    args = parser.parse_args()
    main(args)