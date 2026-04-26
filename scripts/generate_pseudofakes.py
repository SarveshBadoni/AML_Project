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

from src.config import FACES_DIR, MASKS_DIR, RECON_DIR, METADATA_DIR, RANDOM_SEED
from src.utils import ensure_dir, print_section, set_seed


MASK_TYPES = [
    "macro_81",
    "macro_4",
    "micro_eye",
    "micro_mouth",
    "micro_eye_mouth",
]


def load_rgb_image(path: Path):
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def save_rgb_image(path: Path, image_rgb):
    ensure_dir(path.parent)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), image_bgr)


def load_mask(path: Path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return mask


def find_recon_path(recon_root: Path, video_name: str, frame_name: str) -> Path:
    candidates = [
        recon_root / video_name / f"{frame_name}.jpg",
        recon_root / video_name / f"{frame_name}.png",
        recon_root / video_name / f"{frame_name}_out.jpg",
        recon_root / video_name / f"{frame_name}_out.png",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No reconstruction file found for video='{video_name}', frame='{frame_name}' in {recon_root}"
    )


def color_transform(image_rgb: np.ndarray) -> np.ndarray:
    img = image_rgb.astype(np.float32)

    alpha = random.uniform(0.85, 1.15)   # contrast
    beta = random.uniform(-12, 12)       # brightness
    img = img * alpha + beta

    hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= random.uniform(0.85, 1.15)  # saturation
    hsv[..., 2] *= random.uniform(0.9, 1.1)    # value
    hsv[..., 1:] = np.clip(hsv[..., 1:], 0, 255)

    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return out


def frequency_transform(image_rgb: np.ndarray) -> np.ndarray:
    out = image_rgb.copy()

    if random.random() < 0.5:
        k = random.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)

    if random.random() < 0.3:
        noise = np.random.normal(0, random.uniform(1.0, 4.0), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out


def T(image_rgb: np.ndarray) -> np.ndarray:
    image_rgb = color_transform(image_rgb)
    image_rgb = frequency_transform(image_rgb)
    return image_rgb


def choose_recon_variant(image_rgb: np.ndarray, ae_rgb: np.ndarray, sr_rgb: np.ndarray):
    u = random.random()
    if u <= 0.3:
        return "ae", ae_rgb
    elif u <= 0.5:
        return "sr", sr_rgb
    else:
        return "original", image_rgb.copy()


def blend_with_mask(source_rgb: np.ndarray, target_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Equation-style blending:
    keep source where mask=1, replace outside with target branch.

    Using the same convention as the debug notebook:
    fake = source * mask + target * (1 - mask)
    """
    mask_f = (mask.astype(np.float32) / 255.0)[..., None]
    blended = source_rgb.astype(np.float32) * mask_f + target_rgb.astype(np.float32) * (1.0 - mask_f)
    return np.clip(blended, 0, 255).astype(np.uint8)


def collect_face_files(class_name="original", limit_videos=-1, max_per_video=-1):
    class_dir = FACES_DIR / class_name
    if not class_dir.exists():
        raise FileNotFoundError(f"Face directory not found: {class_dir}")

    video_dirs = sorted([p for p in class_dir.iterdir() if p.is_dir()])
    if limit_videos > 0:
        video_dirs = video_dirs[:limit_videos]

    records = []
    for video_dir in video_dirs:
        face_files = sorted(video_dir.glob("*.jpg"))
        if max_per_video > 0:
            face_files = face_files[:max_per_video]

        for face_path in face_files:
            records.append(
                {
                    "source_folder": class_name,
                    "video_name": video_dir.name,
                    "face_path": str(face_path),
                    "file_name": face_path.name,
                    "frame_stem": face_path.stem,
                }
            )
    return pd.DataFrame(records)


def generate_one(row, output_root: Path):
    source_folder = row["source_folder"]
    video_name = row["video_name"]
    face_path = Path(row["face_path"])
    frame_stem = row["frame_stem"]
    file_name = row["file_name"]

    image = load_rgb_image(face_path)
    ae = load_rgb_image(find_recon_path(RECON_DIR / "ae" / source_folder, video_name, frame_stem))
    sr = load_rgb_image(find_recon_path(RECON_DIR / "sr" / source_folder, video_name, frame_stem))

    mask_type = random.choice(MASK_TYPES)
    mask_path = MASKS_DIR / mask_type / source_folder / video_name / f"{frame_stem}.png"
    mask = load_mask(mask_path)

    recon_type, It = choose_recon_variant(image, ae, sr)
    Is = image.copy()

    # Source-target augmentation
    if random.random() < 0.5:
        Is = T(Is)
    else:
        It = T(It)

    fake = blend_with_mask(Is, It, mask)

    out_path = output_root / source_folder / video_name / file_name
    save_rgb_image(out_path, fake)

    return {
        "source_folder": source_folder,
        "video_name": video_name,
        "frame_stem": frame_stem,
        "original_face_path": str(face_path),
        "output_fake_path": str(out_path),
        "mask_type": mask_type,
        "mask_path": str(mask_path),
        "recon_type": recon_type,
        "ae_path": str(find_recon_path(RECON_DIR / "ae" / source_folder, video_name, frame_stem)),
        "sr_path": str(find_recon_path(RECON_DIR / "sr" / source_folder, video_name, frame_stem)),
        "status": "done",
        "error": "",
    }


def main(args):
    set_seed(RANDOM_SEED)

    print_section("Collecting original face crops")
    df = collect_face_files(
        class_name="original",
        limit_videos=args.limit_videos,
        max_per_video=args.max_per_video,
    )
    if len(df) == 0:
        raise RuntimeError("No original face crops found.")

    print(f"Total face crops found: {len(df)}")

    output_root = RECON_DIR.parent / "pseudofakes"
    ensure_dir(output_root)

    logs = []

    print_section("Generating FIA-USA pseudo-fakes")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Pseudo-fakes"):
        out_path = output_root / row["source_folder"] / row["video_name"] / row["file_name"]

        if out_path.exists() and not args.overwrite:
            logs.append(
                {
                    "source_folder": row["source_folder"],
                    "video_name": row["video_name"],
                    "frame_stem": row["frame_stem"],
                    "original_face_path": row["face_path"],
                    "output_fake_path": str(out_path),
                    "mask_type": "",
                    "mask_path": "",
                    "recon_type": "",
                    "ae_path": "",
                    "sr_path": "",
                    "status": "skipped_exists",
                    "error": "",
                }
            )
            continue

        try:
            rec = generate_one(row, output_root)
            logs.append(rec)
        except Exception as e:
            logs.append(
                {
                    "source_folder": row["source_folder"],
                    "video_name": row["video_name"],
                    "frame_stem": row["frame_stem"],
                    "original_face_path": row["face_path"],
                    "output_fake_path": str(out_path),
                    "mask_type": "",
                    "mask_path": "",
                    "recon_type": "",
                    "ae_path": "",
                    "sr_path": "",
                    "status": "failed",
                    "error": str(e),
                }
            )

    logs_df = pd.DataFrame(logs)

    print_section("Saving log")
    log_path = METADATA_DIR / "pseudofake_generation_log.csv"
    logs_df.to_csv(log_path, index=False)
    print(f"Saved log: {log_path}")

    print_section("Summary")
    total = len(logs_df)
    done = int((logs_df["status"] == "done").sum())
    skipped = int((logs_df["status"] == "skipped_exists").sum())
    failed = int((logs_df["status"] == "failed").sum())

    print(f"Total files : {total}")
    print(f"Done        : {done}")
    print(f"Skipped     : {skipped}")
    print(f"Failed      : {failed}")

    print_section("Finished")
    print(f"Pseudo-fakes saved under: {output_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate FIA-USA pseudo-fakes from original face crops.")
    parser.add_argument("--limit_videos", type=int, default=-1)
    parser.add_argument("--max_per_video", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    main(args)