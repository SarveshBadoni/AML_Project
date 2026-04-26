import sys
import argparse
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

import torch

# Make src importable when running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.ae_model import FaceAutoEncoder
from src.config import CHECKPOINTS_DIR, FACES_DIR, RECON_DIR, METADATA_DIR
from src.utils import ensure_dir, print_section


def load_rgb_image(path: Path):
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def save_rgb_image(path: Path, image_rgb):
    ensure_dir(path.parent)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), image_bgr)


def image_to_tensor(image_rgb, image_size=224):
    resized = cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).float() / 255.0
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # 1,C,H,W
    return tensor


def tensor_to_image(tensor):
    image = tensor.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    image = (image * 255.0).clip(0, 255).astype("uint8")
    return image


def load_ae_model(ckpt_path: Path, device: str):
    checkpoint = torch.load(ckpt_path, map_location=device)
    latent_channels = checkpoint.get("args", {}).get("latent_channels", 512)

    model = FaceAutoEncoder(latent_channels=latent_channels).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def ae_reconstruct(model, image_rgb, image_size=224, device="cuda"):
    orig_h, orig_w = image_rgb.shape[:2]
    x = image_to_tensor(image_rgb, image_size=image_size).to(device)
    y = model(x)
    recon = tensor_to_image(y)
    recon = cv2.resize(recon, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    return recon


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


def main(args):
    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"

    ckpt_path = CHECKPOINTS_DIR / "autoencoder" / "best_ae.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"AE checkpoint not found: {ckpt_path}")

    print_section("Loading AE model")
    model, checkpoint = load_ae_model(ckpt_path, device=device)
    print(f"Using device     : {device}")
    print(f"Checkpoint epoch : {checkpoint['epoch']}")
    print(f"Checkpoint val   : {checkpoint['val_loss']:.6f}")

    print_section("Collecting face files")
    df = collect_face_files(
        class_name="original",
        limit_videos=args.limit_videos,
        max_per_video=args.max_per_video,
    )
    if len(df) == 0:
        raise RuntimeError("No face files found for AE precompute.")

    print(f"Total face crops found: {len(df)}")

    output_root = RECON_DIR / "ae"
    ensure_dir(output_root)

    logs = []

    print_section("Precomputing AE reconstructions")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="AE recon"):
        source_folder = row["source_folder"]
        video_name = row["video_name"]
        face_path = Path(row["face_path"])
        file_name = row["file_name"]

        out_path = output_root / source_folder / video_name / file_name

        if out_path.exists() and not args.overwrite:
            logs.append(
                {
                    "source_folder": source_folder,
                    "video_name": video_name,
                    "face_path": str(face_path),
                    "recon_path": str(out_path),
                    "status": "skipped_exists",
                    "error": "",
                }
            )
            continue

        try:
            image_rgb = load_rgb_image(face_path)
            recon_rgb = ae_reconstruct(
                model,
                image_rgb,
                image_size=args.image_size,
                device=device,
            )
            save_rgb_image(out_path, recon_rgb)

            logs.append(
                {
                    "source_folder": source_folder,
                    "video_name": video_name,
                    "face_path": str(face_path),
                    "recon_path": str(out_path),
                    "status": "done",
                    "error": "",
                }
            )
        except Exception as e:
            logs.append(
                {
                    "source_folder": source_folder,
                    "video_name": video_name,
                    "face_path": str(face_path),
                    "recon_path": str(out_path),
                    "status": "failed",
                    "error": str(e),
                }
            )

    logs_df = pd.DataFrame(logs)

    print_section("Saving log")
    log_path = METADATA_DIR / "ae_reconstruction_log.csv"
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
    print(f"AE reconstructions saved under: {output_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute AE reconstructions for original face crops.")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--limit_videos", type=int, default=-1)
    parser.add_argument("--max_per_video", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    main(args)