import sys
import argparse
from pathlib import Path
from typing import List, Dict

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score

# Make src importable when running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import CHECKPOINTS_DIR, FACES_DIR, METADATA_DIR
from src.model_affs import build_affs_model
from src.utils import print_section


REAL_FOLDER = "original"
FAKE_FOLDERS = [
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
    "FaceShifter",
    "DeepFakeDetection",
]


def load_rgb_image(path: Path) -> np.ndarray:
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def resize_image(image_rgb: np.ndarray, image_size: int) -> np.ndarray:
    return cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    image = image_rgb.astype(np.float32) / 255.0
    image = torch.from_numpy(image).permute(2, 0, 1)
    return image


def collect_images_from_folder(folder_name: str, limit_videos: int = -1, max_per_video: int = -1) -> List[Dict]:
    root_dir = FACES_DIR / folder_name
    if not root_dir.exists():
        raise FileNotFoundError(f"Folder not found: {root_dir}")

    video_dirs = sorted([p for p in root_dir.iterdir() if p.is_dir()])
    if limit_videos > 0:
        video_dirs = video_dirs[:limit_videos]

    records = []
    label = 0 if folder_name == REAL_FOLDER else 1

    for video_dir in video_dirs:
        image_files = sorted(video_dir.glob("*.jpg"))
        if max_per_video > 0:
            image_files = image_files[:max_per_video]

        for image_path in image_files:
            records.append(
                {
                    "folder_name": folder_name,
                    "video_name": video_dir.name,
                    "frame_stem": image_path.stem,
                    "image_path": str(image_path),
                    "label": label,
                }
            )

    return records


def build_eval_dataframe(fake_folder: str, limit_videos: int = -1, max_per_video: int = -1) -> pd.DataFrame:
    real_records = collect_images_from_folder(
        REAL_FOLDER,
        limit_videos=limit_videos,
        max_per_video=max_per_video,
    )
    fake_records = collect_images_from_folder(
        fake_folder,
        limit_videos=limit_videos,
        max_per_video=max_per_video,
    )

    df = pd.DataFrame(real_records + fake_records)
    if len(df) == 0:
        raise RuntimeError(f"No evaluation samples found for fake folder: {fake_folder}")

    return df.reset_index(drop=True)


class EvalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_size: int = 224):
        self.df = df.reset_index(drop=True).copy()
        self.image_size = image_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = Path(row["image_path"])
        label = float(row["label"])

        image_rgb = load_rgb_image(image_path)
        image_rgb = resize_image(image_rgb, self.image_size)
        image_tensor = image_to_tensor(image_rgb)

        return {
            "image": image_tensor,
            "label": torch.tensor(label, dtype=torch.float32),
            "folder_name": row["folder_name"],
            "video_name": row["video_name"],
            "frame_stem": row["frame_stem"],
            "image_path": str(image_path),
        }


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    preds = (probs >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(labels, preds),
    }

    if len(set(labels.tolist())) > 1:
        metrics["auc"] = roc_auc_score(labels, probs)
    else:
        metrics["auc"] = float("nan")

    return metrics


@torch.no_grad()
def run_eval(model, loader, device: str):
    model.eval()

    all_labels = []
    all_probs = []
    all_rows = []

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        logits = model(images)
        probs = torch.sigmoid(logits)

        all_labels.append(labels.cpu())
        all_probs.append(probs.cpu())

        batch_size = images.size(0)
        for i in range(batch_size):
            all_rows.append(
                {
                    "folder_name": batch["folder_name"][i],
                    "video_name": batch["video_name"][i],
                    "frame_stem": batch["frame_stem"][i],
                    "image_path": batch["image_path"][i],
                    "label": float(labels[i].cpu().item()),
                    "prob_fake": float(probs[i].cpu().item()),
                }
            )

    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.cat(all_probs).numpy()

    metrics = compute_metrics(all_labels, all_probs)
    pred_df = pd.DataFrame(all_rows)

    return metrics, pred_df


def load_checkpoint_model(ckpt_path: Path, indices_path: Path, device: str):
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not indices_path.exists():
        raise FileNotFoundError(f"AFFS indices not found: {indices_path}")

    checkpoint = torch.load(ckpt_path, map_location=device)
    args = checkpoint.get("args", {})

    model = build_affs_model(
        indices_path=indices_path,
        pretrained_backbone=False,
        fpn_dim=args.get("fpn_dim", 128),
        dropout=args.get("dropout", 0.4),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint


def main(args):
    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"

    ckpt_path = CHECKPOINTS_DIR / "affs" / "best_affs.pt"
    indices_path = METADATA_DIR / "affs" / "selected_channels_efficientnet_b4.pt"

    print_section("Loading AFFS model")
    model, checkpoint = load_checkpoint_model(ckpt_path, indices_path, device)
    print(f"Device          : {device}")
    print(f"Checkpoint path : {ckpt_path}")
    print(f"Indices path    : {indices_path}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'N/A')}")

    all_summary_rows = []

    for fake_folder in FAKE_FOLDERS:
        print_section(f"Evaluating against: {fake_folder}")

        df = build_eval_dataframe(
            fake_folder=fake_folder,
            limit_videos=args.limit_videos,
            max_per_video=args.max_per_video,
        )

        print(f"Total samples: {len(df)}")
        print(f"Real samples : {(df['label'] == 0).sum()}")
        print(f"Fake samples : {(df['label'] == 1).sum()}")

        dataset = EvalDataset(df, image_size=args.image_size)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        metrics, pred_df = run_eval(model, loader, device)

        print(
            f"{fake_folder} -> "
            f"acc={metrics['accuracy']:.4f}, auc={metrics['auc']:.4f}"
        )

        pred_path = METADATA_DIR / f"affs_eval_predictions_{fake_folder}.csv"
        pred_df.to_csv(pred_path, index=False)

        all_summary_rows.append(
            {
                "fake_folder": fake_folder,
                "num_samples": int(len(df)),
                "num_real": int((df["label"] == 0).sum()),
                "num_fake": int((df["label"] == 1).sum()),
                "accuracy": metrics["accuracy"],
                "auc": metrics["auc"],
                "prediction_csv": str(pred_path),
            }
        )

    summary_df = pd.DataFrame(all_summary_rows)

    print_section("Saving summary")
    summary_path = METADATA_DIR / "affs_ffpp_eval_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")

    print_section("Final summary")
    print(summary_df[["fake_folder", "accuracy", "auc"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate AFFS model on actual FF++ fake folders.")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--limit_videos", type=int, default=-1)
    parser.add_argument("--max_per_video", type=int, default=-1)

    args = parser.parse_args()
    main(args)