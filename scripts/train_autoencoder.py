import sys
import argparse
import random
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Make src importable when running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.ae_model import FaceAutoEncoder
from src.config import CHECKPOINTS_DIR, FACES_DIR, METADATA_DIR, RANDOM_SEED
from src.utils import ensure_dir, print_section, set_seed


class FaceAEDataset(Dataset):
    def __init__(self, image_paths, image_size=224):
        self.image_paths = list(image_paths)
        self.image_size = image_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb = cv2.resize(image_rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)

        image = torch.from_numpy(image_rgb).float() / 255.0
        image = image.permute(2, 0, 1)  # HWC -> CHW

        return image, image


def collect_face_images(class_name="original", limit_videos=-1, max_per_video=-1):
    class_dir = FACES_DIR / class_name
    if not class_dir.exists():
        raise FileNotFoundError(f"Face directory not found: {class_dir}")

    video_dirs = sorted([p for p in class_dir.iterdir() if p.is_dir()])
    if limit_videos > 0:
        video_dirs = video_dirs[:limit_videos]

    image_paths = []
    for video_dir in video_dirs:
        frames = sorted(video_dir.glob("*.jpg"))
        if max_per_video > 0:
            frames = frames[:max_per_video]
        image_paths.extend(frames)

    return image_paths


def split_train_val(paths, val_ratio=0.1):
    paths = list(paths)
    random.shuffle(paths)
    n_val = max(1, int(len(paths) * val_ratio))
    val_paths = paths[:n_val]
    train_paths = paths[n_val:]
    return train_paths, val_paths


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train(train)

    total_loss = 0.0
    pbar = tqdm(loader, desc="train" if train else "val", leave=False)

    for inputs, targets in pbar:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        pbar.set_postfix(loss=f"{loss.item():.5f}")

    return total_loss / len(loader.dataset)


def main(args):
    set_seed(RANDOM_SEED)

    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"

    print_section("Collecting face crops")
    image_paths = collect_face_images(
        class_name="original",
        limit_videos=args.limit_videos,
        max_per_video=args.max_per_video,
    )
    if len(image_paths) == 0:
        raise RuntimeError("No face images found for AE training.")

    print(f"Total face images collected: {len(image_paths)}")

    train_paths, val_paths = split_train_val(image_paths, val_ratio=args.val_ratio)
    print(f"Train images: {len(train_paths)}")
    print(f"Val images  : {len(val_paths)}")

    train_ds = FaceAEDataset(train_paths, image_size=args.image_size)
    val_ds = FaceAEDataset(val_paths, image_size=args.image_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print_section("Initializing model")
    model = FaceAutoEncoder(latent_channels=args.latent_channels).to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_dir = CHECKPOINTS_DIR / "autoencoder"
    ensure_dir(ckpt_dir)

    best_ckpt_path = ckpt_dir / "best_ae.pt"
    last_ckpt_path = ckpt_dir / "last_ae.pt"
    history_path = METADATA_DIR / "ae_training_history.csv"

    print(f"Device: {device}")
    print(f"Best checkpoint path: {best_ckpt_path}")

    best_val_loss = float("inf")
    history = []

    print_section("Training")
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        print(f"train_loss = {train_loss:.6f}")
        print(f"val_loss   = {val_loss:.6f}")

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "image_size": args.image_size,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "args": vars(args),
            },
            last_ckpt_path,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "args": vars(args),
                },
                best_ckpt_path,
            )
            print("Saved new best checkpoint.")

    print_section("Finished")
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"History saved to: {history_path}")
    print(f"Best model saved to: {best_ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a lightweight face autoencoder.")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent_channels", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--limit_videos", type=int, default=-1)
    parser.add_argument("--max_per_video", type=int, default=-1)

    args = parser.parse_args()
    main(args)