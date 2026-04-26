import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import FACES_DIR, PROCESSED_DATA_ROOT, RANDOM_SEED


PSEUDOFAKES_DIR = PROCESSED_DATA_ROOT / "pseudofakes" / "original"


def load_rgb_image(path: Path) -> np.ndarray:
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def resize_image(image_rgb: np.ndarray, image_size: int) -> np.ndarray:
    return cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    image = image_rgb.astype(np.float32) / 255.0
    image = torch.from_numpy(image).permute(2, 0, 1)  # HWC -> CHW
    return image


def build_pair_records(
    real_root: Path = FACES_DIR / "original",
    fake_root: Path = PSEUDOFAKES_DIR,
) -> pd.DataFrame:
    """
    Build paired records from:
      real_root/<video_name>/<frame>.jpg
      fake_root/<video_name>/<frame>.jpg

    Keeps only samples where both real and pseudo-fake exist.
    """
    if not real_root.exists():
        raise FileNotFoundError(f"Real root not found: {real_root}")
    if not fake_root.exists():
        raise FileNotFoundError(f"Pseudo-fake root not found: {fake_root}")

    records: List[Dict] = []

    real_video_dirs = sorted([p for p in real_root.iterdir() if p.is_dir()])

    for video_dir in real_video_dirs:
        video_name = video_dir.name
        fake_video_dir = fake_root / video_name

        if not fake_video_dir.exists():
            continue

        real_frames = sorted(video_dir.glob("*.jpg"))

        for real_path in real_frames:
            fake_path_jpg = fake_video_dir / real_path.name
            fake_path_png = fake_video_dir / f"{real_path.stem}.png"

            if fake_path_jpg.exists():
                fake_path = fake_path_jpg
            elif fake_path_png.exists():
                fake_path = fake_path_png
            else:
                continue

            records.append(
                {
                    "video_name": video_name,
                    "frame_name": real_path.name,
                    "frame_stem": real_path.stem,
                    "real_path": str(real_path),
                    "fake_path": str(fake_path),
                }
            )

    df = pd.DataFrame(records)
    if len(df) == 0:
        raise RuntimeError("No paired real/pseudo-fake samples found.")

    return df


def split_by_video(
    df: pd.DataFrame,
    val_ratio: float = 0.1,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split by video_name so frames from the same video do not leak across splits.
    """
    video_names = sorted(df["video_name"].unique().tolist())
    rng = random.Random(seed)
    rng.shuffle(video_names)

    n_val = max(1, int(len(video_names) * val_ratio))
    val_videos = set(video_names[:n_val])
    train_videos = set(video_names[n_val:])

    train_df = df[df["video_name"].isin(train_videos)].reset_index(drop=True)
    val_df = df[df["video_name"].isin(val_videos)].reset_index(drop=True)

    return train_df, val_df


def expand_binary_records(pair_df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand paired records into a flat binary-classification dataframe.

    For each pair:
      - one real sample with label 0
      - one pseudo-fake sample with label 1
    """
    rows: List[Dict] = []

    for _, row in pair_df.iterrows():
        rows.append(
            {
                "video_name": row["video_name"],
                "frame_stem": row["frame_stem"],
                "image_path": row["real_path"],
                "label": 0,
                "sample_type": "real",
            }
        )
        rows.append(
            {
                "video_name": row["video_name"],
                "frame_stem": row["frame_stem"],
                "image_path": row["fake_path"],
                "label": 1,
                "sample_type": "pseudo_fake",
            }
        )

    out_df = pd.DataFrame(rows)
    return out_df.reset_index(drop=True)


def build_baseline_splits(
    val_ratio: float = 0.1,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      pair_df      : paired real/fake metadata
      train_df     : expanded train dataframe
      val_df       : expanded val dataframe
    """
    pair_df = build_pair_records()
    train_pairs, val_pairs = split_by_video(pair_df, val_ratio=val_ratio, seed=seed)

    train_df = expand_binary_records(train_pairs)
    val_df = expand_binary_records(val_pairs)

    return pair_df, train_df, val_df


class BaselineBinaryDataset(Dataset):
    """
    Binary classification dataset:
      label 0 -> real
      label 1 -> pseudo-fake
    """

    def __init__(
        self,
        df: pd.DataFrame,
        image_size: int = 224,
        augment: bool = False,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.image_size = image_size
        self.augment = augment

        if len(self.df) == 0:
            raise ValueError("Dataset dataframe is empty.")

    def __len__(self) -> int:
        return len(self.df)

    def _augment_image(self, image_rgb: np.ndarray) -> np.ndarray:
        """
        Light baseline augmentation.
        Keep this simple for the first baseline.
        """
        img = image_rgb.copy()

        if random.random() < 0.5:
            img = cv2.flip(img, 1)

        if random.random() < 0.3:
            alpha = random.uniform(0.9, 1.1)  # contrast
            beta = random.uniform(-8, 8)      # brightness
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        if random.random() < 0.2:
            k = random.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)

        return img

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]

        image_path = Path(row["image_path"])
        label = float(row["label"])

        image_rgb = load_rgb_image(image_path)
        image_rgb = resize_image(image_rgb, self.image_size)

        if self.augment:
            image_rgb = self._augment_image(image_rgb)

        image_tensor = image_to_tensor(image_rgb)
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return {
            "image": image_tensor,
            "label": label_tensor,
            "video_name": row["video_name"],
            "frame_stem": row["frame_stem"],
            "sample_type": row["sample_type"],
            "image_path": str(image_path),
        }


def get_baseline_datasets(
    image_size: int = 224,
    val_ratio: float = 0.1,
    seed: int = RANDOM_SEED,
    train_augment: bool = True,
) -> Tuple[BaselineBinaryDataset, BaselineBinaryDataset, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience builder for train/val datasets.

    Returns:
      train_dataset
      val_dataset
      pair_df
      train_df
      val_df
    """
    pair_df, train_df, val_df = build_baseline_splits(val_ratio=val_ratio, seed=seed)

    train_dataset = BaselineBinaryDataset(
        df=train_df,
        image_size=image_size,
        augment=train_augment,
    )
    val_dataset = BaselineBinaryDataset(
        df=val_df,
        image_size=image_size,
        augment=False,
    )

    return train_dataset, val_dataset, pair_df, train_df, val_df


def summarize_split(train_df: pd.DataFrame, val_df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    return {
        "train": {
            "num_samples": int(len(train_df)),
            "num_real": int((train_df["label"] == 0).sum()),
            "num_fake": int((train_df["label"] == 1).sum()),
            "num_videos": int(train_df["video_name"].nunique()),
        },
        "val": {
            "num_samples": int(len(val_df)),
            "num_real": int((val_df["label"] == 0).sum()),
            "num_fake": int((val_df["label"] == 1).sum()),
            "num_videos": int(val_df["video_name"].nunique()),
        },
    }