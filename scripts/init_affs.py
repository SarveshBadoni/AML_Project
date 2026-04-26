import sys
import argparse
import random
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader

# Make src importable when running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.affs import (
    EfficientNetB4FeatureExtractor,
    compute_affs_channel_scores_for_layer,
    select_top_channels,
    save_affs_indices,
)
from src.config import FACES_DIR, MASKS_DIR, PROCESSED_DATA_ROOT, METADATA_DIR, RANDOM_SEED
from src.utils import ensure_dir, print_section, set_seed


PSEUDOFAKES_DIR = PROCESSED_DATA_ROOT / "pseudofakes" / "original"

# Paper detail: EfficientNet FPN width is 128. Here we keep top-128 channels per extracted stage. :contentReference[oaicite:0]{index=0}
DEFAULT_TOP_M = [128, 128, 128, 128]

MASK_TYPES = [
    "macro_81",
    "macro_4",
    "micro_eye",
    "micro_mouth",
    "micro_eye_mouth",
]


def load_rgb_image(path: Path) -> np.ndarray:
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def load_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return mask


def resize_image(image_rgb: np.ndarray, image_size: int) -> np.ndarray:
    return cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    image = image_rgb.astype(np.float32) / 255.0
    image = torch.from_numpy(image).permute(2, 0, 1)
    return image


def build_pair_records(
    real_root: Path = FACES_DIR / "original",
    fake_root: Path = PSEUDOFAKES_DIR,
) -> pd.DataFrame:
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

            available_masks = []
            for mask_type in MASK_TYPES:
                mask_path = MASKS_DIR / mask_type / "original" / video_name / f"{real_path.stem}.png"
                if mask_path.exists():
                    available_masks.append(mask_type)

            if len(available_masks) == 0:
                continue

            records.append(
                {
                    "video_name": video_name,
                    "frame_name": real_path.name,
                    "frame_stem": real_path.stem,
                    "real_path": str(real_path),
                    "fake_path": str(fake_path),
                    "available_masks": available_masks,
                }
            )

    df = pd.DataFrame(records)
    if len(df) == 0:
        raise RuntimeError("No paired real/pseudo-fake records found for AFFS initialization.")
    return df


class AFFSPairDataset(Dataset):
    """
    Returns:
      real image
      pseudo-fake image
      one randomly selected mask for that pair
    """

    def __init__(self, df: pd.DataFrame, image_size: int = 224):
        self.df = df.reset_index(drop=True).copy()
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        real_path = Path(row["real_path"])
        fake_path = Path(row["fake_path"])

        # Pandas may deserialize list columns oddly; normalize here
        available_masks = row["available_masks"]
        if isinstance(available_masks, str):
            # fallback if loaded from CSV-like serialization
            available_masks = [m.strip().strip("'\"") for m in available_masks.strip("[]").split(",") if m.strip()]

        mask_type = random.choice(available_masks)
        mask_path = MASKS_DIR / mask_type / "original" / row["video_name"] / f"{row['frame_stem']}.png"

        real_rgb = load_rgb_image(real_path)
        fake_rgb = load_rgb_image(fake_path)
        mask = load_mask(mask_path)

        real_rgb = resize_image(real_rgb, self.image_size)
        fake_rgb = resize_image(fake_rgb, self.image_size)
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        real_tensor = image_to_tensor(real_rgb)
        fake_tensor = image_to_tensor(fake_rgb)

        mask_tensor = torch.from_numpy(mask.astype(np.float32) / 255.0).unsqueeze(0)

        return {
            "real": real_tensor,
            "fake": fake_tensor,
            "mask": mask_tensor,
            "video_name": row["video_name"],
            "frame_stem": row["frame_stem"],
            "mask_type": mask_type,
        }


@torch.no_grad()
def accumulate_affs_scores(
    feature_extractor: torch.nn.Module,
    loader: DataLoader,
    device: str,
    top_m_per_layer: List[int],
    max_batches: int = -1,
):
    feature_extractor.eval()

    layer_score_sums = None
    num_batches_used = 0

    pbar = tqdm(loader, desc="AFFS init", leave=False)
    for batch_idx, batch in enumerate(pbar):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        real = batch["real"].to(device, non_blocking=True)
        fake = batch["fake"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        real_feats = feature_extractor(real)
        fake_feats = feature_extractor(fake)

        batch_layer_scores = []
        for layer_idx in range(len(real_feats)):
            scores = compute_affs_channel_scores_for_layer(
                real_feats[layer_idx],
                fake_feats[layer_idx],
                masks,
            ).detach().cpu()
            batch_layer_scores.append(scores)

        if layer_score_sums is None:
            layer_score_sums = [s.clone() for s in batch_layer_scores]
        else:
            for i in range(len(batch_layer_scores)):
                layer_score_sums[i] += batch_layer_scores[i]

        num_batches_used += 1
        pbar.set_postfix(batches=num_batches_used)

    if num_batches_used == 0:
        raise RuntimeError("No AFFS batches were processed.")

    avg_layer_scores = [s / num_batches_used for s in layer_score_sums]

    selected_indices = {}
    layer_score_tables = {}

    for i, scores in enumerate(avg_layer_scores):
        top_m = top_m_per_layer[i]
        selected = select_top_channels(scores, top_m=top_m)

        layer_name = f"layer_{i+1}"
        selected_indices[layer_name] = selected

        layer_score_tables[layer_name] = pd.DataFrame(
            {
                "channel_idx": np.arange(scores.numel()),
                "score": scores.numpy(),
                "selected": np.isin(np.arange(scores.numel()), selected.numpy()).astype(int),
            }
        ).sort_values("score", ascending=True).reset_index(drop=True)

    return selected_indices, layer_score_tables, num_batches_used


def main(args):
    set_seed(RANDOM_SEED)

    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"

    print_section("Building AFFS pair records")
    pair_df = build_pair_records()

    if args.limit_pairs > 0:
        pair_df = pair_df.head(args.limit_pairs).reset_index(drop=True)

    print(f"Total available pairs: {len(pair_df)}")

    dataset = AFFSPairDataset(
        df=pair_df,
        image_size=args.image_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print_section("Building EfficientNet-B4 feature extractor")
    feature_extractor = EfficientNetB4FeatureExtractor(pretrained=args.pretrained).to(device)
    print(f"Device: {device}")

    if args.top_m is not None and len(args.top_m) != 4:
        raise ValueError("--top_m must contain exactly 4 integers.")

    top_m_per_layer = args.top_m if args.top_m is not None else DEFAULT_TOP_M
    print(f"Top channels per layer: {top_m_per_layer}")

    print_section("Running AFFS initialization")
    selected_indices, layer_score_tables, num_batches_used = accumulate_affs_scores(
        feature_extractor=feature_extractor,
        loader=loader,
        device=device,
        top_m_per_layer=top_m_per_layer,
        max_batches=args.max_batches,
    )

    affs_dir = METADATA_DIR / "affs"
    ensure_dir(affs_dir)

    indices_path = affs_dir / "selected_channels_efficientnet_b4.pt"
    save_affs_indices(indices_path, selected_indices)

    for layer_name, score_df in layer_score_tables.items():
        score_df.to_csv(affs_dir / f"{layer_name}_scores.csv", index=False)

    summary_rows = []
    for layer_name, selected in selected_indices.items():
        summary_rows.append(
            {
                "layer_name": layer_name,
                "num_selected": int(selected.numel()),
                "selected_indices_preview": ",".join(map(str, selected[:20].tolist())),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = affs_dir / "affs_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print_section("Finished")
    print(f"Batches used: {num_batches_used}")
    print(f"Selected indices saved to: {indices_path}")
    print(f"Summary saved to: {summary_path}")
    print(summary_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Initialize AFFS channel selection on real/pseudo-fake pairs.")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_batches", type=int, default=200, help="-1 means use all batches")
    parser.add_argument("--limit_pairs", type=int, default=-1)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument(
        "--top_m",
        type=int,
        nargs=4,
        default=None,
        help="Top channels to keep for the 4 extracted layers, e.g. --top_m 128 128 128 128",
    )

    args = parser.parse_args()
    main(args)