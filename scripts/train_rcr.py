import sys
import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import (
    CHECKPOINTS_DIR,
    FACES_DIR,
    MASKS_DIR,
    METADATA_DIR,
    PROCESSED_DATA_ROOT,
    RANDOM_SEED,
)
from src.loss_rcr import RCRLoss
from src.model_affs_rcr import build_affs_rcr_model
from src.utils import ensure_dir, print_section, set_seed


PSEUDOFAKES_DIR = PROCESSED_DATA_ROOT / "pseudofakes" / "original"

MASK_TYPES = [
    "macro_81",
    "macro_4",
    "micro_eye",
    "micro_mouth",
    "micro_eye_mouth",
]


# ============================================================
# SAM optimizer
# ============================================================
class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        if rho < 0.0:
            raise ValueError(f"Invalid rho value: {rho}")

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()

        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)

            for p in group["params"]:
                if p.grad is None:
                    continue

                self.state[p]["old_p"] = p.data.clone()
                e_w = (
                    (torch.pow(p, 2) if group["adaptive"] else 1.0)
                    * p.grad
                    * scale.to(p)
                )
                p.add_(e_w)

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]

        self.base_optimizer.step()

        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norms = []

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                if group["adaptive"]:
                    norms.append(((torch.abs(p) * p.grad).norm(p=2)).to(shared_device))
                else:
                    norms.append((p.grad.norm(p=2)).to(shared_device))

        if len(norms) == 0:
            return torch.tensor(0.0, device=shared_device)

        return torch.norm(torch.stack(norms), p=2)


def disable_running_stats(model):
    def _disable(module):
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.backup_momentum = module.momentum
            module.momentum = 0

    model.apply(_disable)


def enable_running_stats(model):
    def _enable(module):
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and hasattr(
            module, "backup_momentum"
        ):
            module.momentum = module.backup_momentum

    model.apply(_enable)


# ============================================================
# IO helpers
# ============================================================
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
    return cv2.resize(
        image_rgb,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA,
    )


def resize_mask_np(mask: np.ndarray, image_size: int) -> np.ndarray:
    return cv2.resize(
        mask,
        (image_size, image_size),
        interpolation=cv2.INTER_NEAREST,
    )


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    image = image_rgb.astype(np.float32) / 255.0
    return torch.from_numpy(image).permute(2, 0, 1)


def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    mask = mask.astype(np.float32) / 255.0
    mask = (mask > 0.5).astype(np.float32)
    return torch.from_numpy(mask).unsqueeze(0)


# ============================================================
# Pair construction
# ============================================================
def build_pair_records(
    real_root: Path = FACES_DIR / "original",
    fake_root: Path = PSEUDOFAKES_DIR,
) -> pd.DataFrame:
    """
    Builds paired records:

        real_root/<video>/<frame>.jpg
        fake_root/<video>/<frame>.jpg or .png

    Each pair must also have at least one available mask.
    """
    if not real_root.exists():
        raise FileNotFoundError(f"Real root not found: {real_root}")

    if not fake_root.exists():
        raise FileNotFoundError(f"Pseudo-fake root not found: {fake_root}")

    records: List[Dict] = []
    real_video_dirs = sorted([p for p in real_root.iterdir() if p.is_dir()])

    for video_dir in tqdm(real_video_dirs, desc="Building RCR pair records"):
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
                mask_path = (
                    MASKS_DIR
                    / mask_type
                    / "original"
                    / video_name
                    / f"{real_path.stem}.png"
                )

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
        raise RuntimeError("No paired real/pseudo-fake samples found for RCR training.")

    return df


def split_by_video(
    df: pd.DataFrame,
    val_ratio: float = 0.1,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    video_names = sorted(df["video_name"].unique().tolist())

    rng = random.Random(seed)
    rng.shuffle(video_names)

    n_val = max(1, int(len(video_names) * val_ratio))
    val_videos = set(video_names[:n_val])
    train_videos = set(video_names[n_val:])

    train_df = df[df["video_name"].isin(train_videos)].reset_index(drop=True)
    val_df = df[df["video_name"].isin(val_videos)].reset_index(drop=True)

    return train_df, val_df


# ============================================================
# Dataset
# ============================================================
class PairedRCRDataset(Dataset):
    """
    Returns spatially aligned real/fake/mask triplets.

    Critical reproduction fix:
        Any geometric augmentation must be applied identically to:
            real image
            pseudo-fake image
            mask

    The previous version flipped/augmented real and fake independently and
    did not flip the mask. That breaks the pixel-region correspondence required
    by RCR.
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

    @staticmethod
    def _parse_available_masks(available_masks):
        if isinstance(available_masks, list):
            return available_masks

        if isinstance(available_masks, str):
            return [
                m.strip().strip("'\"")
                for m in available_masks.strip("[]").split(",")
                if m.strip()
            ]

        raise TypeError(f"Unexpected available_masks type: {type(available_masks)}")

    def _paired_augment(
        self,
        real_rgb: np.ndarray,
        fake_rgb: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Applies shared geometric augmentation to preserve alignment.

        Photometric augmentation is also applied consistently to real/fake
        where possible, because RCR compares their features.
        """
        if random.random() < 0.5:
            real_rgb = cv2.flip(real_rgb, 1)
            fake_rgb = cv2.flip(fake_rgb, 1)
            mask = cv2.flip(mask, 1)

        if random.random() < 0.3:
            alpha = random.uniform(0.9, 1.1)
            beta = random.uniform(-8, 8)

            real_rgb = np.clip(
                real_rgb.astype(np.float32) * alpha + beta,
                0,
                255,
            ).astype(np.uint8)

            fake_rgb = np.clip(
                fake_rgb.astype(np.float32) * alpha + beta,
                0,
                255,
            ).astype(np.uint8)

        if random.random() < 0.2:
            k = random.choice([3, 5])
            real_rgb = cv2.GaussianBlur(real_rgb, (k, k), 0)
            fake_rgb = cv2.GaussianBlur(fake_rgb, (k, k), 0)

        return real_rgb, fake_rgb, mask

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]

        available_masks = self._parse_available_masks(row["available_masks"])
        mask_type = random.choice(available_masks)

        real_path = Path(row["real_path"])
        fake_path = Path(row["fake_path"])
        mask_path = (
            MASKS_DIR
            / mask_type
            / "original"
            / row["video_name"]
            / f"{row['frame_stem']}.png"
        )

        real_rgb = load_rgb_image(real_path)
        fake_rgb = load_rgb_image(fake_path)
        mask = load_mask(mask_path)

        real_rgb = resize_image(real_rgb, self.image_size)
        fake_rgb = resize_image(fake_rgb, self.image_size)
        mask = resize_mask_np(mask, self.image_size)

        if self.augment:
            real_rgb, fake_rgb, mask = self._paired_augment(
                real_rgb=real_rgb,
                fake_rgb=fake_rgb,
                mask=mask,
            )

        real_tensor = image_to_tensor(real_rgb)
        fake_tensor = image_to_tensor(fake_rgb)
        mask_tensor = mask_to_tensor(mask)

        return {
            "real_image": real_tensor,
            "fake_image": fake_tensor,
            "mask": mask_tensor,
            "real_label": torch.tensor(0.0, dtype=torch.float32),
            "fake_label": torch.tensor(1.0, dtype=torch.float32),
            "video_name": row["video_name"],
            "frame_stem": row["frame_stem"],
            "mask_type": mask_type,
        }


def summarize_pair_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> Dict[str, Dict[str, int]]:
    return {
        "train": {
            "num_pairs": int(len(train_df)),
            "num_videos": int(train_df["video_name"].nunique()),
        },
        "val": {
            "num_pairs": int(len(val_df)),
            "num_videos": int(val_df["video_name"].nunique()),
        },
    }


# ============================================================
# Metrics
# ============================================================
def compute_metrics(labels, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(labels, preds),
    }

    if len(set(labels.tolist())) > 1:
        metrics["auc"] = roc_auc_score(labels, probs)
    else:
        metrics["auc"] = float("nan")

    return metrics


# ============================================================
# AFFS weight loading
# ============================================================
def load_affs_pretrained_weights(
    model: nn.Module,
    affs_ckpt_path: Path,
    device: str,
):
    if not affs_ckpt_path.exists():
        raise FileNotFoundError(f"AFFS checkpoint not found: {affs_ckpt_path}")

    ckpt = torch.load(affs_ckpt_path, map_location=device)

    if "model_state_dict" not in ckpt:
        raise KeyError(
            f"'model_state_dict' not found in AFFS checkpoint: {affs_ckpt_path}"
        )

    src_state = ckpt["model_state_dict"]
    dst_state = model.state_dict()

    matched = {}
    skipped = []

    for k, v in src_state.items():
        if k in dst_state and dst_state[k].shape == v.shape:
            matched[k] = v
        else:
            skipped.append(k)

    dst_state.update(matched)
    model.load_state_dict(dst_state)

    print(f"Loaded AFFS pretrained weights from: {affs_ckpt_path}")
    print(f"Matched keys : {len(matched)}")
    print(f"Skipped keys : {len(skipped)}")

    if len(skipped) > 0:
        print(f"Sample skipped keys: {skipped[:10]}")


# ============================================================
# Loss helper
# ============================================================
def forward_and_compute_losses(
    model,
    bce_criterion,
    rcr_criterion,
    real_images,
    fake_images,
    masks,
    real_labels,
    fake_labels,
    lambda_bce,
    lambda_pcr,
    lambda_icr,
    rcr_seed: Optional[int] = None,
):
    real_logits, real_feat = model(real_images)
    fake_logits, fake_feat = model(fake_images)

    cls_loss_real = bce_criterion(real_logits, real_labels)
    cls_loss_fake = bce_criterion(fake_logits, fake_labels)
    cls_loss = 0.5 * (cls_loss_real + cls_loss_fake)

    rcr_dict = rcr_criterion(
        real_feat=real_feat,
        fake_feat=fake_feat,
        mask=masks,
        seed=rcr_seed,
    )

    pcr_loss = rcr_dict["pcr"]
    icr_loss = rcr_dict["icr"]

    total_loss = (
        lambda_bce * cls_loss
        + lambda_pcr * pcr_loss
        + lambda_icr * icr_loss
    )

    return {
        "total_loss": total_loss,
        "cls_loss": cls_loss,
        "pcr_loss": pcr_loss,
        "icr_loss": icr_loss,
        "real_logits": real_logits,
        "fake_logits": fake_logits,
    }


def assert_finite_outputs(out: Dict[str, torch.Tensor], stage: str, batch_idx: int):
    checks = [
        ("total_loss", out["total_loss"]),
        ("cls_loss", out["cls_loss"]),
        ("pcr_loss", out["pcr_loss"]),
        ("icr_loss", out["icr_loss"]),
    ]

    for name, value in checks:
        if torch.isnan(value) or torch.isinf(value):
            raise RuntimeError(
                f"NaN/Inf detected in {stage} at batch {batch_idx}: "
                f"{name}={value.item()}"
            )

    for name in ["real_logits", "fake_logits"]:
        value = out[name]
        if torch.isnan(value).any() or torch.isinf(value).any():
            raise RuntimeError(
                f"NaN/Inf detected in {stage} at batch {batch_idx}: {name}"
            )


# ============================================================
# Epoch runner
# ============================================================
def run_epoch(
    model,
    loader,
    bce_criterion,
    rcr_criterion,
    optimizer,
    device,
    lambda_bce=1.0,
    lambda_pcr=2.5,
    lambda_icr=0.25,
    train=True,
):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_cls_loss = 0.0
    total_rcr_loss = 0.0
    total_pcr = 0.0
    total_icr = 0.0

    all_labels = []
    all_probs = []

    pbar = tqdm(loader, desc="train" if train else "val", leave=False)

    for batch_idx, batch in enumerate(pbar):
        real_images = batch["real_image"].to(device, non_blocking=True)
        fake_images = batch["fake_image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        real_labels = batch["real_label"].to(device, non_blocking=True)
        fake_labels = batch["fake_label"].to(device, non_blocking=True)

        batch_size = real_images.size(0)

        if train:
            rcr_seed = random.randint(0, 2**31 - 1)

            enable_running_stats(model)

            out = forward_and_compute_losses(
                model=model,
                bce_criterion=bce_criterion,
                rcr_criterion=rcr_criterion,
                real_images=real_images,
                fake_images=fake_images,
                masks=masks,
                real_labels=real_labels,
                fake_labels=fake_labels,
                lambda_bce=lambda_bce,
                lambda_pcr=lambda_pcr,
                lambda_icr=lambda_icr,
                rcr_seed=rcr_seed,
            )

            assert_finite_outputs(out, "first SAM step", batch_idx)

            out["total_loss"].backward()
            optimizer.first_step(zero_grad=True)

            disable_running_stats(model)

            # Critical SAM fix:
            # use the same PCR sampled pairs during the second SAM forward.
            out_second = forward_and_compute_losses(
                model=model,
                bce_criterion=bce_criterion,
                rcr_criterion=rcr_criterion,
                real_images=real_images,
                fake_images=fake_images,
                masks=masks,
                real_labels=real_labels,
                fake_labels=fake_labels,
                lambda_bce=lambda_bce,
                lambda_pcr=lambda_pcr,
                lambda_icr=lambda_icr,
                rcr_seed=rcr_seed,
            )

            assert_finite_outputs(out_second, "second SAM step", batch_idx)

            out_second["total_loss"].backward()
            optimizer.second_step(zero_grad=True)

            used_out = out

        else:
            with torch.no_grad():
                used_out = forward_and_compute_losses(
                    model=model,
                    bce_criterion=bce_criterion,
                    rcr_criterion=rcr_criterion,
                    real_images=real_images,
                    fake_images=fake_images,
                    masks=masks,
                    real_labels=real_labels,
                    fake_labels=fake_labels,
                    lambda_bce=lambda_bce,
                    lambda_pcr=lambda_pcr,
                    lambda_icr=lambda_icr,
                    rcr_seed=batch_idx,
                )

            assert_finite_outputs(used_out, "validation", batch_idx)

        real_probs = torch.sigmoid(used_out["real_logits"])
        fake_probs = torch.sigmoid(used_out["fake_logits"])

        if (
            torch.isnan(real_probs).any()
            or torch.isinf(real_probs).any()
            or torch.isnan(fake_probs).any()
            or torch.isinf(fake_probs).any()
        ):
            raise RuntimeError(
                f"NaN/Inf detected in predicted probabilities at batch {batch_idx}."
            )

        labels = torch.cat([real_labels, fake_labels], dim=0)
        probs = torch.cat([real_probs, fake_probs], dim=0)

        weighted_rcr = (
            lambda_pcr * used_out["pcr_loss"]
            + lambda_icr * used_out["icr_loss"]
        )

        total_loss += used_out["total_loss"].item() * batch_size
        total_cls_loss += used_out["cls_loss"].item() * batch_size
        total_rcr_loss += weighted_rcr.item() * batch_size
        total_pcr += used_out["pcr_loss"].item() * batch_size
        total_icr += used_out["icr_loss"].item() * batch_size

        all_labels.append(labels.detach().cpu())
        all_probs.append(probs.detach().cpu())

        pbar.set_postfix(
            total=f"{used_out['total_loss'].item():.5f}",
            cls=f"{used_out['cls_loss'].item():.5f}",
            pcr=f"{used_out['pcr_loss'].item():.5f}",
            icr=f"{used_out['icr_loss'].item():.5f}",
        )

    avg_loss = total_loss / len(loader.dataset)
    avg_cls_loss = total_cls_loss / len(loader.dataset)
    avg_rcr_loss = total_rcr_loss / len(loader.dataset)
    avg_pcr = total_pcr / len(loader.dataset)
    avg_icr = total_icr / len(loader.dataset)

    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.cat(all_probs).numpy()

    metrics = compute_metrics(all_labels, all_probs)
    metrics["loss"] = avg_loss
    metrics["cls_loss"] = avg_cls_loss
    metrics["rcr_loss"] = avg_rcr_loss
    metrics["pcr"] = avg_pcr
    metrics["icr"] = avg_icr

    return metrics


# ============================================================
# Main
# ============================================================
def main(args):
    set_seed(RANDOM_SEED)

    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"

    print_section("Building paired RCR datasets")

    pair_df = build_pair_records()

    train_df, val_df = split_by_video(
        pair_df,
        val_ratio=args.val_ratio,
        seed=RANDOM_SEED,
    )

    split_summary = summarize_pair_split(train_df, val_df)

    print("Split summary:")
    print(split_summary)

    train_ds = PairedRCRDataset(
        df=train_df,
        image_size=args.image_size,
        augment=True,
    )

    val_ds = PairedRCRDataset(
        df=val_df,
        image_size=args.image_size,
        augment=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    print_section("Building AFFS + RCR model")

    indices_path = METADATA_DIR / "affs" / "selected_channels_efficientnet_b4.pt"

    if not indices_path.exists():
        raise FileNotFoundError(
            f"AFFS indices not found: {indices_path}\n"
            f"Run scripts/init_affs.py first."
        )

    model = build_affs_rcr_model(
        indices_path=indices_path,
        pretrained_backbone=args.pretrained,
        fpn_dim=args.fpn_dim,
        dropout=args.dropout,
    ).to(device)

    if args.load_affs_weights:
        affs_ckpt_path = CHECKPOINTS_DIR / "affs" / "best_affs.pt"
        load_affs_pretrained_weights(model, affs_ckpt_path, device)

    bce_criterion = nn.BCEWithLogitsLoss()

    rcr_criterion = RCRLoss(
        temperature=args.temperature,
        boundary_kernel=args.boundary_kernel,
        max_pairs_per_image=args.max_pairs_per_image,
    )

    optimizer = SAM(
        model.parameters(),
        base_optimizer=torch.optim.SGD,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        rho=args.sam_rho,
        adaptive=args.sam_adaptive,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer.base_optimizer,
        T_max=args.epochs,
    )

    ckpt_dir = CHECKPOINTS_DIR / "rcr"
    ensure_dir(ckpt_dir)
    ensure_dir(METADATA_DIR)

    best_ckpt_path = ckpt_dir / "best_rcr.pt"
    last_ckpt_path = ckpt_dir / "last_rcr.pt"
    history_path = METADATA_DIR / "rcr_training_history.csv"
    split_train_path = METADATA_DIR / "rcr_train_pairs.csv"
    split_val_path = METADATA_DIR / "rcr_val_pairs.csv"

    train_df.to_csv(split_train_path, index=False)
    val_df.to_csv(split_val_path, index=False)

    print(f"Device              : {device}")
    print(f"Train pairs         : {len(train_ds)}")
    print(f"Val pairs           : {len(val_ds)}")
    print(f"AFFS indices        : {indices_path}")
    print(f"Load AFFS weights   : {args.load_affs_weights}")
    print(f"Best checkpoint     : {best_ckpt_path}")
    print(f"History CSV         : {history_path}")
    print(f"Image size          : {args.image_size}")
    print(f"Batch size          : {args.batch_size}")
    print(f"LR                  : {args.lr}")
    print(f"Lambda BCE          : {args.lambda_bce}")
    print(f"Lambda PCR          : {args.lambda_pcr}")
    print(f"Lambda ICR          : {args.lambda_icr}")
    print(f"Temperature         : {args.temperature}")
    print(f"Boundary kernel     : {args.boundary_kernel}")
    print(f"Max pairs/image     : {args.max_pairs_per_image}")
    print(f"SAM rho             : {args.sam_rho}")

    best_val_auc = -1.0
    history = []

    print_section("Training RCR model")

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            bce_criterion=bce_criterion,
            rcr_criterion=rcr_criterion,
            optimizer=optimizer,
            device=device,
            lambda_bce=args.lambda_bce,
            lambda_pcr=args.lambda_pcr,
            lambda_icr=args.lambda_icr,
            train=True,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            bce_criterion=bce_criterion,
            rcr_criterion=rcr_criterion,
            optimizer=optimizer,
            device=device,
            lambda_bce=args.lambda_bce,
            lambda_pcr=args.lambda_pcr,
            lambda_icr=args.lambda_icr,
            train=False,
        )

        scheduler.step()
        current_lr = optimizer.base_optimizer.param_groups[0]["lr"]

        print(
            f"train_loss={train_metrics['loss']:.6f} | "
            f"train_cls={train_metrics['cls_loss']:.6f} | "
            f"train_rcr={train_metrics['rcr_loss']:.6f} | "
            f"train_pcr={train_metrics['pcr']:.6f} | "
            f"train_icr={train_metrics['icr']:.6f} | "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"train_auc={train_metrics['auc']:.4f}"
        )

        print(
            f"val_loss={val_metrics['loss']:.6f} | "
            f"val_cls={val_metrics['cls_loss']:.6f} | "
            f"val_rcr={val_metrics['rcr_loss']:.6f} | "
            f"val_pcr={val_metrics['pcr']:.6f} | "
            f"val_icr={val_metrics['icr']:.6f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_auc={val_metrics['auc']:.4f} | "
            f"lr={current_lr:.7f}"
        )

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_cls_loss": train_metrics["cls_loss"],
            "train_rcr_loss": train_metrics["rcr_loss"],
            "train_pcr": train_metrics["pcr"],
            "train_icr": train_metrics["icr"],
            "train_acc": train_metrics["accuracy"],
            "train_auc": train_metrics["auc"],
            "val_loss": val_metrics["loss"],
            "val_cls_loss": val_metrics["cls_loss"],
            "val_rcr_loss": val_metrics["rcr_loss"],
            "val_pcr": val_metrics["pcr"],
            "val_icr": val_metrics["icr"],
            "val_acc": val_metrics["accuracy"],
            "val_auc": val_metrics["auc"],
            "lr": current_lr,
            "batch_size": args.batch_size,
            "image_size": args.image_size,
            "fpn_dim": args.fpn_dim,
            "lambda_bce": args.lambda_bce,
            "lambda_pcr": args.lambda_pcr,
            "lambda_icr": args.lambda_icr,
            "temperature": args.temperature,
            "boundary_kernel": args.boundary_kernel,
            "max_pairs_per_image": args.max_pairs_per_image,
            "sam_rho": args.sam_rho,
        }

        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.base_optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "args": vars(args),
            "indices_path": str(indices_path),
        }

        torch.save(ckpt, last_ckpt_path)

        val_auc = val_metrics["auc"]

        if pd.notna(val_auc) and val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(ckpt, best_ckpt_path)
            print("Saved new best checkpoint.")

    print_section("Finished")
    print(f"Best val AUC        : {best_val_auc:.6f}")
    print(f"Best checkpoint     : {best_ckpt_path}")
    print(f"Last checkpoint     : {last_ckpt_path}")
    print(f"History CSV         : {history_path}")
    print(f"Train pairs CSV     : {split_train_path}")
    print(f"Val pairs CSV       : {split_val_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train AFFS + RCR model on paired real/pseudo-fake samples."
    )

    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=50)

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--fpn_dim", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_ratio", type=float, default=0.1)

    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--load_affs_weights", action="store_true")

    # Paper-style loss weights
    parser.add_argument("--lambda_bce", type=float, default=1.0)
    parser.add_argument("--lambda_pcr", type=float, default=2.5)
    parser.add_argument("--lambda_icr", type=float, default=0.25)
    parser.add_argument("--temperature", type=float, default=0.7)

    # RCR implementation controls
    parser.add_argument("--boundary_kernel", type=int, default=3)
    parser.add_argument("--max_pairs_per_image", type=int, default=256)

    # SAM
    parser.add_argument("--sam_rho", type=float, default=0.05)
    parser.add_argument("--sam_adaptive", action="store_true")

    args = parser.parse_args()
    main(args)