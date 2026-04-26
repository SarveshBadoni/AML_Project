import sys
import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import CHECKPOINTS_DIR, METADATA_DIR, RANDOM_SEED
from src.dataset import get_baseline_datasets, summarize_split
from src.model_frequency import build_frequency_model, load_rgb_branch_from_baseline
from src.utils import ensure_dir, print_section, set_seed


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


def assert_finite_tensor(name: str, tensor: torch.Tensor):
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        raise RuntimeError(f"NaN/Inf detected in {name}")


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    train=True,
):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_labels = []
    all_probs = []

    pbar = tqdm(loader, desc="train" if train else "val", leave=False)

    for batch_idx, batch in enumerate(pbar):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, labels)

            assert_finite_tensor("logits", logits)
            assert_finite_tensor("loss", loss)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        probs = torch.sigmoid(logits)

        total_loss += loss.item() * images.size(0)
        all_labels.append(labels.detach().cpu())
        all_probs.append(probs.detach().cpu())

        pbar.set_postfix(loss=f"{loss.item():.5f}")

    avg_loss = total_loss / len(loader.dataset)

    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.cat(all_probs).numpy()

    metrics = compute_metrics(all_labels, all_probs)
    metrics["loss"] = avg_loss

    return metrics


def main(args):
    set_seed(RANDOM_SEED)

    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"

    print_section("Building datasets")

    train_ds, val_ds, pair_df, train_df, val_df = get_baseline_datasets(
        image_size=args.image_size,
        val_ratio=args.val_ratio,
        seed=RANDOM_SEED,
        train_augment=True,
    )

    split_summary = summarize_split(train_df, val_df)

    print("Split summary:")
    print(split_summary)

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

    print_section("Building frequency-aware model")

    model = build_frequency_model(
        pretrained_backbone=args.pretrained,
        freq_dim=args.freq_dim,
        dropout=args.dropout,
        frequency_mode=args.frequency_mode,
    ).to(device)

    if args.load_baseline_rgb:
        baseline_ckpt_path = CHECKPOINTS_DIR / "baseline" / "best_baseline.pt"
        load_info = load_rgb_branch_from_baseline(
            model=model,
            baseline_ckpt_path=baseline_ckpt_path,
            device=device,
        )
        print(f"Loaded RGB branch from baseline: {baseline_ckpt_path}")
        print(f"Matched RGB tensors: {load_info['matched']}")
        print(f"Skipped tensors     : {load_info['skipped']}")

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    ckpt_dir = CHECKPOINTS_DIR / "frequency"
    ensure_dir(ckpt_dir)
    ensure_dir(METADATA_DIR)

    best_ckpt_path = ckpt_dir / "best_frequency.pt"
    last_ckpt_path = ckpt_dir / "last_frequency.pt"
    history_path = METADATA_DIR / "frequency_training_history.csv"
    split_train_path = METADATA_DIR / "frequency_train_split.csv"
    split_val_path = METADATA_DIR / "frequency_val_split.csv"

    train_df.to_csv(split_train_path, index=False)
    val_df.to_csv(split_val_path, index=False)

    print(f"Device              : {device}")
    print(f"Train samples       : {len(train_ds)}")
    print(f"Val samples         : {len(val_ds)}")
    print(f"Image size          : {args.image_size}")
    print(f"Batch size          : {args.batch_size}")
    print(f"Epochs              : {args.epochs}")
    print(f"LR                  : {args.lr}")
    print(f"Frequency mode      : {args.frequency_mode}")
    print(f"Frequency dim       : {args.freq_dim}")
    print(f"Load baseline RGB   : {args.load_baseline_rgb}")
    print(f"Best checkpoint     : {best_ckpt_path}")
    print(f"History CSV         : {history_path}")

    best_val_auc = -1.0
    history = []

    print_section("Training frequency-aware model")

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            train=True,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            train=False,
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"train_loss={train_metrics['loss']:.6f} | "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"train_auc={train_metrics['auc']:.4f}"
        )

        print(
            f"val_loss={val_metrics['loss']:.6f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_auc={val_metrics['auc']:.4f} | "
            f"lr={current_lr:.7f}"
        )

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["accuracy"],
            "train_auc": train_metrics["auc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_auc": val_metrics["auc"],
            "lr": current_lr,
            "batch_size": args.batch_size,
            "image_size": args.image_size,
            "frequency_mode": args.frequency_mode,
            "freq_dim": args.freq_dim,
            "dropout": args.dropout,
            "load_baseline_rgb": args.load_baseline_rgb,
        }

        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "args": vars(args),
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train frequency-aware RGB + FFT deepfake detector."
    )

    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--freq_dim", type=int, default=256)
    parser.add_argument(
        "--frequency_mode",
        type=str,
        default="fft",
        choices=["fft", "high_fft"],
    )

    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_ratio", type=float, default=0.1)

    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--load_baseline_rgb", action="store_true")

    args = parser.parse_args()
    main(args)