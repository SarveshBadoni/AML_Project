import sys
import argparse
from pathlib import Path
from typing import Optional, List, Dict

import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import CHECKPOINTS_DIR, FACES_DIR, METADATA_DIR
from src.model_frequency import build_frequency_model
from src.explainability_utils import (
    load_rgb_image,
    resize_rgb,
    image_to_tensor,
    GradCAM,
    make_explanation_panel,
    ask_ollama_llava,
    build_llava_prompt,
)


FAKE_FOLDERS = [
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
    "FaceShifter",
    "DeepFakeDetection",
]


def get_target_layer(model):
    """
    For FrequencyAwareEfficientNetB4:
        RGB branch is model.rgb_features.

    We use the final EfficientNet feature block for Grad-CAM.
    """
    if hasattr(model, "rgb_features"):
        return model.rgb_features[-1]

    raise AttributeError(
        "Could not find model.rgb_features. "
        "This script is intended for the frequency-aware model."
    )


def load_frequency_checkpoint(
    checkpoint_path: Path,
    device: str,
):
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    args = ckpt.get("args", {})

    model = build_frequency_model(
        pretrained_backbone=False,
        freq_dim=args.get("freq_dim", 256),
        dropout=args.get("dropout", 0.4),
        frequency_mode=args.get("frequency_mode", "fft"),
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    return model, ckpt


def collect_images_from_folder(
    folder_name: str,
    label: int,
    max_images: int,
    max_per_video: int,
) -> List[Dict]:
    root = FACES_DIR / folder_name

    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {root}")

    rows = []
    video_dirs = sorted([p for p in root.iterdir() if p.is_dir()])

    for video_dir in video_dirs:
        image_paths = sorted(video_dir.glob("*.jpg"))

        if max_per_video > 0:
            image_paths = image_paths[:max_per_video]

        for image_path in image_paths:
            rows.append(
                {
                    "image_path": str(image_path),
                    "folder_name": folder_name,
                    "video_name": video_dir.name,
                    "frame_stem": image_path.stem,
                    "label": label,
                }
            )

            if max_images > 0 and len(rows) >= max_images:
                return rows

    return rows


def build_default_sample_dataframe(
    max_real: int,
    max_fake_per_folder: int,
    max_per_video: int,
) -> pd.DataFrame:
    rows = []

    rows.extend(
        collect_images_from_folder(
            folder_name="original",
            label=0,
            max_images=max_real,
            max_per_video=max_per_video,
        )
    )

    for fake_folder in FAKE_FOLDERS:
        rows.extend(
            collect_images_from_folder(
                folder_name=fake_folder,
                label=1,
                max_images=max_fake_per_folder,
                max_per_video=max_per_video,
            )
        )

    df = pd.DataFrame(rows)

    if len(df) == 0:
        raise RuntimeError("No explanation samples found.")

    return df


def build_sample_dataframe_from_csv(
    csv_path: Path,
    max_samples: int,
    strategy: str,
) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = ["image_path"]

    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"Required column '{col}' not found in {csv_path}")

    if "label" not in df.columns:
        df["label"] = -1

    if "prob_fake" in df.columns:
        if strategy == "high_conf_fake":
            df = df.sort_values("prob_fake", ascending=False)
        elif strategy == "high_conf_real":
            df = df.sort_values("prob_fake", ascending=True)
        elif strategy == "uncertain":
            df["uncertainty"] = (df["prob_fake"] - 0.5).abs()
            df = df.sort_values("uncertainty", ascending=True)
        elif strategy == "mixed":
            high_fake = df.sort_values("prob_fake", ascending=False).head(max_samples // 3)
            high_real = df.sort_values("prob_fake", ascending=True).head(max_samples // 3)
            uncertain = df.assign(
                uncertainty=(df["prob_fake"] - 0.5).abs()
            ).sort_values("uncertainty", ascending=True).head(
                max_samples - len(high_fake) - len(high_real)
            )
            df = pd.concat([high_fake, high_real, uncertain], axis=0)
        else:
            raise ValueError(
                "strategy must be one of: high_conf_fake, high_conf_real, uncertain, mixed"
            )

    if max_samples > 0:
        df = df.head(max_samples)

    return df.reset_index(drop=True)


def explain_one_image(
    model,
    gradcam,
    image_path: Path,
    true_label: Optional[int],
    image_size: int,
    device: str,
    output_dir: Path,
    ollama_model: str,
    ollama_host: str,
    use_llava: bool,
):
    image_rgb = load_rgb_image(image_path)
    image_rgb = resize_rgb(image_rgb, image_size)

    tensor = image_to_tensor(image_rgb).unsqueeze(0).to(device)

    cam, prob_fake = gradcam(tensor, target_class="fake")

    safe_stem = image_path.stem
    parent_name = image_path.parent.name
    grandparent_name = image_path.parent.parent.name

    out_base = f"{grandparent_name}_{parent_name}_{safe_stem}"

    panel_path = output_dir / f"{out_base}_explanation.png"
    text_path = output_dir / f"{out_base}_llava.txt"

    make_explanation_panel(
        image_rgb=image_rgb,
        cam=cam,
        prob_fake=prob_fake,
        true_label=true_label,
        output_path=panel_path,
    )

    llava_response = ""

    if use_llava:
        prompt = build_llava_prompt(
            prob_fake=prob_fake,
            true_label=true_label,
            image_path=image_path,
        )

        llava_response = ask_ollama_llava(
            image_path=panel_path,
            prompt=prompt,
            model_name=ollama_model,
            host=ollama_host,
        )

        with open(text_path, "w", encoding="utf-8") as f:
            f.write(llava_response + "\n")

    return {
        "image_path": str(image_path),
        "true_label": true_label,
        "prob_fake": prob_fake,
        "pred_label": int(prob_fake >= 0.5),
        "panel_path": str(panel_path),
        "llava_text_path": str(text_path) if use_llava else "",
        "llava_response": llava_response,
    }


def main(args):
    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"

    if args.checkpoint_path is not None:
        checkpoint_path = Path(args.checkpoint_path)
    else:
        checkpoint_path = CHECKPOINTS_DIR / "frequency" / args.checkpoint_name

    print("=" * 60)
    print("Loading frequency-aware model")
    print("=" * 60)

    model, ckpt = load_frequency_checkpoint(checkpoint_path, device)

    print(f"Device          : {device}")
    print(f"Checkpoint path : {checkpoint_path}")
    print(f"Checkpoint epoch: {ckpt.get('epoch', 'N/A')}")
    print(f"Checkpoint args : {ckpt.get('args', {})}")

    target_layer = get_target_layer(model)
    gradcam = GradCAM(model=model, target_layer=target_layer)

    output_dir = Path(args.output_dir)

    if not output_dir.is_absolute():
        output_dir = METADATA_DIR / output_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Building explanation sample list")
    print("=" * 60)

    if args.csv_path is not None:
        df = build_sample_dataframe_from_csv(
            csv_path=Path(args.csv_path),
            max_samples=args.max_samples,
            strategy=args.strategy,
        )
    else:
        df = build_default_sample_dataframe(
            max_real=args.max_real,
            max_fake_per_folder=args.max_fake_per_folder,
            max_per_video=args.max_per_video,
        )

        if args.max_samples > 0:
            df = df.head(args.max_samples)

    print(f"Samples selected: {len(df)}")
    print(f"Output dir      : {output_dir}")
    print(f"Use LLaVA       : {args.use_llava}")
    print(f"Ollama model    : {args.ollama_model}")
    print(f"Ollama host     : {args.ollama_host}")

    rows = []

    print("=" * 60)
    print("Generating explanations")
    print("=" * 60)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Explaining"):
        image_path = Path(row["image_path"])

        label_value = row.get("label", -1)
        true_label = None if int(label_value) < 0 else int(label_value)

        try:
            result = explain_one_image(
                model=model,
                gradcam=gradcam,
                image_path=image_path,
                true_label=true_label,
                image_size=args.image_size,
                device=device,
                output_dir=output_dir,
                ollama_model=args.ollama_model,
                ollama_host=args.ollama_host,
                use_llava=args.use_llava,
            )

            rows.append(result)

        except Exception as e:
            rows.append(
                {
                    "image_path": str(image_path),
                    "true_label": true_label,
                    "prob_fake": None,
                    "pred_label": None,
                    "panel_path": "",
                    "llava_text_path": "",
                    "llava_response": f"ERROR: {type(e).__name__}: {e}",
                }
            )

    gradcam.close()

    summary_df = pd.DataFrame(rows)
    summary_path = output_dir / "explanation_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("=" * 60)
    print("Finished")
    print("=" * 60)
    print(f"Saved summary: {summary_path}")
    print(f"Saved panels : {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM + Ollama LLaVA explanations for frequency-aware model."
    )

    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--image_size", type=int, default=224)

    parser.add_argument(
        "--checkpoint_name",
        type=str,
        default="best_frequency.pt",
        choices=["best_frequency.pt", "last_frequency.pt"],
    )

    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Optional explicit checkpoint path. Overrides --checkpoint_name.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="frequency_llava_explanations",
    )

    parser.add_argument(
        "--csv_path",
        type=str,
        default=None,
        help=(
            "Optional prediction CSV with image_path, label, prob_fake columns. "
            "Useful after evaluation."
        ),
    )

    parser.add_argument(
        "--strategy",
        type=str,
        default="mixed",
        choices=["high_conf_fake", "high_conf_real", "uncertain", "mixed"],
    )

    parser.add_argument("--max_samples", type=int, default=12)
    parser.add_argument("--max_real", type=int, default=3)
    parser.add_argument("--max_fake_per_folder", type=int, default=2)
    parser.add_argument("--max_per_video", type=int, default=1)

    parser.add_argument("--use_llava", action="store_true")
    parser.add_argument("--ollama_model", type=str, default="llava")
    parser.add_argument("--ollama_host", type=str, default="http://localhost:11434")

    args = parser.parse_args()
    main(args)