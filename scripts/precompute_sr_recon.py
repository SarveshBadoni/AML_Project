import sys
import argparse
import subprocess
from pathlib import Path

import pandas as pd
from tqdm import tqdm
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import FACES_DIR, RECON_DIR, METADATA_DIR
from src.utils import ensure_dir, print_section


def collect_video_dirs(class_name="original", limit_videos=-1):
    class_dir = FACES_DIR / class_name
    if not class_dir.exists():
        raise FileNotFoundError(f"Face directory not found: {class_dir}")

    video_dirs = sorted([p for p in class_dir.iterdir() if p.is_dir()])
    if limit_videos > 0:
        video_dirs = video_dirs[:limit_videos]

    return video_dirs


def count_outputs(directory: Path):
    if not directory.exists():
        return 0
    return len(list(directory.glob("*")))


def run_realesrgan_on_folder(
    realesrgan_repo: Path,
    input_dir: Path,
    output_dir: Path,
    model_name: str = "RealESRGAN_x4plus",
    outscale: float = 1.0,
):
    ensure_dir(output_dir)

    cmd = [
        sys.executable,
        "inference_realesrgan.py",
        "-n",
        model_name,
        "-i",
        str(input_dir),
        "-o",
        str(output_dir),
        "--outscale",
        str(outscale),
    ]

    result = subprocess.run(
        cmd,
        cwd=str(realesrgan_repo),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result


def main(args):
    realesrgan_repo = Path(args.realesrgan_repo).resolve()
    if not realesrgan_repo.exists():
        raise FileNotFoundError(f"Real-ESRGAN repo not found: {realesrgan_repo}")

    infer_script = realesrgan_repo / "inference_realesrgan.py"
    if not infer_script.exists():
        raise FileNotFoundError(f"inference_realesrgan.py not found in: {realesrgan_repo}")

    print_section("Collecting face video folders")
    video_dirs = collect_video_dirs(class_name="original", limit_videos=args.limit_videos)
    if len(video_dirs) == 0:
        raise RuntimeError("No original face folders found.")

    print(f"Total original video folders: {len(video_dirs)}")

    output_root = RECON_DIR / "sr" / "original"
    ensure_dir(output_root)

    logs = []

    print_section("Running Real-ESRGAN folder by folder")
    for video_dir in tqdm(video_dirs, desc="SR recon folders"):
        video_name = video_dir.name
        out_dir = output_root / video_name

        if out_dir.exists() and count_outputs(out_dir) > 0 and not args.overwrite:
            logs.append(
                {
                    "video_name": video_name,
                    "input_dir": str(video_dir),
                    "output_dir": str(out_dir),
                    "status": "skipped_exists",
                    "num_outputs": count_outputs(out_dir),
                    "returncode": 0,
                    "error": "",
                }
            )
            continue

        if out_dir.exists() and args.overwrite:
            for p in out_dir.glob("*"):
                p.unlink()

        result = run_realesrgan_on_folder(
            realesrgan_repo=realesrgan_repo,
            input_dir=video_dir,
            output_dir=out_dir,
            model_name=args.model_name,
            outscale=args.outscale,
        )

        num_outputs = count_outputs(out_dir)
        status = "done" if result.returncode == 0 else "failed"

        logs.append(
            {
                "video_name": video_name,
                "input_dir": str(video_dir),
                "output_dir": str(out_dir),
                "status": status,
                "num_outputs": num_outputs,
                "returncode": result.returncode,
                "error": result.stderr.strip()[:2000],
            }
        )

    logs_df = pd.DataFrame(logs)

    print_section("Saving log")
    log_path = METADATA_DIR / "sr_reconstruction_log.csv"
    logs_df.to_csv(log_path, index=False)
    print(f"Saved log: {log_path}")

    print_section("Summary")
    total = len(logs_df)
    done = int((logs_df["status"] == "done").sum())
    skipped = int((logs_df["status"] == "skipped_exists").sum())
    failed = int((logs_df["status"] == "failed").sum())
    total_outputs = int(logs_df["num_outputs"].sum())

    print(f"Total video folders : {total}")
    print(f"Done                : {done}")
    print(f"Skipped             : {skipped}")
    print(f"Failed              : {failed}")
    print(f"Total output files  : {total_outputs}")

    print_section("Finished")
    print(f"SR reconstructions saved under: {output_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute SR reconstructions for original face crops using Real-ESRGAN.")
    parser.add_argument(
        "--realesrgan_repo",
        type=str,
        default=str(PROJECT_ROOT / "Real-ESRGAN"),
        help="Path to Real-ESRGAN repo",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="RealESRGAN_x4plus",
        help="Real-ESRGAN model name",
    )
    parser.add_argument(
        "--outscale",
        type=float,
        default=1.0,
        help="Final output scale",
    )
    parser.add_argument(
        "--limit_videos",
        type=int,
        default=-1,
        help="Limit number of original video folders for debugging",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing SR outputs",
    )

    args = parser.parse_args()
    main(args)