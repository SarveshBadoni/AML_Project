import sys
import argparse
import subprocess
from pathlib import Path

import pandas as pd

# Make src importable when running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import METADATA_DIR
from src.utils import ensure_dir, print_section


FAKE_FOLDERS = [
    # "Deepfakes",
    # "Face2Face",
    # "FaceSwap",
    # "NeuralTextures",
    # "FaceShifter",
    # "DeepFakeDetection",
    # "DFD",
    "DFD_original",
]


def run_command_live(cmd, cwd=None):
    """
    Run a command while streaming stdout/stderr live to terminal.
    """
    process = subprocess.Popen(
        cmd,
        cwd=cwd,
    )
    process.wait()
    return process.returncode


def main(args):
    ensure_dir(METADATA_DIR)

    logs = []

    print_section("Starting FF++ evaluation preprocessing")

    for folder_name in FAKE_FOLDERS:
        print_section(f"Processing folder: {folder_name}")

        frame_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "extract_frames.py"),
            "--only_class",
            folder_name,
            "--sample_every",
            str(args.sample_every),
            "--max_frames",
            str(args.max_frames),
        ]
        if args.overwrite:
            frame_cmd.append("--overwrite")

        print("Running frame extraction:")
        print(" ".join(frame_cmd))
        frame_returncode = run_command_live(frame_cmd, cwd=str(PROJECT_ROOT))
        frame_ok = frame_returncode == 0
        print(f"Frame extraction return code: {frame_returncode}")

        face_returncode = None
        face_ok = False

        if frame_ok:
            face_cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "extract_faces.py"),
                "--only_class",
                folder_name,
                "--device",
                args.device,
            ]
            if args.overwrite:
                face_cmd.append("--overwrite")

            print("Running face extraction:")
            print(" ".join(face_cmd))
            face_returncode = run_command_live(face_cmd, cwd=str(PROJECT_ROOT))
            face_ok = face_returncode == 0
            print(f"Face extraction return code: {face_returncode}")

        logs.append(
            {
                "folder_name": folder_name,
                "frame_returncode": frame_returncode,
                "frame_status": "done" if frame_ok else "failed",
                "face_returncode": face_returncode,
                "face_status": "done" if face_ok else ("not_run" if not frame_ok else "failed"),
            }
        )

    logs_df = pd.DataFrame(logs)

    log_path = METADATA_DIR / "ffpp_eval_preprocessing_log.csv"
    logs_df.to_csv(log_path, index=False)

    print_section("Finished")
    print(f"Saved log: {log_path}")
    print(logs_df[["folder_name", "frame_status", "face_status"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare FaceForensics++ fake folders for evaluation.")
    parser.add_argument("--sample_every", type=int, default=10, help="Save every Nth frame")
    parser.add_argument("--max_frames", type=int, default=30, help="Maximum frames per video")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")

    args = parser.parse_args()
    main(args)