import sys
from pathlib import Path

import pandas as pd

# Make src importable when running from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import (
    CSV_DIR,
    FAKE_FOLDERS,
    FFPP_FOLDERS,
    LABEL_MAP,
    METADATA_DIR,
    RANDOM_SEED,
    RAW_DATA_ROOT,
    VIDEO_EXTENSIONS,
)
from src.utils import ensure_dir, list_files, print_dict, print_section, save_json, set_seed


def check_raw_structure():
    """
    Verify that the expected FaceForensics++ folders exist.
    """
    print_section("Checking raw dataset structure")

    missing = []
    for folder_name in FFPP_FOLDERS:
        folder_path = RAW_DATA_ROOT / folder_name
        exists = folder_path.exists()
        print(f"{folder_name:<20} -> {'FOUND' if exists else 'MISSING'}")
        if not exists:
            missing.append(folder_name)

    csv_exists = CSV_DIR.exists()
    print(f"{'csv':<20} -> {'FOUND' if csv_exists else 'MISSING'}")
    if not csv_exists:
        missing.append("csv")

    if missing:
        raise FileNotFoundError(
            f"Missing required dataset folders: {missing}\n"
            f"Expected dataset root: {RAW_DATA_ROOT}"
        )

    print("\nRaw dataset structure looks correct.")


def collect_video_metadata():
    """
    Scan all dataset folders and collect metadata for every video.
    """
    print_section("Collecting video metadata")

    records = []
    class_counts = {}

    for folder_name in FFPP_FOLDERS:
        folder_path = RAW_DATA_ROOT / folder_name
        video_files = list_files(folder_path, extensions=VIDEO_EXTENSIONS, recursive=False)

        class_counts[folder_name] = len(video_files)

        for video_path in video_files:
            records.append(
                {
                    "video_name": video_path.stem,
                    "file_name": video_path.name,
                    "relative_path": str(video_path.relative_to(PROJECT_ROOT)),
                    "absolute_path": str(video_path.resolve()),
                    "source_folder": folder_name,
                    "label": LABEL_MAP[folder_name],
                    "is_real": 1 if folder_name == "original" else 0,
                    "is_fake": 0 if folder_name == "original" else 1,
                    "file_extension": video_path.suffix.lower(),
                }
            )

    print("Video count by folder:")
    print_dict(class_counts)

    total_videos = sum(class_counts.values())
    total_real = class_counts.get("original", 0)
    total_fake = sum(class_counts.get(folder, 0) for folder in FAKE_FOLDERS)

    print("\nDataset totals:")
    print(f"Total videos: {total_videos}")
    print(f"Real videos : {total_real}")
    print(f"Fake videos : {total_fake}")

    df = pd.DataFrame(records)
    return df, class_counts


def inspect_csv_folder():
    """
    Scan metadata CSV files provided with FaceForensics++.
    """
    print_section("Inspecting csv folder")

    csv_files = list_files(CSV_DIR, extensions=[".csv"], recursive=False)
    print(f"Number of CSV files found: {len(csv_files)}")

    csv_info = []
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
            rows, cols = df.shape
        except Exception:
            rows, cols = None, None

        csv_info.append(
            {
                "file_name": csv_path.name,
                "relative_path": str(csv_path.relative_to(PROJECT_ROOT)),
                "rows": rows,
                "columns": cols,
            }
        )

    for item in csv_info:
        print(
            f"{item['file_name']:<30} rows={item['rows']} cols={item['columns']}"
        )

    return csv_info


def save_outputs(metadata_df, class_counts, csv_info):
    """
    Save metadata CSV and summary JSON.
    """
    print_section("Saving outputs")

    ensure_dir(METADATA_DIR)

    metadata_csv_path = METADATA_DIR / "all_videos_metadata.csv"
    summary_json_path = METADATA_DIR / "dataset_summary.json"

    metadata_df = metadata_df.sort_values(
        by=["source_folder", "video_name"]
    ).reset_index(drop=True)
    metadata_df.to_csv(metadata_csv_path, index=False)

    summary = {
        "raw_data_root": str(RAW_DATA_ROOT.resolve()),
        "total_videos": int(len(metadata_df)),
        "total_real": int((metadata_df["is_real"] == 1).sum()),
        "total_fake": int((metadata_df["is_fake"] == 1).sum()),
        "class_counts": class_counts,
        "num_csv_files": len(csv_info),
        "csv_files": csv_info,
        "random_seed": RANDOM_SEED,
    }

    save_json(summary, summary_json_path)

    print(f"Saved metadata CSV : {metadata_csv_path}")
    print(f"Saved summary JSON : {summary_json_path}")


def main():
    set_seed(RANDOM_SEED)

    check_raw_structure()
    metadata_df, class_counts = collect_video_metadata()
    csv_info = inspect_csv_folder()
    save_outputs(metadata_df, class_counts, csv_info)

    print_section("Done")
    print("Dataset preparation completed successfully.")


if __name__ == "__main__":
    main()