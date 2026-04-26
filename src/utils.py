import json
import random
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None


def ensure_dir(path):
    """
    Create directory if it does not already exist.
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def ensure_dirs(paths):
    """
    Create multiple directories.
    """
    for path in paths:
        ensure_dir(path)


def list_files(directory, extensions=None, recursive=False):
    """
    List files in a directory filtered by extensions.

    Args:
        directory (str or Path): Folder to scan.
        extensions (list[str] or None): File extensions to keep, e.g. ['.mp4'].
        recursive (bool): Whether to scan recursively.

    Returns:
        list[Path]: Sorted list of file paths.
    """
    directory = Path(directory)

    if not directory.exists():
        return []

    if recursive:
        files = [p for p in directory.rglob("*") if p.is_file()]
    else:
        files = [p for p in directory.iterdir() if p.is_file()]

    if extensions is not None:
        extensions = set(ext.lower() for ext in extensions)
        files = [p for p in files if p.suffix.lower() in extensions]

    return sorted(files)


def save_json(data, path):
    """
    Save dictionary/list to JSON.
    """
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def load_json(path):
    """
    Load JSON file.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed=42):
    """
    Set random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def print_section(title):
    """
    Pretty console section title.
    """
    line = "=" * 60
    print(f"\n{line}")
    print(title)
    print(line)


def print_dict(d):
    """
    Pretty-print dictionary line by line.
    """
    for key, value in d.items():
        print(f"{key}: {value}")