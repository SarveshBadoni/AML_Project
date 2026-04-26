from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_ROOT / "data"
RAW_DATA_ROOT = DATA_ROOT / "raw" / "FaceForensics++_C23"
PROCESSED_DATA_ROOT = DATA_ROOT / "processed"

FRAMES_DIR = PROCESSED_DATA_ROOT / "frames"
FACES_DIR = PROCESSED_DATA_ROOT / "faces"
LANDMARKS_DIR = PROCESSED_DATA_ROOT / "landmarks"
MASKS_DIR = PROCESSED_DATA_ROOT / "masks"
RECON_DIR = PROCESSED_DATA_ROOT / "recon"
METADATA_DIR = PROCESSED_DATA_ROOT / "metadata"
PRETRAINED_DIR = PROJECT_ROOT / "pretrained"
DLIB_81_LANDMARK_PATH = PRETRAINED_DIR / "shape_predictor_81_face_landmarks.dat"

SPLITS_DIR = DATA_ROOT / "splits"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = OUTPUTS_DIR / "logs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Dataset folders
FFPP_FOLDERS = [
    "original",
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
    "FaceShifter",
    "DeepFakeDetection",
    "DFD",
    "DFD_original",
]

REAL_FOLDERS = ["original", "DFD_original"]

FAKE_FOLDERS = [
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
    "FaceShifter",
    "DeepFakeDetection",
    "DFD",
]

CSV_DIR = RAW_DATA_ROOT / "csv"

# File extensions
VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv"]
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]

# Labels
LABEL_MAP = {
    "original": 0,
    "DFD_original": 0,
    "Deepfakes": 1,
    "Face2Face": 1,
    "FaceSwap": 1,
    "NeuralTextures": 1,
    "FaceShifter": 1,
    "DeepFakeDetection": 1,
    "DFD": 1,
}

# Misc
RANDOM_SEED = 42