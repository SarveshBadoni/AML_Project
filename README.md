# AML Project: Generalizable Deepfake Detection with Frequency-Aware Explainability

This repository contains an AML course project on deepfake detection. The project reproduces the baseline pipeline from the paper:

> **From Specificity to Generality: Revisiting Generalizable Artifacts in Detecting Face Deepfakes**

Along with the reproduction, this project adds two extensions:

1. **Frequency-domain extension** using FFT features with the baseline detector.
2. **Explainability module** using Grad-CAM, FFT visualization, and Ollama/LLaVA-generated explanations.

The final practical comparison in this project includes:

- Baseline EfficientNet-B4 detector
- AFFS module
- RCR module
- Baseline + FFT frequency-domain extension
- Grad-CAM + FFT + LLaVA explainability

---

## 1. Repository Structure

```text
.
├── checkpoints
│   ├── affs
│   ├── autoencoder
│   ├── baseline
│   ├── frequency
│   └── rcr
├── data
│   ├── processed
│   │   ├── faces
│   │   ├── frames
│   │   ├── landmarks
│   │   ├── masks
│   │   ├── metadata
│   │   ├── pseudofakes
│   │   └── recon
│   ├── raw
│   │   └── FaceForensics++_C23
│   └── splits
├── inference_visualization.ipynb
├── notebooks
├── pretrained
│   └── shape_predictor_81_face_landmarks.dat
├── Real-ESRGAN
├── requirements.txt
├── scripts
│   ├── evaluate_affs_ffpp.py
│   ├── evaluate_baseline_ffpp.py
│   ├── evaluate_frequency_ffpp.py
│   ├── evaluate_rcr_ffpp.py
│   ├── explain_frequency_llava.py
│   ├── extract_faces.py
│   ├── extract_frames.py
│   ├── extract_landmarks.py
│   ├── generate_masks.py
│   ├── generate_pseudofakes.py
│   ├── init_affs.py
│   ├── precompute_ae_recon.py
│   ├── precompute_sr_recon.py
│   ├── prepare_data.py
│   ├── prepare_ffpp_eval_faces.py
│   ├── train_affs.py
│   ├── train_autoencoder.py
│   ├── train_baseline.py
│   ├── train_frequency.py
│   └── train_rcr.py
└── src
    ├── ae_model.py
    ├── affs.py
    ├── config.py
    ├── dataset.py
    ├── explainability_utils.py
    ├── frequency_utils.py
    ├── gradcam_utils.py
    ├── loss_rcr.py
    ├── model_affs.py
    ├── model_affs_rcr.py
    ├── model_frequency.py
    ├── model.py
    └── utils.py
```

---

## 2. Hardware and Software Used

The project was developed and tested with:

- Ubuntu/Linux environment
- Python 3.12 virtual environment
- NVIDIA GPU
- CUDA-enabled PyTorch
- RTX 3060 12 GB during development
- FaceForensics++ C23 dataset
- Real-ESRGAN for super-resolution reconstruction
- Ollama + LLaVA for explanation generation

For long training jobs, use `tmux`.

---

## 3. Clone the Repository

```bash
git clone https://github.com/SarveshBadoni/AML_Project.git
cd AML_Project
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Upgrade pip:

```bash
pip install --upgrade pip setuptools wheel
```

Install PyTorch CUDA wheels first:

```bash
pip install torch==2.2.2+cu121 torchvision==0.17.2+cu121 torchaudio==2.2.2+cu121 \
  --index-url https://download.pytorch.org/whl/cu121
```

Then install the remaining requirements:

```bash
pip install -r requirements.txt
```

If `dlib` installation fails, install system dependencies first:

```bash
sudo apt update
sudo apt install -y build-essential cmake libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev
pip install dlib
```

---

## 4. Dataset Setup

### 4.1 Download FaceForensics++ C23 from Kaggle

Dataset used:

```text
https://www.kaggle.com/datasets/xdxd003/ff-c23
```

Install and configure Kaggle:

```bash
pip install kaggle
mkdir -p ~/.kaggle
```

Place your Kaggle API token at:

```text
~/.kaggle/kaggle.json
```

Set permissions:

```bash
chmod 600 ~/.kaggle/kaggle.json
```

Download the dataset:

```bash
mkdir -p data/raw
kaggle datasets download -d xdxd003/ff-c23 -p data/raw
```

Unzip:

```bash
unzip data/raw/ff-c23.zip -d data/raw/FaceForensics++_C23
```

Expected raw data folder:

```text
data/raw/FaceForensics++_C23
```

The dataset should contain folders such as:

```text
original
Deepfakes
Face2Face
FaceSwap
NeuralTextures
FaceShifter
DeepFakeDetection
csv
```

---

## 5. Pretrained Landmark Model

This project uses an 81-point dlib landmark predictor.

Expected file:

```text
pretrained/shape_predictor_81_face_landmarks.dat
```

Place the file manually in the `pretrained/` directory.

Expected structure:

```text
pretrained/
└── shape_predictor_81_face_landmarks.dat
```

---

## 6. Real-ESRGAN Setup

The project uses Real-ESRGAN for the super-resolution reconstruction branch.

Clone Real-ESRGAN inside the project root if it is not already present:

```bash
git clone https://github.com/xinntao/Real-ESRGAN.git
cd Real-ESRGAN
pip install -r requirements.txt
python setup.py develop
cd ..
```

Download the Real-ESRGAN x4 model weights and place them at:

```text
Real-ESRGAN/weights/RealESRGAN_x4plus.pth
```

Expected structure:

```text
Real-ESRGAN/
└── weights
    └── RealESRGAN_x4plus.pth
```

If Real-ESRGAN dependency conflicts occur with recent `torchvision`, install the provided requirements from this repository first and then install Real-ESRGAN in editable mode.

---

## 7. Data Preprocessing Pipeline

Run preprocessing in the following order.

### 7.1 Extract Frames

```bash
python scripts/extract_frames.py
```

This creates:

```text
data/processed/frames
```

### 7.2 Extract Face Crops

```bash
python scripts/extract_faces.py
```

This creates:

```text
data/processed/faces
```

Face extraction uses MTCNN as a practical implementation choice.

### 7.3 Extract Landmarks

```bash
python scripts/extract_landmarks.py
```

This creates:

```text
data/processed/landmarks
```

### 7.4 Generate Masks

```bash
python scripts/generate_masks.py
```

This creates multiple mask types:

```text
data/processed/masks/macro_81
data/processed/masks/macro_4
data/processed/masks/micro_eye
data/processed/masks/micro_mouth
data/processed/masks/micro_eye_mouth
```

### 7.5 Train Autoencoder

```bash
python scripts/train_autoencoder.py
```

Checkpoints are saved to:

```text
checkpoints/autoencoder
```

### 7.6 Precompute Autoencoder Reconstructions

```bash
python scripts/precompute_ae_recon.py
```

Output:

```text
data/processed/recon
```

### 7.7 Precompute Super-Resolution Reconstructions

```bash
python scripts/precompute_sr_recon.py
```

This uses Real-ESRGAN and saves SR reconstructions in the processed reconstruction directory.

### 7.8 Generate FIA-USA-Style Pseudo-Fakes

```bash
python scripts/generate_pseudofakes.py
```

Output:

```text
data/processed/pseudofakes/original
```

---

## 8. Training

Use `tmux` for long training runs:

```bash
tmux new -s aml_train
```

### 8.1 Train Baseline

```bash
python scripts/train_baseline.py \
  --device cuda \
  --epochs 20 \
  --batch_size 16 \
  --num_workers 4
```

Checkpoints:

```text
checkpoints/baseline/best_baseline.pt
checkpoints/baseline/last_baseline.pt
```

### 8.2 Initialize AFFS

```bash
python scripts/init_affs.py
```

Selected AFFS channels are saved to:

```text
data/processed/metadata/affs/selected_channels_efficientnet_b4.pt
```

### 8.3 Train AFFS

```bash
python scripts/train_affs.py \
  --device cuda \
  --pretrained \
  --epochs 20 \
  --batch_size 16 \
  --num_workers 4
```

Checkpoints:

```text
checkpoints/affs/best_affs.pt
checkpoints/affs/last_affs.pt
```

### 8.4 Train RCR

```bash
python scripts/train_rcr.py \
  --device cuda \
  --pretrained \
  --load_affs_weights \
  --epochs 20 \
  --batch_size 16 \
  --num_workers 4 \
  --lr 3e-4 \
  --lambda_bce 1.0 \
  --lambda_pcr 2.5 \
  --lambda_icr 0.25 \
  --temperature 0.7 \
  --boundary_kernel 3 \
  --max_pairs_per_image 256
```

Checkpoints:

```text
checkpoints/rcr/best_rcr.pt
checkpoints/rcr/last_rcr.pt
```

Note: In this reproduction, RCR was implemented and evaluated, but transfer performance was weaker than the baseline and frequency extension.

### 8.5 Train Baseline + Frequency Extension

This is the proposed frequency-domain novelty model.

```bash
python scripts/train_frequency.py \
  --device cuda \
  --pretrained \
  --load_baseline_rgb \
  --epochs 20 \
  --batch_size 16 \
  --num_workers 4 \
  --lr 1e-4 \
  --weight_decay 1e-4 \
  --dropout 0.4 \
  --freq_dim 256 \
  --frequency_mode fft
```

Checkpoints:

```text
checkpoints/frequency/best_frequency.pt
checkpoints/frequency/last_frequency.pt
```

This model uses:

- RGB EfficientNet-B4 baseline branch
- FFT log-magnitude frequency branch
- Feature fusion before binary classification

---

## 9. Evaluation

### 9.1 Evaluate Baseline on FF++

```bash
python scripts/evaluate_baseline_ffpp.py \
  --device cuda \
  --checkpoint_name best_baseline.pt \
  --batch_size 32 \
  --num_workers 4
```

### 9.2 Evaluate AFFS on FF++

```bash
python scripts/evaluate_affs_ffpp.py \
  --device cuda \
  --checkpoint_name best_affs.pt \
  --batch_size 32 \
  --num_workers 4
```

### 9.3 Evaluate RCR on FF++

```bash
python scripts/evaluate_rcr_ffpp.py \
  --device cuda \
  --checkpoint_name best_rcr.pt \
  --batch_size 32 \
  --num_workers 4
```

### 9.4 Evaluate Frequency Model on FF++

```bash
python scripts/evaluate_frequency_ffpp.py \
  --device cuda \
  --checkpoint_name best_frequency.pt \
  --batch_size 32 \
  --num_workers 4
```

The frequency model summary is saved to:

```text
data/processed/metadata/frequency_ffpp_eval_summary.csv
```

---

## 10. Inference Notebook

Final inference is provided through:

```text
inference_visualization.ipynb
```

The notebook supports inference on at least three user-editable images.

It shows predictions from:

- Baseline
- AFFS
- RCR
- Baseline + Frequency

It also shows:

- model fake probabilities
- final prediction labels
- Grad-CAM visualization for the frequency model
- FFT frequency visualization
- Ollama/LLaVA natural-language explanation

### How to Use

Start Jupyter:

```bash
cd AML_Project
source .venv/bin/activate
jupyter notebook
```

Open:

```text
inference_visualization.ipynb
```

Edit the image paths in the image selection cell, for example:

```python
IMAGE_SPECS = [
    {
        "name": "real_example",
        "path": "data/processed/faces/original/000/frame_000000.jpg",
        "true_label": 0,
    },
    {
        "name": "deepfake_example",
        "path": "data/processed/faces/Deepfakes/000_003/frame_000000.jpg",
        "true_label": 1,
    },
    {
        "name": "faceshifter_example",
        "path": "data/processed/faces/FaceShifter/000_003/frame_000000.jpg",
        "true_label": 1,
    },
]
```

Then run all cells.

---

## 11. Ollama + LLaVA Setup for Explainability

The explainability module uses local Ollama with the LLaVA vision-language model.

### 11.1 Install Ollama

Install Ollama from:

```text
https://ollama.com/
```

On Linux, the usual installation command is:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### 11.2 Pull LLaVA

```bash
ollama pull llava
```

Check that the model is available:

```bash
ollama list
```

Expected output should include:

```text
llava:latest
```

### 11.3 Start Ollama Server

```bash
ollama serve
```

If you see:

```text
bind: address already in use
```

that usually means Ollama is already running.

Test the API:

```bash
curl http://localhost:11434/api/generate \
  -d '{
    "model": "llava",
    "prompt": "Say hello in one short sentence.",
    "stream": false
  }'
```

You should receive a JSON response containing a `response` field.

---

## 12. Generate Grad-CAM + LLaVA Explanations

After training the frequency model, run:

```bash
python scripts/explain_frequency_llava.py \
  --device cuda \
  --checkpoint_name best_frequency.pt \
  --max_samples 12 \
  --output_dir frequency_llava_final \
  --use_llava \
  --ollama_model llava
```

Outputs are saved under:

```text
data/processed/metadata/frequency_llava_final
```

Each sample gets:

- explanation panel PNG
- LLaVA text explanation
- summary CSV

The explanation panel includes:

1. Original face crop
2. FFT log-magnitude visualization
3. Grad-CAM heatmap
4. Grad-CAM overlay

Important: LLaVA is used only to convert the visual explanation into readable text. The model prediction comes from the trained detector, not from LLaVA.

---

## 13. Project Results Summary

The baseline model reproduced strong transfer behavior on FF++ manipulation folders.

The AFFS module was reproduced and gave mixed transfer performance.

The RCR module was implemented and evaluated, but in this reproduction it did not improve transfer performance.

The proposed frequency-domain extension showed useful gains on several manipulation types. In particular, the frequency model improved over the baseline on:

- FaceSwap
- FaceShifter
- DeepFakeDetection

This supports the idea that frequency-domain artifacts can complement RGB spatial features for generalizable deepfake detection, although the improvement is manipulation-dependent.

---

## 14. Important Notes

1. Dataset files are not included in the repository.
2. Checkpoint files may be too large for GitHub. If not committed, place them manually inside the expected checkpoint folders.
3. Real-ESRGAN weights are not guaranteed to be included. Place them manually if needed.
4. The dlib 81-point landmark model must be placed in `pretrained/`.
5. Run long preprocessing and training commands inside `tmux`.
6. Always evaluate `best_*.pt` checkpoints, not `last_*.pt`, unless intentionally debugging.

---

## 15. Common Issues

### CUDA out of memory

Reduce batch size:

```bash
--batch_size 8
```

or:

```bash
--batch_size 12
```

### Real-ESRGAN import errors

Reinstall Real-ESRGAN:

```bash
cd Real-ESRGAN
pip install -r requirements.txt
python setup.py develop
cd ..
```

### Ollama no response

Check server:

```bash
curl http://localhost:11434/api/generate \
  -d '{"model":"llava","prompt":"hello","stream":false}'
```

If this fails, start Ollama:

```bash
ollama serve
```

### LLaVA gives incorrect wording

The detector output should be treated as ground truth for the explanation text. If the LLaVA text contradicts the numeric prediction, use the numeric prediction and regenerate with a stricter prompt.

