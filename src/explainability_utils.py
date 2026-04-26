import base64
import json
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional, Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


# ============================================================
# Image helpers
# ============================================================
def load_rgb_image(path: Path) -> np.ndarray:
    img_bgr = cv2.imread(str(path))

    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def resize_rgb(image_rgb: np.ndarray, image_size: int) -> np.ndarray:
    return cv2.resize(
        image_rgb,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA,
    )


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    image = image_rgb.astype(np.float32) / 255.0
    tensor = torch.from_numpy(image).permute(2, 0, 1)
    return tensor


def tensor_to_uint8_image(tensor: torch.Tensor) -> np.ndarray:
    """
    tensor: [3, H, W] or [1, 3, H, W], range roughly [0,1]
    output: RGB uint8 [H, W, 3]
    """
    if tensor.dim() == 4:
        tensor = tensor[0]

    arr = tensor.detach().cpu().float().clamp(0, 1)
    arr = arr.permute(1, 2, 0).numpy()
    arr = (arr * 255.0).round().astype(np.uint8)

    return arr


# ============================================================
# FFT visualization
# ============================================================
def make_fft_visualization(image_rgb: np.ndarray) -> np.ndarray:
    """
    Creates a displayable FFT log-magnitude image.

    Input:
        RGB uint8 image [H, W, 3]

    Output:
        RGB uint8 image [H, W, 3]
    """
    image = image_rgb.astype(np.float32) / 255.0

    fft_channels = []

    for c in range(3):
        fft = np.fft.fft2(image[:, :, c])
        fft = np.fft.fftshift(fft)
        mag = np.abs(fft)
        log_mag = np.log1p(mag)

        log_mag = log_mag - log_mag.min()
        log_mag = log_mag / (log_mag.max() + 1e-8)

        fft_channels.append(log_mag)

    fft_img = np.stack(fft_channels, axis=-1)
    fft_img = (fft_img * 255.0).round().astype(np.uint8)

    return fft_img


# ============================================================
# Grad-CAM
# ============================================================
class GradCAM:
    """
    Minimal Grad-CAM implementation.

    For binary fake detection:
        target_class="fake" uses the model logit directly.
        target_class="real" uses negative logit.

    This is suitable for models returning:
        logits
        or (logits, features)
        or {"logits": logits}
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_handle = self.target_layer.register_forward_hook(
            self._forward_hook
        )
        self.backward_handle = self.target_layer.register_full_backward_hook(
            self._backward_hook
        )

    def _forward_hook(self, module, inputs, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    @staticmethod
    def _extract_logits(outputs: torch.Tensor) -> torch.Tensor:
        if isinstance(outputs, dict):
            logits = outputs["logits"]
        elif isinstance(outputs, (tuple, list)):
            logits = outputs[0]
        else:
            logits = outputs

        return logits.view(-1)

    def __call__(
        self,
        image_tensor: torch.Tensor,
        target_class: str = "fake",
    ) -> Tuple[np.ndarray, float]:
        """
        image_tensor:
            [1, 3, H, W]

        returns:
            cam: [H, W], normalized to [0,1]
            prob_fake: float
        """
        if target_class not in ["fake", "real"]:
            raise ValueError("target_class must be 'fake' or 'real'")

        self.model.zero_grad(set_to_none=True)

        outputs = self.model(image_tensor)
        logits = self._extract_logits(outputs)

        logit = logits[0]
        prob_fake = torch.sigmoid(logit).item()

        if target_class == "fake":
            score = logit
        else:
            score = -logit

        score.backward(retain_graph=True)

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Grad-CAM hooks did not capture activations/gradients. "
                "Check target layer."
            )

        activations = self.activations.detach()
        gradients = self.gradients.detach()

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=image_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.detach().cpu().numpy(), prob_fake

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


def overlay_cam_on_image(
    image_rgb: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    image_rgb:
        RGB uint8 [H, W, 3]

    cam:
        float [H, W] in [0,1]

    output:
        RGB uint8 overlay
    """
    cam_uint8 = (cam * 255.0).round().astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    overlay = (
        alpha * heatmap_rgb.astype(np.float32)
        + (1.0 - alpha) * image_rgb.astype(np.float32)
    )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    return overlay


def make_explanation_panel(
    image_rgb: np.ndarray,
    cam: np.ndarray,
    prob_fake: float,
    true_label: Optional[int],
    output_path: Path,
):
    """
    Saves a 2x2 visual explanation panel:
        original
        FFT log magnitude
        Grad-CAM heatmap
        Grad-CAM overlay
    """
    fft_img = make_fft_visualization(image_rgb)
    overlay = overlay_cam_on_image(image_rgb, cam)

    cam_uint8 = (cam * 255.0).round().astype(np.uint8)
    cam_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    cam_rgb = cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2RGB)

    h, w, _ = image_rgb.shape

    def add_title(img: np.ndarray, title: str) -> np.ndarray:
        canvas = img.copy()
        canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

        cv2.rectangle(
            canvas_bgr,
            (0, 0),
            (canvas_bgr.shape[1], 28),
            (0, 0, 0),
            -1,
        )

        cv2.putText(
            canvas_bgr,
            title,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        return cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)

    label_text = "unknown" if true_label is None else ("fake" if true_label == 1 else "real")
    pred_text = "fake" if prob_fake >= 0.5 else "real"

    title_original = f"Original | true={label_text}"
    title_fft = "FFT log-magnitude"
    title_cam = "Grad-CAM heatmap"
    title_overlay = f"Overlay | pred={pred_text}, p(fake)={prob_fake:.3f}"

    panels = [
        add_title(image_rgb, title_original),
        add_title(fft_img, title_fft),
        add_title(cam_rgb, title_cam),
        add_title(overlay, title_overlay),
    ]

    top = np.concatenate([panels[0], panels[1]], axis=1)
    bottom = np.concatenate([panels[2], panels[3]], axis=1)
    grid = np.concatenate([top, bottom], axis=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    grid_bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), grid_bgr)


# ============================================================
# Ollama LLaVA
# ============================================================
def encode_image_base64(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def ask_ollama_llava(
    image_path: Path,
    prompt: str,
    model_name: str = "llava",
    host: str = "http://localhost:11434",
    timeout: int = 180,
) -> str:
    """
    Calls local Ollama LLaVA using /api/generate.

    Requires:
        ollama serve
        ollama pull llava

    No external API is used.
    """
    image_b64 = encode_image_base64(image_path)

    payload = {
        "model": model_name,
        "prompt": prompt,
        "images": [image_b64],
        "stream": False,
    }

    url = host.rstrip("/") + "/api/generate"

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url=url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            parsed = json.loads(raw)
            return parsed.get("response", "").strip()

    except urllib.error.URLError as e:
        return (
            "OLLAMA_ERROR: Could not connect to Ollama. "
            "Make sure `ollama serve` is running and the model is available. "
            f"Details: {e}"
        )

    except Exception as e:
        return f"OLLAMA_ERROR: {type(e).__name__}: {e}"


def build_llava_prompt(
    prob_fake: float,
    true_label: Optional[int],
    image_path: Path,
) -> str:
    label_text = "unknown" if true_label is None else ("fake" if true_label == 1 else "real")
    pred_text = "fake" if prob_fake >= 0.5 else "real"

    prompt = f"""
You are analyzing a deepfake detection explanation panel.

The panel contains four views:
1. Original face crop.
2. FFT log-magnitude frequency representation.
3. Grad-CAM heatmap from the detector.
4. Grad-CAM overlay on the face.

Model prediction:
- predicted label: {pred_text}
- probability of fake: {prob_fake:.4f}
- ground-truth label: {label_text}
- image path: {image_path}

Give a concise technical explanation for an AML course project.

Use this structure:
1. Prediction summary.
2. Which visible regions the Grad-CAM focuses on.
3. Whether the frequency-domain view appears to contain abnormal high-frequency artifacts, compression patterns, or unnatural texture cues.
4. Whether the explanation supports or weakens the model prediction.
5. One limitation: mention that this is an auxiliary visual explanation, not definitive forensic proof.

Do not claim identity. Do not overstate certainty.
""".strip()

    return prompt