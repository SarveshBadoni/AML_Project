from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """
    Minimal Grad-CAM implementation for binary deepfake classifiers.

    It works with models that return:
        logits
        (logits, features)
        {"logits": logits}

    For binary classifiers:
        target_class = "fake" means maximize fake logit.
        target_class = "real" means minimize fake logit.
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

    def _forward_hook(self, module, input, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    @staticmethod
    def _extract_logits(outputs):
        if isinstance(outputs, dict):
            logits = outputs["logits"]
        elif isinstance(outputs, (tuple, list)):
            logits = outputs[0]
        else:
            logits = outputs

        return logits.view(-1)

    def generate(
        self,
        image_tensor: torch.Tensor,
        target_class: str = "fake",
    ) -> Tuple[np.ndarray, float]:
        """
        Args:
            image_tensor:
                [1, 3, H, W]

            target_class:
                "fake" or "real"

        Returns:
            cam:
                [H, W], values in [0, 1]

            prob_fake:
                model probability for fake class
        """
        if image_tensor.dim() != 4 or image_tensor.size(0) != 1:
            raise ValueError(
                f"Expected image_tensor shape [1, 3, H, W], got {image_tensor.shape}"
            )

        if target_class not in ["fake", "real"]:
            raise ValueError("target_class must be either 'fake' or 'real'")

        self.model.zero_grad(set_to_none=True)

        outputs = self.model(image_tensor)
        logits = self._extract_logits(outputs)

        prob_fake = torch.sigmoid(logits)[0].item()

        if target_class == "fake":
            score = logits[0]
        else:
            score = -logits[0]

        score.backward(retain_graph=False)

        if self.activations is None:
            raise RuntimeError("Grad-CAM activations were not captured.")

        if self.gradients is None:
            raise RuntimeError("Grad-CAM gradients were not captured.")

        activations = self.activations
        gradients = self.gradients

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
        cam