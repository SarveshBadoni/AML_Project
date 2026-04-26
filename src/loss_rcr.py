import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


def resize_mask(mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """
    Resize binary mask to feature-map resolution.

    Input:
        mask: [B, 1, H, W]

    Output:
        mask: [B, 1, h, w] with values in {0, 1}
    """
    mask = mask.float()

    if mask.max() > 1.5:
        mask = mask / 255.0

    mask = F.interpolate(mask, size=(h, w), mode="nearest")
    mask = (mask > 0.5).float()

    return mask


def binary_erode(mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """
    Binary erosion using max-pooling on the inverse mask.

    This is used to remove boundary pixels, because the paper says boundary
    pixels are discarded during RCR.
    """
    if kernel_size <= 1:
        return (mask > 0.5).float()

    mask = (mask > 0.5).float()
    inv = 1.0 - mask

    inv_dilated = F.max_pool2d(
        inv,
        kernel_size=kernel_size,
        stride=1,
        padding=kernel_size // 2,
    )

    eroded = 1.0 - inv_dilated
    eroded = (eroded > 0.5).float()

    return eroded


def get_inside_outside_masks(
    mask: torch.Tensor,
    h: int,
    w: int,
    boundary_kernel: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build inside and outside masks at feature-map resolution.

    inside:
        forged / manipulated region

    outside:
        authentic region

    Boundary pixels are removed by eroding both the mask and inverse mask.
    If erosion removes an entire region, we fall back to the original region
    for that sample.
    """
    mask = resize_mask(mask, h, w)

    inside = mask
    outside = 1.0 - mask

    if boundary_kernel <= 1:
        return inside, outside

    inside_eroded = binary_erode(inside, boundary_kernel)
    outside_eroded = binary_erode(outside, boundary_kernel)

    inside_count = inside_eroded.flatten(1).sum(dim=1)
    outside_count = outside_eroded.flatten(1).sum(dim=1)

    inside = torch.where(
        (inside_count < 1).view(-1, 1, 1, 1),
        inside,
        inside_eroded,
    )

    outside = torch.where(
        (outside_count < 1).view(-1, 1, 1, 1),
        outside,
        outside_eroded,
    )

    return inside, outside


def flatten_features(feat: torch.Tensor) -> torch.Tensor:
    """
    Convert feature map from [B, C, H, W] to [B, H*W, C].
    """
    b, c, h, w = feat.shape
    return feat.permute(0, 2, 3, 1).reshape(b, h * w, c)


def cosine_similarity(
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Pixel-wise cosine similarity.

    a, b:
        [N, C]

    output:
        [N]
    """
    a = F.normalize(a, p=2, dim=-1, eps=eps)
    b = F.normalize(b, p=2, dim=-1, eps=eps)

    return (a * b).sum(dim=-1)


def contrastive_two_group_loss(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """
    Numerically stable contrastive ratio:

        -log( exp(pos/tau) / (exp(pos/tau) + exp(neg/tau)) )

    Implemented with logsumexp.
    """
    pos_logsumexp = torch.logsumexp(positive_scores / temperature, dim=0)
    neg_logsumexp = torch.logsumexp(negative_scores / temperature, dim=0)

    loss = torch.logaddexp(pos_logsumexp, neg_logsumexp) - pos_logsumexp

    return loss


def pcr_loss(
    real_feat: torch.Tensor,
    fake_feat: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
    boundary_kernel: int,
    max_pairs_per_image: int,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    PCR: Pseudo-fake Contrastive Regularization.

    Paper logic:
        In real image R:
            inside-mask region and outside-mask region are both real.

        In pseudo-fake image F:
            inside-mask region is fake/manipulated.
            outside-mask region is real/authentic.

    Therefore:
        similarity(real_inside, real_outside) should be higher than
        similarity(fake_inside, fake_outside).
    """
    b, c, h, w = real_feat.shape

    inside_mask, outside_mask = get_inside_outside_masks(
        mask=mask,
        h=h,
        w=w,
        boundary_kernel=boundary_kernel,
    )

    real_flat = flatten_features(real_feat)
    fake_flat = flatten_features(fake_feat)

    inside_bool = inside_mask.view(b, -1) > 0.5
    outside_bool = outside_mask.view(b, -1) > 0.5

    generator = None
    if seed is not None:
        generator = torch.Generator(device=real_feat.device)
        generator.manual_seed(int(seed))

    real_scores = []
    fake_scores = []

    for i in range(b):
        inside_idx = torch.nonzero(inside_bool[i], as_tuple=False).squeeze(1)
        outside_idx = torch.nonzero(outside_bool[i], as_tuple=False).squeeze(1)

        if inside_idx.numel() == 0 or outside_idx.numel() == 0:
            continue

        k = min(
            max_pairs_per_image,
            inside_idx.numel(),
            outside_idx.numel(),
        )

        if generator is not None:
            inside_perm = torch.randperm(
                inside_idx.numel(),
                device=real_feat.device,
                generator=generator,
            )[:k]

            outside_perm = torch.randperm(
                outside_idx.numel(),
                device=real_feat.device,
                generator=generator,
            )[:k]
        else:
            inside_perm = torch.randperm(
                inside_idx.numel(),
                device=real_feat.device,
            )[:k]

            outside_perm = torch.randperm(
                outside_idx.numel(),
                device=real_feat.device,
            )[:k]

        inside_sample = inside_idx[inside_perm]
        outside_sample = outside_idx[outside_perm]

        real_sim = cosine_similarity(
            real_flat[i][inside_sample],
            real_flat[i][outside_sample],
        )

        fake_sim = cosine_similarity(
            fake_flat[i][inside_sample],
            fake_flat[i][outside_sample],
        )

        real_scores.append(real_sim)
        fake_scores.append(fake_sim)

    if len(real_scores) == 0 or len(fake_scores) == 0:
        return real_feat.new_tensor(0.0)

    real_scores = torch.cat(real_scores, dim=0)
    fake_scores = torch.cat(fake_scores, dim=0)

    loss = contrastive_two_group_loss(
        positive_scores=real_scores,
        negative_scores=fake_scores,
        temperature=temperature,
    )

    return loss


def icr_loss(
    real_feat: torch.Tensor,
    fake_feat: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
    boundary_kernel: int,
) -> torch.Tensor:
    """
    ICR: Inter-image Contrastive Regularization.

    Paper logic:
        Real image R and pseudo-fake image F are paired and spatially aligned.

        Outside mask:
            R and F are both authentic.
            Features should be similar.

        Inside mask:
            R is authentic.
            F is manipulated.
            Features should be less similar.

    Therefore:
        similarity(real_outside, fake_outside) should be higher than
        similarity(real_inside, fake_inside).
    """
    b, c, h, w = real_feat.shape

    inside_mask, outside_mask = get_inside_outside_masks(
        mask=mask,
        h=h,
        w=w,
        boundary_kernel=boundary_kernel,
    )

    real_flat = flatten_features(real_feat)
    fake_flat = flatten_features(fake_feat)

    inside_bool = inside_mask.view(b, -1) > 0.5
    outside_bool = outside_mask.view(b, -1) > 0.5

    outside_scores = []
    inside_scores = []

    for i in range(b):
        inside_idx = torch.nonzero(inside_bool[i], as_tuple=False).squeeze(1)
        outside_idx = torch.nonzero(outside_bool[i], as_tuple=False).squeeze(1)

        if outside_idx.numel() > 0:
            outside_sim = cosine_similarity(
                real_flat[i][outside_idx],
                fake_flat[i][outside_idx],
            )
            outside_scores.append(outside_sim)

        if inside_idx.numel() > 0:
            inside_sim = cosine_similarity(
                real_flat[i][inside_idx],
                fake_flat[i][inside_idx],
            )
            inside_scores.append(inside_sim)

    if len(outside_scores) == 0 or len(inside_scores) == 0:
        return real_feat.new_tensor(0.0)

    outside_scores = torch.cat(outside_scores, dim=0)
    inside_scores = torch.cat(inside_scores, dim=0)

    loss = contrastive_two_group_loss(
        positive_scores=outside_scores,
        negative_scores=inside_scores,
        temperature=temperature,
    )

    return loss


class RCRLoss(nn.Module):
    """
    Region Contrastive Regularization loss.

    Returns:
        {
            "pcr": PCR loss,
            "icr": ICR loss,
        }

    Training script should combine them as:

        total = BCE + lambda_pcr * PCR + lambda_icr * ICR

    Paper-style values:
        lambda_bce = 1.0
        lambda_pcr = 2.5
        lambda_icr = 0.25
        temperature = 0.7
    """

    def __init__(
        self,
        temperature: float = 0.7,
        boundary_kernel: int = 3,
        max_pairs_per_image: int = 256,
    ):
        super().__init__()

        self.temperature = float(temperature)
        self.boundary_kernel = int(boundary_kernel)
        self.max_pairs_per_image = int(max_pairs_per_image)

    def forward(
        self,
        real_feat: torch.Tensor,
        fake_feat: torch.Tensor,
        mask: torch.Tensor,
        seed: Optional[int] = None,
    ):
        pcr = pcr_loss(
            real_feat=real_feat,
            fake_feat=fake_feat,
            mask=mask,
            temperature=self.temperature,
            boundary_kernel=self.boundary_kernel,
            max_pairs_per_image=self.max_pairs_per_image,
            seed=seed,
        )

        icr = icr_loss(
            real_feat=real_feat,
            fake_feat=fake_feat,
            mask=mask,
            temperature=self.temperature,
            boundary_kernel=self.boundary_kernel,
        )

        return {
            "pcr": pcr,
            "icr": icr,
        }