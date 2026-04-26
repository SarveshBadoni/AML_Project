import torch


def rgb_to_fft_magnitude(
    images: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Convert RGB images to normalized FFT log-magnitude maps.

    Input:
        images: [B, 3, H, W], expected range [0, 1]

    Output:
        freq: [B, 3, H, W], normalized per image/channel

    Design:
        1. Apply 2D FFT independently per channel.
        2. Shift low frequency to the image center.
        3. Use log(1 + magnitude) for dynamic-range compression.
        4. Normalize per sample/channel.

    This keeps the representation differentiable and GPU-friendly.
    """
    if images.dim() != 4:
        raise ValueError(f"Expected images with shape [B, 3, H, W], got {images.shape}")

    if images.size(1) != 3:
        raise ValueError(f"Expected 3-channel RGB input, got {images.size(1)} channels")

    images = images.float()

    fft = torch.fft.fft2(images, dim=(-2, -1), norm="ortho")
    fft = torch.fft.fftshift(fft, dim=(-2, -1))

    magnitude = torch.abs(fft)
    log_magnitude = torch.log1p(magnitude)

    mean = log_magnitude.mean(dim=(-2, -1), keepdim=True)
    std = log_magnitude.std(dim=(-2, -1), keepdim=True).clamp_min(eps)

    freq = (log_magnitude - mean) / std

    return freq


def rgb_to_high_frequency_fft(
    images: torch.Tensor,
    keep_ratio: float = 0.25,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Optional high-frequency emphasis version.

    It suppresses the centered low-frequency region and keeps the outer
    frequency bands.

    Input:
        images: [B, 3, H, W]

    Output:
        high_freq: [B, 3, H, W]
    """
    if not (0.0 < keep_ratio < 1.0):
        raise ValueError(f"keep_ratio must be in (0, 1), got {keep_ratio}")

    freq = rgb_to_fft_magnitude(images, eps=eps)

    b, c, h, w = freq.shape

    center_h = h // 2
    center_w = w // 2

    low_h = int(h * keep_ratio)
    low_w = int(w * keep_ratio)

    h1 = max(0, center_h - low_h // 2)
    h2 = min(h, center_h + low_h // 2)
    w1 = max(0, center_w - low_w // 2)
    w2 = min(w, center_w + low_w // 2)

    mask = torch.ones((1, 1, h, w), device=freq.device, dtype=freq.dtype)
    mask[:, :, h1:h2, w1:w2] = 0.0

    high_freq = freq * mask

    mean = high_freq.mean(dim=(-2, -1), keepdim=True)
    std = high_freq.std(dim=(-2, -1), keepdim=True).clamp_min(eps)
    high_freq = (high_freq - mean) / std

    return high_freq