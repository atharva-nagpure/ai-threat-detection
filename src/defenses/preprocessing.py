"""
Input preprocessing defenses for mitigating adversarial perturbations.

These techniques reduce the effectiveness of adversarial attacks by
transforming inputs before they reach the classifier, removing
high-frequency noise that adversarial perturbations typically exploit.
"""

import io

import torch
import torch.nn.functional as F
import numpy as np


class InputSanitizer:
    """
    Collection of input-transformation defenses that neutralise adversarial
    perturbations while preserving semantic content.

    Each method accepts a batch of image tensors in [0, 1] range and returns
    the sanitised batch.
    """

    @staticmethod
    def jpeg_compress(images: torch.Tensor, quality: int = 75) -> torch.Tensor:
        """
        Simulate JPEG compression / decompression.

        JPEG discards high-frequency DCT coefficients, which is exactly
        where small adversarial perturbations live.

        Args:
            images: Batch tensor of shape (B, C, H, W) in [0, 1].
            quality: JPEG quality factor (1-100). Lower = more aggressive.

        Returns:
            Reconstructed tensor after JPEG round-trip.
        """
        try:
            from PIL import Image as PILImage
        except ImportError:
            # Graceful fallback — return as-is if Pillow unavailable
            return images

        device = images.device
        result = []

        for img in images:
            # CHW -> HWC uint8
            np_img = (img.detach().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

            if np_img.shape[2] == 1:
                pil_img = PILImage.fromarray(np_img.squeeze(2), mode="L")
            else:
                pil_img = PILImage.fromarray(np_img, mode="RGB")

            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            pil_img = PILImage.open(buf)

            reconstructed = np.array(pil_img).astype(np.float32) / 255.0
            if reconstructed.ndim == 2:
                reconstructed = reconstructed[np.newaxis, :, :]
            else:
                reconstructed = reconstructed.transpose(2, 0, 1)

            result.append(torch.tensor(reconstructed))

        return torch.stack(result).to(device)

    @staticmethod
    def gaussian_smooth(images: torch.Tensor, kernel_size: int = 3, sigma: float = 1.0) -> torch.Tensor:
        """
        Apply Gaussian blur to spatially smooth adversarial noise.

        Args:
            images: Batch tensor of shape (B, C, H, W) in [0, 1].
            kernel_size: Size of the Gaussian kernel (must be odd).
            sigma: Standard deviation of the Gaussian kernel.

        Returns:
            Smoothed tensor.
        """
        if kernel_size % 2 == 0:
            kernel_size += 1

        channels = images.shape[1]

        # Build 1-D Gaussian kernel
        coords = torch.arange(kernel_size, dtype=torch.float32, device=images.device) - kernel_size // 2
        gauss_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
        gauss_1d = gauss_1d / gauss_1d.sum()

        # Outer product -> 2-D kernel -> (C_out, C_in/groups, kH, kW)
        kernel_2d = gauss_1d.outer(gauss_1d).unsqueeze(0).unsqueeze(0)
        kernel_2d = kernel_2d.repeat(channels, 1, 1, 1)

        padding = kernel_size // 2
        smoothed = F.conv2d(images, kernel_2d, padding=padding, groups=channels)
        return torch.clamp(smoothed, 0, 1)

    @staticmethod
    def bit_depth_reduce(images: torch.Tensor, bits: int = 4) -> torch.Tensor:
        """
        Reduce colour bit-depth by quantising pixel values.

        Adversarial perturbations rely on fine-grained pixel changes that
        get destroyed when the colour palette is reduced.

        Args:
            images: Batch tensor of shape (B, C, H, W) in [0, 1].
            bits: Target bit depth (1-8).

        Returns:
            Quantised tensor.
        """
        levels = 2 ** bits - 1
        quantised = torch.round(images * levels) / levels
        return torch.clamp(quantised, 0, 1)

    @staticmethod
    def spatial_smooth(images: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
        """
        Apply median filtering for spatial smoothing.

        Median filters are particularly effective against salt-and-pepper
        style adversarial noise.

        Args:
            images: Batch tensor of shape (B, C, H, W) in [0, 1].
            kernel_size: Size of the median filter window (must be odd).

        Returns:
            Median-filtered tensor.
        """
        if kernel_size % 2 == 0:
            kernel_size += 1

        padding = kernel_size // 2
        # Unfold -> take median across the local neighbourhood
        unfolded = F.unfold(images, kernel_size=kernel_size, padding=padding)
        # Reshape to (B, C, kernel_size**2, H*W) then median over dim 2
        b, c, h, w = images.shape
        unfolded = unfolded.view(b, c, kernel_size ** 2, h * w)
        median_vals = unfolded.median(dim=2).values
        return median_vals.view(b, c, h, w)

    @staticmethod
    def apply(images: torch.Tensor, methods: list[str] | None = None, **kwargs) -> torch.Tensor:
        """
        Apply one or more sanitisation methods sequentially.

        Args:
            images: Batch tensor of shape (B, C, H, W) in [0, 1].
            methods: List of method names to apply. Defaults to
                     ["bit_depth_reduce", "gaussian_smooth"].
            **kwargs: Additional keyword arguments forwarded to each method.

        Returns:
            Sanitised tensor.
        """
        if methods is None:
            methods = ["bit_depth_reduce", "gaussian_smooth"]

        dispatch = {
            "jpeg_compress": InputSanitizer.jpeg_compress,
            "gaussian_smooth": InputSanitizer.gaussian_smooth,
            "bit_depth_reduce": InputSanitizer.bit_depth_reduce,
            "spatial_smooth": InputSanitizer.spatial_smooth,
        }

        result = images
        for method in methods:
            if method not in dispatch:
                raise ValueError(f"Unknown sanitisation method: {method}. Choose from {list(dispatch.keys())}")
            result = dispatch[method](result, **kwargs)

        return result
