import math
from statistics import fmean, pstdev

import torch
from torch.nn import functional as F


def image_metrics(prediction, target, lpips_metric=None):
    """Compute paired metrics in the ranges used by the original inference code."""
    prediction = prediction.clamp(-1, 1)
    target = target.clamp(-1, 1)
    pred_01 = (prediction + 1) * 0.5
    target_01 = (target + 1) * 0.5
    mse = F.mse_loss(pred_01, target_01).item()
    result = {
        "psnr": 10 * math.log10(1 / max(mse, 1e-8)),
        "ssim": structural_similarity(pred_01, target_01),
        "mae": F.l1_loss(pred_01, target_01).item(),
    }
    if lpips_metric is not None:
        if prediction.shape[1] == 1:
            prediction = prediction.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)
        result["lpips"] = lpips_metric(prediction, target).item()
    return result


def structural_similarity(prediction, target):
    channels = prediction.shape[1]
    coords = torch.arange(-5, 6, device=prediction.device, dtype=torch.float32)
    gaussian = torch.exp(-coords.square() / (2 * 1.5 ** 2))
    gaussian /= gaussian.sum()
    window = torch.outer(gaussian, gaussian).expand(channels, 1, 11, 11).contiguous()

    def smooth(image):
        return F.conv2d(image, window, padding=5, groups=channels)

    pred_mean = smooth(prediction)
    target_mean = smooth(target)
    mean_product = pred_mean * target_mean
    pred_variance = smooth(prediction.square()) - pred_mean.square()
    target_variance = smooth(target.square()) - target_mean.square()
    covariance = smooth(prediction * target) - mean_product
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    numerator = (2 * mean_product + c1) * (2 * covariance + c2)
    denominator = (pred_mean.square() + target_mean.square() + c1) * (pred_variance + target_variance + c2)
    return (numerator / denominator).mean().item()


def summarize_results(results):
    lines = []
    for metric in ("psnr", "ssim", "mae", "lpips"):
        values = [row[metric] for row in results if metric in row and math.isfinite(row[metric])]
        if values:
            lines.append(
                f"{metric.upper()} {fmean(values):.4f} ± {pstdev(values):.4f} "
                f"(min {min(values):.4f}, max {max(values):.4f})"
            )
    return lines
