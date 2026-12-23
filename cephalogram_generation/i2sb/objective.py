import torch
from torch.nn import functional as F

from .bridge import predict_target

LOSS_VARIANTS = {
    "no-heatmap": (1.0, 1.0, 0.0, 0.0),
    "heatmap": (1.0, 1.0, 0.0, 0.0),
    "weighted": (5.0, 3.0, 0.0, 0.0),
    "full": (5.0, 3.0, 0.3, 0.1),
}


def weight_map(heatmap, heatmap_weight, bbox_weight, bbox_min_peaks):
    weights = 1 + heatmap * (heatmap_weight - 1)
    if bbox_weight == 1:
        return weights

    maxima = F.max_pool2d(heatmap, kernel_size=3, stride=1, padding=1)
    peaks = (heatmap == maxima) & (heatmap > 0.5)
    for index in range(heatmap.size(0)):
        coords = peaks[index, 0].nonzero()
        if coords.size(0) < bbox_min_peaks:
            continue
        amplitudes = heatmap[index, 0, coords[:, 0], coords[:, 1]]
        coords = coords[amplitudes.argsort(descending=True)[:bbox_min_peaks]]
        y_min, x_min = coords.amin(dim=0).tolist()
        y_max, x_max = coords.amax(dim=0).tolist()
        margin_y = int(0.1 * (y_max - y_min))
        margin_x = int(0.1 * (x_max - x_min))
        region = weights[index, 0, max(0, y_min - margin_y):y_max + margin_y + 1,
                         max(0, x_min - margin_x):x_max + margin_x + 1]
        region.clamp_(min=bbox_weight)
    return weights


def sobel_loss(prediction, target):
    horizontal = prediction.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    channels = prediction.shape[1]
    gradients = []
    for kernel in (horizontal, horizontal.T):
        kernel = kernel.reshape(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        pred_gradient = F.conv2d(prediction, kernel, padding=1, groups=channels)
        target_gradient = F.conv2d(target, kernel, padding=1, groups=channels)
        gradients.append(F.l1_loss(pred_gradient, target_gradient))
    return (gradients[0] + gradients[1]) * 0.5


def training_loss(model, diffusion, batch, bridge, loss_settings, device):
    source = batch["source"].to(device)
    target = batch["target"].to(device)
    heatmap = batch.get("heatmap")
    if heatmap is not None:
        heatmap = heatmap.to(device)

    endpoint = source + torch.randn_like(source) if bridge["add_x1_noise"] else source
    step = torch.randint(0, bridge["interval"], (source.size(0),), device=device)
    noisy = diffusion.q_sample(step, target, endpoint, ot_ode=bridge["ot_ode"])
    std = diffusion.get_std_fwd(step, xdim=target.shape[1:])
    label = (noisy - target) / std
    prediction = model(noisy, step, source=source, heatmap=heatmap)
    error = (prediction - label).square()

    if heatmap is not None and (loss_settings["heatmap_weight"] != 1 or loss_settings["bbox_weight"] != 1):
        weights = weight_map(
            heatmap, loss_settings["heatmap_weight"], loss_settings["bbox_weight"], loss_settings["bbox_min_peaks"]
        )
        error = error * weights
    loss = error.mean()
    l1_weight = loss_settings["l1_weight"]
    gradient_weight = loss_settings["gradient_weight"]
    if l1_weight or gradient_weight:
        clean_prediction = predict_target(diffusion, step, noisy, prediction, clip=True)
        if l1_weight:
            loss = loss + l1_weight * F.l1_loss(clean_prediction, target)
        if gradient_weight:
            loss = loss + gradient_weight * sobel_loss(clean_prediction, target)
    return loss
