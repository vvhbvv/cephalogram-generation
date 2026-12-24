# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from guided_diffusion.script_util import create_model

ARCHITECTURE_DEFAULTS = {
    "image_size": 256,
    "num_channels": 128,
    "num_res_blocks": 2,
    "channel_mult": "1,1,2,2,4,4",
    "attention_resolutions": "32,16,8",
    "num_heads": 4,
    "num_head_channels": 64,
    "num_heads_upsample": -1,
    "dropout": 0.0,
    "class_cond": False,
    "use_checkpoint": False,
    "use_scale_shift_norm": True,
    "resblock_updown": True,
    "use_new_attention_order": False,
}


@dataclass(frozen=True)
class Conditioning:
    image_channels: int = 3
    cond_x1: bool = True
    use_heatmap: bool = False

    @property
    def input_channels(self):
        return self.image_channels * (1 + self.cond_x1) + self.use_heatmap


def read_model_config(path):
    if path is None:
        return {}
    overrides = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(overrides, dict):
        raise ValueError("The U-Net configuration must be a JSON object.")
    unknown = overrides.keys() - ARCHITECTURE_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown U-Net configuration keys: {', '.join(sorted(unknown))}.")
    return overrides


class Image256Net(nn.Module):
    """Wrap the ADM U-Net with the channel layout used by the bridge."""

    def __init__(self, architecture, conditioning, noise_levels):
        super().__init__()
        self.conditioning = conditioning
        if conditioning.image_channels not in {1, 3}:
            raise ValueError("The bridge supports one- or three-channel image tensors.")
        levels = architecture["channel_mult"].split(",")
        if architecture["image_size"] < 1 or architecture["image_size"] % (2 ** (len(levels) - 1)):
            raise ValueError("Image size must be divisible by the U-Net's total downsampling factor.")
        self.diffusion_model = create_model(
            **architecture,
            in_channels=conditioning.input_channels,
            out_channels=conditioning.image_channels,
        )
        self.register_buffer("noise_levels", noise_levels, persistent=False)

    def forward(self, noisy, steps, source=None, heatmap=None):
        parts = [noisy]
        if self.conditioning.cond_x1:
            if source is None or source.shape != noisy.shape:
                raise ValueError("The source condition must have the shape of the noisy image.")
            parts.append(source)
        if self.conditioning.use_heatmap:
            expected_shape = (noisy.size(0), 1, *noisy.shape[-2:])
            if heatmap is None or heatmap.shape != expected_shape:
                raise ValueError(f"This model requires heatmaps with shape {expected_shape}.")
            parts.append(heatmap)

        network_input = torch.cat(parts, dim=1) if len(parts) > 1 else noisy
        timesteps = self.noise_levels[steps]
        labels = None
        if self.diffusion_model.num_classes is not None:
            labels = torch.zeros(noisy.size(0), dtype=torch.long, device=noisy.device)
        return self.diffusion_model(network_input, timesteps, y=labels)
