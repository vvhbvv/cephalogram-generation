# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import argparse
import math

import torch

from .diffusion import Diffusion
from .util import space_indices

BRIDGE_DEFAULTS = {
    "interval": 1000,
    "beta_max": 0.1,
    "t0": 1e-4,
    "T": 1.0,
    "ot_ode": False,
    "add_x1_noise": False,
}


def add_bridge_arguments(parser):
    parser.add_argument("--interval", type=int, help="even number of bridge schedule steps")
    parser.add_argument("--beta-max", type=float, help="bridge beta schedule parameter")
    parser.add_argument("--t0", type=float, help="starting time for the network embedding")
    parser.add_argument("--T", type=float, help="ending time for the network embedding")
    parser.add_argument("--ot-ode", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--add-x1-noise", action=argparse.BooleanOptionalAction, default=None)


def bridge_settings(args, saved=None):
    settings = BRIDGE_DEFAULTS | (saved or {})
    settings.update({
        name: getattr(args, name)
        for name in BRIDGE_DEFAULTS
        if getattr(args, name) is not None
    })
    return settings


def build_bridge(settings, device):
    interval = settings["interval"]
    beta_max = settings["beta_max"]
    t0 = settings["t0"]
    end_time = settings["T"]
    if type(interval) is not int or interval < 2 or interval % 2:
        raise ValueError("The bridge interval must be an even integer of at least 2.")
    if not math.isfinite(beta_max) or beta_max <= 0:
        raise ValueError("The bridge beta-max must be finite and positive.")
    if not (0 <= t0 < end_time and math.isfinite(end_time)):
        raise ValueError("The bridge embedding requires finite times with 0 <= t0 < T.")

    # Reuse the symmetric square-root-linear schedule from the original runner.
    root_betas = torch.linspace(1e-2, math.sqrt(beta_max / interval), interval, dtype=torch.float64)
    first_half = root_betas[:interval // 2].square()
    betas = torch.cat((first_half, first_half.flip(0))).tolist()
    noise_levels = torch.linspace(t0, end_time, interval) * interval
    return Diffusion(betas, device), noise_levels


def predict_target(diffusion, step, noisy, prediction, clip=False):
    std = diffusion.get_std_fwd(step, xdim=noisy.shape[1:])
    target = noisy - std * prediction
    return target.clamp(-1, 1) if clip else target


@torch.inference_mode()
def sample(model, diffusion, source, heatmap, settings, nfe, clip, log_count=1):
    steps = space_indices(settings["interval"], nfe + 1)
    log_steps = [steps[i] for i in space_indices(nfe, min(nfe, log_count))]
    start = source
    if settings["add_x1_noise"]:
        start = source + torch.randn_like(source)

    def predict_clean(noisy, index):
        step = torch.full((noisy.size(0),), index, dtype=torch.long, device=noisy.device)
        prediction = model(noisy, step, source=source, heatmap=heatmap)
        return predict_target(diffusion, step, noisy, prediction, clip=clip)

    states, _ = diffusion.ddpm_sampling(
        steps, predict_clean, start, ot_ode=settings["ot_ode"], log_steps=log_steps, verbose=False
    )
    prediction = states[:, 0]
    if log_count > 1:
        states = torch.cat((start.detach().cpu().unsqueeze(1), states.flip(1)), dim=1)
    return prediction, states
