# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

"""Train a cephalogram bridge with paired source and target images."""

import argparse
import csv
import math
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch_ema import ExponentialMovingAverage

from i2sb.bridge import add_bridge_arguments, bridge_settings, build_bridge
from i2sb.checkpoints import (
    initialize_training_weights,
    load_checkpoint,
    model_state,
    save_checkpoint,
)
from i2sb.data import CephalogramDataset
from i2sb.network import (
    ARCHITECTURE_DEFAULTS,
    Conditioning,
    Image256Net,
    read_model_config,
)
from i2sb.objective import LOSS_VARIANTS, training_loss

DEFAULT_BBOX_MIN_PEAKS = 40


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cepha-data-root", type=Path, required=True, help="root of paired train and val folders")
    parser.add_argument("--cepha-train-root", type=Path)
    parser.add_argument("--cepha-val-root", type=Path)
    parser.add_argument("--log-dir", type=Path, default=Path("runs"), help="parent directory for new runs")
    parser.add_argument("--name", help="run name within --log-dir, defaults to a timestamp")
    parser.add_argument("--variant", choices=tuple(LOSS_VARIANTS), default="no-heatmap")
    parser.add_argument("--heatmap-weight", type=float, help="weight at a heatmap peak")
    parser.add_argument("--bbox-weight", type=float, help="minimum weight inside the heatmap bounding box")
    parser.add_argument(
        "--bbox-min-peaks", type=int,
        help=f"minimum detected peaks for bounding-box weights (new runs default to {DEFAULT_BBOX_MIN_PEAKS})",
    )
    parser.add_argument("--l1-weight", type=float)
    parser.add_argument("--gradient-weight", type=float)
    parser.add_argument("--cond-x1", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--flip", action=argparse.BooleanOptionalAction, default=True, help="joint random horizontal flip")
    parser.add_argument("--image-channels", type=int, choices=(1, 3), default=3)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--model-config", type=Path, help="U-Net settings JSON")
    add_bridge_arguments(parser)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=8, help="examples per forward pass")
    parser.add_argument("--num-itr", type=int, default=100_000, help="total optimizer updates")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--l2-norm", type=float, default=0.0, help="AdamW weight decay")
    parser.add_argument("--lr-step", type=int, default=1000)
    parser.add_argument("--lr-gamma", type=float, default=0.99)
    parser.add_argument("--ema", type=float, default=0.99)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=1000, help="updates between validation and checkpoint saves")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device such as cuda:1")
    parser.add_argument("--seed", type=int, default=0)
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--init-weights", type=Path, help="local compatible bridge or ADM initialization weights")
    checkpoint.add_argument("--resume", type=Path, help="checkpoint produced by this training entry point")
    return parser


def loss_settings(args, saved_objective=None):
    names = ("heatmap_weight", "bbox_weight", "l1_weight", "gradient_weight")
    settings = {
        name: getattr(args, name) if getattr(args, name) is not None else default
        for name, default in zip(names, LOSS_VARIANTS[args.variant])
    }
    for name, value in settings.items():
        minimum = 1 if name in {"heatmap_weight", "bbox_weight"} else 0
        if not math.isfinite(value) or value < minimum:
            raise ValueError(f"{name.replace('_', '-')} must be finite and at least {minimum}.")
    if args.variant == "no-heatmap":
        settings.update(heatmap_weight=1.0, bbox_weight=1.0)
    bbox_min_peaks = args.bbox_min_peaks
    if bbox_min_peaks is None:
        bbox_min_peaks = (saved_objective or {}).get("bbox_min_peaks", DEFAULT_BBOX_MIN_PEAKS)
    if type(bbox_min_peaks) is not int or bbox_min_peaks < 1:
        raise ValueError("--bbox-min-peaks must be a positive integer.")
    return settings | {"variant": args.variant, "bbox_min_peaks": bbox_min_peaks}


def validate_args(args):
    positive = (args.batch_size, args.microbatch, args.num_itr, args.lr_step,
                args.log_every, args.save_every)
    if min(positive) < 1 or args.num_workers < 0:
        raise ValueError("Batch sizes, iteration counts and logging intervals must be positive.")
    if not all(math.isfinite(value) for value in (args.lr, args.l2_norm, args.lr_gamma, args.ema)):
        raise ValueError("Optimizer arguments must be finite.")
    if not (args.lr > 0 and args.l2_norm >= 0 and 0 < args.lr_gamma <= 1 and 0 <= args.ema < 1):
        raise ValueError("Invalid learning rate, weight decay, learning-rate decay or EMA decay.")
    if args.name is not None and (Path(args.name).name != args.name or args.name in {"", ".", ".."}):
        raise ValueError("--name must be a single directory name.")


def batches(loader):
    while True:
        yield from loader


def microbatches(batch, size):
    for start in range(0, batch["source"].size(0), size):
        yield {name: values[start:start + size] for name, values in batch.items()}


@torch.no_grad()
def validate(model, ema, loader, diffusion, bridge, objective, device, microbatch_size):
    total, count = 0.0, 0
    was_training = model.training
    model.eval()
    with ema.average_parameters():
        for batch in loader:
            for microbatch in microbatches(batch, microbatch_size):
                loss = training_loss(model, diffusion, microbatch, bridge, objective, device)
                size = microbatch["source"].size(0)
                total += loss.item() * size
                count += size
    model.train(was_training)
    return total / count


def train(args):
    validate_args(args)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.")
    torch.manual_seed(args.seed)

    architecture = ARCHITECTURE_DEFAULTS | read_model_config(args.model_config)
    if args.image_size is not None:
        architecture["image_size"] = args.image_size
    bridge = bridge_settings(args)
    checkpoint = load_checkpoint(args.resume) if args.resume else None
    saved_metadata = checkpoint.get("meta") if isinstance(checkpoint, dict) else None
    if args.resume and not isinstance(saved_metadata, dict):
        raise ValueError("--resume requires a checkpoint produced by this training entry point.")
    objective = loss_settings(args, saved_metadata.get("objective") if saved_metadata else None)
    conditioning = Conditioning(args.image_channels, args.cond_x1, args.variant != "no-heatmap")
    metadata = {
        "architecture": architecture,
        "bridge": bridge,
        "conditioning": asdict(conditioning),
        "objective": objective,
    }
    if args.resume and saved_metadata != metadata:
        raise ValueError("Resume must use the checkpoint's architecture, conditioning, schedule and objective.")
    image_size = architecture["image_size"]
    train_root = args.cepha_train_root or args.cepha_data_root
    val_root = args.cepha_val_root or args.cepha_data_root
    train_dataset = CephalogramDataset(train_root, "train", image_size, conditioning, flip=args.flip)
    val_dataset = CephalogramDataset(val_root, "val", image_size, conditioning)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=args.num_workers)
    diffusion, noise_levels = build_bridge(bridge, device)
    model = Image256Net(architecture, conditioning, noise_levels)
    if args.init_weights:
        initialize_training_weights(model, load_checkpoint(args.init_weights))
    model.to(device)
    ema = ExponentialMovingAverage(model.parameters(), decay=args.ema)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.l2_norm)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)
    iteration = 0
    best_val = float("inf")
    if args.resume:
        state, _ = model_state(checkpoint)
        model.load_state_dict(state, strict=True)
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["sched"])
        iteration = checkpoint["iteration"]
        best_val = checkpoint["best_val"]
        del checkpoint, state
    if iteration >= args.num_itr:
        raise ValueError("--num-itr must exceed the checkpoint's completed iteration count.")

    name = args.name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = args.log_dir / name
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Training {args.variant} on {device} with {len(train_dataset)} train and {len(val_dataset)} validation pairs.")
    print(f"Output directory {run_dir}")
    train_batches = batches(train_loader)
    model.train()
    with (run_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(("iteration", "learning_rate", "train_loss", "val_loss"))
        for step in range(iteration + 1, args.num_itr + 1):
            batch = next(train_batches)
            batch_size = batch["source"].size(0)
            optimizer.zero_grad(set_to_none=True)
            train_loss = 0.0
            for microbatch in microbatches(batch, args.microbatch):
                loss = training_loss(model, diffusion, microbatch, bridge, objective, device)
                fraction = microbatch["source"].size(0) / batch_size
                (loss * fraction).backward()
                train_loss += loss.item() * fraction
            if not math.isfinite(train_loss):
                raise ValueError(f"Non-finite training loss at update {step}.")
            optimizer.step()
            ema.update()
            scheduler.step()

            val_loss = None
            if step % args.save_every == 0 or step == args.num_itr:
                val_loss = validate(model, ema, val_loader, diffusion, bridge, objective, device, args.microbatch)
                if not math.isfinite(val_loss):
                    raise ValueError(f"Non-finite validation loss at update {step}.")
                improved = val_loss < best_val
                best_val = min(best_val, val_loss)
                checkpoint = {
                    "net": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                    "sched": scheduler.state_dict(), "meta": metadata, "iteration": step, "best_val": best_val,
                }
                save_checkpoint(checkpoint, run_dir / "latest.pt")
                if improved:
                    save_checkpoint(checkpoint, run_dir / "best_loss.pt")
            if step == iteration + 1 or step % args.log_every == 0 or val_loss is not None:
                lr = optimizer.param_groups[0]["lr"]
                writer.writerow((step, lr, train_loss, val_loss))
                log.flush()
                message = f"Update {step}/{args.num_itr}, train loss {train_loss:.6f}"
                if val_loss is not None:
                    message += f", validation loss {val_loss:.6f}"
                print(message, flush=True)


def main():
    parser = create_parser()
    args = parser.parse_args()
    try:
        train(args)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
