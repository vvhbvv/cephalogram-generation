"""Generate post-treatment cephalograms from registered source images."""

import argparse
import json
from pathlib import Path

import torch

from i2sb.bridge import add_bridge_arguments, bridge_settings, build_bridge, sample
from i2sb.checkpoints import inference_architecture, load_checkpoint, model_state
from i2sb.data import (
    IMAGE_EXTENSIONS,
    find_heatmap,
    find_target,
    output_stem,
    read_heatmap,
    read_image,
    write_image,
)
from i2sb.metrics import image_metrics, summarize_results
from i2sb.network import Image256Net


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-path", "--ckpt_path", required=True, type=Path)
    parser.add_argument("--weights", choices=("net", "ema"), default="net", help="checkpoint parameters to use")
    parser.add_argument("--model-config", type=Path, help="U-Net settings JSON for legacy weights")
    parser.add_argument("--image-size", type=int, help="trained resolution, if absent from checkpoint metadata")
    parser.add_argument("--cond-x1", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use-heatmap", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--clip-denoise", action=argparse.BooleanOptionalAction, default=True)
    add_bridge_arguments(parser)
    parser.add_argument("--nfe", type=int, help="number of reverse network evaluations")
    parser.add_argument("--mode", choices=("single", "batch"), default="single")
    parser.add_argument("--input", type=Path, help="source image for single mode")
    parser.add_argument("--heatmap", type=Path, help="single-channel .npy heatmap for single mode")
    parser.add_argument("--output", type=Path, default=Path("output.png"))
    parser.add_argument("--input-dir", "--input_dir", type=Path, help="source images for batch mode")
    parser.add_argument("--heatmap-dir", "--heatmap_dir", type=Path)
    parser.add_argument("--output-dir", "--output_dir", type=Path, default=Path("inference_results"))
    parser.add_argument("--gt", type=Path, help="optional registered reference image for single mode")
    parser.add_argument("--gt-dir", "--gt_dir", type=Path, help="optional registered reference images for batch mode")
    parser.add_argument("--lpips", action="store_true", help="also compute AlexNet LPIPS when references are supplied")
    parser.add_argument("--save-trajectory", "--save_trajectory", action="store_true", help="save single-image sampling frames")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device such as cuda:1")
    parser.add_argument("--seed", type=int, help="random seed for reverse sampling")
    return parser


def validate_paths(args, parser):
    if not args.ckpt_path.is_file():
        parser.error(f"Checkpoint not found: {args.ckpt_path}")
    if args.mode == "single":
        if args.input is None or not args.input.is_file():
            parser.error("Single mode requires an existing --input image.")
        for path in (args.heatmap, args.gt):
            if path is not None and not path.is_file():
                parser.error(f"Input file not found: {path}")
        if args.input.resolve() == args.output.resolve() or (args.gt and args.gt.resolve() == args.output.resolve()):
            parser.error("Output must use a different path from the source and reference.")
    else:
        if args.input_dir is None or not args.input_dir.is_dir():
            parser.error("Batch mode requires an existing --input-dir.")
        for directory in (args.heatmap_dir, args.gt_dir):
            if directory is not None and not directory.is_dir():
                parser.error(f"Input directory not found: {directory}")
        if any(args.output_dir.resolve() == directory.resolve() for directory in (args.input_dir, args.gt_dir) if directory):
            parser.error("Output directory must differ from the source and reference directories.")
        if args.save_trajectory:
            parser.error("--save-trajectory requires single mode.")
    if args.lpips and (args.gt if args.mode == "single" else args.gt_dir) is None:
        parser.error("--lpips requires a reference via --gt or --gt-dir.")


def load_lpips(device):
    try:
        import lpips
    except ImportError as exc:
        raise ValueError("Install the optional lpips package to use --lpips.") from exc
    return lpips.LPIPS(net="alex").to(device).eval()


@torch.inference_mode()
def generate(args, model, diffusion, bridge, size, input_path, output_path,
             heatmap_path=None, gt_path=None, lpips_metric=None):
    channels = model.conditioning.image_channels
    protected = (input_path, heatmap_path, gt_path, args.ckpt_path)
    if any(output_path.resolve() == path.resolve() for path in protected if path is not None):
        raise ValueError("Output would overwrite an input file.")
    source = read_image(input_path, size, channels, source=True).unsqueeze(0).to(args.device)
    heatmap = None
    if model.conditioning.use_heatmap:
        if heatmap_path is None:
            raise ValueError(f"No paired heatmap found for {input_path.name}.")
        heatmap = read_heatmap(heatmap_path, size).unsqueeze(0).to(args.device)
    target = read_image(gt_path, size, channels).unsqueeze(0).to(args.device) if gt_path else None
    prediction, states = sample(
        model, diffusion, source, heatmap, bridge, args.nfe, args.clip_denoise,
        log_count=10 if args.save_trajectory else 1,
    )
    metrics = image_metrics(prediction.to(args.device), target, lpips_metric) if target is not None else {}
    write_image(prediction[0], output_path)
    if args.save_trajectory:
        trajectory = output_path.parent / f"{output_path.stem}_trajectory"
        for index, image in enumerate(states[0]):
            write_image(image, trajectory / f"step_{index:03d}.png")
    return metrics


def run_batch(args, model, diffusion, bridge, size, lpips_metric):
    sources = sorted(
        path for path in args.input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not sources:
        raise ValueError(f"No supported images found in {args.input_dir}.")
    outputs = [args.output_dir / (output_stem(path.stem) + path.suffix) for path in sources]
    if len(set(outputs)) != len(outputs):
        raise ValueError("Some inputs map to the same output filename.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for source, output in zip(sources, outputs):
        heatmap = find_heatmap(source, args.heatmap_dir) if args.heatmap_dir else None
        target = find_target(source, args.gt_dir) if args.gt_dir else None
        row = {"input": source.name, "gt": target.name if target else None}
        try:
            row.update(generate(args, model, diffusion, bridge, size, source, output, heatmap, target, lpips_metric))
        except (OSError, RuntimeError, ValueError) as exc:
            row.update(output=None, status="failed", error=str(exc))
            print(f"{source.name}: {exc}")
        else:
            row.update(output=output.name, status="success")
            if args.gt_dir and target is None:
                error = f"No paired reference found in {args.gt_dir}."
                row.update(status="missing_gt", error=error)
                print(f"{source.name}: {error}")
        results.append(row)
    (args.output_dir / "inference_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.gt_dir:
        scored_count = sum("mae" in row for row in results)
        pairs = f"Paired samples: {scored_count}/{len(results)}"
        (args.output_dir / "inference_metrics_summary.txt").write_text(
            "\n".join([pairs, *summarize_results(results)]) + "\n", encoding="utf-8"
        )
        print(pairs)
    generated_count = sum(row["output"] is not None for row in results)
    print(f"Generated {generated_count} of {len(results)} images in {args.output_dir}")
    return 0 if all(row["status"] == "success" for row in results) else 1


def main():
    parser = create_parser()
    args = parser.parse_args()
    validate_paths(args, parser)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = torch.device(args.device)
    if args.device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.")
    if args.seed is not None:
        torch.manual_seed(args.seed)

    try:
        checkpoint = load_checkpoint(args.ckpt_path)
        state, ema_state = model_state(checkpoint, args.weights)
        metadata = checkpoint.get("meta", {})
        has_heatmap = bool(args.heatmap if args.mode == "single" else args.heatmap_dir)
        architecture, conditioning = inference_architecture(args, metadata, state, has_heatmap)
        if conditioning.use_heatmap and not has_heatmap:
            raise ValueError("This checkpoint requires --heatmap in single mode or --heatmap-dir in batch mode.")
        if has_heatmap and not conditioning.use_heatmap:
            raise ValueError("This checkpoint has no heatmap input. Remove the heatmap argument.")
        bridge = bridge_settings(args, metadata.get("bridge"))
        diffusion, noise_levels = build_bridge(bridge, args.device)
        if args.nfe is None:
            args.nfe = min(100, bridge["interval"] - 1)
        if not 0 < args.nfe < bridge["interval"]:
            raise ValueError("--nfe must be at least 1 and smaller than --interval.")

        model = Image256Net(architecture, conditioning, noise_levels)
        model.load_state_dict(state, strict=True)
        if ema_state is not None:
            from torch_ema import ExponentialMovingAverage
            ema = ExponentialMovingAverage(model.parameters(), decay=ema_state["decay"])
            ema.load_state_dict(ema_state)
            ema.copy_to()
            del ema
        del checkpoint, state, ema_state
        model.to(args.device).eval()
        lpips_metric = load_lpips(args.device) if args.lpips else None
        size = architecture["image_size"]
        print(f"Model on {args.device}, input channels {conditioning.input_channels}, schedule steps {bridge['interval']}, NFE {args.nfe}")
        if args.mode == "batch":
            return run_batch(args, model, diffusion, bridge, size, lpips_metric)
        metrics = generate(args, model, diffusion, bridge, size, args.input, args.output,
                           args.heatmap, args.gt, lpips_metric)
        print(f"Saved {args.output}")
        for name, value in metrics.items():
            print(f"{name.upper()} {value:.4f}")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
