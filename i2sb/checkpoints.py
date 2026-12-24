import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .network import ARCHITECTURE_DEFAULTS, Conditioning, read_model_config

FIRST_CONV = "diffusion_model.input_blocks.0.0.weight"
OUTPUT_CONV = "diffusion_model.out.2.weight"
LABEL_EMBEDDING = "diffusion_model.label_emb.weight"


def load_checkpoint(path):
    # Older training checkpoints recorded NumPy scalar losses and metrics.
    numpy_scalar = np._core.multiarray.scalar
    allowed = [
        (numpy_scalar, "numpy.core.multiarray.scalar"),
        numpy_scalar,
        np.dtype,
        type(np.dtype("float32")),
        type(np.dtype("float64")),
        type(np.dtype("int32")),
        type(np.dtype("int64")),
    ]
    try:
        with torch.serialization.safe_globals(allowed):
            return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError(
            "The checkpoint contains an unsupported serialized object. "
            "Export its model state_dict as a tensor-only checkpoint."
        ) from exc


def save_checkpoint(checkpoint, path):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def model_state(checkpoint, weights="net"):
    if not isinstance(checkpoint, dict):
        raise ValueError("A checkpoint must contain a PyTorch model state dictionary.")
    ema = checkpoint.get("ema")
    if weights == "ema" and not isinstance(ema, dict):
        raise ValueError("The checkpoint has no EMA weights. Use --weights net.")
    shadows = ema if isinstance(ema, dict) and "shadow_params" in ema else None
    if weights == "ema" and shadows is None:
        state = ema
    else:
        state = checkpoint.get("net", checkpoint.get("state_dict", checkpoint))
        if state is checkpoint and isinstance(ema, dict) and shadows is None:
            state = ema
    if not isinstance(state, dict) or not state:
        raise ValueError("The checkpoint has no model weights.")

    cleaned = {}
    for name, value in state.items():
        name = name.removeprefix("module.")
        if not name.startswith("diffusion_model."):
            name = "diffusion_model." + name
        cleaned[name] = value
    if not all(torch.is_tensor(cleaned.get(key)) and cleaned[key].ndim == 4
               for key in (FIRST_CONV, OUTPUT_CONV)):
        raise ValueError("The checkpoint has no recognizable bridge U-Net weights.")
    return cleaned, shadows if weights == "ema" else None


def inference_architecture(args, saved, state, has_heatmap):
    architecture = ARCHITECTURE_DEFAULTS | {
        "num_channels": state[FIRST_CONV].shape[0],
        "class_cond": LABEL_EMBEDDING in state,
    } | saved.get("architecture", {}) | read_model_config(args.model_config)
    if args.image_size is not None:
        architecture["image_size"] = args.image_size

    saved_conditioning = saved.get("conditioning", {})
    source_condition = args.cond_x1 if args.cond_x1 is not None else saved_conditioning.get("cond_x1")
    use_heatmap = args.use_heatmap if args.use_heatmap is not None else saved_conditioning.get("use_heatmap")
    output_channels = state[OUTPUT_CONV].shape[0]
    input_channels = state[FIRST_CONV].shape[1]
    if output_channels not in {1, 3}:
        raise ValueError(f"Expected a bridge with 1 or 3 output channels, found {output_channels}.")

    candidates = []
    for cond_x1 in (True, False):
        for heatmap in (True, False):
            candidate = Conditioning(output_channels, cond_x1, heatmap)
            if (candidate.input_channels == input_channels
                    and (source_condition is None or source_condition == cond_x1)
                    and (use_heatmap is None or use_heatmap == heatmap)):
                candidates.append(candidate)
    if not candidates:
        raise ValueError(
            f"Conditioning options do not match the checkpoint's {input_channels} input and "
            f"{output_channels} output channels."
        )
    if len(candidates) > 1:
        # A legacy 2-input grayscale network could use either the source or a heatmap.
        candidates = [candidate for candidate in candidates if candidate.use_heatmap == has_heatmap]
    return architecture, candidates[0]


def initialize_training_weights(model, checkpoint):
    state, _ = model_state(checkpoint)
    expected = model.state_dict()
    first_conv = state[FIRST_CONV]
    conditioning = model.conditioning
    target_channels = conditioning.image_channels
    source_channels = state[OUTPUT_CONV].shape[0]
    grayscale_conversion = target_channels == 1 and source_channels in {3, 6}
    if first_conv.shape[1] == 3 and (first_conv.shape[1] != conditioning.input_channels or grayscale_conversion):
        image_weights = first_conv
        if conditioning.image_channels == 1:
            image_weights = first_conv.sum(dim=1, keepdim=True)
        parts = [image_weights]
        if conditioning.cond_x1:
            parts.append(0.1 * image_weights)
        if conditioning.use_heatmap:
            parts.append(first_conv.mean(dim=1, keepdim=True))
        state[FIRST_CONV] = torch.cat(parts, dim=1)
    elif first_conv.shape[1] == 6 and conditioning.input_channels == 7:
        state[FIRST_CONV] = torch.cat((first_conv, first_conv[:, :3].mean(dim=1, keepdim=True)), dim=1)

    if source_channels == 6 or grayscale_conversion:
        for key in (OUTPUT_CONV, "diffusion_model.out.2.bias"):
            tensor = state[key][:3]
            state[key] = tensor if target_channels == 3 else tensor.mean(dim=0, keepdim=True)
    if state[FIRST_CONV].shape != expected[FIRST_CONV].shape:
        raise ValueError("The initialization weights have an incompatible first convolution.")
    model.load_state_dict(state, strict=True)
