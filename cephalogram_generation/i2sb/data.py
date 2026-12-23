from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
LEGACY_DIRECTORIES = {
    "pre_img": "pre_img_512",
    "post_img_registered": "post_img_regis_512",
    "heatmaps": "heatmaps_sigma3.0",
}


def read_image(path, size, channels, source=False):
    # Original training converts the source to grayscale, then repeats it for RGB models.
    mode = "L" if source or channels == 1 else "RGB"
    with Image.open(path) as image:
        image = image.convert(mode).resize((size, size), Image.Resampling.BILINEAR)
        pixels = torch.from_numpy(np.array(image, copy=True))
    tensor = pixels.unsqueeze(0) if pixels.ndim == 2 else pixels.permute(2, 0, 1)
    if source and channels == 3:
        tensor = tensor.expand(3, -1, -1)
    return tensor.float().div(127.5).sub(1)


def read_heatmap(path, size):
    array = np.load(path, allow_pickle=False).astype(np.float32)
    if array.ndim == 2:
        array = array[None, :, :]
    if array.ndim != 3 or array.shape[0] != 1 or array.size == 0:
        raise ValueError(f"{path} must contain a heatmap with shape (H, W) or (1, H, W).")
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError(f"{path} must contain finite heatmap values in [0, 1].")
    tensor = torch.from_numpy(array)
    if tensor.shape[-2:] != (size, size):
        tensor = F.interpolate(
            tensor.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
        ).squeeze(0)
    return tensor


def write_image(tensor, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = tensor.detach().cpu().clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)
    array = pixels[0] if pixels.size(0) == 1 else pixels.permute(1, 2, 0)
    Image.fromarray(array.contiguous().numpy()).save(path)


def output_stem(stem):
    return stem.removesuffix("_pre") + "_post" if stem.endswith("_pre") else stem


def find_heatmap(input_path, directory):
    stem = output_stem(input_path.stem)
    for name in (f"{stem}.npy", f"{stem}_heatmap.npy"):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def find_target(input_path, directory):
    stem = output_stem(input_path.stem)
    extensions = [input_path.suffix, *sorted(IMAGE_EXTENSIONS - {input_path.suffix})]
    source_path = input_path.resolve()
    for extension in extensions:
        candidate = directory / f"{stem}{extension}"
        if candidate.is_file() and candidate.resolve() != source_path:
            return candidate
    return None


def data_directory(split_directory, name):
    directory = split_directory / name
    if directory.is_dir():
        return directory
    legacy_directory = split_directory / LEGACY_DIRECTORIES[name]
    if legacy_directory.is_dir():
        return legacy_directory
    raise ValueError(f"Missing data directory: {directory} (legacy path: {legacy_directory})")


class CephalogramDataset(Dataset):
    """Read paired data for one split and apply a shared training flip."""

    def __init__(self, root, split, image_size, conditioning, flip=True):
        split_directory = Path(root) / split
        source_directory = data_directory(split_directory, "pre_img")
        target_directory = data_directory(split_directory, "post_img_registered")
        heatmap_directory = data_directory(split_directory, "heatmaps") if conditioning.use_heatmap else None

        self.samples = []
        for source in sorted(source_directory.glob("*_pre.png")):
            target = target_directory / (output_stem(source.stem) + ".png")
            if not target.is_file():
                raise ValueError(f"Missing paired target for {source.name}: {target}")
            heatmap = None
            if heatmap_directory is not None:
                heatmap = find_heatmap(source, heatmap_directory)
                if heatmap is None:
                    raise ValueError(f"Missing paired heatmap for {source.name} in {heatmap_directory}")
            self.samples.append((source, target, heatmap))
        if not self.samples:
            raise ValueError(f"No *_pre.png files found in {source_directory}.")
        self.image_size = image_size
        self.conditioning = conditioning
        self.flip = flip and split == "train"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        source, target, heatmap = self.samples[index]
        channels = self.conditioning.image_channels
        inputs = {
            "source": read_image(source, self.image_size, channels, source=True),
            "target": read_image(target, self.image_size, channels),
        }
        if heatmap is not None:
            inputs["heatmap"] = read_heatmap(heatmap, self.image_size)
        if self.flip and torch.rand(()) < 0.5:
            inputs = {name: tensor.flip(-1) for name, tensor in inputs.items()}
        return inputs
