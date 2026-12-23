"""Write geometric test images and heatmaps for the command-line smoke test."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def draw_image(size, offset):
    image = Image.new("L", (size, size), 32)
    draw = ImageDraw.Draw(image)
    draw.ellipse((size // 8, size // 8, 3 * size // 4, 3 * size // 4), fill=104)
    draw.rectangle((size // 3 + offset, size // 2, size // 2 + offset, 3 * size // 4), fill=208)
    return image


def generate(root, size):
    if size < 16:
        raise ValueError("Use an image size of at least 16 pixels.")
    yy, xx = np.mgrid[:size, :size]
    for split, count in (("train", 3), ("val", 2)):
        split_directory = root / split
        source_directory = split_directory / "pre_img"
        target_directory = split_directory / "post_img_registered"
        heatmap_directory = split_directory / "heatmaps"
        for directory in (source_directory, target_directory, heatmap_directory):
            directory.mkdir(parents=True, exist_ok=True)
        for index in range(1, count + 1):
            stem = f"synthetic_{index:03d}"
            draw_image(size, index).save(source_directory / f"{stem}_pre.png")
            draw_image(size, index + 2).save(target_directory / f"{stem}_post.png")
            center_x = size // 2 + index + 2
            center_y = 3 * size // 4
            squared_distance = (xx - center_x) ** 2 + (yy - center_y) ** 2
            heatmap = np.exp(-squared_distance / (2 * 3.0 ** 2)).astype(np.float32)
            np.save(heatmap_directory / f"{stem}_post.npy", heatmap, allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=32)
    args = parser.parse_args()
    generate(args.output_dir, args.image_size)
    print(f"Created synthetic pairs in {args.output_dir}")
