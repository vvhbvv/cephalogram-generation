# Landmark-guided cephalogram generation

This package implements Stage 2 of an orthodontic image prediction pipeline. Given a registered pre-treatment cephalogram and, for a landmark-conditioned checkpoint, a single-channel heatmap of predicted post-treatment landmarks, the bridge samples a post-treatment cephalogram. Landmark prediction and registration are upstream steps. The archive contains source code and a script that creates geometric test inputs. Clinical inputs and model checkpoints are supplied locally.

## Installation

The following commands use Python 3.10–3.12 and the PyTorch 2.6 CPU wheel. For CUDA, install a matching PyTorch build first and then install the remaining requirements.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Run the following commands from the extracted directory. Paths in the examples are relative to that directory.

## Generate one image

```bash
python inference.py \
  --ckpt-path checkpoints/landmark_guided.pt \
  --input data/val/pre_img/case_002_pre.png \
  --heatmap data/val/heatmaps/case_002_post.npy \
  --output results/case_002_post.png \
  --nfe 50 --seed 0
```

The heatmap is a finite array in `[0, 1]` with shape `(H, W)` or `(1, H, W)`. Its coordinate frame must match the input cephalogram. The loader resizes both inputs to the training resolution. Use the heatmap produced from predicted post-treatment landmarks for ordinary inference. Heatmaps from observed post-treatment landmarks are intended for oracle evaluation with the corresponding checkpoint.

The CLI reads the architecture and bridge schedule from checkpoints written by `train.py`. For a legacy checkpoint, pass its trained `--image-size`, `--interval`, `--beta-max`, `--t0` and `--T` values when they differ from the CLI defaults of 256, 1000, 0.1, 0.0001 and 1.0. The default architecture is a 256-pixel U-Net. Use `--model-config` to specify architectural differences. `--nfe` sets the reverse evaluations and must be smaller than `--interval`. The inference examples use 50 evaluations for faster sampling. The original batch launcher used `--nfe 200` on a 1000-step schedule.

Inference accepts raw model state dictionaries and legacy checkpoint dictionaries with a `net` entry, including weights saved through DistributedDataParallel. The default uses `net` weights. Select `--weights ema` to use the EMA parameters from a checkpoint that stores them. For a checkpoint trained without heatmaps, omit `--heatmap` or `--heatmap-dir`. A legacy one-channel model with two input channels can be disambiguated with `--no-cond-x1 --use-heatmap` for noisy image plus heatmap, or `--cond-x1 --no-use-heatmap` for noisy image plus source image.

## Generate a directory of images

```bash
python inference.py --mode batch \
  --ckpt-path checkpoints/landmark_guided.pt \
  --input-dir data/val/pre_img --heatmap-dir data/val/heatmaps \
  --output-dir results/generated --nfe 50 --seed 0
```

The batch loader accepts PNG and JPEG sources. For `case_002_pre.png` it looks for `case_002_post.npy` or `case_002_post_heatmap.npy` and writes `case_002_post.png`. If the source has no `_pre` suffix, the stem is preserved. The batch report records each file's outcome.

Pass `--gt` for a single image or `--gt-dir data/val/post_img_registered` for a batch to compute MAE, PSNR and SSIM. Batch evaluation pairs inputs ending in `_pre` with references ending in `_post`, and matches other inputs by their original stem. When a reference is missing, the script still generates the image, reports `missing_gt`, and exits with a nonzero status. The metrics summary reports the number of scored pairs and the number of inputs. To add AlexNet LPIPS, install `lpips` and pass `--lpips` with the reference images. Single-image mode can write sampling frames from the same pass with `--save-trajectory`.

## Train with paired data

Arrange the paired images and landmark heatmaps as follows. Put the registered post-treatment images in `post_img_registered`. The arrays and images can have different pixel resolutions as long as their fields of view match.

```text
data/
  train/
    pre_img/case_001_pre.png
    post_img_registered/case_001_post.png
    heatmaps/case_001_post.npy
  val/
    pre_img/case_002_pre.png
    post_img_registered/case_002_post.png
    heatmaps/case_002_post.npy
```

For existing datasets, the loader also accepts `pre_img_512`, `post_img_regis_512` and `heatmaps_sigma3.0` as aliases. If both names exist for a directory in the same split, the layout shown above takes precedence.

| Training variant | Denoiser heatmap | Objective |
| --- | --- | --- |
| `no-heatmap` | Omitted | Denoising MSE |
| `heatmap` | Included | Denoising MSE |
| `weighted` | Included | Spatially weighted denoising MSE |
| `full` | Included | Spatially weighted denoising MSE plus image L1 and Sobel gradient losses |

```bash
python train.py --cepha-data-root data --name landmark_guided \
  --variant weighted --image-size 256 --interval 1000 --beta-max 0.1 \
  --batch-size 16 --microbatch 8 --lr 1e-4 --num-itr 100000 --device cuda
```

The command uses one device and writes checkpoints and a CSV log under `runs/landmark_guided/`. The original launcher settings are shown for the schedule and optimizer. Supply the values from your experiment when reproducing a specific run. Training starts from random initialization by default. For a run with pretrained initialization, pass compatible local ADM or bridge weights via `--init-weights`. To continue a run from this package, pass `--resume runs/landmark_guided/latest.pt` with the same model and loss options, a higher total `--num-itr`, and a new run name. Continuation restores the model, optimizer, scheduler and EMA state. If `--bbox-min-peaks` is omitted on resume, training uses the value saved in the checkpoint.

The `weighted` and `full` variants use a base pixel weight of `1 + 4H`. By default, a rectangular region of interest is computed for each resized heatmap with at least 40 local peaks above 0.5. The box encloses the 40 strongest peaks, is expanded by 10% on each side, and is clipped to the image. Pixel weights inside the box have a minimum of 3. Samples with fewer eligible peaks use only the base heatmap weights. Use `--bbox-min-peaks` to change the peak threshold and the number of peaks retained. Use `--bbox-weight 1` for heatmap weighting alone. The `full` defaults for L1 and Sobel weights are 0.3 and 0.1. Set each with `--l1-weight` and `--gradient-weight`.

By default the network works with three-channel image tensors and includes the pre-treatment image as a separate denoiser condition. Use `--image-channels 1 --no-cond-x1` when training a grayscale heatmap-conditioned denoiser whose only channels are the noisy image and the heatmap. The pre-treatment image still supplies the starting endpoint for the bridge.

## Run a CPU smoke test

```bash
python examples/make_synthetic_data.py --output-dir demo_data

python train.py --cepha-data-root demo_data --name smoke --device cpu \
  --model-config examples/smoke_model.json --variant weighted \
  --interval 8 --batch-size 2 --microbatch 1 --bbox-min-peaks 1 --num-itr 2

python inference.py --ckpt-path runs/smoke/latest.pt --device cpu \
  --input demo_data/val/pre_img/synthetic_001_pre.png \
  --heatmap demo_data/val/heatmaps/synthetic_001_post.npy \
  --output results/smoke_post.png --nfe 2 --seed 0
```

The smoke test exercises input pairing, heatmap loading, optimization, checkpoint saving and sampling with a small model. It sets `--bbox-min-peaks 1` because each synthetic heatmap contains one landmark.

## License and attribution

The bridge implementation derives from [I²SB by Liu et al. (ICML 2023)](https://github.com/NVlabs/I2SB). The bundled [NVIDIA Source Code License for I2SB](LICENSE) permits use for non-commercial research or evaluation under its terms.

The ADM U-Net implementation is adapted from [OpenAI guided-diffusion](https://github.com/openai/guided-diffusion). Its license is retained in [LICENSE_GUIDED_DIFFUSION](guided_diffusion/LICENSE_GUIDED_DIFFUSION).
