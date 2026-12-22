#!/usr/bin/env python3
"""Evaluate video desnowing predictions with the paper's scoring protocol.

Primary protocol: continuous BT.601 Y from saved uint8 RGB predictions,
Gaussian SSIM (sigma=1.5), no border crop, tile 384 / overlap 128, and
video-equal aggregation (average frames within a video, then average videos).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from basicsr.models.archs.desnow_arch import make_model

METRICS = ["y_psnr", "y_ssim", "rgb_psnr", "y_round_psnr", "y_round_ssim"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resets_before(frame_index: int, mode: str) -> bool:
    if mode == "continuous":
        return frame_index == 0
    if mode == "h5":
        return frame_index % 5 == 0
    raise ValueError(f"Unknown reset mode: {mode}")


def tile_coordinates(height: int, width: int, tile: int, overlap: int):
    height += (-height) % 8
    width += (-width) % 8
    tile = min(tile, height, width)
    if tile <= overlap or tile % 8 != 0 or overlap % 8 != 0:
        raise ValueError(
            f"Invalid tile/overlap: tile={tile}, overlap={overlap} "
            "(tile > overlap and both must be multiples of 8)"
        )
    stride = tile - overlap
    ys = list(range(0, height - tile, stride)) + [height - tile]
    xs = list(range(0, width - tile, stride)) + [width - tile]
    return [(y, x, tile) for y in ys for x in xs]


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Failed to read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise IOError(f"Failed to write image: {path}")


def to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0


def y_channel(image: np.ndarray) -> np.ndarray:
    values = image.astype(np.float64)
    return (65.481 * values[..., 0] + 128.553 * values[..., 1] + 24.966 * values[..., 2]) / 255.0 + 16.0


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float(10.0 * math.log10(255.0 ** 2 / mse)) if mse else float("inf")


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32) / 255.0
    b = b.astype(np.float32) / 255.0
    ma = gaussian_filter(a, 1.5)
    mb = gaussian_filter(b, 1.5)
    va = gaussian_filter(a * a, 1.5) - ma * ma
    vb = gaussian_filter(b * b, 1.5) - mb * mb
    cov = gaussian_filter(a * b, 1.5) - ma * mb
    return float(
        np.mean(
            ((2.0 * ma * mb + 0.01 ** 2) * (2.0 * cov + 0.03 ** 2))
            / ((ma * ma + mb * mb + 0.01 ** 2) * (va + vb + 0.03 ** 2))
        )
    )


def quality(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred_y = y_channel(prediction)
    target_y = y_channel(target)
    return {
        "y_psnr": psnr(pred_y, target_y),
        "y_ssim": ssim(pred_y, target_y),
        "rgb_psnr": psnr(prediction, target),
        "y_round_psnr": psnr(np.round(pred_y), np.round(target_y)),
        "y_round_ssim": ssim(np.round(pred_y), np.round(target_y)),
    }


class TiledRestorer:
    """Run independent tiles with recurrent state and uniform overlap fusion."""

    def __init__(self, model, device, batch_size=8, tile=384, overlap=128):
        self.model = model
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.tile = tile
        self.overlap = overlap
        self.cache = {}
        self.coordinates = None
        self.shape = None
        self.last_initialization_tiles = 0

    def clear(self) -> None:
        self.cache = {}

    @torch.inference_mode()
    def step(self, previous: torch.Tensor, current: torch.Tensor, reset: bool = False) -> torch.Tensor:
        if previous.shape != current.shape:
            raise ValueError("Previous and current frame shapes differ")
        _, _, height, width = current.shape
        if self.shape is None:
            self.shape = (height, width)
            self.coordinates = tile_coordinates(height, width, self.tile, self.overlap)
        elif self.shape != (height, width):
            raise ValueError("Frame shape changed within a video")
        if reset:
            self.clear()
        expected_new = not self.cache

        current = F.pad(current, (0, (-width) % 8, 0, (-height) % 8), "reflect")
        previous = F.pad(previous, (0, (-width) % 8, 0, (-height) % 8), "reflect")
        total = torch.zeros_like(current, device="cpu")
        weight = torch.zeros_like(total)
        new_cache = {}
        self.last_initialization_tiles = 0

        for start in range(0, len(self.coordinates), self.batch_size):
            batch = self.coordinates[start:start + self.batch_size]
            inp = torch.stack(
                [
                    torch.stack(
                        [
                            previous[0, :, y:y + t, x:x + t],
                            current[0, :, y:y + t, x:x + t],
                        ],
                        0,
                    )
                    for y, x, t in batch
                ],
                0,
            ).to(self.device)
            old = [self.cache.get((y, x)) for y, x, _ in batch]
            if expected_new:
                if not all(value is None for value in old):
                    raise RuntimeError("Cache state is partially initialized")
                key, value = None, None
                self.last_initialization_tiles += len(batch)
            else:
                if not all(value is not None for value in old):
                    raise RuntimeError("Cache state is missing for some tiles")

                def merge(which):
                    merged = []
                    for layer in range(len(old[0][which])):
                        parts = [entry[which][layer] for entry in old]
                        if parts[0] is None:
                            if not all(part is None for part in parts):
                                raise RuntimeError("Cache layer is partially initialized")
                            merged.append(None)
                        else:
                            merged.append(torch.cat(parts, 0))
                    return merged

                key, value = merge(0), merge(1)

            prediction, key, value = self.model(inp, key, value)
            if not torch.isfinite(prediction).all():
                raise FloatingPointError("Non-finite prediction")
            for state in key + value:
                if state is not None and not torch.isfinite(state).all():
                    raise FloatingPointError("Non-finite recurrent state")
            prediction = prediction.cpu()
            for j, (y, x, t) in enumerate(batch):
                new_cache[(y, x)] = (
                    [a[j:j + 1].detach().clone() if a is not None else None for a in key],
                    [a[j:j + 1].detach().clone() if a is not None else None for a in value],
                )
                total[..., y:y + t, x:x + t].add_(prediction[j:j + 1])
                weight[..., y:y + t, x:x + t].add_(1)

        if len(new_cache) != len(self.coordinates):
            raise RuntimeError("Incomplete tile cache")
        self.cache = new_cache
        if not (weight > 0).all():
            raise RuntimeError("Uncovered output pixels")
        return (total / weight).clamp(0, 1)[..., :height, :width]


def load_model(config_path: Path, weights_path: Path, device):
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Weights not found: {weights_path}. Download model weights as described in weights/README.md."
        )
    with config_path.open("r", encoding="utf-8") as handle:
        options = yaml.safe_load(handle)
    if options.get("use_both_input"):
        raise ValueError("Evaluation expects a single-frame model config (use_both_input: false)")
    model = make_model(options)
    try:
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(weights_path, map_location="cpu")
    state_dict = checkpoint["params"] if isinstance(checkpoint, dict) and "params" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval(), options


def resolve_data_dirs(data_root, input_dir, gt_dir):
    if input_dir or gt_dir:
        if not (input_dir and gt_dir):
            raise ValueError("Specify both --input-dir and --gt-dir")
        return Path(input_dir), Path(gt_dir)

    root = Path(data_root)
    if not root.exists() and os.environ.get("DATASET_ROOT"):
        fallback = Path(os.environ["DATASET_ROOT"]) / "RVSD" / "test"
        if fallback.exists():
            root = fallback
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_root}. "
            "Pass --data-root or --input-dir/--gt-dir."
        )
    for input_name, gt_name in (("snow", "clean"), ("blur", "gt")):
        input_path = root / input_name
        gt_path = root / gt_name
        if input_path.is_dir() and gt_path.is_dir():
            return input_path, gt_path
    raise FileNotFoundError(
        f"Could not find snow/clean or blur/gt directories under {root}"
    )


def collect_videos(input_dir: Path, gt_dir: Path, video=None, max_frames=None):
    gt_videos = sorted(path for path in gt_dir.iterdir() if path.is_dir())
    if video is not None:
        gt_videos = [
            path for path in gt_videos
            if path.name == video or (path.name.endswith("_GT") and path.name[:-3] == video)
        ]
    if not gt_videos:
        raise ValueError(f"No videos found in {gt_dir}" + (f" matching {video}" if video else ""))

    videos = []
    input_dirs = {path.name: path for path in input_dir.iterdir() if path.is_dir()}
    for gt_video in gt_videos:
        input_video = input_dirs.get(gt_video.name)
        if input_video is None and gt_video.name.endswith("_GT"):
            input_video = input_dirs.get(gt_video.name[:-3] + "_Snow")
        if input_video is None:
            raise FileNotFoundError(f"Missing input directory for video {gt_video.name}: {input_dir}")
        gt_files = sorted(
            path for path in gt_video.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        input_files = sorted(
            path for path in input_video.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not gt_files or not input_files:
            raise ValueError(f"Empty frame list for video {gt_video.name}")
        if len(gt_files) != len(input_files):
            raise ValueError(
                f"Frame count mismatch for video {gt_video.name}: "
                f"{len(input_files)} inputs vs {len(gt_files)} targets"
            )
        if max_frames is not None:
            gt_files = gt_files[:max_frames]
            input_files = input_files[:max_frames]
        video_name = gt_video.name[:-3] if gt_video.name.endswith("_GT") else gt_video.name
        videos.append((video_name, input_files, gt_files))
    return videos


def write_csv(path: Path, rows) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="options/inference.yml")
    parser.add_argument("--weights", default="weights/desnow_rvsd.pth")
    parser.add_argument("--data-root", default="./datasets/RVSD/test")
    parser.add_argument("--input-dir", help="Directory containing degraded frames (video folders)")
    parser.add_argument("--gt-dir", help="Directory containing clean frames (video folders)")
    parser.add_argument("--output-dir", default="outputs/eval")
    parser.add_argument("--video", help="Evaluate only one video folder")
    parser.add_argument("--max-frames", type=int, help="Limit frames per video (smoke tests only)")
    parser.add_argument("--reset", choices=("continuous", "h5"), default="continuous")
    parser.add_argument("--tile", type=int, default=384)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument(
        "--batch-size", type=int, default=8,
        help="Independent tiles per forward pass; use 1 for the serial reference",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--save-images", action=argparse.BooleanOptionalAction, default=True,
        help="Save uint8 RGB predictions under <output-dir>/images",
    )
    return parser


def main():
    args = build_parser().parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be positive")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    config_path = Path(args.config)
    weights_path = Path(args.weights)
    model, _ = load_model(config_path, weights_path, device)
    input_dir, gt_dir = resolve_data_dirs(args.data_root, args.input_dir, args.gt_dir)
    videos = collect_videos(input_dir, gt_dir, video=args.video, max_frames=args.max_frames)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    per_frame_rows = []
    per_video_rows = []

    for video_name, input_files, gt_files in videos:
        restorer = TiledRestorer(
            model, device, batch_size=args.batch_size,
            tile=args.tile, overlap=args.overlap,
        )
        previous = None
        video_rows = []
        for index, (input_path, gt_path) in enumerate(zip(input_files, gt_files)):
            current = to_tensor(read_rgb(input_path)).to(device)
            if previous is None:
                previous = current
            reset = resets_before(index, args.reset)
            prediction = restorer.step(previous, current, reset=reset)
            expected_initialization = len(restorer.coordinates) if reset else 0
            if restorer.last_initialization_tiles != expected_initialization:
                raise RuntimeError(
                    f"{video_name} frame {index}: expected "
                    f"{expected_initialization} initialized tiles, got "
                    f"{restorer.last_initialization_tiles}"
                )

            pred_uint8 = (prediction[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            gt_uint8 = read_rgb(gt_path)
            if pred_uint8.shape != gt_uint8.shape:
                raise ValueError(
                    f"{video_name} frame {index}: shape mismatch "
                    f"{pred_uint8.shape} vs {gt_uint8.shape}"
                )
            metrics = quality(pred_uint8, gt_uint8)
            if not all(math.isfinite(value) for value in metrics.values()):
                raise FloatingPointError(f"{video_name} frame {index}: non-finite metric")
            prediction_relative = ""
            if args.save_images:
                prediction_path = output_dir / "images" / video_name / f"Frame_{index + 1}.png"
                save_rgb(prediction_path, pred_uint8)
                prediction_relative = str(prediction_path.relative_to(output_dir))

            row = {
                "video": video_name,
                "frame_index": index,
                "filename": input_path.name,
                "gt_filename": gt_path.name,
                "prediction": prediction_relative,
                "reset_before": reset,
                "history_frames": index if args.reset == "continuous" else index % 5,
                "initialization_tiles": restorer.last_initialization_tiles,
                "tile_count": len(restorer.coordinates),
                **metrics,
            }
            video_rows.append(row)
            per_frame_rows.append(row)
            previous = current

        video_row = {
            "video": video_name,
            "frames": len(video_rows),
            **{metric: float(np.mean([row[metric] for row in video_rows])) for metric in METRICS},
        }
        per_video_rows.append(video_row)
        print(
            f"{video_name}\t{len(video_rows)}\t"
            f"Y-PSNR={video_row['y_psnr']:.6f}\tY-SSIM={video_row['y_ssim']:.6f}",
            flush=True,
        )

    summary_rows = []
    for aggregation in ("video_equal", "frame_equal"):
        if aggregation == "video_equal":
            values = {
                metric: float(np.mean([row[metric] for row in per_video_rows]))
                for metric in METRICS
            }
        else:
            values = {
                metric: float(np.mean([row[metric] for row in per_frame_rows]))
                for metric in METRICS
            }
        summary_rows.append({
            "mode": args.reset,
            "aggregation": aggregation,
            "videos": len(per_video_rows),
            "frames": len(per_frame_rows),
            **values,
        })

    write_csv(output_dir / "per_frame.csv", per_frame_rows)
    write_csv(output_dir / "per_video.csv", per_video_rows)
    write_csv(output_dir / "summary.csv", summary_rows)

    metadata = {
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "weights": str(weights_path),
        "weights_sha256": sha256_file(weights_path),
        "input_dir": str(input_dir),
        "gt_dir": str(gt_dir),
        "output_dir": str(output_dir),
        "videos": len(per_video_rows),
        "frames": len(per_frame_rows),
        "reset_mode": args.reset,
        "tile": args.tile,
        "overlap": args.overlap,
        "batch_size": args.batch_size,
        "precision": "fp32",
        "tf32": False,
        "metric": "saved uint8 RGB -> continuous BT.601 Y; peak 255; no border crop; Gaussian SSIM sigma=1.5",
        "primary_aggregation": "mean frame score per video, then equal weight across videos",
        "torch": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "elapsed_seconds": time.monotonic() - started,
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print("Summary:")
    for row in summary_rows:
        print(
            f"  {row['aggregation']}: videos={row['videos']} frames={row['frames']} "
            f"Y-PSNR={row['y_psnr']:.6f} Y-SSIM={row['y_ssim']:.6f} "
            f"RGB-PSNR={row['rgb_psnr']:.6f} "
            f"Y-round-PSNR={row['y_round_psnr']:.6f} Y-round-SSIM={row['y_round_ssim']:.6f}"
        )
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()
