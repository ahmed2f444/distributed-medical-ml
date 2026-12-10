"""Standalone inference script to overlay predicted tumor masks on validation MRI slices."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.metrics import compute_segmentation_metrics
from src.model import MedicalUNet
from src.preprocessing import discover_mri_pairs, preprocess_scan_and_mask, split_by_patient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference with trained MedicalUNet and save mask overlays."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_medical_unet.pt",
        help="Path to trained rank-0 checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/overlays",
        help="Directory to write comparison PNG images.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=6,
        help="Number of validation slices (prioritizing tumor-positive slices) to render.",
    )
    return parser.parse_args()


def render_overlay_figure(
    scan_2d: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Save a 3-panel comparison: FLAIR scan, Ground Truth overlay, Predicted overlay."""
    scan_u8 = np.clip(
        (scan_2d - scan_2d.min()) / (scan_2d.max() - scan_2d.min() + 1e-6) * 255.0,
        0,
        255,
    ).astype(np.uint8)
    base_rgb = cv2.cvtColor(scan_u8, cv2.COLOR_GRAY2RGB)

    gt_overlay = base_rgb.copy()
    gt_overlay[gt_mask == 1] = [46, 204, 113]  # Green for ground truth tumor

    pred_overlay = base_rgb.copy()
    pred_overlay[pred_mask == 1] = [231, 76, 60]  # Red for predicted tumor

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(scan_u8, cmap="gray")
    axes[0].set_title("Input FLAIR MRI")
    axes[1].imshow(cv2.addWeighted(base_rgb, 0.65, gt_overlay, 0.35, 0))
    axes[1].set_title("Ground Truth Mask")
    axes[2].imshow(cv2.addWeighted(base_rgb, 0.65, pred_overlay, 0.35, 0))
    axes[2].set_title("Predicted Mask")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    seed = int(cfg["project"]["seed"])

    model = MedicalUNet(
        in_channels=int(model_cfg["in_channels"]),
        out_classes=int(model_cfg["out_classes"]),
        base_features=int(model_cfg["base_features"]),
        residual=bool(model_cfg.get("residual", False)),
        attention=bool(model_cfg.get("attention", False)),
        dropout=float(model_cfg.get("dropout", 0.0)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    pairs = discover_mri_pairs(data_cfg["root_dir"])
    _, val_pairs = split_by_patient(
        pairs,
        val_split=float(data_cfg["val_split"]),
        seed=seed,
        max_samples=data_cfg.get("max_samples"),
    )

    # Prioritize validation slices that contain a tumor mask so overlays are informative.
    positive_samples = []
    fallback_samples = []
    image_size = int(data_cfg["image_size"])
    in_channels = int(data_cfg["in_channels"])
    apply_denoise = bool(data_cfg["apply_denoise"])

    for pair in val_pairs:
        scan_chw, mask_hw = preprocess_scan_and_mask(
            scan_path=pair.scan_path,
            mask_path=pair.mask_path,
            image_size=image_size,
            in_channels=in_channels,
            apply_denoise=apply_denoise,
            augment=False,
        )
        item = (pair, scan_chw, mask_hw)
        if mask_hw.sum() > 0:
            positive_samples.append(item)
            if len(positive_samples) >= args.num_samples:
                break
        elif len(fallback_samples) < args.num_samples:
            fallback_samples.append(item)

    selected = positive_samples if positive_samples else fallback_samples
    out_dir = Path(args.output_dir)

    for idx, (pair, scan_chw, mask_hw) in enumerate(selected, start=1):
        logits = model(torch.from_numpy(scan_chw).unsqueeze(0))
        metrics = compute_segmentation_metrics(
            logits, torch.from_numpy(mask_hw).unsqueeze(0)
        )
        pred_mask = torch.argmax(logits, dim=1).squeeze(0).numpy()
        out_file = out_dir / f"overlay_{idx:02d}_{pair.scan_path.stem}.png"
        render_overlay_figure(
            scan_2d=scan_chw[1] if scan_chw.shape[0] > 1 else scan_chw[0],
            gt_mask=mask_hw,
            pred_mask=pred_mask,
            title=f"{pair.scan_path.stem} | Dice={metrics['dice']:.3f} | IoU={metrics['iou']:.3f}",
            out_path=out_file,
        )
        print(f"Saved {out_file} (Dice={metrics['dice']:.4f})")


if __name__ == "__main__":
    main()
