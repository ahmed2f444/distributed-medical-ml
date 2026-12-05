"""Segmentation accuracy and distributed training benchmark metrics."""

from __future__ import annotations

import csv
from pathlib import Path
import torch


@torch.no_grad()
def compute_segmentation_metrics(
    logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-5
) -> dict[str, float]:
    """Compute foreground Dice coefficient, IoU, and pixel accuracy from logits."""
    preds = torch.argmax(logits, dim=1)
    pred_fg = (preds == 1).float()
    true_fg = (targets == 1).float()

    intersection = float((pred_fg * true_fg).sum().item())
    pred_sum = float(pred_fg.sum().item())
    true_sum = float(true_fg.sum().item())
    union = pred_sum + true_sum - intersection

    dice = (2.0 * intersection + smooth) / (pred_sum + true_sum + smooth)
    iou = (intersection + smooth) / (union + smooth)
    pixel_acc = float((preds == targets).float().mean().item())
    return {"dice": dice, "iou": iou, "pixel_acc": pixel_acc}


class BenchmarkLogger:
    """Append per-epoch training and scaling telemetry to CSV on rank 0."""

    FIELDNAMES = [
        "epoch",
        "world_size",
        "train_loss",
        "val_loss",
        "val_dice",
        "val_iou",
        "val_pixel_acc",
        "epoch_time_sec",
        "throughput_img_per_sec",
    ]

    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.FIELDNAMES)
            writer.writeheader()

    def log_epoch(self, row: dict[str, float | int]) -> None:
        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.FIELDNAMES)
            writer.writerow(row)
