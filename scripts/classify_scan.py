"""Single-scan MRI tumor classification and segmentation inference script for cluster nodes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import time

import cv2
import numpy as np
import torch

from src.model import MedicalUNet
from src.preprocessing import preprocess_single_scan


def render_prediction_overlay(display_u8: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    """Render an RGB MRI overlay with highlighted tumor segmentation and contour."""
    base_rgb = cv2.cvtColor(display_u8, cv2.COLOR_GRAY2RGB)
    overlay = base_rgb.copy()
    overlay[pred_mask == 1] = [231, 76, 60]  # Red tumor highlight
    blended = cv2.addWeighted(base_rgb, 0.65, overlay, 0.35, 0)

    contours, _ = cv2.findContours(
        (pred_mask * 255).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if contours:
        cv2.drawContours(blended, contours, -1, (255, 215, 0), 1)

    if blended.shape[0] < 256:
        blended = cv2.resize(blended, (256, 256), interpolation=cv2.INTER_NEAREST)
    return blended


@torch.no_grad()
def _run_single_checkpoint(
    image_path: Path,
    checkpoint_path: Path,
    node_name: str | None = None,
    node_role: str = "worker",
    prob_threshold: float = 0.5,
    min_tumor_pixels: int = 15,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Run one MedicalUNet checkpoint on a single MRI slice."""
    if not image_path.exists():
        raise FileNotFoundError(f"Input MRI image not found: {image_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    t_total_start = time.perf_counter()

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    image_size = int(data_cfg["image_size"])
    in_channels = int(data_cfg["in_channels"])
    apply_denoise = bool(data_cfg.get("apply_denoise", True))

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

    scan_chw, display_u8 = preprocess_single_scan(
        scan_path=image_path,
        image_size=image_size,
        in_channels=in_channels,
        apply_denoise=apply_denoise,
    )
    tensor = torch.from_numpy(scan_chw).unsqueeze(0)

    t_infer_start = time.perf_counter()
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
    inference_time_ms = (time.perf_counter() - t_infer_start) * 1000.0

    pred_mask = (probs >= prob_threshold).astype(np.uint8)
    tumor_pixels = int(pred_mask.sum())
    total_pixels = int(pred_mask.size)
    tumor_area_pct = 100.0 * tumor_pixels / max(1, total_pixels)

    tumor_detected = tumor_pixels >= min_tumor_pixels
    classification = "Tumor Detected" if tumor_detected else "No Tumor Detected"

    max_tumor_prob = float(probs.max())
    mean_tumor_prob_in_mask = (
        float(probs[pred_mask == 1].mean()) if tumor_pixels > 0 else 0.0
    )
    confidence_pct = (
        mean_tumor_prob_in_mask * 100.0
        if tumor_detected
        else (1.0 - max_tumor_prob) * 100.0
    )

    overlay_rgb = render_prediction_overlay(display_u8, pred_mask)
    total_time_ms = (time.perf_counter() - t_total_start) * 1000.0

    result = {
        "status": "ok",
        "node_name": node_name or socket.gethostname(),
        "node_role": node_role,
        "hostname": socket.gethostname(),
        "image_name": image_path.name,
        "image_size": image_size,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_val_dice": round(float(checkpoint.get("val_dice", 0.0)), 4),
        "classification": classification,
        "tumor_detected": tumor_detected,
        "confidence_pct": round(confidence_pct, 2),
        "max_tumor_prob": round(max_tumor_prob, 4),
        "mean_tumor_prob_in_mask": round(mean_tumor_prob_in_mask, 4),
        "tumor_pixels": tumor_pixels,
        "total_pixels": total_pixels,
        "tumor_area_pct": round(tumor_area_pct, 3),
        "prob_threshold": prob_threshold,
        "min_tumor_pixels": min_tumor_pixels,
        "inference_time_ms": round(inference_time_ms, 2),
        "total_time_ms": round(total_time_ms, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    return result, overlay_rgb, (pred_mask * 255).astype(np.uint8)


@torch.no_grad()
def classify_scan(
    image_path: Path,
    checkpoint_path: Path,
    node_name: str | None = None,
    node_role: str = "worker",
    prob_threshold: float = 0.5,
    min_tumor_pixels: int = 15,
    mode: str = "precision",
    fast_checkpoint_path: Path | None = None,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Run fast (128), precision (256), or hybrid (128->256 escalation) MRI classification."""
    fast_ckpt = (
        fast_checkpoint_path
        if fast_checkpoint_path is not None
        else checkpoint_path.with_name("best_medical_unet_128.pt")
    )
    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"fast", "precision", "hybrid"}:
        raise ValueError(f"Unsupported inference mode: {mode}")

    if normalized_mode == "fast" and fast_ckpt.exists():
        res, ov, msk = _run_single_checkpoint(
            image_path, fast_ckpt, node_name, node_role, prob_threshold, min_tumor_pixels
        )
        res["inference_mode"] = "fast"
        res["escalation_stage"] = f"stage1_{res['image_size']}"
        return res, ov, msk

    if normalized_mode == "hybrid" and fast_ckpt.exists() and fast_ckpt != checkpoint_path:
        res1, ov1, msk1 = _run_single_checkpoint(
            image_path, fast_ckpt, node_name, node_role, prob_threshold, min_tumor_pixels
        )
        is_borderline = (res1["max_tumor_prob"] >= 0.05) and (
            res1["tumor_pixels"] < 100 or res1["confidence_pct"] < 90.0
        )
        if not is_borderline or not checkpoint_path.exists():
            res1["inference_mode"] = "hybrid"
            res1["escalation_stage"] = f"stage1_{res1['image_size']}"
            return res1, ov1, msk1

        res2, ov2, msk2 = _run_single_checkpoint(
            image_path, checkpoint_path, node_name, node_role, prob_threshold, min_tumor_pixels
        )
        res2["inference_mode"] = "hybrid"
        res2["escalation_stage"] = f"stage2_{res2['image_size']}"
        res2["fast_stage_ms"] = res1["inference_time_ms"]
        res2["inference_time_ms"] = round(
            float(res1["inference_time_ms"]) + float(res2["inference_time_ms"]), 2
        )
        res2["total_time_ms"] = round(
            float(res1["total_time_ms"]) + float(res2["total_time_ms"]), 2
        )
        return res2, ov2, msk2

    res, ov, msk = _run_single_checkpoint(
        image_path, checkpoint_path, node_name, node_role, prob_threshold, min_tumor_pixels
    )
    res["inference_mode"] = normalized_mode
    res["escalation_stage"] = f"stage2_{res['image_size']}"
    return res, ov, msk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify a single MRI scan on a cluster node using trained MedicalUNet."
    )
    parser.add_argument("--image", type=str, required=True, help="Path to MRI scan image.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_medical_unet.pt",
        help="Path to precision (256x256) model checkpoint.",
    )
    parser.add_argument(
        "--fast-checkpoint",
        type=str,
        default=None,
        help="Optional path to fast (128x128) model checkpoint for fast/hybrid modes.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["fast", "precision", "hybrid"],
        default="precision",
        help="Inference profile: fast (128), precision (256), or hybrid (128->256 escalation).",
    )
    parser.add_argument("--node-name", type=str, default=None, help="Logical node identifier.")
    parser.add_argument("--node-role", type=str, default="worker", help="Node role label.")
    parser.add_argument("--prob-threshold", type=float, default=0.5)
    parser.add_argument("--min-tumor-pixels", type=int, default=15)
    parser.add_argument(
        "--output-json",
        type=str,
        default="result.json",
        help="Path to save JSON classification output.",
    )
    parser.add_argument(
        "--output-overlay",
        type=str,
        default=None,
        help="Optional path to save RGB overlay PNG.",
    )
    parser.add_argument(
        "--output-mask",
        type=str,
        default=None,
        help="Optional path to save binary tumor mask PNG.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result, overlay_rgb, mask_u8 = classify_scan(
        image_path=Path(args.image).expanduser(),
        checkpoint_path=Path(args.checkpoint).expanduser(),
        node_name=args.node_name,
        node_role=args.node_role,
        prob_threshold=args.prob_threshold,
        min_tumor_pixels=args.min_tumor_pixels,
        mode=args.mode,
        fast_checkpoint_path=(
            Path(args.fast_checkpoint).expanduser() if args.fast_checkpoint else None
        ),
    )

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.output_overlay:
        out_overlay = Path(args.output_overlay)
        out_overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_overlay), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))

    if args.output_mask:
        out_mask = Path(args.output_mask)
        out_mask.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_mask), mask_u8)

    print(
        f"[{result['node_name']}] {result['image_name']} -> {result['classification']} "
        f"(conf={result['confidence_pct']}%, tumor_px={result['tumor_pixels']}, "
        f"time={result['inference_time_ms']}ms)"
    )


if __name__ == "__main__":
    main()
