"""Main PyTorch DDP (Gloo) training entrypoint for Distributed Medical Image Processing."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
import yaml
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from src.dataset import LggMriSegmentationDataset
from src.distributed import (
    DistributedContext,
    cleanup_distributed,
    configure_cpu_threads,
    reduce_mean,
    reduce_sum,
    setup_distributed,
)
from src.metrics import BenchmarkLogger
from src.model import DiceCrossEntropyLoss, MedicalUNet
from src.preprocessing import discover_mri_pairs, split_by_patient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distributed Medical Vision Training (PyTorch DDP + Gloo)"
    )
    parser.add_argument(
        "--config", type=str, default="configs/train_config.yaml", help="Path to YAML config."
    )
    parser.add_argument(
        "--single-node",
        action="store_true",
        help="Run single-node CPU baseline without DDP process group.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--image-size", type=int, default=None, help="Override image size.")
    parser.add_argument("--base-features", type=int, default=None, help="Override U-Net base channels.")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap dataset size.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers.")
    parser.add_argument(
        "--cache-data",
        action="store_true",
        help="Preload resized images and masks in RAM to avoid repeated disk I/O.",
    )
    parser.add_argument(
        "--output-ckpt",
        type=str,
        default=None,
        help="Optional output checkpoint path (defaults to checkpoints/best_medical_unet.pt).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Execution device for single-node training (distributed Gloo uses CPU).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional checkpoint path to resume weights and epoch counter from.",
    )
    parser.add_argument(
        "--metrics-tag",
        type=str,
        default=None,
        help="Optional filename tag override for results/metrics_<tag>.csv.",
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    criterion: torch.nn.Module,
    ctx: DistributedContext,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate loss and global dataset-level Dice/IoU/accuracy/slice metrics across all ranks."""
    model.eval()
    total_loss = 0.0
    batches = 0
    total_inter = 0.0
    total_pred_fg = 0.0
    total_true_fg = 0.0
    total_correct = 0.0
    total_pixels = 0.0
    tp_slices = 0.0
    fp_slices = 0.0
    tn_slices = 0.0
    fn_slices = 0.0

    with torch.no_grad():
        for scans, masks in val_loader:
            scans = scans.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(scans)
                loss = criterion(logits, masks)
            preds = torch.argmax(logits, dim=1)
            pred_fg = preds == 1
            true_fg = masks == 1

            total_loss += float(loss.item())
            total_inter += float((pred_fg & true_fg).sum().item())
            total_pred_fg += float(pred_fg.sum().item())
            total_true_fg += float(true_fg.sum().item())
            total_correct += float((preds == masks).sum().item())
            total_pixels += float(masks.numel())

            pred_has_tumor = pred_fg.sum(dim=(1, 2)) >= 15
            true_has_tumor = true_fg.sum(dim=(1, 2)) > 0
            tp_slices += float((pred_has_tumor & true_has_tumor).sum().item())
            fp_slices += float((pred_has_tumor & ~true_has_tumor).sum().item())
            tn_slices += float((~pred_has_tumor & ~true_has_tumor).sum().item())
            fn_slices += float((~pred_has_tumor & true_has_tumor).sum().item())
            batches += 1

    global_loss = reduce_sum(total_loss, ctx)
    global_batches = max(1.0, reduce_sum(float(batches), ctx))
    global_inter = reduce_sum(total_inter, ctx)
    global_pred_fg = reduce_sum(total_pred_fg, ctx)
    global_true_fg = reduce_sum(total_true_fg, ctx)
    global_correct = reduce_sum(total_correct, ctx)
    global_pixels = max(1.0, reduce_sum(total_pixels, ctx))
    g_tp = reduce_sum(tp_slices, ctx)
    g_fp = reduce_sum(fp_slices, ctx)
    g_tn = reduce_sum(tn_slices, ctx)
    g_fn = reduce_sum(fn_slices, ctx)

    smooth = 1e-5
    global_union = global_pred_fg + global_true_fg - global_inter
    val_dice = (2.0 * global_inter + smooth) / (global_pred_fg + global_true_fg + smooth)
    val_iou = (global_inter + smooth) / (global_union + smooth)
    val_pixel_acc = global_correct / global_pixels
    slice_total = max(1.0, g_tp + g_fp + g_tn + g_fn)

    return {
        "val_loss": global_loss / global_batches,
        "val_dice": val_dice,
        "val_iou": val_iou,
        "val_pixel_acc": val_pixel_acc,
        "slice_acc": (g_tp + g_tn) / slice_total,
        "slice_sens": g_tp / max(1.0, g_tp + g_fn),
        "slice_spec": g_tn / max(1.0, g_tn + g_fp),
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = int(cfg["project"]["seed"])
    torch.manual_seed(seed)

    dist_cfg = cfg["distributed"]
    threads = configure_cpu_threads(dist_cfg.get("omp_num_threads"))
    ctx = setup_distributed(
        backend=dist_cfg["backend"],
        master_ip=dist_cfg["master_addr"],
        port=str(dist_cfg["master_port"]),
        socket_ifname=dist_cfg.get("socket_ifname"),
        force_single_node=args.single_node,
    )

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    image_size = args.image_size or int(data_cfg["image_size"])
    base_features = args.base_features or int(model_cfg["base_features"])
    data_cfg["image_size"] = image_size
    model_cfg["base_features"] = base_features
    max_samples = args.max_samples if args.max_samples is not None else data_cfg.get("max_samples")
    epochs = args.epochs or int(train_cfg["epochs"])
    batch_size = args.batch_size or int(train_cfg["batch_size"])

    pairs = discover_mri_pairs(data_cfg["root_dir"])
    train_pairs, val_pairs = split_by_patient(
        pairs,
        val_split=float(data_cfg["val_split"]),
        seed=seed,
        max_samples=max_samples,
    )

    train_dataset = LggMriSegmentationDataset(
        train_pairs,
        image_size=image_size,
        in_channels=int(data_cfg["in_channels"]),
        apply_denoise=bool(data_cfg["apply_denoise"]),
        augment=bool(data_cfg["augment_train"]),
        seed=seed + ctx.rank,
        cache_in_memory=args.cache_data,
    )
    val_dataset = LggMriSegmentationDataset(
        val_pairs,
        image_size=image_size,
        in_channels=int(data_cfg["in_channels"]),
        apply_denoise=bool(data_cfg["apply_denoise"]),
        augment=False,
        seed=seed,
        cache_in_memory=args.cache_data,
    )

    train_sampler = (
        DistributedSampler(
            train_dataset, num_replicas=ctx.world_size, rank=ctx.rank, shuffle=True, seed=seed
        )
        if ctx.distributed
        else None
    )
    val_sampler = (
        DistributedSampler(
            val_dataset, num_replicas=ctx.world_size, rank=ctx.rank, shuffle=False, seed=seed
        )
        if ctx.distributed
        else None
    )

    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(train_cfg.get("num_workers", 0))
    )
    if ctx.distributed:
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but no CUDA GPU is available.")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader_extra = (
        {"pin_memory": True, "persistent_workers": (num_workers > 0)}
        if device.type == "cuda"
        else {}
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=num_workers,
        **loader_extra,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=num_workers,
        **loader_extra,
    )

    base_model = MedicalUNet(
        in_channels=int(model_cfg["in_channels"]),
        out_classes=int(model_cfg["out_classes"]),
        base_features=base_features,
        residual=bool(model_cfg.get("residual", False)),
        attention=bool(model_cfg.get("attention", False)),
        dropout=float(model_cfg.get("dropout", 0.0)),
    ).to(device)
    model: torch.nn.Module = DDP(base_model) if ctx.distributed else base_model

    base_lr = float(train_cfg["learning_rate"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=base_lr * 0.05
    )
    criterion = DiceCrossEntropyLoss(
        ce_weight=float(train_cfg["ce_weight"]),
        dice_weight=float(train_cfg["dice_weight"]),
        fg_weight=float(train_cfg.get("fg_weight", 3.0)),
        smooth=float(train_cfg.get("dice_smooth", 1.0)),
        focal_gamma=float(train_cfg.get("focal_gamma", 0.0)),
        sample_dice_weight=float(train_cfg.get("sample_dice_weight", 0.0)),
    ).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch = 1
    best_dice = -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        base_model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_dice = float(ckpt.get("val_dice", -1.0))
        for _ in range(start_epoch - 1):
            scheduler.step()

    logger = None
    ckpt_dir = Path(train_cfg["checkpoint_dir"])
    out_ckpt_path = Path(args.output_ckpt) if args.output_ckpt else (ckpt_dir / "best_medical_unet.pt")
    if ctx.rank == 0:
        out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        default_tag = (
            f"ddp_w{ctx.world_size}"
            if ctx.distributed
            else ("cuda_single" if device.type == "cuda" else "single_node")
        )
        run_tag = args.metrics_tag or default_tag
        logger = BenchmarkLogger(Path(train_cfg["results_dir"]) / f"metrics_{run_tag}.csv")
        print(
            f"[Master Rank 0] Starting training | mode={run_tag} | device={device.type} | "
            f"backend={ctx.backend} | threads={threads} | train_slices={len(train_dataset)} | "
            f"val_slices={len(val_dataset)} | img_size={image_size} | ch={data_cfg['in_channels']}"
        )

    try:
        for epoch in range(start_epoch, epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()
            epoch_start = time.perf_counter()
            running_loss = 0.0
            batches = 0

            for scans, masks in train_loader:
                scans = scans.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                optimizer.zero_grad()
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    outputs = model(scans)
                    loss = criterion(outputs, masks)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.item())
                batches += 1

            epoch_time = time.perf_counter() - epoch_start
            scheduler.step()
            avg_train_loss = reduce_mean(running_loss / max(1, batches), ctx)
            val_stats = evaluate(model, val_loader, criterion, ctx, device)
            throughput = len(train_dataset) / max(epoch_time, 1e-6)

            if ctx.rank == 0 and logger is not None:
                logger.log_epoch(
                    {
                        "epoch": epoch,
                        "world_size": ctx.world_size,
                        "train_loss": round(avg_train_loss, 6),
                        "val_loss": round(val_stats["val_loss"], 6),
                        "val_dice": round(val_stats["val_dice"], 6),
                        "val_iou": round(val_stats["val_iou"], 6),
                        "val_pixel_acc": round(val_stats["val_pixel_acc"], 6),
                        "epoch_time_sec": round(epoch_time, 3),
                        "throughput_img_per_sec": round(throughput, 3),
                    }
                )
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} | "
                    f"train_loss={avg_train_loss:.4f} | val_loss={val_stats['val_loss']:.4f} | "
                    f"val_dice={val_stats['val_dice']:.4f} | slice_acc={val_stats['slice_acc']:.3f} "
                    f"(sens={val_stats['slice_sens']:.3f}, spec={val_stats['slice_spec']:.3f}) | "
                    f"time={epoch_time:.2f}s | throughput={throughput:.2f} img/s"
                )
                if val_stats["val_dice"] > best_dice:
                    best_dice = val_stats["val_dice"]
                    state_dict = (
                        model.module.state_dict()
                        if isinstance(model, DDP)
                        else model.state_dict()
                    )
                    tmp_ckpt_path = out_ckpt_path.with_suffix(".pt.tmp")
                    torch.save(
                        {
                            "epoch": epoch,
                            "val_dice": best_dice,
                            "model_state_dict": state_dict,
                            "config": cfg,
                        },
                        tmp_ckpt_path,
                    )
                    for attempt in range(8):
                        try:
                            os.replace(tmp_ckpt_path, out_ckpt_path)
                            break
                        except OSError:
                            if attempt == 7:
                                raise
                            time.sleep(0.5)
    finally:
        cleanup_distributed(ctx)


if __name__ == "__main__":
    main()
