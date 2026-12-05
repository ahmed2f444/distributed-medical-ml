"""Main PyTorch DDP (Gloo) training entrypoint for Distributed Medical Image Processing."""

from __future__ import annotations

import argparse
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
    setup_distributed,
)
from src.metrics import BenchmarkLogger, compute_segmentation_metrics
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
    parser.add_argument("--max-samples", type=int, default=None, help="Cap dataset size.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers.")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    criterion: torch.nn.Module,
    ctx: DistributedContext,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_acc = 0.0
    batches = 0

    with torch.no_grad():
        for scans, masks in val_loader:
            logits = model(scans)
            loss = criterion(logits, masks)
            metrics = compute_segmentation_metrics(logits, masks)
            total_loss += float(loss.item())
            total_dice += metrics["dice"]
            total_iou += metrics["iou"]
            total_acc += metrics["pixel_acc"]
            batches += 1

    denom = max(1, batches)
    return {
        "val_loss": reduce_mean(total_loss / denom, ctx),
        "val_dice": reduce_mean(total_dice / denom, ctx),
        "val_iou": reduce_mean(total_iou / denom, ctx),
        "val_pixel_acc": reduce_mean(total_acc / denom, ctx),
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
    )
    val_dataset = LggMriSegmentationDataset(
        val_pairs,
        image_size=image_size,
        in_channels=int(data_cfg["in_channels"]),
        apply_denoise=bool(data_cfg["apply_denoise"]),
        augment=False,
        seed=seed,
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
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=num_workers,
    )

    base_model = MedicalUNet(
        in_channels=int(model_cfg["in_channels"]),
        out_classes=int(model_cfg["out_classes"]),
        base_features=int(model_cfg["base_features"]),
    )
    model: torch.nn.Module = DDP(base_model) if ctx.distributed else base_model

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    criterion = DiceCrossEntropyLoss(
        ce_weight=float(train_cfg["ce_weight"]),
        dice_weight=float(train_cfg["dice_weight"]),
    )

    logger = None
    ckpt_dir = Path(train_cfg["checkpoint_dir"])
    if ctx.rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        run_tag = f"ddp_w{ctx.world_size}" if ctx.distributed else "single_node"
        logger = BenchmarkLogger(Path(train_cfg["results_dir"]) / f"metrics_{run_tag}.csv")
        print(
            f"[Master Rank 0] Starting training | mode={run_tag} | backend={ctx.backend} | "
            f"threads={threads} | train_slices={len(train_dataset)} | val_slices={len(val_dataset)} | "
            f"img_size={image_size}"
        )

    best_dice = -1.0
    try:
        for epoch in range(1, epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()
            epoch_start = time.perf_counter()
            running_loss = 0.0
            batches = 0

            for scans, masks in train_loader:
                optimizer.zero_grad()
                outputs = model(scans)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item())
                batches += 1

            epoch_time = time.perf_counter() - epoch_start
            avg_train_loss = reduce_mean(running_loss / max(1, batches), ctx)
            val_stats = evaluate(model, val_loader, criterion, ctx)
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
                    f"val_dice={val_stats['val_dice']:.4f} | time={epoch_time:.2f}s | "
                    f"throughput={throughput:.2f} img/s"
                )
                if val_stats["val_dice"] > best_dice:
                    best_dice = val_stats["val_dice"]
                    state_dict = (
                        model.module.state_dict()
                        if isinstance(model, DDP)
                        else model.state_dict()
                    )
                    torch.save(
                        {
                            "epoch": epoch,
                            "val_dice": best_dice,
                            "model_state_dict": state_dict,
                            "config": cfg,
                        },
                        ckpt_dir / "best_medical_unet.pt",
                    )
    finally:
        cleanup_distributed(ctx)


if __name__ == "__main__":
    main()
