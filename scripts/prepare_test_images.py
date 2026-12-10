"""Curate real unseen validation MRI scans into `system testing images/`."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import shutil

import cv2
import numpy as np

from src.preprocessing import ScanPair, discover_mri_pairs, split_by_patient


@dataclass(frozen=True)
class CuratedScan:
    """Metadata for a curated test MRI scan."""

    filename: str
    patient_id: str
    source_tif: str
    ground_truth_label: str
    gt_tumor_pixels: int
    tumor_size_bucket: str
    file_format: str


def _inspect_validation_slices(val_pairs: list[ScanPair]) -> list[tuple[ScanPair, int, float]]:
    """Measure ground-truth tumor pixels and brain foreground brightness for validation slices."""
    stats: list[tuple[ScanPair, int, float]] = []
    for pair in val_pairs:
        mask = cv2.imread(str(pair.mask_path), cv2.IMREAD_GRAYSCALE)
        scan = cv2.imread(str(pair.scan_path), cv2.IMREAD_COLOR)
        if mask is None or scan is None:
            continue
        tumor_pixels = int((mask > 0).sum())
        brain_mean = float(scan[:, :, 1].mean())
        stats.append((pair, tumor_pixels, brain_mean))
    return stats


def curate_system_testing_images(
    data_dir: Path,
    output_dir: Path,
    val_split: float = 0.2,
    seed: int = 42,
    num_positive: int = 6,
    num_negative: int = 4,
    exclude_manifest: Path | None = None,
    prefix: str = "mri",
) -> list[CuratedScan]:
    """Select diverse validation MRI slices (positive + negative) and export them cleanly."""
    excluded_patients: set[str] = set()
    if exclude_manifest is not None and exclude_manifest.exists():
        with exclude_manifest.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                pid = str(row.get("patient_id", "")).strip()
                if pid:
                    excluded_patients.add(pid)

    pairs = discover_mri_pairs(data_dir)
    _, val_pairs = split_by_patient(pairs, val_split=val_split, seed=seed)
    if excluded_patients:
        remaining = [p for p in val_pairs if p.patient_id not in excluded_patients]
        if remaining:
            val_pairs = remaining
    stats = _inspect_validation_slices(val_pairs)

    positives = [item for item in stats if item[1] >= 120]
    positives.sort(key=lambda item: item[1])

    negatives = [item for item in stats if item[1] == 0 and item[2] >= 12.0]

    selected_pos: list[tuple[ScanPair, int, str]] = []
    used_pos_patients: set[str] = set()
    if positives:
        # Spread picks across small, medium, and large tumor sizes and distinct patients.
        target_indices = np.linspace(0, len(positives) - 1, num=min(num_positive, len(positives)), dtype=int)
        for idx in target_indices:
            pair, px, _ = positives[int(idx)]
            if pair.patient_id in used_pos_patients:
                # Find nearest tumor-size neighbor from a different patient if available.
                alt = next(
                    (p for p in positives if p[0].patient_id not in used_pos_patients),
                    None,
                )
                if alt is not None:
                    pair, px, _ = alt
            used_pos_patients.add(pair.patient_id)
            bucket = "small" if px < 400 else ("medium" if px < 1400 else "large")
            selected_pos.append((pair, px, bucket))

    selected_neg: list[tuple[ScanPair, int, str]] = []
    used_neg_patients: set[str] = set()
    for pair, px, _ in negatives:
        if pair.patient_id in used_neg_patients:
            continue
        used_neg_patients.add(pair.patient_id)
        selected_neg.append((pair, px, "none"))
        if len(selected_neg) >= num_negative:
            break
    if len(selected_neg) < num_negative:
        already = {p.scan_path for p, _, _ in selected_neg}
        for pair, px, _ in negatives:
            if pair.scan_path not in already:
                selected_neg.append((pair, px, "none"))
                if len(selected_neg) >= num_negative:
                    break

    output_dir.mkdir(parents=True, exist_ok=True)
    curated: list[CuratedScan] = []

    def _export_png(pair: ScanPair, out_name: str, label: str, px: int, bucket: str) -> None:
        bgr = cv2.imread(str(pair.scan_path), cv2.IMREAD_COLOR)
        if bgr is None:
            return
        out_path = output_dir / out_name
        cv2.imwrite(str(out_path), bgr)
        curated.append(
            CuratedScan(
                filename=out_name,
                patient_id=pair.patient_id,
                source_tif=str(pair.scan_path.relative_to(data_dir.parent.parent))
                if data_dir.parent.parent in pair.scan_path.parents
                else pair.scan_path.name,
                ground_truth_label=label,
                gt_tumor_pixels=px,
                tumor_size_bucket=bucket,
                file_format="png",
            )
        )

    for idx, (pair, px, bucket) in enumerate(selected_pos, start=1):
        out_name = f"{prefix}_{idx:02d}_tumor_{bucket}_{pair.scan_path.stem}.png"
        _export_png(pair, out_name, "Tumor Detected", px, bucket)

    for idx, (pair, px, bucket) in enumerate(selected_neg, start=1):
        out_name = f"{prefix}_{len(selected_pos) + idx:02d}_no_tumor_{pair.scan_path.stem}.png"
        _export_png(pair, out_name, "No Tumor Detected", px, bucket)

    # Also include 2 raw .tif samples (1 tumor, 1 healthy) so native TIFF upload is testable.
    if selected_pos:
        pos_pair, pos_px, pos_bucket = selected_pos[-1]
        tif_name = f"{prefix}_raw_tumor_{pos_pair.scan_path.stem}.tif"
        shutil.copy2(pos_pair.scan_path, output_dir / tif_name)
        curated.append(
            CuratedScan(
                filename=tif_name,
                patient_id=pos_pair.patient_id,
                source_tif=pos_pair.scan_path.name,
                ground_truth_label="Tumor Detected",
                gt_tumor_pixels=pos_px,
                tumor_size_bucket=pos_bucket,
                file_format="tif",
            )
        )
    if selected_neg:
        neg_pair, neg_px, neg_bucket = selected_neg[0]
        tif_name = f"{prefix}_raw_no_tumor_{neg_pair.scan_path.stem}.tif"
        shutil.copy2(neg_pair.scan_path, output_dir / tif_name)
        curated.append(
            CuratedScan(
                filename=tif_name,
                patient_id=neg_pair.patient_id,
                source_tif=neg_pair.scan_path.name,
                ground_truth_label="No Tumor Detected",
                gt_tumor_pixels=neg_px,
                tumor_size_bucket=neg_bucket,
                file_format="tif",
            )
        )

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "filename",
                "patient_id",
                "source_tif",
                "ground_truth_label",
                "gt_tumor_pixels",
                "tumor_size_bucket",
                "file_format",
            ],
        )
        writer.writeheader()
        for item in curated:
            writer.writerow(item.__dict__)

    return curated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Populate `system testing images/` with curated validation MRI scans."
    )
    parser.add_argument("--data-dir", type=str, default="data/lgg-mri-segmentation")
    parser.add_argument("--output-dir", type=str, default="system testing images")
    parser.add_argument("--num-positive", type=int, default=6)
    parser.add_argument("--num-negative", type=int, default=4)
    parser.add_argument(
        "--exclude-manifest",
        type=str,
        default=None,
        help="Optional existing manifest CSV whose patient IDs should be excluded.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="mri",
        help="Filename prefix for exported scans (e.g. 'new_mri').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    curated = curate_system_testing_images(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        num_positive=args.num_positive,
        num_negative=args.num_negative,
        exclude_manifest=Path(args.exclude_manifest) if args.exclude_manifest else None,
        prefix=args.prefix,
    )
    print(f"Exported {len(curated)} MRI test scans into '{args.output_dir}':")
    for item in curated:
        print(
            f"  - {item.filename} | {item.ground_truth_label} "
            f"(gt_pixels={item.gt_tumor_pixels}, patient={item.patient_id})"
        )


if __name__ == "__main__":
    main()
