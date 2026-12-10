"""Stage 01 — Medical scan discovery, patient-level splitting, and OpenCV preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import cv2
import numpy as np


@dataclass(frozen=True)
class ScanPair:
    """Paired 2D MRI slice and binary tumor segmentation mask."""

    patient_id: str
    scan_path: Path
    mask_path: Path


def discover_mri_pairs(root_dir: str | Path) -> list[ScanPair]:
    """Discover paired `.tif` MRI scans and `*_mask.tif` masks without duplicates."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root directory not found: {root}")

    search_root = root / "kaggle_3m" if (root / "kaggle_3m").is_dir() else root
    pairs: list[ScanPair] = []
    seen: set[tuple[str, str]] = set()
    for mask_path in sorted(search_root.rglob("*_mask.tif")):
        scan_name = mask_path.name.replace("_mask.tif", ".tif")
        scan_path = mask_path.with_name(scan_name)
        key = (mask_path.parent.name, scan_name)
        if scan_path.exists() and key not in seen:
            seen.add(key)
            pairs.append(
                ScanPair(
                    patient_id=mask_path.parent.name,
                    scan_path=scan_path,
                    mask_path=mask_path,
                )
            )

    if not pairs:
        raise RuntimeError(
            f"No paired MRI scan/mask `.tif` files found under {root}."
        )
    return pairs


def split_by_patient(
    pairs: list[ScanPair],
    val_split: float = 0.2,
    seed: int = 42,
    max_samples: int | None = None,
) -> tuple[list[ScanPair], list[ScanPair]]:
    """Split scan pairs deterministically by patient ID to prevent slice leakage."""
    patients = sorted({pair.patient_id for pair in pairs})
    rng = random.Random(seed)
    rng.shuffle(patients)

    val_count = max(1, int(round(len(patients) * val_split))) if len(patients) > 1 else 0
    val_patients = set(patients[:val_count])

    train_pairs = [p for p in pairs if p.patient_id not in val_patients]
    val_pairs = [p for p in pairs if p.patient_id in val_patients]

    if max_samples is not None and max_samples > 0:
        val_cap = max(1, int(round(max_samples * val_split)))
        train_cap = max(1, max_samples - val_cap)
        train_pairs = train_pairs[:train_cap]
        val_pairs = val_pairs[:val_cap]

    return train_pairs, val_pairs


def zscore_normalize(image: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Apply per-channel Z-score intensity normalization to float32 MRI slice."""
    img = image.astype(np.float32)
    mean = img.mean(axis=(0, 1), keepdims=True)
    std = img.std(axis=(0, 1), keepdims=True)
    return (img - mean) / (std + eps)


def _extract_scan_channels(bgr: np.ndarray, in_channels: int) -> np.ndarray:
    """Convert BGR image to FLAIR single-channel or 3-channel RGB array."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if in_channels == 1:
        # Channel 1 in LGG MRI TIFFs corresponds to the FLAIR sequence;
        # for standard grayscale images saved as BGR, R == G == B so channel 1 matches intensity.
        return rgb[:, :, 1:2]
    if in_channels == 3:
        return rgb
    raise ValueError(f"Unsupported in_channels={in_channels}; expected 1 or 3.")


def _denoise_and_resize_scan(
    scan: np.ndarray,
    image_size: int,
    apply_denoise: bool,
) -> np.ndarray:
    """Apply optional 3x3 Gaussian denoising and bilinear resize to (H, W, C)."""
    if apply_denoise:
        denoised = cv2.GaussianBlur(scan, ksize=(3, 3), sigmaX=0.5)
        if denoised.ndim == 2:
            denoised = denoised[:, :, np.newaxis]
        scan = denoised

    if scan.shape[0] != image_size or scan.shape[1] != image_size:
        resized = cv2.resize(
            scan, (image_size, image_size), interpolation=cv2.INTER_LINEAR
        )
        if resized.ndim == 2:
            resized = resized[:, :, np.newaxis]
        scan = resized
    return scan


def preprocess_single_scan(
    scan_path: str | Path,
    image_size: int = 128,
    in_channels: int = 1,
    apply_denoise: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and preprocess a single uploaded MRI image for inference (no mask required).

    Returns:
        scan_chw: float32 array of shape (C, H, W), Z-score normalized
        display_u8: uint8 array of shape (H, W) suitable for visualization overlays
    """
    bgr = cv2.imread(str(scan_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read MRI scan image: {scan_path}")

    scan = _extract_scan_channels(bgr, in_channels=in_channels)
    scan = _denoise_and_resize_scan(
        scan, image_size=image_size, apply_denoise=apply_denoise
    )

    display_src = scan[:, :, 0] if scan.shape[2] == 1 else scan[:, :, 1]
    display_f = display_src.astype(np.float32)
    display_u8 = np.clip(
        (display_f - display_f.min()) / (display_f.max() - display_f.min() + 1e-6) * 255.0,
        0,
        255,
    ).astype(np.uint8)

    scan_norm = zscore_normalize(scan)
    scan_chw = np.transpose(scan_norm, (2, 0, 1)).astype(np.float32)
    return scan_chw, display_u8


def load_resized_scan_and_mask(
    scan_path: str | Path,
    mask_path: str | Path,
    image_size: int = 128,
    in_channels: int = 1,
    apply_denoise: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load, channel-extract, denoise, and resize an MRI scan/mask pair."""
    bgr = cv2.imread(str(scan_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read MRI scan: {scan_path}")

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to read segmentation mask: {mask_path}")

    scan = _extract_scan_channels(bgr, in_channels=in_channels)
    was_resized = scan.shape[0] != image_size or scan.shape[1] != image_size
    scan = _denoise_and_resize_scan(
        scan, image_size=image_size, apply_denoise=apply_denoise
    )
    if was_resized:
        mask = cv2.resize(
            mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST
        )
    return scan, mask


def finalize_scan_and_mask(
    scan: np.ndarray,
    mask: np.ndarray,
    augment: bool = False,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply optional augmentations and Z-score normalization to resized arrays."""
    if augment:
        gen = rng or random
        if gen.random() < 0.5:
            scan = np.ascontiguousarray(scan[:, ::-1, :])
            mask = np.ascontiguousarray(mask[:, ::-1])
        if gen.random() < 0.5:
            scan = np.ascontiguousarray(scan[::-1, :, :])
            mask = np.ascontiguousarray(mask[::-1, :])
        k = gen.randint(0, 3)
        if k > 0:
            scan = np.ascontiguousarray(np.rot90(scan, k=k, axes=(0, 1)))
            mask = np.ascontiguousarray(np.rot90(mask, k=k, axes=(0, 1)))
        if gen.random() < 0.5:
            h, w = scan.shape[:2]
            angle = gen.uniform(-12.0, 12.0)
            scale = gen.uniform(0.90, 1.10)
            tx = gen.uniform(-0.06 * w, 0.06 * w)
            ty = gen.uniform(-0.06 * h, 0.06 * h)
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            warped_scan = cv2.warpAffine(
                scan, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )
            if warped_scan.ndim == 2:
                warped_scan = warped_scan[:, :, np.newaxis]
            scan = warped_scan
            mask = cv2.warpAffine(
                mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )
        # Clean grayscale-variant augmentation (FLAIR gray or luminance gray broadcast) without breaking 3-ch sequence order
        if scan.ndim == 3 and scan.shape[2] == 3:
            mode_roll = gen.random()
            if mode_roll < 0.25:
                gray = scan[:, :, 1].astype(np.float32)
                scan = np.repeat(gray[:, :, np.newaxis], 3, axis=2)
            elif mode_roll < 0.50:
                gray = (
                    0.299 * scan[:, :, 0].astype(np.float32)
                    + 0.587 * scan[:, :, 1].astype(np.float32)
                    + 0.114 * scan[:, :, 2].astype(np.float32)
                )
                scan = np.repeat(gray[:, :, np.newaxis], 3, axis=2)

        # Non-linear gamma jitter (survives per-slice Z-score normalization unlike scalar gain)
        scan_f = scan.astype(np.float32)
        max_val = float(scan_f.max())
        if max_val > 0.0 and gen.random() < 0.5:
            gamma = gen.uniform(0.75, 1.30)
            scan_f = np.power(np.clip(scan_f / max_val, 0.0, 1.0), gamma) * max_val
        scan_norm = zscore_normalize(scan_f)
        if gen.random() < 0.35:
            np_rng = np.random.default_rng(gen.randint(0, 2**31 - 1))
            noise = np_rng.normal(0.0, 0.04, size=scan_norm.shape).astype(np.float32)
            scan_norm = scan_norm + noise
    else:
        scan_norm = zscore_normalize(scan)

    scan_chw = np.transpose(scan_norm, (2, 0, 1)).astype(np.float32)
    mask_hw = (mask > 0).astype(np.int64)
    return scan_chw, mask_hw


def preprocess_scan_and_mask(
    scan_path: str | Path,
    mask_path: str | Path,
    image_size: int = 128,
    in_channels: int = 1,
    apply_denoise: bool = True,
    augment: bool = False,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load an MRI slice + mask, denoise, resize, augment, and Z-score normalize.

    Returns:
        scan_chw: float32 array of shape (C, H, W)
        mask_hw: int64 array of shape (H, W) with values in {0, 1}
    """
    scan, mask = load_resized_scan_and_mask(
        scan_path=scan_path,
        mask_path=mask_path,
        image_size=image_size,
        in_channels=in_channels,
        apply_denoise=apply_denoise,
    )
    return finalize_scan_and_mask(scan, mask, augment=augment, rng=rng)
