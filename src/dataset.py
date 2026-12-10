"""PyTorch Dataset wrapper for sharded LGG Brain MRI Segmentation training."""

from __future__ import annotations

import random
import torch
from torch.utils.data import Dataset

from src.preprocessing import (
    ScanPair,
    finalize_scan_and_mask,
    load_resized_scan_and_mask,
    preprocess_scan_and_mask,
)


class LggMriSegmentationDataset(Dataset):
    """2D Brain MRI slice + tumor mask dataset compatible with PyTorch DistributedSampler."""

    def __init__(
        self,
        pairs: list[ScanPair],
        image_size: int = 128,
        in_channels: int = 1,
        apply_denoise: bool = True,
        augment: bool = False,
        seed: int = 42,
        cache_in_memory: bool = False,
    ) -> None:
        self.pairs = pairs
        self.image_size = image_size
        self.in_channels = in_channels
        self.apply_denoise = apply_denoise
        self.augment = augment
        self._rng = random.Random(seed)
        self._cached_arrays = (
            [
                load_resized_scan_and_mask(
                    scan_path=p.scan_path,
                    mask_path=p.mask_path,
                    image_size=image_size,
                    in_channels=in_channels,
                    apply_denoise=apply_denoise,
                )
                for p in pairs
            ]
            if cache_in_memory
            else None
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cached_arrays is not None:
            scan, mask = self._cached_arrays[idx]
            scan_chw, mask_hw = finalize_scan_and_mask(
                scan.copy(), mask.copy(), augment=self.augment, rng=self._rng
            )
        else:
            pair = self.pairs[idx]
            scan_chw, mask_hw = preprocess_scan_and_mask(
                scan_path=pair.scan_path,
                mask_path=pair.mask_path,
                image_size=self.image_size,
                in_channels=self.in_channels,
                apply_denoise=self.apply_denoise,
                augment=self.augment,
                rng=self._rng,
            )
        return torch.from_numpy(scan_chw), torch.from_numpy(mask_hw)
