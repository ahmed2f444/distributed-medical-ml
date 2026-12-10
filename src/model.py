"""2D Medical U-Net architecture and Dice + Cross-Entropy segmentation loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two 3x3 Conv2d -> BatchNorm2d -> ReLU blocks with optional residual shortcut and dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        residual: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.residual = residual
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        layers.extend(
            [
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        if not residual:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

        if residual:
            self.shortcut: nn.Module = (
                nn.Identity()
                if in_channels == out_channels
                else nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                )
            )
            self.final_relu = nn.ReLU(inplace=True)
        else:
            self.shortcut = nn.Identity()
            self.final_relu = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.residual:
            out = self.final_relu(out + self.shortcut(x))
        return out


class AttentionGate(nn.Module):
    """Additive spatial attention gate for suppressing background false positives on skip maps."""

    def __init__(self, gate_channels: int, skip_channels: int) -> None:
        super().__init__()
        inter_channels = max(8, skip_channels // 2)
        self.w_gate = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.w_skip = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = F.interpolate(
                gate, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        attn = self.psi(self.w_gate(gate) + self.w_skip(skip))
        return skip * attn


class MedicalUNet(nn.Module):
    """2D Medical U-Net with optional residual blocks and attention-gated skip connections."""

    def __init__(
        self,
        in_channels: int = 1,
        out_classes: int = 2,
        base_features: int = 16,
        residual: bool = False,
        attention: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        f = base_features
        self.attention = attention
        self.enc1 = DoubleConv(in_channels, f, residual=residual)
        self.enc2 = DoubleConv(f, f * 2, residual=residual)
        self.enc3 = DoubleConv(f * 2, f * 4, residual=residual, dropout=dropout * 0.5)
        self.enc4 = DoubleConv(f * 4, f * 8, residual=residual, dropout=dropout)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv(f * 8, f * 16, residual=residual, dropout=dropout)

        self.up4 = nn.ConvTranspose2d(f * 16, f * 8, kernel_size=2, stride=2)
        self.att4 = AttentionGate(f * 8, f * 8) if attention else None
        self.dec4 = DoubleConv(f * 16, f * 8, residual=residual, dropout=dropout * 0.5)

        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.att3 = AttentionGate(f * 4, f * 4) if attention else None
        self.dec3 = DoubleConv(f * 8, f * 4, residual=residual)

        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(f * 2, f * 2) if attention else None
        self.dec2 = DoubleConv(f * 4, f * 2, residual=residual)

        self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.att1 = AttentionGate(f, f) if attention else None
        self.dec1 = DoubleConv(f * 2, f, residual=residual)

        self.head = nn.Conv2d(f, out_classes, kernel_size=1)

    @staticmethod
    def _align_and_concat(upsampled: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if upsampled.shape[-2:] != skip.shape[-2:]:
            upsampled = F.interpolate(
                upsampled, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        return torch.cat([skip, upsampled], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        u4 = self.up4(b)
        s4 = self.att4(u4, e4) if self.att4 is not None else e4
        d4 = self.dec4(self._align_and_concat(u4, s4))

        u3 = self.up3(d4)
        s3 = self.att3(u3, e3) if self.att3 is not None else e3
        d3 = self.dec3(self._align_and_concat(u3, s3))

        u2 = self.up2(d3)
        s2 = self.att2(u2, e2) if self.att2 is not None else e2
        d2 = self.dec2(self._align_and_concat(u2, s2))

        u1 = self.up1(d2)
        s1 = self.att1(u1, e1) if self.att1 is not None else e1
        d1 = self.dec1(self._align_and_concat(u1, s1))
        return self.head(d1)


class DiceCrossEntropyLoss(nn.Module):
    """Combined Focal/Weighted Cross-Entropy and Batch + Sample-wise Soft Dice loss."""

    def __init__(
        self,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        fg_weight: float = 3.0,
        smooth: float = 1.0,
        focal_gamma: float = 0.0,
        sample_dice_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.fg_weight = fg_weight
        self.smooth = smooth
        self.focal_gamma = focal_gamma
        self.sample_dice_weight = sample_dice_weight
        weight = (
            torch.tensor([1.0, float(fg_weight)], dtype=torch.float32)
            if fg_weight != 1.0
            else None
        )
        self.register_buffer("class_weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_raw = F.cross_entropy(logits, targets, weight=self.class_weight, reduction="none")
        if self.focal_gamma > 0.0:
            ce_unweighted = F.cross_entropy(logits, targets, reduction="none")
            pt = torch.exp(-ce_unweighted.clamp(max=20.0))
            ce_loss = (((1.0 - pt) ** self.focal_gamma) * ce_raw).mean()
        else:
            ce_loss = ce_raw.mean()

        probs = torch.softmax(logits, dim=1)[:, 1]
        target_fg = (targets == 1).float()
        intersection = (probs * target_fg).sum()
        union = probs.sum() + target_fg.sum()
        batch_dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - batch_dice

        if self.sample_dice_weight > 0.0:
            has_fg = target_fg.sum(dim=(1, 2)) > 0.0
            if has_fg.any():
                p_pos = probs[has_fg]
                t_pos = target_fg[has_fg]
                inter_s = (p_pos * t_pos).sum(dim=(1, 2))
                union_s = p_pos.sum(dim=(1, 2)) + t_pos.sum(dim=(1, 2))
                sample_dice = ((2.0 * inter_s + self.smooth) / (union_s + self.smooth)).mean()
                dice_loss = (
                    (1.0 - self.sample_dice_weight) * dice_loss
                    + self.sample_dice_weight * (1.0 - sample_dice)
                )

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss
