from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F
import pytorch_lightning as pl


@dataclass
class ModelConfig:
    num_classes: int
    token_classes: int = 3
    backbone_channels: Sequence[int] = (32, 64, 128, 256)
    dropout: float = 0.1
    lr: float = 3e-4
    weight_decay: float = 1e-4
    ctc_weight: float = 0.3
    class_weights: Sequence[float] | None = None


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: tuple[int, int]) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SignalClassifier(pl.LightningModule):
    def __init__(self, cfg: ModelConfig, class_names: Sequence[str]) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["class_names"])
        self.cfg = cfg
        self.class_names = list(class_names)
        if cfg.class_weights is not None:
            weight_tensor = torch.tensor(cfg.class_weights, dtype=torch.float32)
            self.register_buffer("class_weights", weight_tensor)
            self._use_class_weights = True
        else:
            self.class_weights = None
            self._use_class_weights = False
        in_channels = 1
        strides = [(1, 2), (2, 2), (1, 2), (1, 2)]
        blocks = []
        time_downsample = 1
        for idx, channels in enumerate(cfg.backbone_channels):
            stride = strides[idx] if idx < len(strides) else (1, 2)
            blocks.append(ConvBlock(in_channels, channels, stride=stride))
            in_channels = channels
            time_downsample *= stride[1]
        self.backbone = nn.Sequential(*blocks)
        self.time_downsample = time_downsample
        self.classifier_head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.backbone_channels[-1], cfg.num_classes),
        )
        seq_hidden = cfg.backbone_channels[-1]
        self.sequence_proj = nn.Conv1d(cfg.backbone_channels[-1], seq_hidden, kernel_size=1)
        self.sequence_decoder = nn.GRU(
            input_size=seq_hidden,
            hidden_size=seq_hidden // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.sequence_head = nn.Linear(seq_hidden, cfg.token_classes)
        self.ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    def forward(self, features: torch.Tensor, feature_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.backbone(features)
        gap = torch.mean(x, dim=(-2, -1))
        class_logits = self.classifier_head(gap)

        seq_features = torch.mean(x, dim=2)  # average across frequency axis
        seq_features = self.sequence_proj(seq_features)
        seq_features = seq_features.transpose(1, 2)  # (B, T, C)
        seq_features, _ = self.sequence_decoder(seq_features)
        seq_logits = self.sequence_head(seq_features)
        seq_log_probs = F.log_softmax(seq_logits, dim=-1).transpose(0, 1)  # (T, B, C)

        reduced_lengths = torch.clamp(
            torch.div(feature_lengths, self.time_downsample, rounding_mode="floor"),
            min=1,
        )
        return class_logits, seq_log_probs, reduced_lengths

    def _shared_step(self, batch: dict, stage: str) -> torch.Tensor:
        features = batch["features"]
        feature_lengths = batch["feature_lengths"]
        labels = batch["labels"]
        class_logits, seq_log_probs, reduced_lengths = self(features, feature_lengths)
        weight = self.class_weights if self._use_class_weights else None
        loss_cls = F.cross_entropy(class_logits, labels, weight=weight)
        token_targets = batch["token_targets"]
        token_lengths = batch["token_lengths"]
        if token_targets.numel() > 0:
            loss_ctc = self.ctc_loss(seq_log_probs, token_targets, reduced_lengths, token_lengths)
        else:
            loss_ctc = torch.tensor(0.0, device=self.device)
        loss = loss_cls + self.cfg.ctc_weight * loss_ctc
        preds = class_logits.argmax(dim=1)
        acc = (preds == labels).float().mean()
        self.log_dict(
            {
                f"{stage}_loss": loss,
                f"{stage}_cls_loss": loss_cls,
                f"{stage}_ctc_loss": loss_ctc,
                f"{stage}_acc": acc,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=(stage != "test"),
            sync_dist=False,
        )
        return loss

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        self._shared_step(batch, "val")

    def test_step(self, batch: dict, batch_idx: int) -> None:
        self._shared_step(batch, "test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


