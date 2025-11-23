from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
from typing import Sequence

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torch.nn.functional as F

from signals.features import AugmentationConfig, FeatureConfig, FeatureExtractor

TOKEN_VOCAB = {"S": 1, "L": 2}
TOKEN_LIST = ["<blank>", "S", "L"]


@dataclass(frozen=True)
class ManifestRecord:
    file: Path
    signal_id: str
    split: str
    pattern: str
    tokens: list[str]


class SignalManifestDataset(Dataset):
    def __init__(
        self,
        entries: Sequence[ManifestRecord],
        *,
        label_to_index: dict[str, int],
        feature_cfg: FeatureConfig,
        aug_cfg: AugmentationConfig,
        use_cache: bool = True,
    ) -> None:
        self.entries = list(entries)
        self.label_to_index = label_to_index
        self.feature_cfg = feature_cfg
        self.aug_cfg = aug_cfg
        self.use_cache = use_cache and aug_cfg.cache_safe()
        self.extractor = FeatureExtractor(feature_cfg, aug_cfg)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict:
        entry = self.entries[index]
        feature_result = self.extractor.extract_from_file(
            entry.file,
            use_cache=self.use_cache,
        )
        features = torch.from_numpy(feature_result.features).unsqueeze(0)  # (1, mels, time)
        label = self.label_to_index[entry.signal_id]
        token_targets = torch.tensor(
            [TOKEN_VOCAB.get(tok, TOKEN_VOCAB["S"]) for tok in entry.tokens],
            dtype=torch.long,
        )
        return {
            "features": features,
            "feature_length": features.shape[-1],
            "label": label,
            "token_targets": token_targets,
            "token_length": token_targets.shape[0],
            "signal_id": entry.signal_id,
        }


def _pad_features(batch: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    max_time = max(item.shape[-1] for item in batch)
    padded = []
    lengths = []
    for feat in batch:
        length = feat.shape[-1]
        pad = max_time - length
        if pad > 0:
            feat = F.pad(feat, (0, pad))
        padded.append(feat)
        lengths.append(length)
    stacked = torch.stack(padded)
    return stacked, torch.tensor(lengths, dtype=torch.long)


def _collate_batch(samples: Sequence[dict]) -> dict:
    features, feature_lengths = _pad_features([s["features"] for s in samples])
    labels = torch.tensor([s["label"] for s in samples], dtype=torch.long)
    token_targets = torch.cat([s["token_targets"] for s in samples])
    token_lengths = torch.tensor([s["token_length"] for s in samples], dtype=torch.long)
    return {
        "features": features,
        "feature_lengths": feature_lengths,
        "labels": labels,
        "token_targets": token_targets,
        "token_lengths": token_lengths,
        "signal_ids": [s["signal_id"] for s in samples],
    }


def load_manifest(manifest_path: Path) -> list[ManifestRecord]:
    entries: list[ManifestRecord] = []
    with manifest_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            split = payload.get("split", "train")
            tokens = payload.get("tokens") or list(payload.get("pattern", ""))
            entries.append(
                ManifestRecord(
                    file=Path(payload["file"]),
                    signal_id=payload["signal_id"],
                    split=split,
                    pattern=payload.get("pattern", ""),
                    tokens=[str(token).upper() for token in tokens],
                )
            )
    return entries


try:
    import pytorch_lightning as pl

    class SignalDataModule(pl.LightningDataModule):
        def __init__(
            self,
            *,
            manifest_path: Path,
            feature_cfg: FeatureConfig | None = None,
            train_aug_cfg: AugmentationConfig | None = None,
            eval_aug_cfg: AugmentationConfig | None = None,
            batch_size: int = 16,
            num_workers: int = 4,
            pin_memory: bool = True,
            use_cache: bool = True,
            balance_batches: bool = True,
            compute_class_weights: bool = True,
        ) -> None:
            super().__init__()
            self.manifest_path = Path(manifest_path)
            self.feature_cfg = feature_cfg or FeatureConfig()
            self.train_aug_cfg = train_aug_cfg or AugmentationConfig()
            self.eval_aug_cfg = eval_aug_cfg or AugmentationConfig(
                enable_time_shift=False,
                enable_specaugment=False,
                enable_random_eq=False,
                enable_reverb=False,
                enable_noise_bed=False,
                enable_ambient_beds=False,
                enable_overlays=False,
            )
            self.batch_size = batch_size
            self.num_workers = num_workers
            self.pin_memory = pin_memory
            self.use_cache = use_cache
            self.balance_batches = balance_batches
            self.compute_class_weights = compute_class_weights
            self.entries_by_split: dict[str, list[ManifestRecord]] = {}
            self.label_to_index: dict[str, int] = {}
            self.class_names: list[str] = []
            self.train_sample_weights: torch.Tensor | None = None
            self.class_weight_vector: list[float] | None = None

        def setup(self, stage: str | None = None) -> None:
            entries = load_manifest(self.manifest_path)
            self.entries_by_split = {"train": [], "val": [], "test": []}
            label_set = set()
            for entry in entries:
                label_set.add(entry.signal_id)
                split = entry.split.lower()
                if split not in self.entries_by_split:
                    self.entries_by_split.setdefault(split, []).append(entry)
                else:
                    self.entries_by_split[split].append(entry)
            self.class_names = sorted(label_set)
            self.label_to_index = {label: idx for idx, label in enumerate(self.class_names)}
            self._prepare_sampling_metadata()

        def _prepare_sampling_metadata(self) -> None:
            train_entries = self.entries_by_split.get("train", [])
            if not train_entries:
                self.train_sample_weights = None
                self.class_weight_vector = None
                return
            label_counts = Counter(entry.signal_id for entry in train_entries)
            if self.balance_batches and label_counts:
                sample_weights = [1.0 / label_counts[entry.signal_id] for entry in train_entries]
                self.train_sample_weights = torch.tensor(sample_weights, dtype=torch.double)
            else:
                self.train_sample_weights = None
            if self.compute_class_weights and label_counts:
                total = sum(label_counts.values())
                num_classes = len(self.class_names) if self.class_names else 1
                class_weights: list[float] = []
                for label in self.class_names:
                    freq = label_counts.get(label, 0)
                    if freq == 0:
                        class_weights.append(0.0)
                    else:
                        class_weights.append(total / (num_classes * freq))
                self.class_weight_vector = class_weights
            else:
                self.class_weight_vector = None

        def _dataset_for_split(self, split: str) -> SignalManifestDataset:
            entries = self.entries_by_split.get(split, [])
            if split == "train":
                aug_cfg = self.train_aug_cfg
            else:
                aug_cfg = self.eval_aug_cfg
            return SignalManifestDataset(
                entries,
                label_to_index=self.label_to_index,
                feature_cfg=self.feature_cfg,
                aug_cfg=aug_cfg,
                use_cache=self.use_cache and split != "train",
            )

        def train_dataloader(self) -> DataLoader:
            dataset = self._dataset_for_split("train")
            sampler = None
            shuffle = True
            if self.balance_batches and self.train_sample_weights is not None:
                sampler = WeightedRandomSampler(
                    weights=self.train_sample_weights,
                    num_samples=len(self.train_sample_weights),
                    replacement=True,
                )
                shuffle = False
            return DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=shuffle,
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                collate_fn=_collate_batch,
            )

        def val_dataloader(self) -> DataLoader:
            return DataLoader(
                self._dataset_for_split("val"),
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                collate_fn=_collate_batch,
            )

        def test_dataloader(self) -> DataLoader:
            return DataLoader(
                self._dataset_for_split("test"),
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                collate_fn=_collate_batch,
            )

except ImportError:
    # If Lightning isn't installed yet (e.g., docs build) we expose a stub.
    pass


