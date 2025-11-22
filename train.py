from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import pytorch_lightning as pl

from models.signal_classifier import ModelConfig, SignalClassifier
from signals.data import SignalDataModule
from signals.features import AugmentationConfig, FeatureConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the COLREG signal classifier.")
    parser.add_argument("--manifest", type=Path, default=Path("manifest.jsonl"), help="Path to manifest JSONL.")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--precision", type=str, default="16-mixed", help="Precision setting for Lightning Trainer.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--test-after-fit", action="store_true", help="Run evaluation on the test split after training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    feature_cfg = FeatureConfig()
    train_aug_cfg = AugmentationConfig(
        enable_time_shift=True,
        enable_specaugment=True,
        enable_random_eq=True,
        enable_reverb=False,
        enable_noise_bed=True,
        noise_std=0.0015,
        enable_ambient_beds=False,
        enable_overlays=False,
        rng_seed=None,
    )
    eval_aug_cfg = AugmentationConfig(
        enable_time_shift=False,
        enable_specaugment=False,
        enable_random_eq=False,
        enable_reverb=False,
        enable_noise_bed=False,
        enable_ambient_beds=False,
        enable_overlays=False,
    )

    datamodule = SignalDataModule(
        manifest_path=args.manifest,
        feature_cfg=feature_cfg,
        train_aug_cfg=train_aug_cfg,
        eval_aug_cfg=eval_aug_cfg,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_cache=True,
    )
    datamodule.setup("fit")

    model_cfg = ModelConfig(
        num_classes=len(datamodule.class_names),
        token_classes=3,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        ctc_weight=args.ctc_weight,
    )
    model = SignalClassifier(model_cfg, class_names=datamodule.class_names)

    trainer = pl.Trainer(
        default_root_dir=str(args.output_dir),
        accelerator="auto",
        devices="auto",
        max_epochs=args.max_epochs,
        precision=args.precision,
        gradient_clip_val=1.0,
        log_every_n_steps=25,
    )
    trainer.fit(model, datamodule=datamodule)

    if args.test_after_fit:
        trainer.test(model, datamodule=datamodule)


if __name__ == "__main__":
    main()


