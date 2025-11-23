from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint

from models.signal_classifier import ModelConfig, SignalClassifier
from models.visualization_callback import TrainingVisualizationCallback
from models.confusion_callback import ConfusionMatrixCallback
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
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers per split (0 avoids Docker shared-memory issues on CPU).",
    )
    parser.add_argument("--precision", type=str, default="16-mixed", help="Precision setting for Lightning Trainer.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--test-after-fit", action="store_true", help="Run evaluation on the test split after training.")
    parser.add_argument(
        "--pin-memory",
        action="store_true",
        help="Enable pinned memory loading (useful on CUDA runs, ignored on CPU).",
    )
    parser.add_argument(
        "--no-balanced-sampler",
        action="store_true",
        help="Disable per-class weighted sampling in the training DataLoader.",
    )
    parser.add_argument(
        "--no-class-weights",
        action="store_true",
        help="Disable inverse-frequency class weights for the classification loss.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Path to checkpoint to resume training from (e.g., runs/exp05/.../best-epoch=09-val_loss=0.123.ckpt).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    precision = args.precision
    if precision == "16-mixed" and not torch.cuda.is_available():
        precision = "bf16-mixed"

    num_workers = max(0, args.num_workers)
    pin_memory = args.pin_memory and torch.cuda.is_available()
    if args.pin_memory and not torch.cuda.is_available():
        print("Pin memory disabled: CUDA device not available.")

    feature_cfg = FeatureConfig()
    train_aug_cfg = AugmentationConfig(
        enable_time_shift=False,
        enable_specaugment=False,
        enable_random_eq=False,
        enable_reverb=False,
        enable_noise_bed=False,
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
        num_workers=num_workers,
        use_cache=True,
        pin_memory=pin_memory,
        balance_batches=not args.no_balanced_sampler,
        compute_class_weights=not args.no_class_weights,
    )
    datamodule.setup("fit")
    class_weights = None if args.no_class_weights else datamodule.class_weight_vector

    model_cfg = ModelConfig(
        num_classes=len(datamodule.class_names),
        token_classes=3,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        ctc_weight=args.ctc_weight,
        class_weights=class_weights,
    )
    model = SignalClassifier(model_cfg, class_names=datamodule.class_names)

    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="best-{epoch:02d}-{val_loss:.3f}",
        verbose=True,
    )
    
    viz_output_dir = args.output_dir / "visualizations"
    visualization_callback = TrainingVisualizationCallback(output_dir=viz_output_dir)
    confusion_callback = ConfusionMatrixCallback(output_dir=viz_output_dir, class_names=datamodule.class_names)

    trainer = pl.Trainer(
        default_root_dir=str(args.output_dir),
        accelerator="auto",
        devices="auto",
        max_epochs=args.max_epochs,
        precision=precision,
        gradient_clip_val=1.0,
        log_every_n_steps=25,
        callbacks=[checkpoint_callback, visualization_callback, confusion_callback],
    )
    
    ckpt_path = str(args.resume_from) if args.resume_from else None
    if ckpt_path:
        print(f"Resuming training from checkpoint: {ckpt_path}")
    
    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)

    if args.test_after_fit:
        trainer.test(model, datamodule=datamodule)


if __name__ == "__main__":
    main()


