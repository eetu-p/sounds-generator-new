from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback


class TrainingVisualizationCallback(Callback):
    def __init__(self, output_dir: Path | str):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return

        log_dir = Path(trainer.log_dir)
        metrics_file = log_dir / "metrics.csv"

        if not metrics_file.exists():
            return

        try:
            df = pd.read_csv(metrics_file)
            
            if df.empty or "epoch" not in df.columns:
                return

            self._plot_training_curves(df, trainer.current_epoch)
            self._plot_accuracy_curves(df, trainer.current_epoch)
            
        except Exception as e:
            print(f"Warning: Could not generate visualizations: {e}")

    def _plot_training_curves(self, df: pd.DataFrame, current_epoch: int) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Training Progress (Epoch {current_epoch})", fontsize=16, fontweight="bold")

        train_loss = df["train_loss"].dropna()
        val_loss = df["val_loss"].dropna()
        train_cls_loss = df["train_cls_loss"].dropna()
        val_cls_loss = df["val_cls_loss"].dropna()
        train_ctc_loss = df["train_ctc_loss"].dropna()
        val_ctc_loss = df["val_ctc_loss"].dropna()

        axes[0, 0].plot(train_loss.index, train_loss.values, "b-", label="Train Loss", linewidth=2)
        axes[0, 0].plot(val_loss.index, val_loss.values, "r-", label="Val Loss", linewidth=2)
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Total Loss")
        axes[0, 0].set_title("Total Loss (Classification + CTC)")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(train_cls_loss.index, train_cls_loss.values, "b-", label="Train CLS Loss", linewidth=2)
        axes[0, 1].plot(val_cls_loss.index, val_cls_loss.values, "r-", label="Val CLS Loss", linewidth=2)
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Classification Loss")
        axes[0, 1].set_title("Classification Loss")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(train_ctc_loss.index, train_ctc_loss.values, "b-", label="Train CTC Loss", linewidth=2)
        axes[1, 0].plot(val_ctc_loss.index, val_ctc_loss.values, "r-", label="Val CTC Loss", linewidth=2)
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("CTC Loss")
        axes[1, 0].set_title("CTC Sequence Loss")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        if len(val_loss) > 0:
            best_epoch = val_loss.idxmin()
            best_val_loss = val_loss.min()
            axes[1, 1].text(
                0.5, 0.7,
                f"Best Val Loss: {best_val_loss:.4f}",
                ha="center", va="center", fontsize=14, fontweight="bold",
                transform=axes[1, 1].transAxes,
            )
            axes[1, 1].text(
                0.5, 0.5,
                f"at Epoch: {best_epoch}",
                ha="center", va="center", fontsize=12,
                transform=axes[1, 1].transAxes,
            )
            axes[1, 1].text(
                0.5, 0.3,
                f"Current Epoch: {current_epoch}",
                ha="center", va="center", fontsize=12, color="blue",
                transform=axes[1, 1].transAxes,
            )
        axes[1, 1].axis("off")

        plt.tight_layout()
        output_path = self.output_dir / f"training_curves_epoch_{current_epoch:03d}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved training curves: {output_path}")

    def _plot_accuracy_curves(self, df: pd.DataFrame, current_epoch: int) -> None:
        if "train_acc" not in df.columns or "val_acc" not in df.columns:
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle(f"Classification Accuracy (Epoch {current_epoch})", fontsize=16, fontweight="bold")

        train_acc = df["train_acc"].dropna()
        val_acc = df["val_acc"].dropna()

        ax.plot(train_acc.index, train_acc.values * 100, "b-", label="Train Accuracy", linewidth=2, marker="o")
        ax.plot(val_acc.index, val_acc.values * 100, "r-", label="Val Accuracy", linewidth=2, marker="s")
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Accuracy (%)", fontsize=12)
        ax.set_title("Model Accuracy Over Time")
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])

        if len(val_acc) > 0:
            best_val_acc = val_acc.max()
            best_epoch = val_acc.idxmax()
            ax.axhline(y=best_val_acc * 100, color="green", linestyle="--", alpha=0.5, linewidth=1.5)
            ax.text(
                0.02, best_val_acc * 100 + 2,
                f"Best: {best_val_acc*100:.2f}% @ epoch {best_epoch}",
                fontsize=10, color="green", fontweight="bold",
            )

        plt.tight_layout()
        output_path = self.output_dir / f"accuracy_curves_epoch_{current_epoch:03d}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved accuracy curves: {output_path}")

