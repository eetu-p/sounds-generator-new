from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from sklearn.metrics import confusion_matrix


class ConfusionMatrixCallback(Callback):
    def __init__(self, output_dir: Path | str, class_names: list[str]):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.class_names = class_names
        self.val_preds = []
        self.val_targets = []

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: torch.Tensor,
        batch: dict,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if trainer.sanity_checking:
            return
            
        # outputs is the loss, we need to get predictions from the model
        # We can re-run the forward pass on the batch to get logits
        # Or better, hook into validation_step end if we store outputs there
        # For simplicity in this callback, let's extract from batch if available or re-compute
        
        # The batch contains labels
        labels = batch["labels"].cpu()
        
        # We need logits. Since we can't easily access them from the return value of validation_step
        # (which is just loss in the current implementation), we'll rely on the module
        # to have produced them, or we compute them here.
        # Re-computing is safer given the current code structure.
        
        with torch.no_grad():
            features = batch["features"].to(pl_module.device)
            feature_lengths = batch["feature_lengths"].to(pl_module.device)
            class_logits, _, _ = pl_module(features, feature_lengths)
            preds = class_logits.argmax(dim=1).cpu()
            
        self.val_preds.append(preds)
        self.val_targets.append(labels)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking or not self.val_preds:
            return

        all_preds = torch.cat(self.val_preds).numpy()
        all_targets = torch.cat(self.val_targets).numpy()
        
        # Clear for next epoch
        self.val_preds.clear()
        self.val_targets.clear()

        # Compute confusion matrix
        cm = confusion_matrix(all_targets, all_preds, labels=range(len(self.class_names)))
        
        # Normalize by row (true class)
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm)  # Handle division by zero for missing classes

        # Plot
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            ax=ax,
        )
        
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_title(f"Confusion Matrix (Epoch {trainer.current_epoch})", fontsize=14)
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        output_path = self.output_dir / f"confusion_matrix_epoch_{trainer.current_epoch:03d}.png"
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Saved confusion matrix: {output_path}")

