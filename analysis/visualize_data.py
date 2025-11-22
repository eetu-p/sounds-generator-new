from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


S_COLOR = "#1f77b4"
L_COLOR = "#ff7f0e"
GAP_COLOR = "#c7c7c7"
SPLIT_PALETTE = {
    "train": "#1f77b4",
    "val": "#ff7f0e",
    "test": "#2ca02c",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate diagnostic visuals for the COLREG dataset and model.")
    parser.add_argument("--manifest", type=Path, default=Path("manifest.jsonl"), help="Path to the manifest JSONL.")
    parser.add_argument(
        "--signal-spec",
        type=Path,
        default=Path("data/specs/colreg_map.json"),
        help="Signal metadata JSON path.",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("runs/exp01/lightning_logs/version_1/metrics.csv"),
        help="Trainer metrics CSV path.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/visualizations"), help="Where to store figures.")
    return parser.parse_args()


def load_signal_spec(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text())
    return payload.get("signals", []), payload.get("metadata", {})


def load_manifest_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            tokens = payload.get("tokens") or list(payload.get("pattern", ""))
            rows.append(
                {
                    "signal_id": payload["signal_id"],
                    "split": payload.get("split", "train").lower(),
                    "pattern": payload.get("pattern", ""),
                    "tokens": [str(tok).upper() for tok in tokens],
                    "clip_duration": payload.get("clip_duration"),
                    "category": payload.get("category"),
                }
            )
    return pd.DataFrame(rows)


def plot_signal_sequences(signals: list[dict[str, Any]], metadata: dict[str, Any], output_dir: Path) -> None:
    if not signals:
        return
    ordered = sorted(signals, key=lambda s: s["id"])
    base_gap = metadata.get("gap_duration_s", 1.0)
    fig_height = max(4, 0.6 * len(ordered))
    fig, ax = plt.subplots(figsize=(12, fig_height))
    for row, signal in enumerate(ordered):
        start = 0.0
        pattern = signal.get("pattern", "")
        durations = signal.get("sequence_seconds", [])
        label_y = row + 0.5
        for idx, (symbol, duration) in enumerate(zip(pattern, durations)):
            color = S_COLOR if symbol == "S" else L_COLOR
            ax.broken_barh([(start, duration)], (row, 0.8), facecolors=color, edgecolors="black", linewidth=0.5)
            start += duration
            if idx < len(pattern) - 1:
                gap = base_gap * signal.get("gap_scale", 1.0)
                ax.broken_barh([(start, gap)], (row + 0.3, 0.2), facecolors=GAP_COLOR, alpha=0.5)
                start += gap
        ax.text(start + 0.1, label_y, signal["description"], va="center", fontsize=9, color="#444444")
    ax.set_title("Signal timelines (short vs long blasts)")
    ax.set_xlabel("Seconds")
    ax.set_ylabel("Signal")
    ax.set_yticks([i + 0.4 for i in range(len(ordered))], [sig["id"] for sig in ordered])
    ax.grid(axis="x", color="#e0e0e0", linestyle="--", linewidth=0.5)
    legend = [
        Patch(facecolor=S_COLOR, edgecolor="black", label="Short (S)"),
        Patch(facecolor=L_COLOR, edgecolor="black", label="Long (L)"),
        Patch(facecolor=GAP_COLOR, edgecolor="black", label="Gap"),
    ]
    ax.legend(handles=legend, loc="upper right")
    fig.tight_layout()
    fig.savefig(output_dir / "signal_sequences.png", dpi=200)
    plt.close(fig)


def _signal_order(signals: list[dict[str, Any]]) -> list[str]:
    return [signal["id"] for signal in sorted(signals, key=lambda s: s["id"])]


def plot_signal_distribution(df: pd.DataFrame, signals: list[dict[str, Any]], output_dir: Path) -> None:
    if df.empty:
        return
    order = _signal_order(signals)
    counts = (
        df.groupby(["signal_id", "split"])
        .size()
        .rename("count")
        .reset_index()
    )
    pivot = counts.pivot(index="signal_id", columns="split", values="count").reindex(order)
    pivot = pivot.fillna(0)
    split_order = [split for split in ["train", "val", "test"] if split in pivot.columns]
    split_order += [col for col in pivot.columns if col not in split_order]
    pivot = pivot[split_order]
    color_order = [SPLIT_PALETTE.get(split, "#999999") for split in pivot.columns]
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot.plot(kind="bar", stacked=True, color=color_order, ax=ax, width=0.85)
    ax.set_ylabel("Number of clips")
    ax.set_xlabel("Signal")
    ax.set_title("Dataset coverage per signal (stacked by split)")
    ax.legend(title="Split")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, color="#dddddd")
    fig.tight_layout()
    fig.savefig(output_dir / "signal_split_distribution.png", dpi=200)
    plt.close(fig)

    percent = pivot.div(pivot.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(order))))
    annot = percent.mul(100).round(1)
    sns.heatmap(
        percent,
        annot=annot,
        fmt=".1f",
        cmap="YlGnBu",
        cbar_kws={"label": "Split percentage"},
        ax=ax,
    )
    ax.set_title("Per-signal data split share (%)")
    ax.set_xlabel("Split")
    ax.set_ylabel("Signal")
    fig.tight_layout()
    fig.savefig(output_dir / "signal_split_percentages.png", dpi=200)
    plt.close(fig)


def plot_clip_durations(df: pd.DataFrame, signals: list[dict[str, Any]], output_dir: Path) -> None:
    if df.empty or "clip_duration" not in df:
        return
    order = _signal_order(signals)
    subset = df.dropna(subset=["clip_duration"])
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(12, max(4, 0.4 * len(order))))
    sns.boxplot(data=subset, x="clip_duration", y="signal_id", order=order, ax=ax, color="#9ecae1")
    sns.stripplot(
        data=subset,
        x="clip_duration",
        y="signal_id",
        order=order,
        ax=ax,
        size=2,
        color="#333333",
        jitter=True,
        alpha=0.4,
    )
    ax.set_xlabel("Clip duration (s)")
    ax.set_ylabel("Signal")
    ax.set_title("Clip duration spread per signal")
    fig.tight_layout()
    fig.savefig(output_dir / "clip_duration_distribution.png", dpi=200)
    plt.close(fig)


def plot_token_composition(signals: list[dict[str, Any]], output_dir: Path) -> None:
    if not signals:
        return
    records: list[dict[str, Any]] = []
    for signal in sorted(signals, key=lambda s: s["id"]):
        counts = Counter(signal.get("pattern", ""))
        total = sum(counts.values()) or 1
        records.append(
            {
                "signal_id": signal["id"],
                "token": "Short (S)",
                "share": counts.get("S", 0) / total,
            }
        )
        records.append(
            {
                "signal_id": signal["id"],
                "token": "Long (L)",
                "share": counts.get("L", 0) / total,
            }
        )
    df = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=df, x="signal_id", y="share", hue="token", ax=ax, palette=[S_COLOR, L_COLOR])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Pattern share")
    ax.set_xlabel("Signal")
    ax.set_title("Token composition per signal")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_dir / "token_composition.png", dpi=200)
    plt.close(fig)


def plot_training_metrics(metrics_path: Path, output_dir: Path) -> None:
    if not metrics_path.exists():
        return
    df = pd.read_csv(metrics_path)
    if df.empty:
        return
    agg = (
        df.groupby("epoch")
        .agg(
            train_acc=("train_acc", "max"),
            val_acc=("val_acc", "max"),
            train_loss=("train_loss", "max"),
            val_loss=("val_loss", "max"),
            train_ctc_loss=("train_ctc_loss", "max"),
            val_ctc_loss=("val_ctc_loss", "max"),
            train_cls_loss=("train_cls_loss", "max"),
            val_cls_loss=("val_cls_loss", "max"),
        )
        .reset_index()
        .sort_values("epoch")
    )
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    axes[0].plot(agg["epoch"], agg["train_acc"], label="train", color=S_COLOR)
    axes[0].plot(agg["epoch"], agg["val_acc"], label="val", color=L_COLOR)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Accuracy")
    axes[0].grid(True, linewidth=0.4, linestyle="--", color="#dddddd")
    axes[0].legend(loc="lower right")

    axes[1].plot(agg["epoch"], agg["train_loss"], label="train total", color=S_COLOR)
    axes[1].plot(agg["epoch"], agg["val_loss"], label="val total", color=L_COLOR)
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Total loss")
    axes[1].grid(True, linewidth=0.4, linestyle="--", color="#dddddd")
    axes[1].legend(loc="upper right")

    axes[2].plot(agg["epoch"], agg["train_cls_loss"], label="train cls", color="#9467bd")
    axes[2].plot(agg["epoch"], agg["val_cls_loss"], label="val cls", color="#bcbd22")
    axes[2].plot(agg["epoch"], agg["train_ctc_loss"], label="train ctc", color="#17becf", linestyle="--")
    axes[2].plot(agg["epoch"], agg["val_ctc_loss"], label="val ctc", color="#8c564b", linestyle="--")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Loss components")
    axes[2].set_title("CTC vs classification losses")
    axes[2].grid(True, linewidth=0.4, linestyle="--", color="#dddddd")
    axes[2].legend(loc="upper right", ncol=2)

    fig.suptitle("Training progress overview", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / "training_metrics.png", dpi=200)
    plt.close(fig)


def main() -> None:
    sns.set_theme(style="whitegrid")
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    signals, metadata = load_signal_spec(args.signal_spec)
    manifest_df = load_manifest_df(args.manifest)

    plot_signal_sequences(signals, metadata, output_dir)
    plot_token_composition(signals, output_dir)
    plot_signal_distribution(manifest_df, signals, output_dir)
    plot_clip_durations(manifest_df, signals, output_dir)
    plot_training_metrics(args.metrics, output_dir)


if __name__ == "__main__":
    main()


