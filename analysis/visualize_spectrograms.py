#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from signals.features import AugmentationConfig, FeatureConfig, FeatureExtractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize log-mel spectrograms from the dataset.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifest.jsonl"),
        help="Path to manifest JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/spectrograms"),
        help="Directory to save spectrogram visualizations.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of samples to visualize per signal class.",
    )
    parser.add_argument(
        "--signals",
        action="append",
        help="Specific signal IDs to visualize (repeat to add more). Defaults to all.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to visualize (train/val/test).",
    )
    return parser.parse_args()


def load_manifest_records(manifest_path: Path, split: str) -> list[dict]:
    records = []
    with manifest_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("split", "").lower() == split.lower():
                records.append(record)
    return records


def visualize_spectrogram(
    feature_result,
    record: dict,
    output_path: Path,
) -> None:
    logmel = feature_result.features
    duration = feature_result.duration
    sample_rate = feature_result.sample_rate

    fig, ax = plt.subplots(figsize=(12, 6))
    
    time_steps = logmel.shape[1]
    time_axis = np.linspace(0, duration, time_steps)
    
    img = ax.imshow(
        logmel,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        extent=[0, duration, 0, logmel.shape[0]],
        interpolation="nearest",
    )
    
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Mel Frequency Bin", fontsize=12)
    ax.set_title(
        f"{record['signal_id']}\n{record['description']}\nPattern: {record['pattern']} | Duration: {duration:.2f}s",
        fontsize=10,
        pad=10,
    )
    
    cbar = plt.colorbar(img, ax=ax)
    cbar.set_label("Log Mel Power (dB)", fontsize=10)
    
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    
    feature_cfg = FeatureConfig()
    aug_cfg = AugmentationConfig(
        enable_time_shift=False,
        enable_specaugment=False,
        enable_random_eq=False,
        enable_reverb=False,
        enable_noise_bed=False,
        enable_ambient_beds=False,
        enable_overlays=False,
    )
    extractor = FeatureExtractor(feature_cfg, aug_cfg)
    
    records = load_manifest_records(args.manifest, args.split)
    if not records:
        print(f"No records found for split '{args.split}' in {args.manifest}")
        return
    
    by_signal = {}
    for record in records:
        signal_id = record["signal_id"]
        if args.signals and signal_id not in args.signals:
            continue
        by_signal.setdefault(signal_id, []).append(record)
    
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    for signal_id, signal_records in sorted(by_signal.items()):
        signal_dir = args.output_dir / signal_id
        signal_dir.mkdir(parents=True, exist_ok=True)
        
        samples_to_viz = signal_records[: args.num_samples]
        
        print(f"Visualizing {len(samples_to_viz)} samples for '{signal_id}'...")
        
        for idx, record in enumerate(samples_to_viz, start=1):
            file_path = Path(record["file"])
            if not file_path.exists():
                print(f"  Skipping {file_path} (not found)")
                continue
            
            try:
                feature_result = extractor.extract_from_file(file_path, use_cache=True)
                
                output_filename = f"{signal_id}_{idx:03d}.png"
                output_path = signal_dir / output_filename
                
                visualize_spectrogram(feature_result, record, output_path)
                print(f"  Saved: {output_path}")
            except Exception as e:
                print(f"  Error processing {file_path}: {e}")
    
    print(f"\nSpectrograms saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

