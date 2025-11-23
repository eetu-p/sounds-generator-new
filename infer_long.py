from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import numpy as np
import librosa

# Import model definition
try:
    from train_parsed import ShipHornClassifier
except ImportError:
    import torch.nn as nn
    HIDDEN_SIZE = 64
    class ShipHornClassifier(nn.Module):
        def __init__(self, num_classes):
            super(ShipHornClassifier, self).__init__()
            self.conv_layers = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2, 2)
            )
            self.rnn = nn.GRU(input_size=64*16, hidden_size=HIDDEN_SIZE, 
                              num_layers=2, batch_first=True, dropout=0.3)
            self.fc = nn.Linear(HIDDEN_SIZE, num_classes)

        def forward(self, x):
            x = self.conv_layers(x) 
            x = x.permute(0, 3, 1, 2)
            batch_size, time_steps, C, F = x.shape
            x = x.reshape(batch_size, time_steps, C * F)
            _, hn = self.rnn(x)
            x = hn[-1] 
            x = self.fc(x)
            return x

# --- CONFIG ---
SR = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
MAX_DURATION = 20
TARGET_WIDTH = int(MAX_DURATION * SR / HOP_LENGTH) 

def compute_spectrogram_from_audio(y):
    """
    Computes spectrogram from a loaded audio array.
    """
    try:
        mels = librosa.feature.melspectrogram(
            y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        mels_db = librosa.power_to_db(mels, ref=np.max)

        min_db = mels_db.min()
        max_db = mels_db.max()
        if max_db - min_db > 0:
            mels_db = (mels_db - min_db) / (max_db - min_db)
        else:
            mels_db = np.zeros_like(mels_db)

        current_width = mels_db.shape[1]
        if current_width < TARGET_WIDTH:
            padding = TARGET_WIDTH - current_width
            mels_db = np.pad(mels_db, ((0, 0), (0, padding)), mode='constant')
        else:
            mels_db = mels_db[:, :TARGET_WIDTH]

        return mels_db.astype(np.float32)

    except Exception as e:
        print(f"Error computing spectrogram: {e}")
        return None

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sliding-window inference on long audio.")
    parser.add_argument("--audio", type=str, required=True, help="Path to input .wav file.")
    parser.add_argument("--checkpoint", type=str, default="best_model.pth")
    parser.add_argument("--mapping", type=str, default="class_mapping.json")
    # parser.add_argument("--stride", type=float, default=5.0, help="Stride in seconds for sliding window.")
    parser.add_argument("--trim-start", action="store_true", help="Trim leading silence before processing.")
    parser.add_argument("--top-db", type=float, default=60, help="Threshold (in decibels) below reference to consider as silence.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser.parse_args()

def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available(): return torch.device("cuda")
        if torch.backends.mps.is_available(): return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and torch.cuda.is_available(): return torch.device("cuda")
    if requested == "mps" and torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

def main() -> None:
    args = parse_args()
    audio_path = Path(args.audio)
    
    # Load Metadata
    with open(args.mapping, 'r') as f:
        class_to_idx = json.load(f)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(class_to_idx)

    # Load Model
    device = select_device(args.device)
    model = ShipHornClassifier(num_classes).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    # Load Full Audio
    print(f"Loading {audio_path.name}...")
    y, _ = librosa.load(audio_path, sr=SR)

    if args.trim_start:
        non_silent_intervals = librosa.effects.split(y, top_db=args.top_db)
        if len(non_silent_intervals) > 0:
            start_sample = non_silent_intervals[0][0]
            y = y[start_sample:]
            print(f"Trimmed {start_sample/SR:.2f}s of leading silence.")
        else:
            print("Warning: Audio appears to be fully silent based on top_db threshold.")

    total_duration = len(y) / SR
    print(f"Duration: {total_duration:.2f}s")

    # Trimming/Cropping Logic (No more sliding window)
    window_samples = int(MAX_DURATION * SR)

    # 1. Trim leading silence if requested (already done above)
    # 2. Slice the first 20s (or less)
    if len(y) > window_samples:
        y = y[:window_samples]
        print(f"Cropped to first {MAX_DURATION}s.")
    elif len(y) < window_samples:
        padding = window_samples - len(y)
        y = np.pad(y, (0, padding), mode='constant')
        print(f"Padded with {padding/SR:.2f}s of silence.")
    
    # 3. Compute spectrogram and infer
    spectrogram = compute_spectrogram_from_audio(y)
    if spectrogram is None:
        print("Failed to compute spectrogram.")
        return

    with torch.no_grad():
        input_tensor = torch.from_numpy(spectrogram).unsqueeze(0).unsqueeze(0).to(device)
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        
        top_score, top_idx = torch.max(probs, dim=1)
        score = top_score.item()
        class_idx = top_idx.item()
        prediction = idx_to_class.get(class_idx, "Unknown")

    print("\n--- Final Prediction ---")
    print(f"Class:  {prediction}")
    print(f"Conf:   {score*100:.2f}%")


if __name__ == "__main__":
    main()
