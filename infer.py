from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import numpy as np
import librosa

# Import your model definition
try:
    from train_parsed import ShipHornClassifier
except ImportError:
    # Fallback: Redefine the model class here if import fails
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

# --- PREPROCESSING CONFIG (MUST MATCH parse.py) ---
SR = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
MAX_DURATION = 20
TARGET_WIDTH = int(MAX_DURATION * SR / HOP_LENGTH) 

def compute_spectrogram(y):
    """
    Computes spectrogram from loaded audio array.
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
    parser = argparse.ArgumentParser(description="Run inference on a single audio clip.")
    parser.add_argument("--audio", type=str, required=True, help="Path to the input .wav file.")
    parser.add_argument("--checkpoint", type=str, default="best_model.pth", help="Path to trained model checkpoint.")
    parser.add_argument("--mapping", type=str, default="class_mapping.json", help="Path to class mapping JSON.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions to display.")
    parser.add_argument("--trim-start", action="store_true", help="Trim leading silence before processing.")
    parser.add_argument("--top-db", type=float, default=60, help="Threshold (in decibels) below reference to consider as silence.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Device to run inference on.")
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
    checkpoint_path = Path(args.checkpoint)
    mapping_path = Path(args.mapping)

    if not audio_path.exists():
        raise SystemExit(f"Audio file not found: {audio_path}")
    if not checkpoint_path.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
    if not mapping_path.exists():
        raise SystemExit(f"Mapping file not found: {mapping_path}")

    # 1. Load Class Mapping
    with open(mapping_path, 'r') as f:
        class_to_idx = json.load(f)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(class_to_idx)

    # 2. Load Model
    device = select_device(args.device)
    print(f"Using device: {device}")

    model = ShipHornClassifier(num_classes).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # 3. Preprocess Audio
    print(f"Processing audio: {audio_path.name}...")
    try:
        y, _ = librosa.load(audio_path, sr=SR)
        
        if args.trim_start:
            non_silent_intervals = librosa.effects.split(y, top_db=args.top_db)
            if len(non_silent_intervals) > 0:
                start_sample = non_silent_intervals[0][0]
                y = y[start_sample:]
                print(f"Trimmed {start_sample/SR:.2f}s of leading silence.")
            else:
                print("Warning: Audio appears to be fully silent based on top_db threshold.")
        
        # Pad Waveform to MAX_DURATION (20s) if shorter
        target_length = int(SR * MAX_DURATION)
        if len(y) < target_length:
            padding = target_length - len(y)
            y = np.pad(y, (0, padding), mode='constant')
        elif len(y) > target_length:
            y = y[:target_length]
                
        spectrogram = compute_spectrogram(y)
    except Exception as e:
        print(f"Error loading audio: {e}")
        spectrogram = None
    
    if spectrogram is None:
        raise SystemExit("Failed to process audio file.")

    # Prepare Tensor: (1, 1, 128, 861) -> (Batch, Channel, Freq, Time)
    input_tensor = torch.from_numpy(spectrogram).unsqueeze(0).unsqueeze(0).to(device)

    # 4. Inference
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    # 5. Display Results
    top_k = min(args.top_k, num_classes)
    scores, indices = torch.topk(probabilities, k=top_k)
    
    print("\n--- Predictions ---")
    for i in range(top_k):
        score = scores[0][i].item()
        class_idx = indices[0][i].item()
        class_name = idx_to_class.get(class_idx, "Unknown")
        print(f"{i+1}. {class_name}: {score*100:.2f}%")

if __name__ == "__main__":
    main()
