import json
import os
import numpy as np
import librosa
import argparse
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# --- CONFIGURATION ---
# Audio Parameters (Optimized for Horn Signals)
SR = 22050           # Sample Rate
N_FFT = 2048         # Window size
HOP_LENGTH = 512     # Time resolution (approx 23ms per frame)
N_MELS = 128         # Frequency resolution
MAX_DURATION = 20    # Max seconds to pad/truncate to (covers longest sequence)

# Calculate target width in frames
TARGET_WIDTH = int(MAX_DURATION * SR / HOP_LENGTH) 

def compute_spectrogram(audio_path):
    """
    Loads audio, computes Mel-Spectrogram, converts to dB, 
    normalizes, and pads/truncates to fixed length.
    """
    try:
    # 1. Load Audio
    y, _ = librosa.load(audio_path, sr=SR)

    # 1.5 Pad Waveform to MAX_DURATION (20s)
    target_length = int(SR * MAX_DURATION)
    if len(y) < target_length:
        padding = target_length - len(y)
        y = np.pad(y, (0, padding), mode='constant')
    elif len(y) > target_length:
        y = y[:target_length]

    # 2. Compute Mel Spectrogram
        mels = librosa.feature.melspectrogram(
            y=y, 
            sr=SR, 
            n_fft=N_FFT, 
            hop_length=HOP_LENGTH, 
            n_mels=N_MELS
        )

        # 3. Convert to Log Scale (dB)
        mels_db = librosa.power_to_db(mels, ref=np.max)

        # 4. Normalize (0 to 1 range)
        # This ensures all inputs are in the same range for the Neural Network
        min_db = mels_db.min()
        max_db = mels_db.max()
        if max_db - min_db > 0:
            mels_db = (mels_db - min_db) / (max_db - min_db)
        else:
            mels_db = np.zeros_like(mels_db)

        # 5. Pad or Truncate to TARGET_WIDTH
        current_width = mels_db.shape[1]
        
        if current_width < TARGET_WIDTH:
            # Pad with zeros (silence) on the right
            padding = TARGET_WIDTH - current_width
            mels_db = np.pad(mels_db, ((0, 0), (0, padding)), mode='constant')
        else:
            # Truncate if too long
            mels_db = mels_db[:, :TARGET_WIDTH]

        return mels_db.astype(np.float32)

    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def process_entry(entry, output_root):
    """
    Worker function to process a single JSON line entry.
    """
    # Parse JSON
    data = json.loads(entry)
    
    file_path = data['file']
    label = data['signal_id']
    split = data['split']  # 'train' or 'val'
    
    # Create Output Directory: output_root/split/label/
    # Example: processed_features/train/altering_course_port/
    save_dir = os.path.join(output_root, split, label)
    os.makedirs(save_dir, exist_ok=True)
    
    # Generate Output Filename (replace .wav with .npy)
    filename = os.path.basename(file_path).replace('.wav', '.npy')
    save_path = os.path.join(save_dir, filename)
    
    # Skip if already exists (resume capability)
    if os.path.exists(save_path):
        return
        
    # Compute
    spectrogram = compute_spectrogram(file_path)
    
    # Save
    if spectrogram is not None:
        # Atomic write: save to temp file then rename
        temp_path = save_path + ".tmp"
        np.save(temp_path, spectrogram)
        os.rename(temp_path, save_path)

def main():
    parser = argparse.ArgumentParser(description="Pre-compute Spectrograms from JSONL manifest")
    parser.add_argument('--manifest', type=str, required=True, help="Path to your .jsonl file")
    parser.add_argument('--output_dir', type=str, default="processed_data", help="Where to save .npy files")
    args = parser.parse_args()

    # Read all lines from manifest
    print(f"Reading manifest: {args.manifest}")
    with open(args.manifest, 'r') as f:
        lines = f.readlines()

    print(f"Found {len(lines)} files. Starting processing...")
    print(f"Target Tensor Shape: ({N_MELS}, {TARGET_WIDTH})")

    # Use ProcessPoolExecutor for parallel processing
    # This will maximize CPU usage on your M3 Pro
    with ProcessPoolExecutor() as executor:
        futures = []
        for line in lines:
            futures.append(executor.submit(process_entry, line, args.output_dir))
        
        # Progress bar
        for f in tqdm(futures, total=len(lines), unit="file"):
            f.result()

    print(f"\nProcessing Complete! Data saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
