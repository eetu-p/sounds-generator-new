import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
from pathlib import Path

# --- CONFIG (Must match parse.py) ---
SR = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

def generate_spectrogram_plot(audio_path, output_path):
    try:
        y, sr = librosa.load(audio_path, sr=SR)
        mels = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        mels_db = librosa.power_to_db(mels, ref=np.max)

        plt.figure(figsize=(12, 6))
        librosa.display.specshow(mels_db, sr=sr, hop_length=HOP_LENGTH, x_axis='time', y_axis='mel')
        plt.colorbar(format='%+2.0f dB')
        plt.title(f'Mel-frequency Spectrogram: {Path(audio_path).name}')
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        print(f"Saved spectrogram to {output_path}")

    except Exception as e:
        print(f"Error processing {audio_path}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Generate spectrogram images for long audio files.")
    parser.add_argument("--input_dir", type=str, default="output_long", help="Directory containing .wav files")
    parser.add_argument("--output_dir", type=str, default="output_long/spectrograms", help="Directory to save .png files")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    files = [f for f in os.listdir(args.input_dir) if f.endswith(".wav")]
    print(f"Found {len(files)} wav files in {args.input_dir}")

    for f in files:
        audio_path = os.path.join(args.input_dir, f)
        output_filename = f.replace(".wav", ".png")
        output_path = os.path.join(args.output_dir, output_filename)
        generate_spectrogram_plot(audio_path, output_path)

if __name__ == "__main__":
    main()

