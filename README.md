# Ship Horn Signal Classifier

This repository provides a complete pipeline for generating, training, and deploying a deep learning model to classify ship horn signals based on COLREGs (International Regulations for Preventing Collisions at Sea).

## Project Structure

- **`generate_signals.py`**: Synthetic data generator. Creates `.wav` files and a JSONL manifest with randomized horn timbres, durations, and noise.
- **`parse.py`**: Preprocessing script. Converts `.wav` files into fixed-size log-mel spectrograms (`.npy`) for training.
- **`train_parsed.py`**: Main training script. Trains a CRNN (Convolutional Recurrent Neural Network) on the preprocessed data.
- **`infer.py`**: Inference script. Classifies new audio clips using the trained model.
- **`models/`**: Contains neural network architecture definitions.
- **`data/specs/colreg_map.json`**: Canonical COLREG Rule 34 definitions (timings, patterns).

## Quick Start (Docker)

The easiest way to run the project is using Docker Compose.

### 1. Generate Synthetic Data
Create a dataset of randomized ship horn signals.
```bash
docker compose run --rm sounds generate --count 50 --output output --manifest manifest.jsonl
```

### 2. Preprocess Data
Convert audio files to spectrogram tensors for faster training.
```bash
docker compose run --rm sounds parse --manifest manifest.jsonl
```

### 3. Train the Model
Train the classifier on the preprocessed data.
```bash
docker compose run --rm sounds train_parsed
```
*This will save `best_model.pth` and `class_mapping.json` to your root directory, and generate a `per_class_accuracy.png` chart updating live after each epoch.*

### 4. Run Inference
Classify a specific audio file using your trained model.
```bash
docker compose run --rm sounds python infer.py --audio output/altering_course_port/altering_course_port_0001.wav
```
*Note: The inference script automatically uses `best_model.pth` and `class_mapping.json` from the current directory by default.*

### 5. Run the Demo Container
Build the image (tagged `demo`) and execute the randomized evaluation script entirely inside Docker.
```bash
# Build once, or whenever dependencies change
docker compose build sounds

# Run demo against your working tree (mounts the repo into /workspace)
docker run --rm -v "$(pwd)":/workspace demo
```
Pass any `demo.py` flags after the image name; the entrypoint treats leading option-style arguments as demo flags, so both commands below are valid.
```bash
docker run --rm -v "$(pwd)":/workspace demo --num-files 10 --audio-dir output_long
docker run --rm -v "$(pwd)":/workspace demo demo --num-files 10 --audio-dir output_long
```
Running without a bind mount consumes the `output/` directory baked into the image at build time; rebuild after generating new audio so those clips are available. Use the bind-mount form above if you need immediate access to your current working tree without rebuilding.

## CLI Reference

### Generator (`generate_signals.py`)
```bash
python generate_signals.py [options]
```
- `--count`: Number of examples per class.
- `--output`: Directory to save `.wav` files.
- `--manifest`: Path to save the metadata JSONL file.
- See `python generate_signals.py -h` for advanced synthesis controls (jitter, noise, overlay, etc.).

### Preprocessing (`parse.py`)
```bash
python parse.py --manifest manifest.jsonl --output_dir processed_data
```
- Handles audio loading, resampling (22.05kHz), mel-spectrogram conversion, and padding/truncation to a fixed 20s duration.

### Training (`train_parsed.py`)
```bash
python train_parsed.py
```
- Trains a CRNN model (CNN for features + GRU for sequence modeling).
- Includes validation, early stopping, and per-class accuracy reporting.
- Automatically resumes from `best_model.pth` if it exists.

### Inference (`infer.py`)
```bash
python infer.py --audio path/to/file.wav [--checkpoint best_model.pth] [--mapping class_mapping.json]
```
- Applies the exact same preprocessing (padding/normalization) as the training pipeline to ensure consistent results.
- Outputs top-k class probabilities.

## Dataset & Signals

The signals are defined in `data/specs/colreg_map.json` and cover standard maneuvering signals:
- **Short Blast (S)**: ~1s
- **Long Blast (L)**: ~5s
- **Classes**:
    - `altering_course_starboard` (1 short)
    - `altering_course_port` (2 short)
    - `operating_astern_propulsion` (3 short)
    - `agreement_to_be_overtaken` (long, short, long, short)
    - `danger_or_unclear_intentions` (5+ short)
    - ... and others defined in the specs.

## Architecture

The model (`ShipHornClassifier`) consists of:
1.  **CNN Encoder**: 3-layer Convolutional block to extract frequency-domain features from the spectrogram.
2.  **RNN Decoder**: 2-layer GRU to capture temporal dependencies (sequences of blasts).
3.  **Classification Head**: Fully connected layer to predict the signal class.

## License

[Your License Here]
