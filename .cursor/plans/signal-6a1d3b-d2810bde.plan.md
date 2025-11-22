<!-- d2810bde-e303-4d83-ad04-8bfd44dca74c f3571d04-5778-46d9-8976-383ce79f03d7 -->
# Kongsberg Signals Plan

## 1. Spec Alignment & Validation

- Encode the whistle/flash table from `Kongsberg Specs.pdf` into a canonical label map (durations in seconds, S/L token strings) stored in `data/specs/colreg_map.json`.
- Implement validators in `generate_signals.py` that assert every clip or manifest row matches one of the approved patterns before it is added to the dataset.

## 2. Dataset Generation & Manifests

- Extend `generate_signals.py` (or `data/generation/`) to synthesize WAV clips for every COLREG/Kongsberg class with configurable durations, intervals, ambient noise beds, and multi-vessel overlays.
- Emit a JSONL/CSV manifest (`data/manifests/signals.jsonl`) capturing clip path, label, S/L token string, vessel id, augmentation parameters, and split field (train/val/test) derived via deterministic seeding.

## 3. Feature Extraction & Augmentation

- Build a preprocessing module (e.g., `signals/features.py`) that loads audio via `torchaudio`/`librosa`, resamples to 22.05 kHz, and computes log-mel spectrograms plus delta features with caching support.
- Add augmentation blocks (time-shift, SpecAugment, random EQ/convolution reverb, ambient noise mixing, multi-source overlays) toggled by config flags for experimentation.

## 4. Modeling & Training Strategy

- Implement a PyTorch Lightning model (`models/signal_classifier.py`) using a CNN backbone (EfficientNet/ConvNeXt) that feeds two heads: (a) multi-class/multi-label classifier for the mandated labels, (b) auxiliary sequence decoder (CTC/transformer) that predicts the S/L token sequence.
- Train using AdamW + mixed precision, curriculum that starts on single-vessel clean data then fine-tunes on noisy/mixed scenes, and log metrics (accuracy, macro-F1, sequence edit distance) to TensorBoard/W&B.

## 5. Dockerized Pipelines

- Author a Dockerfile that installs audio deps (libsndfile) and project requirements, plus entrypoints `train.sh` and `infer.sh`.
- Ensure `docker run train` can optionally regenerate data, run preprocessing, and train with mounted `/data`; `docker run infer -v $(pwd)/input.wav:/input.wav` loads checkpoints and outputs class probabilities + decoded sequence.

## 6. Deliverables & Documentation

- Update `README.md` and create a PDF one-pager summarizing dataset strategy, compliance notes, training results, and inference instructions (include COLREG references).
- Package sample audio files, trained weights, manifests, and provide demo guidance (script + commands) alongside Make targets (`make train`, `make infer`).

### To-dos

- [ ] Encode COLREG map + validators
- [ ] Generate WAVs + manifests w/ splits
- [ ] Implement spectrogram + augmentation
- [ ] Build/train dual-head Lightning model
- [ ] Ship Docker cmds + docs