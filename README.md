# Ship horn dataset generator

This repository turns the manoeuvring and warning signals from the COLREGs
summary (short/long blasts plus the table you shared) into synthetic sound
clips that you can feed into a model.

It contains:

- `data/specs/colreg_map.json` – canonical COLREG Rule 34 mapping (pattern,
  durations, rule references, permissible gaps).
- `signals.json` – every signal in the briefing (pattern + description).
- `generate_signals.py` – synthesiser/CLI that randomises horn timbre,
  duration, loudness, vibrato and noise for each blast, then writes
  labelled `.wav` files and (optionally) a JSONL manifest.
- `signals/features.py` – feature extraction + augmentation stack that turns
  waveform clips into cached log-mel tensors for model training.

The defaults mirror the timing hints from the slide: short ≈1 s, long
≈5.5 s, 1 s gaps. The danger signal gets a tighter gap to mimic the
“rapid” five-blast call.

## Quick start

```bash
cd /Users/angelincalu/Code/sounds
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_signals.py --count 50 --output output --manifest manifest.jsonl
```

That command produces 50 randomised takes for every signal, stores them
under `output/<signal-id>/<signal-id>_0001.wav`, and logs the per-blast
metadata to `manifest.jsonl`.

## Dockerized pipelines

You can run the entire toolchain through Docker without installing Python on the host:

```bash
docker compose build
# Generate a dataset
docker compose run --rm sounds generate --count 50 --output output --manifest manifest.jsonl
# Train the Lightning model
docker compose run --rm sounds train --manifest manifest.jsonl --batch-size 32 --max-epochs 50 --output-dir runs/exp01
# Produce the analysis plots
docker compose run --rm sounds visualize --manifest manifest.jsonl --metrics runs/exp01/lightning_logs/version_1/metrics.csv --output-dir runs/visualizations
```

The compose file keeps `output/`, `runs/`, and cached features mounted on the host so you can inspect
results between runs. Drop into an interactive shell via `docker compose run --rm sounds bash` if you
need to chain multiple commands manually.

## CLI reference

```
python generate_signals.py [options]
```

Key options:

- `--signal altering_course_port --signal turn...` → limit generation to
  specific IDs (defaults to all signals defined in `signals.json`).
- `--count 200` → number of variations per selected signal.
- `--output ./dataset` → root folder for `.wav` files.
- `--manifest ./dataset/manifest.jsonl` → write one JSON record per clip
  (path, pattern, actual durations, carrier frequencies, vibrato, etc.).
- `--spec-map data/specs/colreg_map.json` → change or verify the canonical
  COLREG reference used for validation.
- `--seed 1234` → make the run deterministic.
- `--short-duration / --long-duration / --gap-duration` → override the
  baseline timing in seconds.
- `--duration-jitter` (fraction), `--frequency-min/max`, `--amplitude-jitter`,
  `--noise-std`, `--attack-time`, `--decay-factor`, `--vibrato-*` options let
  you stretch the synthesiser’s behaviour to taste.
- `--duration-rnd-min/max` and `--gap-rnd-min/max` → per-blast/gap uniform
  multipliers added on top of the COLREG timings (defaults -0.5/+1 → 0.5×–2×).
- `--overlay-probability`, `--overlay-max-signals`, `--overlay-gain-min/max`
  → sprinkle additional vessels into a clip with controllable gain.
- `--ambient-dir`, `--ambient-min/max-gain`, `--ambient-bed-std/ambient-bed-alpha` →
  mix real ambience (looped from WAVs) and/or synthetic low‑frequency beds.
- `--split-train/val/test`, `--split-seed`, `--fleet-size`/`--vessel-id`,
  `--vessel-prefix` → deterministic vessel IDs and dataset splits baked into
  the manifest.

Run `python generate_signals.py -h` to see every flag.

## Extending or tweaking the patterns

`signals.json` remains a convenient subset/alias list, but the source of truth
is `data/specs/colreg_map.json`. Each entry in `signals.json` accepts:

- `id` – file/manifest prefix.
- `description` – human-readable label (propagated into the manifest).
- `pattern` – combination of `S` (short ≈1 s) and `L` (long ≈5.5 s).
- `gap_scale` (legacy) – preserved for backward compatibility, but spacing is
  now taken from the spec map (edit `colreg_map.json` to change it).

Update the spec map if you need alternative timings or pattern approvals; the
generator validates every manifest row against it before writing datasets, then
applies the configurable RND scaling so no two clips share identical spacing.

## Dataset splits & manifest schema

Each manifest record now captures everything needed for downstream training:

- `split` – deterministic (train/val/test) assignment driven by `--split-*`
  ratios and `--split-seed`.
- `vessel_id` – reproducible fleet member (either user-supplied via repeated
  `--vessel-id` flags or auto-generated from `--fleet-size`/`--vessel-prefix`).
- `tokens`, `pattern`, `sequence_seconds`, `gap_scale` – direct tie-back to the
  COLREG spec entry.
- `augmentation` – snapshot of every synthesis/overlay/ambient knob plus
  ranges for reproducibility.
- `overlays` – zero or more background horns with their own metadata,
  placement offsets, and gain.
- `ambient` – list describing any file-based bed that was mixed plus any
  synthetic noise bed that was injected.
- `clip_duration`, `sample_rate`, `blasts` – exact waveform length and the
  per-blast parameters that hit the synthesiser.

## Feature extraction & augmentation

- `signals/features.py` exposes `FeatureExtractor`, `FeatureConfig`, and
  `AugmentationConfig`. Audio is loaded through `soundfile`, resampled with
  `librosa`, converted to log-mel tensors, and optionally cached under
  `data/cache/features`.
- Augmentations (time shift, SpecAugment, random EQ, synthetic reverb, ambient
  beds, multi-source overlays, Gaussian noise) are toggled by the flags inside
  `AugmentationConfig`. The cache auto-disables when any stochastic block is
  active to prevent stale tensors.
- Overlay/ambient pools are simple path lists; the extractor will randomly pick
  clips, resample them, trim/pad to the target length, and mix them at the
  configured gain range.

Example:

```python
from pathlib import Path
from signals.features import FeatureConfig, AugmentationConfig, FeatureExtractor

feature_cfg = FeatureConfig()
aug_cfg = AugmentationConfig(
    enable_time_shift=True,
    enable_specaugment=True,
    enable_overlays=True,
    overlay_paths=("output/danger_or_unclear_intentions/danger_or_unclear_intentions_0001.wav",),
)
extractor = FeatureExtractor(feature_cfg, aug_cfg)
result = extractor.extract_from_file(Path("output/altering_course_starboard/altering_course_starboard_0001.wav"))
print(result.features.shape, result.applied_augmentations)
```

## Training the classifier

- `train.py` wires the manifest, feature extractor, Lightning `SignalDataModule`,
  and `SignalClassifier` dual-head model (class logits + CTC sequence decoder).
- The default configuration reads `manifest.jsonl`, enables the stronger
  augmentations only on the training split, and logs runs under `./runs`.
- Example:

```bash
python train.py \
  --manifest manifest.jsonl \
  --batch-size 24 \
  --max-epochs 40 \
  --learning-rate 3e-4 \
  --test-after-fit
```

Adjust `--precision` or `--devices` via Lightning environment variables if you
have multiple GPUs.

## Output structure & metadata

- Hierarchical folder (`output/<signal-id>/file.wav`) keeps classes separate.
- Audio is mono, 32‑bit float by default, peak-normalised to the requested
  level (0.95).
- `manifest.jsonl` (optional) is newline-delimited JSON. Each record now includes:
  - `file`, `signal_id`, `label` (description), `pattern`, and tokenized `tokens`.
  - Rule metadata (`category`, `rule`, `sequence_seconds`) and the true blast
    parameter list (`blasts`).
  - `clip_duration`, `vessel_id`, and `split` so downstream jobs can bucket
    clips without recomputing.
  - `augmentation` payload describing the generator settings for that run.
  - `overlays` array with any extra vessels mixed into the clip (id, rule,
    start time, per-blast params).
  - `ambient` entries describing any file or synthetic beds that were mixed under the horn.

## Ideas for further augmentation

- Mix in real-world background beds (wind, sea, harbour) by adding
  pre-recorded loops after generation.
- Apply EQ, convolution reverb, or doppler-ish pitch sweeps in a DAW or
  downstream script, using the manifest to keep provenance.
- Export spectrograms (`librosa`, `torchvision`) if the target model prefers
  images over waveforms.

Feel free to adjust the synthesiser (e.g. add harmonics, envelopes,
filtering) – the CLI surfaces the most important levers, and the code is
small enough to tune quickly.


