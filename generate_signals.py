#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from colreg_specs import (
    SpecBundle,
    SpecValidationError,
    assert_instance_matches_spec,
    load_spec_bundle,
    validate_catalog,
)


@dataclass
class SynthSettings:
    sample_rate: int = 44_100
    short_duration: float = 1.0
    long_duration: float = 5.5
    gap_duration: float = 1.0
    duration_jitter: float = 0.08
    frequency_min: float = 160.0
    frequency_max: float = 210.0
    amplitude_jitter: float = 0.12
    vibrato_rate_min: float = 3.0
    vibrato_rate_max: float = 6.5
    vibrato_depth_min: float = 0.01
    vibrato_depth_max: float = 0.03
    attack_time: float = 0.18
    decay_factor: float = 0.78
    noise_std: float = 0.004
    target_peak: float = 0.95
    duration_rnd_min: float = -0.5
    duration_rnd_max: float = 1.0
    gap_rnd_min: float = -0.5
    gap_rnd_max: float = 1.0
    ambient_bed_std: float = 0.0
    ambient_lowpass_alpha: float = 0.25


@dataclass
class OverlaySettings:
    probability: float = 0.0
    max_overlays: int = 0
    gain_min: float = 0.2
    gain_max: float = 0.7


@dataclass
class DatasetSettings:
    vessel_ids: tuple[str, ...]
    split_thresholds: tuple[tuple[str, float], ...]
    split_seed: str


@dataclass(frozen=True)
class AmbientClip:
    path: pathlib.Path
    audio: np.ndarray


def load_signals(path: pathlib.Path, spec_bundle: SpecBundle) -> list[dict]:
    raw = json.loads(path.read_text())
    validate_catalog(raw, spec_bundle)

    signals: list[dict] = []
    for entry in raw:
        spec = spec_bundle.signals[entry["id"]]
        signals.append(
            {
                "id": spec.id,
                "pattern": spec.pattern,
                "description": entry.get("description", spec.description),
                "gap_scale": spec.gap_scale,
                "category": spec.category,
                "rule": spec.rule,
                "spec": spec,
            }
        )

    return signals


def resample_audio_mono(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    duration = audio.shape[0] / orig_sr
    target_len = max(1, int(round(duration * target_sr)))
    orig_times = np.linspace(0, duration, audio.shape[0], endpoint=False)
    target_times = np.linspace(0, duration, target_len, endpoint=False)
    resampled = np.interp(target_times, orig_times, audio)
    return resampled.astype(np.float32)


def load_ambient_clips(directory: pathlib.Path, sample_rate: int) -> list[AmbientClip]:
    if not directory.exists():
        raise SpecValidationError(f"Ambient directory does not exist: {directory}")

    clips: list[AmbientClip] = []
    for path in sorted(directory.rglob("*.wav")):
        data, sr = sf.read(path, dtype="float32")
        mono = resample_audio_mono(np.asarray(data), sr, sample_rate)
        peak = np.max(np.abs(mono))
        if peak > 0:
            mono = mono / peak
        clips.append(AmbientClip(path=path.resolve(), audio=mono))

    if not clips:
        raise SpecValidationError(f"No ambient .wav files found under {directory}")

    return clips


def sample_ambient_snippet(
    pool: list[AmbientClip], length: int, rng: np.random.Generator
) -> tuple[np.ndarray, AmbientClip, int]:
    clip = pool[int(rng.integers(0, len(pool)))]
    audio = clip.audio
    if audio.shape[0] < length:
        repeats = math.ceil(length / audio.shape[0])
        audio = np.tile(audio, repeats)
    start_max = max(0, audio.shape[0] - length)
    start = int(rng.integers(0, start_max + 1)) if start_max > 0 else 0
    snippet = audio[start : start + length].copy()
    return snippet, clip, start


def apply_fractional_jitter(value: float, fraction: float, rng: np.random.Generator) -> float:
    if fraction <= 0:
        return value
    spread = value * fraction
    return max(0.05, rng.normal(loc=value, scale=spread / 2))


def apply_relative_rnd(
    value: float, low: float, high: float, rng: np.random.Generator
) -> float:
    if value <= 0 or (low == 0 and high == 0):
        return value
    low, high = sorted((low, high))
    scale = 1.0 + rng.uniform(low, high)
    scale = max(0.05, scale)
    return value * scale


def generate_ambient_bed(samples: int, cfg: SynthSettings, rng: np.random.Generator):
    if cfg.ambient_bed_std <= 0 or samples <= 0:
        return None
    bed = rng.normal(0.0, cfg.ambient_bed_std, samples)
    alpha = max(0.0, min(1.0, cfg.ambient_lowpass_alpha))
    if alpha == 0.0:
        return bed
    filtered = np.empty_like(bed)
    prev = 0.0
    for idx, sample in enumerate(bed):
        prev = alpha * sample + (1.0 - alpha) * prev
        filtered[idx] = prev
    return filtered


def deterministic_hash_float(key: str, seed: str) -> float:
    blob = f"{seed}:{key}".encode("utf-8")
    digest = hashlib.sha1(blob).digest()
    return int.from_bytes(digest[:8], byteorder="big") / (2**64 - 1)


def assign_split_from_cfg(key: str, dataset_cfg: DatasetSettings) -> str:
    value = deterministic_hash_float(key, dataset_cfg.split_seed)
    for split_name, threshold in dataset_cfg.split_thresholds:
        if value < threshold:
            return split_name
    return dataset_cfg.split_thresholds[-1][0]


def assign_vessel(key: str, dataset_cfg: DatasetSettings) -> str:
    choices = dataset_cfg.vessel_ids
    idx = int(deterministic_hash_float(key, dataset_cfg.split_seed) * len(choices))
    return choices[idx % len(choices)]


def build_split_thresholds(train: float, val: float, test: float) -> tuple[tuple[str, float], ...]:
    ratios = [
        ("train", train),
        ("val", val),
        ("test", test),
    ]
    positive = [(name, max(0.0, ratio)) for name, ratio in ratios if ratio > 0]
    total = sum(ratio for _, ratio in positive)
    if total <= 0:
        raise SystemExit("At least one dataset split must have a positive ratio.")
    thresholds: list[tuple[str, float]] = []
    cumulative = 0.0
    for name, ratio in positive:
        cumulative += ratio / total
        thresholds.append((name, min(1.0, cumulative)))
    thresholds[-1] = (thresholds[-1][0], 1.0)
    return tuple(thresholds)


def synthesize_blast(
    *,
    duration: float,
    frequency: float,
    amplitude: float,
    vibrato_rate: float,
    vibrato_depth: float,
    cfg: SynthSettings,
) -> np.ndarray:
    samples = max(1, int(duration * cfg.sample_rate))
    t = np.linspace(0, duration, samples, endpoint=False)

    fundamental = np.sin(2 * np.pi * frequency * t)
    harmonic_2 = 0.55 * np.sin(2 * np.pi * frequency * 2.01 * t)
    harmonic_3 = 0.28 * np.sin(2 * np.pi * frequency * 2.98 * t)
    waveform = fundamental + harmonic_2 + harmonic_3

    vibrato = 1.0 + vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)

    attack = np.minimum(t / max(cfg.attack_time, 1e-4), 1.0)
    decay = np.exp(-t / max(duration * cfg.decay_factor, 1e-3))
    envelope = attack * decay

    return amplitude * waveform * vibrato * envelope


def synthesize_pattern(
    pattern: str,
    *,
    cfg: SynthSettings,
    rng: np.random.Generator,
    gap_scale: float,
) -> tuple[np.ndarray, list[dict]]:
    segments: list[np.ndarray] = []
    metadata: list[dict] = []

    for idx, symbol in enumerate(pattern):
        if symbol == "_":
            # Handle "longer pause" (3-6 seconds)
            pause_duration = rng.uniform(3.0, 6.0)
            pause_samples = max(1, int(cfg.sample_rate * pause_duration))
            segments.append(np.zeros(pause_samples, dtype=np.float64))
            # Pause does not generate a blast metadata entry
            continue

        base_duration = cfg.short_duration if symbol == "S" else cfg.long_duration
        duration = apply_fractional_jitter(base_duration, cfg.duration_jitter, rng)
        duration = apply_relative_rnd(
            duration, cfg.duration_rnd_min, cfg.duration_rnd_max, rng
        )
        frequency = rng.uniform(cfg.frequency_min, cfg.frequency_max)
        amplitude = max(0.2, 1.0 + rng.normal(0, cfg.amplitude_jitter))
        vibrato_rate = rng.uniform(cfg.vibrato_rate_min, cfg.vibrato_rate_max)
        vibrato_depth = rng.uniform(cfg.vibrato_depth_min, cfg.vibrato_depth_max)

        blast = synthesize_blast(
            duration=duration,
            frequency=frequency,
            amplitude=amplitude,
            vibrato_rate=vibrato_rate,
            vibrato_depth=vibrato_depth,
            cfg=cfg,
        )
        segments.append(blast)
        metadata.append(
            {
                "symbol": symbol,
                "duration": duration,
                "frequency": frequency,
                "amplitude": amplitude,
                "vibrato_rate": vibrato_rate,
                "vibrato_depth": vibrato_depth,
            }
        )

        if idx != len(pattern) - 1:
            # Only add standard gap if next symbol is NOT "_"
            # (because "_" serves as a gap/pause itself)
            next_symbol = pattern[idx + 1]
            if next_symbol != "_":
                gap_seconds = cfg.gap_duration * gap_scale
                gap_seconds = apply_relative_rnd(
                    gap_seconds, cfg.gap_rnd_min, cfg.gap_rnd_max, rng
                )
                gap_samples = max(1, int(cfg.sample_rate * gap_seconds))
                segments.append(np.zeros(gap_samples, dtype=np.float64))

    if not segments:
        return np.zeros(0, dtype=np.float32), metadata

    audio = np.concatenate(segments)
    if cfg.noise_std > 0:
        audio = audio + rng.normal(0.0, cfg.noise_std, size=audio.shape)

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = (cfg.target_peak / peak) * audio

    return audio.astype(np.float32), metadata


def ensure_dir(path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_manifest_record(handle, record: dict) -> None:
    handle.write(json.dumps(record))
    handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate vessel sound signal datasets.")
    parser.add_argument(
        "--signals-file",
        type=pathlib.Path,
        default=pathlib.Path("signals.json"),
        help="Path to the JSON file describing signal patterns.",
    )
    parser.add_argument(
        "--spec-map",
        type=pathlib.Path,
        default=pathlib.Path("data/specs/colreg_map.json"),
        help="Path to the canonical COLREG spec map used for validation.",
    )
    parser.add_argument(
        "--signal",
        dest="signals",
        action="append",
        help="Limit generation to specific signal ids (repeatable). Defaults to all.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=25,
        help="Number of randomized variations per signal.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("output"),
        help="Directory for generated wav files.",
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        help="Optional JSONL manifest to log metadata for every clip.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for the random generator (useful for reproducibility).",
    )
    parser.add_argument("--sample-rate", type=int, default=44_100)
    parser.add_argument("--short-duration", type=float, default=1.0)
    parser.add_argument("--long-duration", type=float, default=4.0)
    parser.add_argument("--gap-duration", type=float, default=1.0)
    parser.add_argument("--duration-jitter", type=float, default=0.05)
    parser.add_argument(
        "--duration-rnd-min",
        type=float,
        default=-0.2,
        help="Lower bound for multiplicative duration randomness (value > -1).",
    )
    parser.add_argument(
        "--duration-rnd-max",
        type=float,
        default=0.2,
        help="Upper bound for multiplicative duration randomness.",
    )
    parser.add_argument("--frequency-min", type=float, default=70.0)
    parser.add_argument("--frequency-max", type=float, default=900.0)
    parser.add_argument("--amplitude-jitter", type=float, default=0.12)
    parser.add_argument("--noise-std", type=float, default=0.004)
    parser.add_argument("--target-peak", type=float, default=0.95)
    parser.add_argument("--attack-time", type=float, default=0.18)
    parser.add_argument("--decay-factor", type=float, default=0.78)
    parser.add_argument("--vibrato-rate-min", type=float, default=3.0)
    parser.add_argument("--vibrato-rate-max", type=float, default=6.5)
    parser.add_argument("--vibrato-depth-min", type=float, default=0.01)
    parser.add_argument("--vibrato-depth-max", type=float, default=0.03)
    parser.add_argument(
        "--gap-rnd-min",
        type=float,
        default=-0.2,
        help="Lower bound for multiplicative gap randomness (value > -1).",
    )
    parser.add_argument(
        "--gap-rnd-max",
        type=float,
        default=0.2,
        help="Upper bound for multiplicative gap randomness.",
    )
    parser.add_argument(
        "--overlay-probability",
        type=float,
        default=0.0,
        help="Chance (0-1) of layering extra vessel signals into a clip.",
    )
    parser.add_argument(
        "--overlay-max-signals",
        type=int,
        default=0,
        help="Maximum number of additional vessels to mix when overlaying.",
    )
    parser.add_argument(
        "--overlay-gain-min",
        type=float,
        default=0.15,
        help="Minimum gain multiplier applied to overlay horns.",
    )
    parser.add_argument(
        "--overlay-gain-max",
        type=float,
        default=0.55,
        help="Maximum gain multiplier applied to overlay horns.",
    )
    parser.add_argument(
        "--ambient-dir",
        type=pathlib.Path,
        help="Optional directory of ambient .wav beds to mix under each clip.",
    )
    parser.add_argument(
        "--ambient-min-gain",
        type=float,
        default=0.02,
        help="Minimum gain multiplier applied to ambient beds.",
    )
    parser.add_argument(
        "--ambient-max-gain",
        type=float,
        default=0.1,
        help="Maximum gain multiplier applied to ambient beds.",
    )
    parser.add_argument(
        "--ambient-bed-std",
        type=float,
        default=0.0,
        help="STD for synthetic ambient beds when no files are provided.",
    )
    parser.add_argument(
        "--ambient-bed-alpha",
        type=float,
        default=0.25,
        help="Low-pass alpha (0-1) for smoothing synthetic ambient beds.",
    )
    parser.add_argument(
        "--fleet-size",
        type=int,
        default=8,
        help="Number of synthetic vessel IDs to sample from.",
    )
    parser.add_argument(
        "--vessel-id",
        dest="vessel_ids",
        action="append",
        help="Explicit vessel identifier (repeat to add more).",
    )
    parser.add_argument(
        "--vessel-prefix",
        type=str,
        default="vessel",
        help="Prefix used when generating vessel identifiers.",
    )
    parser.add_argument(
        "--split-train",
        type=float,
        default=0.8,
        help="Train split ratio (used for deterministic hashing).",
    )
    parser.add_argument(
        "--split-val",
        type=float,
        default=0.1,
        help="Validation split ratio.",
    )
    parser.add_argument(
        "--split-test",
        type=float,
        default=0.1,
        help="Test split ratio.",
    )
    parser.add_argument(
        "--split-seed",
        type=str,
        default="colreg-dataset",
        help="Seed phrase used for deterministic split/vessel assignment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        spec_bundle = load_spec_bundle(args.spec_map)
    except SpecValidationError as exc:
        raise SystemExit(f"Failed to load spec map: {exc}") from exc

    try:
        signals = load_signals(args.signals_file, spec_bundle)
    except SpecValidationError as exc:
        raise SystemExit(f"Signal definition error: {exc}") from exc
    if not signals:
        raise SystemExit(f"No signals defined in {args.signals_file}")

    if args.signals:
        allowed = {sid.lower() for sid in args.signals}
        signals = [sig for sig in signals if sig["id"].lower() in allowed]
        if not signals:
            raise SystemExit("Signal filter excluded every entry.")

    duration_rnd_min, duration_rnd_max = sorted(
        (args.duration_rnd_min, args.duration_rnd_max)
    )
    gap_rnd_min, gap_rnd_max = sorted((args.gap_rnd_min, args.gap_rnd_max))
    if duration_rnd_min <= -1.0:
        raise SystemExit("Duration randomness lower bound must be greater than -1.")
    if gap_rnd_min <= -1.0:
        raise SystemExit("Gap randomness lower bound must be greater than -1.")
    if not 0.0 <= args.overlay_probability <= 1.0:
        raise SystemExit("Overlay probability must lie within [0, 1].")
    if args.overlay_max_signals < 0:
        raise SystemExit("Overlay max signals must be non-negative.")
    if args.overlay_gain_min < 0 or args.overlay_gain_max < 0:
        raise SystemExit("Overlay gain range must be non-negative.")
    if args.overlay_gain_min > args.overlay_gain_max:
        raise SystemExit("Overlay min gain cannot exceed max gain.")
    if args.fleet_size <= 0 and not args.vessel_ids:
        raise SystemExit("Fleet size must be positive when no explicit vessel ids are given.")
    if args.ambient_min_gain < 0 or args.ambient_max_gain < 0:
        raise SystemExit("Ambient gains must be non-negative.")
    if args.ambient_min_gain > args.ambient_max_gain:
        raise SystemExit("Ambient min gain cannot exceed max gain.")
    if args.ambient_bed_std < 0:
        raise SystemExit("Ambient bed STD must be non-negative.")
    if not 0.0 <= args.ambient_bed_alpha <= 1.0:
        raise SystemExit("Ambient bed alpha must lie within [0, 1].")
    split_ratios = (args.split_train, args.split_val, args.split_test)
    if any(r < 0 for r in split_ratios):
        raise SystemExit("Split ratios must be non-negative.")
    vessel_ids: tuple[str, ...]
    if args.vessel_ids:
        deduped = list(dict.fromkeys(args.vessel_ids))
        if not deduped:
            raise SystemExit("At least one vessel id must remain after de-duplication.")
        vessel_ids = tuple(deduped)
    else:
        vessel_ids = tuple(
            f"{args.vessel_prefix}_{idx + 1:04d}" for idx in range(args.fleet_size)
        )

    split_thresholds = build_split_thresholds(*split_ratios)
    dataset_cfg = DatasetSettings(
        vessel_ids=vessel_ids,
        split_thresholds=split_thresholds,
        split_seed=args.split_seed,
    )

    overlay_cfg = OverlaySettings(
        probability=args.overlay_probability,
        max_overlays=args.overlay_max_signals,
        gain_min=args.overlay_gain_min,
        gain_max=args.overlay_gain_max,
    )

    cfg = SynthSettings(
        sample_rate=args.sample_rate,
        short_duration=args.short_duration,
        long_duration=args.long_duration,
        gap_duration=args.gap_duration,
        duration_jitter=args.duration_jitter,
        frequency_min=args.frequency_min,
        frequency_max=args.frequency_max,
        amplitude_jitter=args.amplitude_jitter,
        noise_std=args.noise_std,
        target_peak=args.target_peak,
        attack_time=args.attack_time,
        decay_factor=args.decay_factor,
        vibrato_rate_min=args.vibrato_rate_min,
        vibrato_rate_max=args.vibrato_rate_max,
        vibrato_depth_min=args.vibrato_depth_min,
        vibrato_depth_max=args.vibrato_depth_max,
        duration_rnd_min=duration_rnd_min,
        duration_rnd_max=duration_rnd_max,
        gap_rnd_min=gap_rnd_min,
        gap_rnd_max=gap_rnd_max,
        ambient_bed_std=args.ambient_bed_std,
        ambient_lowpass_alpha=args.ambient_bed_alpha,
    )

    ambient_pool: list[AmbientClip] | None = None
    if args.ambient_dir:
        try:
            ambient_pool = load_ambient_clips(args.ambient_dir, args.sample_rate)
        except SpecValidationError as exc:
            raise SystemExit(f"Ambient loading error: {exc}") from exc

    spec_catalog = list(spec_bundle.signals.values())
    overlay_enabled = overlay_cfg.probability > 0 and overlay_cfg.max_overlays > 0
    ambient_file_enabled = (
        ambient_pool is not None and args.ambient_max_gain > 0 and len(ambient_pool) > 0
    )
    ambient_synth_enabled = cfg.ambient_bed_std > 0

    augmentation_info = {
        "duration_jitter": cfg.duration_jitter,
        "duration_rnd_range": [cfg.duration_rnd_min, cfg.duration_rnd_max],
        "gap_rnd_range": [cfg.gap_rnd_min, cfg.gap_rnd_max],
        "frequency_range": [cfg.frequency_min, cfg.frequency_max],
        "amplitude_jitter": cfg.amplitude_jitter,
        "noise_std": cfg.noise_std,
        "vibrato_rate_range": [cfg.vibrato_rate_min, cfg.vibrato_rate_max],
        "vibrato_depth_range": [cfg.vibrato_depth_min, cfg.vibrato_depth_max],
        "overlay_probability": overlay_cfg.probability,
        "overlay_max_signals": overlay_cfg.max_overlays,
        "overlay_gain_range": [overlay_cfg.gain_min, overlay_cfg.gain_max],
        "ambient_dir": str(args.ambient_dir.resolve()) if args.ambient_dir else None,
        "ambient_gain_range": [args.ambient_min_gain, args.ambient_max_gain],
        "ambient_bed_std": cfg.ambient_bed_std,
        "ambient_bed_alpha": cfg.ambient_lowpass_alpha,
        "fleet_size": len(dataset_cfg.vessel_ids),
    }

    rng = np.random.default_rng(args.seed)

    ensure_dir(args.output)
    manifest_handle = args.manifest.open("w") if args.manifest else None

    try:
        for signal in signals:
            spec = signal["spec"]
            signal_dir = args.output / signal["id"]
            ensure_dir(signal_dir)

            for idx in range(args.count):
                audio, metadata = synthesize_pattern(
                    spec.pattern,
                    cfg=cfg,
                    rng=rng,
                    gap_scale=spec.gap_scale,
                )
                assert_instance_matches_spec(metadata, spec)
                overlays_meta: list[dict] = []
                if overlay_enabled and rng.random() < overlay_cfg.probability:
                    overlay_count = int(rng.integers(1, overlay_cfg.max_overlays + 1))
                    for _ in range(overlay_count):
                        overlay_spec = spec_catalog[int(rng.integers(0, len(spec_catalog)))]
                        overlay_audio, overlay_blasts = synthesize_pattern(
                            overlay_spec.pattern,
                            cfg=cfg,
                            rng=rng,
                            gap_scale=overlay_spec.gap_scale,
                        )
                        assert_instance_matches_spec(overlay_blasts, overlay_spec)
                        start_sample = int(rng.integers(0, max(1, audio.shape[0])))
                        end_sample = start_sample + overlay_audio.shape[0]
                        if end_sample > audio.shape[0]:
                            audio = np.pad(audio, (0, end_sample - audio.shape[0]))
                        gain = (
                            rng.uniform(overlay_cfg.gain_min, overlay_cfg.gain_max)
                            if overlay_cfg.gain_max > 0
                            else 1.0
                        )
                        audio[start_sample:end_sample] += overlay_audio * gain
                        overlays_meta.append(
                            {
                                "signal_id": overlay_spec.id,
                                "pattern": overlay_spec.pattern,
                                "category": overlay_spec.category,
                                "rule": overlay_spec.rule,
                                "start_seconds": start_sample / cfg.sample_rate,
                                "gain": gain,
                                "blasts": overlay_blasts,
                            }
                        )

                ambient_events: list[dict] = []
                if ambient_file_enabled:
                    snippet, ambient_clip, ambient_start = sample_ambient_snippet(
                        ambient_pool, audio.shape[0], rng  # type: ignore[arg-type]
                    )
                    gain = rng.uniform(args.ambient_min_gain, args.ambient_max_gain)
                    audio = audio + snippet * gain
                    ambient_events.append(
                        {
                            "type": "file",
                            "file": str(ambient_clip.path),
                            "gain": gain,
                            "start_seconds": ambient_start / cfg.sample_rate,
                        }
                    )
                if ambient_synth_enabled:
                    bed = generate_ambient_bed(audio.shape[0], cfg, rng)
                    if bed is not None:
                        audio = audio + bed
                        ambient_events.append(
                            {
                                "type": "synthetic",
                                "std": cfg.ambient_bed_std,
                                "alpha": cfg.ambient_lowpass_alpha,
                            }
                        )

                peak = np.max(np.abs(audio))
                if peak > 0:
                    audio = (cfg.target_peak / peak) * audio

                filename = f"{signal['id']}_{idx + 1:04d}.wav"
                filepath = signal_dir / filename
                sf.write(filepath, audio, cfg.sample_rate)

                if manifest_handle:
                    clip_key = f"{signal['id']}::{idx + 1:04d}"
                    vessel_id = assign_vessel(clip_key, dataset_cfg)
                    split = assign_split_from_cfg(vessel_id, dataset_cfg)
                    clip_duration = audio.shape[0] / cfg.sample_rate
                    record = {
                        "file": str(filepath.resolve()),
                        "signal_id": signal["id"],
                        "description": signal["description"],
                        "label": signal["description"],
                        "pattern": spec.pattern,
                        "tokens": list(spec.pattern),
                        "gap_scale": spec.gap_scale,
                        "category": signal["category"],
                        "rule": signal["rule"],
                        "sequence_seconds": list(spec.sequence_seconds),
                        "clip_duration": clip_duration,
                        "vessel_id": vessel_id,
                        "split": split,
                        "augmentation": augmentation_info,
                        "overlays": overlays_meta,
                        "ambient": ambient_events or None,
                        "sample_rate": cfg.sample_rate,
                        "blasts": metadata,
                    }
                    write_manifest_record(manifest_handle, record)
    finally:
        if manifest_handle:
            manifest_handle.close()


if __name__ == "__main__":
    main()


