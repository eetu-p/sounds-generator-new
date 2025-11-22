#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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
            gap_seconds = cfg.gap_duration * gap_scale
            gap_seconds = apply_relative_rnd(
                gap_seconds, cfg.gap_rnd_min, cfg.gap_rnd_max, rng
            )
            gap_samples = max(1, int(cfg.sample_rate * gap_seconds))
            segments.append(np.zeros(gap_samples, dtype=np.float64))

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
    parser.add_argument("--long-duration", type=float, default=5.5)
    parser.add_argument("--gap-duration", type=float, default=1.0)
    parser.add_argument("--duration-jitter", type=float, default=0.08)
    parser.add_argument(
        "--duration-rnd-min",
        type=float,
        default=-0.5,
        help="Lower bound for multiplicative duration randomness (value > -1).",
    )
    parser.add_argument(
        "--duration-rnd-max",
        type=float,
        default=1.0,
        help="Upper bound for multiplicative duration randomness.",
    )
    parser.add_argument("--frequency-min", type=float, default=160.0)
    parser.add_argument("--frequency-max", type=float, default=210.0)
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
        default=-0.5,
        help="Lower bound for multiplicative gap randomness (value > -1).",
    )
    parser.add_argument(
        "--gap-rnd-max",
        type=float,
        default=1.0,
        help="Upper bound for multiplicative gap randomness.",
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
    )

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
                filename = f"{signal['id']}_{idx + 1:04d}.wav"
                filepath = signal_dir / filename
                sf.write(filepath, audio, cfg.sample_rate)

                if manifest_handle:
                    record = {
                        "file": str(filepath.resolve()),
                        "signal_id": signal["id"],
                        "description": signal["description"],
                        "pattern": spec.pattern,
                        "gap_scale": spec.gap_scale,
                        "category": signal["category"],
                        "rule": signal["rule"],
                        "sequence_seconds": list(spec.sequence_seconds),
                        "sample_rate": cfg.sample_rate,
                        "blasts": metadata,
                    }
                    write_manifest_record(manifest_handle, record)
    finally:
        if manifest_handle:
            manifest_handle.close()


if __name__ == "__main__":
    main()


