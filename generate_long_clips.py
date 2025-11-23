#!/usr/bin/env python3
import argparse
import pathlib
import numpy as np
import soundfile as sf
from generate_signals import (
    SynthSettings,
    synthesize_pattern,
    load_signals,
    ensure_dir,
)
from colreg_specs import (
    load_spec_bundle,
    SpecValidationError,
)

def main():
    parser = argparse.ArgumentParser(description="Generate long audio clips for each signal.")
    parser.add_argument("--signals-file", type=pathlib.Path, default=pathlib.Path("signals.json"))
    parser.add_argument("--spec-map", type=pathlib.Path, default=pathlib.Path("data/specs/colreg_map.json"))
    parser.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("output_long"))
    parser.add_argument("--duration", type=float, default=32.0, help="Total duration of the clip in seconds.")
    parser.add_argument("--seed", type=int, help="Random seed.")
    args = parser.parse_args()

    # Load specs and signals
    try:
        spec_bundle = load_spec_bundle(args.spec_map)
        signals = load_signals(args.signals_file, spec_bundle)
    except Exception as e:
        print(f"Error loading signals: {e}")
        return

    # Settings from the "good" configuration
    cfg = SynthSettings(
        sample_rate=22050, # Matching the training SR usually helps, but generate_signals defaults to 44100. Let's use 22050.
        short_duration=1.0,
        long_duration=4.0, # Updated conservative duration
        gap_duration=1.0,
        duration_jitter=0.05,
        frequency_min=70.0,
        frequency_max=900.0,
        amplitude_jitter=0.12,
        noise_std=0.0001, # Low noise
        target_peak=0.95,
        attack_time=0.18,
        decay_factor=0.78,
        vibrato_rate_min=3.0,
        vibrato_rate_max=6.5,
        vibrato_depth_min=0.01,
        vibrato_depth_max=0.03,
        duration_rnd_min=-0.2,
        duration_rnd_max=0.2,
        gap_rnd_min=-0.2,
        gap_rnd_max=0.2,
    )

    rng = np.random.default_rng(args.seed)
    ensure_dir(args.output_dir)

    print(f"Generating {len(signals)} clips of {args.duration}s each...")

    for signal in signals:
        signal_id = signal["id"]
        spec = signal["spec"]
        
        # 1. Synthesize the signal
        audio_signal, _ = synthesize_pattern(
            spec.pattern,
            cfg=cfg,
            rng=rng,
            gap_scale=spec.gap_scale
        )

        signal_len = len(audio_signal)
        target_len = int(args.duration * cfg.sample_rate)

        if signal_len > target_len:
            print(f"Warning: Signal {signal_id} is longer than target duration ({signal_len/cfg.sample_rate:.2f}s > {args.duration}s). Truncating.")
            final_audio = audio_signal[:target_len]
        else:
            # 2. Pad randomly
            padding_needed = target_len - signal_len
            offset = rng.integers(0, padding_needed + 1)
            
            # Create silence buffer (or low noise if desired, but padding usually implies silence/ambient)
            # Since we used noise_std in synthesis, let's fill the buffer with that same noise level
            final_audio = rng.normal(0.0, cfg.noise_std, target_len).astype(np.float32)
            
            # Insert signal
            final_audio[offset : offset + signal_len] += audio_signal

        # Normalize
        peak = np.max(np.abs(final_audio))
        if peak > 0:
            final_audio = (cfg.target_peak / peak) * final_audio

        # Save
        filename = f"{signal_id}_long.wav"
        out_path = args.output_dir / filename
        sf.write(out_path, final_audio, cfg.sample_rate)
        print(f"Generated {out_path} ({len(final_audio)/cfg.sample_rate:.2f}s)")

if __name__ == "__main__":
    main()

