#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_AUDIO_DIR = REPO_ROOT / "output"
TOP_PRED_RE = re.compile(r"^1\.\s+(?P<class>[^:]+):\s+(?P<score>[\d.]+)%", re.MULTILINE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run docker-based inference on random .wav files from output."
    )
    parser.add_argument(
        "-n",
        "--num-files",
        type=int,
        default=30,
        help="Number of random .wav files to process (default: 30).",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=DEFAULT_AUDIO_DIR,
        help="Root directory to search for .wav files (default: output).",
    )
    return parser.parse_args()


def collect_wavs(root: Path) -> Sequence[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Audio directory does not exist: {root}")
    return sorted(p for p in root.rglob("*.wav") if p.is_file())


def select_subset(paths: Sequence[Path], count: int) -> Sequence[Path]:
    if count <= 0:
        raise ValueError("num-files must be positive.")
    if not paths:
        raise ValueError("No .wav files found in the target directory.")
    paths = list(paths)
    random.shuffle(paths)
    return paths[: min(len(paths), count)]


def expected_label(path: Path, audio_root: Path) -> str:
    try:
        relative_parts = path.relative_to(audio_root).parts
    except ValueError:
        relative_parts = ()
    if len(relative_parts) > 1:
        label = relative_parts[0]
    else:
        label = path.stem
    if label.endswith("_long"):
        label = label[:-5]
    return label


def parse_top_prediction(output: str) -> str | None:
    match = TOP_PRED_RE.search(output)
    if match:
        return match.group("class").strip()
    return None


def run_infer(
    audio_paths: Iterable[Path], audio_root: Path
) -> list[tuple[Path, str, str | None, bool]]:
    audio_paths = list(audio_paths)
    total = len(audio_paths)
    outcomes: list[tuple[Path, str, str | None, bool]] = []
    for idx, path in enumerate(audio_paths, start=1):
        cmd = [sys.executable, str(REPO_ROOT / "infer.py"), "--audio", str(path)]
        print(f"\n[{idx}/{total}] {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        if result.stdout:
            print(result.stdout.strip())
        if result.stderr:
            print(result.stderr.strip(), file=sys.stderr)
        prediction = parse_top_prediction(result.stdout or "")
        expected = expected_label(path, audio_root)
        is_correct = prediction == expected if prediction else False
        outcomes.append((path, expected, prediction, is_correct))
    return outcomes


def main() -> None:
    args = parse_args()
    try:
        candidates = collect_wavs(args.audio_dir)
        selected = select_subset(candidates, args.num_files)
        print(
            f"Found {len(candidates)} .wav files under {args.audio_dir}. "
            f"Running inference on {len(selected)} random files..."
        )
        outcomes = run_infer(selected, args.audio_dir)
        correct = sum(1 for _, _, _, ok in outcomes if ok)
        total = len(outcomes)
        accuracy = (correct / total * 100) if total else 0.0
        print(f"\nTop-1 accuracy: {correct}/{total} ({accuracy:.2f}%)")
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

