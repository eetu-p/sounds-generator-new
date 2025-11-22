from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import librosa
import numpy as np
import soundfile as sf
from scipy import signal


@dataclass(frozen=True)
class FeatureConfig:
    target_sample_rate: int = 22_050
    n_fft: int = 2_048
    hop_length: int = 256
    win_length: int | None = None
    n_mels: int = 128
    f_min: float = 20.0
    f_max: float | None = None
    center: bool = True
    pad_mode: str = "reflect"
    top_db: float = 80.0
    ref_power: float = 1.0
    dtype: str = "float32"
    cache_dir: Path | None = Path("data/cache/features")


@dataclass(frozen=True)
class AugmentationConfig:
    enable_time_shift: bool = True
    max_time_shift_seconds: float = 0.35
    enable_specaugment: bool = True
    specaugment_freq_param: int = 12
    specaugment_time_param: int = 48
    specaugment_num_freq_masks: int = 1
    specaugment_num_time_masks: int = 1
    enable_random_eq: bool = True
    random_eq_gain_db: float = 4.0
    enable_reverb: bool = False
    reverb_decay_min: float = 0.08
    reverb_decay_max: float = 0.35
    enable_noise_bed: bool = False
    noise_std: float = 0.002
    enable_ambient_beds: bool = False
    ambient_paths: tuple[str, ...] = ()
    ambient_gain: tuple[float, float] = (0.01, 0.05)
    enable_overlays: bool = False
    overlay_paths: tuple[str, ...] = ()
    overlay_probability: float = 0.3
    overlay_max_signals: int = 2
    overlay_gain: tuple[float, float] = (0.1, 0.35)
    rng_seed: int | None = None

    def cache_safe(self) -> bool:
        return not any(
            [
                self.enable_time_shift,
                self.enable_specaugment,
                self.enable_random_eq,
                self.enable_reverb,
                self.enable_noise_bed,
                self.enable_ambient_beds and self.ambient_paths,
                self.enable_overlays and self.overlay_paths,
            ]
        )


@dataclass(frozen=True)
class FeatureResult:
    path: Path
    sample_rate: int
    duration: float
    features: np.ndarray
    applied_augmentations: dict[str, bool]


class FeatureCache:
    def __init__(self, root: Path | None, feature_cfg: FeatureConfig, aug_cfg: AugmentationConfig):
        self.root = root
        self.feature_cfg = feature_cfg
        self.aug_cfg = aug_cfg
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)

    def _serialize(self, payload: dict) -> bytes:
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def _key_path(self, audio_path: Path) -> Path | None:
        if self.root is None or not self.aug_cfg.cache_safe():
            return None
        stat = audio_path.stat()
        data = {
            "audio": str(audio_path.resolve()),
            "mtime": stat.st_mtime_ns,
            "size": stat.st_size,
            "feature_cfg": _normalize_dataclass_dict(asdict(self.feature_cfg)),
            "aug_cfg": _normalize_dataclass_dict(asdict(self.aug_cfg)),
        }
        digest = hashlib.sha1(self._serialize(data)).hexdigest()
        return self.root / f"{digest}.npz"

    def load(self, audio_path: Path) -> np.ndarray | None:
        path = self._key_path(audio_path)
        if not path or not path.exists():
            return None
        artifact = np.load(path, allow_pickle=True)
        return artifact["features"]

    def store(self, audio_path: Path, features: np.ndarray) -> None:
        path = self._key_path(audio_path)
        if not path:
            return
        np.savez_compressed(path, features=features.astype(np.float32))


class FeatureExtractor:
    def __init__(
        self,
        feature_cfg: FeatureConfig | None = None,
        aug_cfg: AugmentationConfig | None = None,
    ) -> None:
        self.feature_cfg = feature_cfg or FeatureConfig()
        self.aug_cfg = aug_cfg or AugmentationConfig(
            enable_time_shift=False,
            enable_specaugment=False,
            enable_random_eq=False,
            enable_reverb=False,
            enable_noise_bed=False,
            enable_ambient_beds=False,
            enable_overlays=False,
        )
        self._cache = FeatureCache(self.feature_cfg.cache_dir, self.feature_cfg, self.aug_cfg)

    def extract_from_file(
        self,
        audio_path: Path,
        *,
        use_cache: bool = True,
        overlay_waveforms: Sequence[np.ndarray] | None = None,
        rng_seed: int | None = None,
    ) -> FeatureResult:
        audio_path = Path(audio_path)
        cached = self._cache.load(audio_path) if use_cache else None
        rng = np.random.default_rng(rng_seed or self.aug_cfg.rng_seed)
        if cached is not None:
            duration = cached.shape[-1] * self.feature_cfg.hop_length / self.feature_cfg.target_sample_rate
            return FeatureResult(
                path=audio_path,
                sample_rate=self.feature_cfg.target_sample_rate,
                duration=duration,
                features=cached,
                applied_augmentations={"cache_hit": True},
            )

        waveform, sr = self._load_waveform(audio_path)
        waveform = self._resample(waveform, sr)
        waveform = self._maybe_mix_overlays(waveform, overlay_waveforms, rng)
        waveform = self._maybe_mix_ambient(waveform, rng)
        waveform = self._maybe_add_noise(waveform, rng)
        waveform = self._maybe_time_shift(waveform, rng)
        waveform = self._maybe_random_eq(waveform, rng)
        waveform = self._maybe_apply_reverb(waveform, rng)

        logmel = self._waveform_to_logmel(waveform)
        logmel = self._maybe_specaugment(logmel, rng)
        result = FeatureResult(
            path=audio_path,
            sample_rate=self.feature_cfg.target_sample_rate,
            duration=waveform.shape[0] / self.feature_cfg.target_sample_rate,
            features=logmel.astype(self.feature_cfg.dtype),
            applied_augmentations=_describe_applied_augments(self.aug_cfg),
        )

        if use_cache and self.aug_cfg.cache_safe():
            self._cache.store(audio_path, result.features)

        return result

    def _load_waveform(self, audio_path: Path) -> tuple[np.ndarray, int]:
        data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        waveform = np.asarray(data, dtype=np.float32)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        return waveform, sr

    def _resample(self, waveform: np.ndarray, sr: int) -> np.ndarray:
        target = self.feature_cfg.target_sample_rate
        if sr == target:
            return waveform
        return librosa.resample(
            waveform,
            orig_sr=sr,
            target_sr=target,
            res_type="kaiser_best",
        ).astype(np.float32)

    def _maybe_mix_overlays(
        self,
        waveform: np.ndarray,
        overlay_waveforms: Sequence[np.ndarray] | None,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if not self.aug_cfg.enable_overlays:
            return waveform

        overlays: list[np.ndarray] = []
        if overlay_waveforms:
            overlays.extend(overlay_waveforms)

        if self.aug_cfg.overlay_paths:
            pool = [Path(p) for p in self.aug_cfg.overlay_paths]
            if rng.random() < self.aug_cfg.overlay_probability:
                count = int(rng.integers(1, self.aug_cfg.overlay_max_signals + 1))
                for _ in range(count):
                    choice = pool[int(rng.integers(0, len(pool)))]
                    clip, sr = self._load_waveform(choice)
                    clip = self._resample(clip, sr)
                    overlays.append(clip)

        if not overlays:
            return waveform

        mixed = waveform.copy()
        for overlay in overlays:
            overlay = _match_length(overlay, mixed.shape[0])
            gain = rng.uniform(*self.aug_cfg.overlay_gain)
            mixed += overlay * gain
        return mixed

    def _maybe_mix_ambient(self, waveform: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.aug_cfg.enable_ambient_beds or not self.aug_cfg.ambient_paths:
            return waveform
        pool = [Path(p) for p in self.aug_cfg.ambient_paths]
        choice = pool[int(rng.integers(0, len(pool)))]
        clip, sr = self._load_waveform(choice)
        clip = self._resample(clip, sr)
        clip = _match_length(clip, waveform.shape[0])
        gain = rng.uniform(*self.aug_cfg.ambient_gain)
        return waveform + clip * gain

    def _maybe_add_noise(self, waveform: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.aug_cfg.enable_noise_bed or self.aug_cfg.noise_std <= 0:
            return waveform
        noise = rng.normal(0.0, self.aug_cfg.noise_std, size=waveform.shape[0])
        return waveform + noise.astype(np.float32)

    def _maybe_time_shift(self, waveform: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.aug_cfg.enable_time_shift or self.aug_cfg.max_time_shift_seconds <= 0:
            return waveform
        max_samples = int(self.aug_cfg.max_time_shift_seconds * self.feature_cfg.target_sample_rate)
        if max_samples <= 0:
            return waveform
        shift = int(rng.integers(-max_samples, max_samples + 1))
        if shift == 0:
            return waveform
        return np.roll(waveform, shift)

    def _maybe_random_eq(self, waveform: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.aug_cfg.enable_random_eq or self.aug_cfg.random_eq_gain_db <= 0:
            return waveform
        spectrum = np.fft.rfft(waveform)
        freq_bins = np.linspace(0.0, 1.0, spectrum.shape[0])
        control_points = np.linspace(0.0, 1.0, 5)
        gains_db = rng.uniform(
            -self.aug_cfg.random_eq_gain_db,
            self.aug_cfg.random_eq_gain_db,
            size=control_points.shape[0],
        )
        gains_linear = 10 ** (np.interp(freq_bins, control_points, gains_db) / 20.0)
        spectrum *= gains_linear
        augmented = np.fft.irfft(spectrum, n=waveform.shape[0])
        return augmented.astype(np.float32)

    def _maybe_apply_reverb(self, waveform: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.aug_cfg.enable_reverb:
            return waveform
        decay = rng.uniform(self.aug_cfg.reverb_decay_min, self.aug_cfg.reverb_decay_max)
        if decay <= 0:
            return waveform
        length = max(2, int(decay * self.feature_cfg.target_sample_rate))
        t = np.linspace(0.0, 1.0, length)
        impulse = np.exp(-t / max(decay, 1e-3))
        impulse *= rng.uniform(0.8, 1.2, size=length)
        convolved = signal.fftconvolve(waveform, impulse, mode="full")[: waveform.shape[0]]
        return convolved.astype(np.float32)

    def _waveform_to_logmel(self, waveform: np.ndarray) -> np.ndarray:
        mel = librosa.feature.melspectrogram(
            y=waveform,
            sr=self.feature_cfg.target_sample_rate,
            n_fft=self.feature_cfg.n_fft,
            hop_length=self.feature_cfg.hop_length,
            win_length=self.feature_cfg.win_length,
            n_mels=self.feature_cfg.n_mels,
            fmin=self.feature_cfg.f_min,
            fmax=self.feature_cfg.f_max,
            center=self.feature_cfg.center,
            pad_mode=self.feature_cfg.pad_mode,
            power=2.0,
            norm="slaney",
        )
        logmel = librosa.power_to_db(
            mel,
            ref=self.feature_cfg.ref_power,
            top_db=self.feature_cfg.top_db,
        )
        return logmel.astype(np.float32)

    def _maybe_specaugment(self, logmel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.aug_cfg.enable_specaugment:
            return logmel
        augmented = logmel.copy()
        num_mels, num_frames = augmented.shape
        for _ in range(self.aug_cfg.specaugment_num_freq_masks):
            width = int(rng.integers(0, self.aug_cfg.specaugment_freq_param + 1))
            if width == 0:
                continue
            start = int(rng.integers(0, max(1, num_mels - width)))
            augmented[start : start + width, :] = augmented.min()
        for _ in range(self.aug_cfg.specaugment_num_time_masks):
            width = int(rng.integers(0, self.aug_cfg.specaugment_time_param + 1))
            if width == 0:
                continue
            start = int(rng.integers(0, max(1, num_frames - width)))
            augmented[:, start : start + width] = augmented.min()
        return augmented


def _match_length(waveform: np.ndarray, target: int) -> np.ndarray:
    if waveform.shape[0] == target:
        return waveform
    if waveform.shape[0] > target:
        return waveform[:target]
    repeats = int(np.ceil(target / waveform.shape[0]))
    tiled = np.tile(waveform, repeats)
    return tiled[:target]


def _normalize_dataclass_dict(payload: dict) -> dict:
    normalized: dict[str, object] = {}
    for key, value in payload.items():
        if isinstance(value, tuple):
            normalized[key] = [_convert_path(v) for v in value]
        elif isinstance(value, list):
            normalized[key] = [_convert_path(v) for v in value]
        else:
            normalized[key] = _convert_path(value)
    return normalized


def _convert_path(value):
    if isinstance(value, Path):
        return str(value)
    return value


def _describe_applied_augments(cfg: AugmentationConfig) -> dict[str, bool]:
    return {
        "time_shift": cfg.enable_time_shift,
        "specaugment": cfg.enable_specaugment,
        "random_eq": cfg.enable_random_eq,
        "reverb": cfg.enable_reverb,
        "noise": cfg.enable_noise_bed,
        "ambient": cfg.enable_ambient_beds and bool(cfg.ambient_paths),
        "overlays": cfg.enable_overlays and bool(cfg.overlay_paths),
    }


