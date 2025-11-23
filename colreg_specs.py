from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Iterable


class SpecValidationError(ValueError):
    pass


@dataclass(frozen=True)
class SignalSpec:
    id: str
    pattern: str
    description: str
    category: str
    rule: str
    sequence_seconds: tuple[float, ...]
    gap_scale: float


@dataclass(frozen=True)
class SpecBundle:
    metadata: dict
    signals: dict[str, SignalSpec]


def _normalize_pattern(raw: str) -> str:
    pattern = "".join(ch for ch in raw.upper() if ch in {"S", "L", "_"})
    if not pattern:
        raise SpecValidationError("Signal pattern must contain at least one S or L.")
    return pattern


def load_spec_bundle(path: pathlib.Path) -> SpecBundle:
    payload = json.loads(path.read_text())
    metadata = payload.get("metadata", {})
    entries = payload.get("signals")
    if not isinstance(entries, list) or not entries:
        raise SpecValidationError("Spec map must contain a non-empty 'signals' array.")

    signals: dict[str, SignalSpec] = {}
    for entry in entries:
        try:
            entry_id = entry["id"]
            pattern = _normalize_pattern(entry["pattern"])
            durations = tuple(float(val) for val in entry["sequence_seconds"])
        except KeyError as exc:
            raise SpecValidationError(f"Missing field in spec entry: {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise SpecValidationError(f"Invalid duration in spec entry {entry}") from exc

        if len(durations) != len(pattern.replace("_", "")):
            raise SpecValidationError(
                f"Pattern length mismatch for {entry_id}: {pattern} vs {durations}"
            )

        gap_scale = float(entry.get("gap_scale", 1.0))
        if gap_scale <= 0:
            raise SpecValidationError(f"Gap scale must be positive (signal: {entry_id}).")

        if entry_id in signals:
            raise SpecValidationError(f"Duplicate signal id detected: {entry_id}")

        signals[entry_id] = SignalSpec(
            id=entry_id,
            pattern=pattern,
            description=entry.get("description", ""),
            category=entry.get("category", ""),
            rule=entry.get("rule", ""),
            sequence_seconds=durations,
            gap_scale=gap_scale,
        )

    return SpecBundle(metadata=metadata, signals=signals)


def validate_catalog(
    catalog: Iterable[dict], spec_bundle: SpecBundle, *, strict_pattern: bool = True
) -> None:
    unknown: list[str] = []
    mismatched: list[str] = []

    for entry in catalog:
        entry_id = entry.get("id")
        if not entry_id or entry_id not in spec_bundle.signals:
            unknown.append(str(entry_id))
            continue
        if strict_pattern:
            declared_pattern = _normalize_pattern(entry.get("pattern", ""))
            expected_pattern = spec_bundle.signals[entry_id].pattern
            if declared_pattern != expected_pattern:
                mismatched.append(
                    f"{entry_id}: declared {declared_pattern}, expected {expected_pattern}"
                )

    if unknown:
        raise SpecValidationError(f"Signals missing in spec map: {', '.join(unknown)}")
    if mismatched:
        raise SpecValidationError(
            "Signal patterns do not match spec map: " + "; ".join(mismatched)
        )


def assert_instance_matches_spec(blasts: list[dict], spec: SignalSpec) -> None:
    observed = "".join(str(b.get("symbol", "")).upper() for b in blasts)
    if observed != spec.pattern.replace("_", ""):
        raise SpecValidationError(
            f"Generated blast sequence {observed} does not match spec {spec.pattern}."
        )


