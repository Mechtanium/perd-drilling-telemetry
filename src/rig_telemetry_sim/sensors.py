"""Observed-surface telemetry transforms that never mutate physical truth."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import math
from numbers import Real
from types import MappingProxyType
from typing import Mapping, Protocol, runtime_checkable

import numpy as np

from ._validation import is_finite_real, is_nonnegative_int
from .models import IdealSurfaceValues


@dataclass(frozen=True)
class SurfaceSensorConfig:
    """Modest deterministic sensor effects for selected numeric channels.

    Noise and quantization are explicit scenario assumptions.  Channel names
    must match ``IdealSurfaceValues`` fields; unspecified channels pass through
    exactly.  No failure catalogue or physical-state mutation is implied.
    """

    gaussian_noise_std: tuple[tuple[str, float], ...] = ()
    quantization_step: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        for label, entries in (
            ("gaussian_noise_std", self.gaussian_noise_std),
            ("quantization_step", self.quantization_step),
        ):
            names: set[str] = set()
            for name, value in entries:
                if (
                    not isinstance(name, str)
                    or not name
                    or name in names
                    or not is_finite_real(value)
                    or value <= 0.0
                ):
                    raise ValueError(f"{label} requires unique names and finite positive values")
                names.add(name)


@dataclass(frozen=True)
class ObservedTelemetry:
    """Immutable observed snapshot, separate from ideal physical projection."""

    timestamp: datetime
    values: Mapping[str, object]
    quality: str
    model_id: str

    def __post_init__(self) -> None:
        # A frozen dataclass alone would still expose a caller-owned mutable
        # dictionary. Copy and freeze this result snapshot so later consumer
        # edits cannot rewrite retained observed telemetry.
        if not isinstance(self.values, Mapping):
            raise ValueError("ObservedTelemetry values must be a mapping")
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        if not isinstance(self.timestamp, datetime):
            raise ValueError("ObservedTelemetry timestamp must be a datetime")
        if not isinstance(self.quality, str) or not self.quality:
            raise ValueError("ObservedTelemetry quality must be a non-empty string")
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("ObservedTelemetry model_id must be a non-empty string")
        for name, value in self.values.items():
            if not isinstance(name, str) or not name:
                raise ValueError("ObservedTelemetry values require non-empty string keys")
            if isinstance(value, Real) and not isinstance(value, bool) and not is_finite_real(value):
                raise ValueError(f"ObservedTelemetry {name} must be finite when numeric")


@runtime_checkable
class SurfaceSensorModel(Protocol):
    model_id: str

    def observe(self, ideal: IdealSurfaceValues, *, seed: int, sample_index: int) -> ObservedTelemetry: ...


def validate_observed_telemetry(
    observation: object,
    *,
    ideal: IdealSurfaceValues | None = None,
    timestamp: datetime | None = None,
) -> ObservedTelemetry:
    """Validate a custom sensor snapshot before it is retained for export."""

    if not isinstance(observation, ObservedTelemetry):
        raise ValueError("SurfaceSensorModel.observe must return ObservedTelemetry")
    if ideal is None:
        if timestamp is None:
            raise ValueError("Observed telemetry validation requires ideal truth")
        if observation.timestamp != timestamp:
            raise ValueError("SurfaceSensorModel.observe returned a mismatched timestamp")
        return observation
    if observation.timestamp != ideal.timestamp:
        raise ValueError("SurfaceSensorModel.observe returned a mismatched timestamp")
    expected = asdict(ideal)
    if set(observation.values) != set(expected):
        missing = sorted(set(expected) - set(observation.values))
        extra = sorted(set(observation.values) - set(expected))
        raise ValueError(
            f"Surface sensor schema mismatch; missing={missing}, extra={extra}"
        )
    if observation.values["timestamp"] != ideal.timestamp:
        raise ValueError("Observed payload timestamp must match wrapper timestamp")
    for name, expected_value in expected.items():
        observed_value = observation.values[name]
        if expected_value is None:
            if observed_value is not None and not (
                isinstance(observed_value, Real)
                and not isinstance(observed_value, bool)
                and is_finite_real(observed_value)
            ):
                raise ValueError(f"Observed channel {name} has invalid optional type")
        elif isinstance(expected_value, bool):
            if not isinstance(observed_value, bool):
                raise ValueError(f"Observed channel {name} must remain boolean")
        elif isinstance(expected_value, Real):
            if (
                isinstance(observed_value, bool)
                or not isinstance(observed_value, Real)
                or not is_finite_real(observed_value)
            ):
                raise ValueError(f"Observed channel {name} must remain finite numeric")
        elif type(observed_value) is not type(expected_value):
            raise ValueError(f"Observed channel {name} changed its declared type")
    return observation


class ReferenceSurfaceSensor:
    """Deterministic independent Gaussian/quantization surface sensor model."""

    model_id = "reference-surface-sensor-v1"

    def __init__(self, config: SurfaceSensorConfig | None = None) -> None:
        self.config = config or SurfaceSensorConfig()
        self._noise = dict(self.config.gaussian_noise_std)
        self._quantization = dict(self.config.quantization_step)

    def observe(self, ideal: IdealSurfaceValues, *, seed: int, sample_index: int) -> ObservedTelemetry:
        if not is_nonnegative_int(seed):
            raise ValueError("seed must be a non-negative integer")
        if not is_nonnegative_int(sample_index):
            raise ValueError("sample_index must be a non-negative integer")
        values: dict[str, object] = asdict(ideal)
        for name, sigma in self._noise.items():
            if name not in values:
                raise ValueError(f"Unknown ideal telemetry channel for sensor noise: {name}")
            current = values[name]
            if current is not None and isinstance(current, Real) and not isinstance(current, bool):
                identity = (
                    f"{seed}|{self.model_id}|{name}|{sample_index}".encode("utf-8")
                )
                channel_seed = int.from_bytes(
                    hashlib.blake2b(identity, digest_size=8).digest(), "big"
                )
                rng = np.random.default_rng(channel_seed)
                values[name] = float(current) + float(rng.normal(0.0, sigma))
        for name, step in self._quantization.items():
            if name not in values:
                raise ValueError(f"Unknown ideal telemetry channel for quantization: {name}")
            current = values[name]
            if current is not None and isinstance(current, Real) and not isinstance(current, bool):
                values[name] = round(float(current) / step) * step
        return ObservedTelemetry(
            timestamp=ideal.timestamp,
            values=values,
            quality="observed",
            model_id=self.model_id,
        )
