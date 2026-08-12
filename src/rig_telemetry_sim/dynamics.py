"""Seeded, bounded operating variation for independently actuated machinery.

The helpers here deliberately produce *forcing terms*, never random telemetry.
Each value is keyed by the run seed, subsystem, maneuver, and physics boundary
so adding a pump sample cannot perturb the block or rotary random stream.  The
Ornstein--Uhlenbeck exact-discretization form keeps the long-run variance
approximately invariant when a supported simulation timestep changes.
"""

from __future__ import annotations

import hashlib
import math
import random

from ._validation import is_finite_real


def _normal(seed: int, *parts: object) -> float:
    """Return one stable standard-normal draw without shared RNG state."""

    encoded = "|".join((str(seed), *(str(part) for part in parts))).encode("utf-8")
    digest = hashlib.blake2b(encoded, digest_size=16, person=b"rig-dynamics").digest()
    return random.Random(int.from_bytes(digest, "big")).gauss(0.0, 1.0)


def bounded_maneuver_value(
    *,
    seed: int,
    subsystem: str,
    maneuver_id: str,
    parameter: str,
    mean: float,
    standard_deviation: float,
    minimum: float,
    maximum: float,
) -> float:
    """Sample a bounded persistent maneuver parameter from an isolated stream."""

    for name, value in (("mean", mean), ("standard_deviation", standard_deviation), ("minimum", minimum), ("maximum", maximum)):
        if not is_finite_real(value):
            raise ValueError(f"{name} must be finite")
    if standard_deviation < 0.0 or minimum <= 0.0 or maximum < minimum:
        raise ValueError("Invalid bounded maneuver distribution")
    value = mean + standard_deviation * _normal(seed, subsystem, maneuver_id, parameter)
    return min(max(value, minimum), maximum)


def advance_ou_disturbance(
    *,
    previous: float,
    sigma: float,
    correlation_time_s: float,
    dt_s: float,
    seed: int,
    subsystem: str,
    maneuver_id: str,
    step_index: int,
) -> float:
    """Advance a zero-mean OU disturbance with exact stationary scaling.

    ``sigma`` is the stationary standard deviation of the acceleration-like
    forcing, not a per-step white-noise amplitude.
    """

    for name, value in (("previous", previous), ("sigma", sigma), ("correlation_time_s", correlation_time_s), ("dt_s", dt_s)):
        if not is_finite_real(value):
            raise ValueError(f"{name} must be finite")
    if sigma < 0.0 or correlation_time_s <= 0.0 or dt_s <= 0.0:
        raise ValueError("OU parameters must be non-negative sigma and positive time scales")
    if sigma == 0.0:
        return 0.0
    rho = math.exp(-dt_s / correlation_time_s)
    innovation = _normal(seed, subsystem, maneuver_id, "ou", step_index)
    return rho * previous + sigma * math.sqrt(max(0.0, 1.0 - rho * rho)) * innovation
