"""Directional well plans and stable minimum-curvature trajectory geometry.

This module deliberately owns directional-survey mathematics.  A well plan is
an immutable target, while an :class:`ActualTrajectory` is built from drilled
orientation states.  Consumers use the resulting spatial stations and do not
reimplement minimum-curvature equations.

Internal angles are radians.  Public convenience constructors named
``from_degrees`` make field-style inputs explicit rather than silently mixing
units.  Coordinates use a right-handed North/East/TVD-down convention:
azimuth is clockwise from North and TVD increases downward.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
import math
from typing import Protocol, Sequence, runtime_checkable

from ._validation import is_finite_real, is_nonnegative_int


_TWO_PI = 2.0 * math.pi
_PARALLEL_TOLERANCE_RAD = 1.0e-7
# A 180-degree tangent reversal has no unique minimum-curvature arc plane.
# The threshold also avoids treating a rounded ``acos(-1)`` result as a huge,
# cancellation-prone ratio factor.
_REVERSAL_TOLERANCE_RAD = 1.0e-10


def wrap_azimuth_rad(value: float) -> float:
    """Normalize an azimuth to ``[0, 2π)`` without changing its direction."""

    if not is_finite_real(value):
        raise ValueError("azimuth must be a finite real number")
    normalized = value % _TWO_PI
    # Avoid serializing an occasional 2π caused by a platform rounding edge.
    return 0.0 if math.isclose(normalized, _TWO_PI, abs_tol=1.0e-15) else normalized


def angular_difference_rad(target: float, current: float) -> float:
    """Return the signed smallest ``target - current`` angular difference."""

    if not is_finite_real(target) or not is_finite_real(current):
        raise ValueError("angles must be finite real numbers")
    return (target - current + math.pi) % _TWO_PI - math.pi


@dataclass(frozen=True)
class DirectionalStation:
    """A measured-depth orientation station used by a well plan or survey.

    ``tvd_m``/``northing_m``/``easting_m`` are allowed only as an explicit
    starting offset for imported trajectories.  Ordinary imported plans need
    supply only MD, inclination, and azimuth; their first station starts at
    the origin by default.
    """

    md_m: float
    inclination_rad: float
    azimuth_rad: float
    tvd_m: float | None = None
    northing_m: float | None = None
    easting_m: float | None = None
    source_id: str = "ASSUMED"

    def __post_init__(self) -> None:
        for name, value in (
            ("md_m", self.md_m),
            ("inclination_rad", self.inclination_rad),
            ("azimuth_rad", self.azimuth_rad),
        ):
            if not is_finite_real(value):
                raise ValueError(f"{name} must be finite")
        if self.md_m < 0.0:
            raise ValueError("md_m must be non-negative")
        if not 0.0 <= self.inclination_rad <= math.pi:
            raise ValueError("inclination_rad must be in [0, pi]")
        if not self.source_id:
            raise ValueError("source_id must be non-empty")
        for name, value in (
            ("tvd_m", self.tvd_m),
            ("northing_m", self.northing_m),
            ("easting_m", self.easting_m),
        ):
            if value is not None and not is_finite_real(value):
                raise ValueError(f"{name} must be finite when provided")
        object.__setattr__(self, "azimuth_rad", wrap_azimuth_rad(self.azimuth_rad))

    @classmethod
    def from_degrees(
        cls,
        *,
        md_m: float,
        inclination_deg: float,
        azimuth_deg: float,
        tvd_m: float | None = None,
        northing_m: float | None = None,
        easting_m: float | None = None,
        source_id: str = "ASSUMED",
    ) -> "DirectionalStation":
        """Construct an explicitly degree-based directional station."""

        for name, value in (
            ("md_m", md_m),
            ("inclination_deg", inclination_deg),
            ("azimuth_deg", azimuth_deg),
        ):
            if not is_finite_real(value):
                raise ValueError(f"{name} must be a finite real number")
        return cls(
            md_m=md_m,
            inclination_rad=math.radians(inclination_deg),
            azimuth_rad=math.radians(azimuth_deg),
            tvd_m=tvd_m,
            northing_m=northing_m,
            easting_m=easting_m,
            source_id=source_id,
        )

    @property
    def inclination_deg(self) -> float:
        return math.degrees(self.inclination_rad)

    @property
    def azimuth_deg(self) -> float:
        return math.degrees(self.azimuth_rad)


@dataclass(frozen=True)
class TrajectoryStation:
    """A directional station after spatial reconstruction.

    Dogleg values describe the interval ending at this station.  The first
    station therefore has zero dogleg and zero dogleg severity.
    """

    md_m: float
    inclination_rad: float
    azimuth_rad: float
    tvd_m: float
    northing_m: float
    easting_m: float
    dogleg_angle_rad: float = 0.0
    dogleg_severity_rad_per_m: float = 0.0
    source_id: str = "DERIVED"

    def __post_init__(self) -> None:
        for name, value in (
            ("md_m", self.md_m),
            ("inclination_rad", self.inclination_rad),
            ("azimuth_rad", self.azimuth_rad),
            ("tvd_m", self.tvd_m),
            ("northing_m", self.northing_m),
            ("easting_m", self.easting_m),
            ("dogleg_angle_rad", self.dogleg_angle_rad),
            ("dogleg_severity_rad_per_m", self.dogleg_severity_rad_per_m),
        ):
            if not is_finite_real(value):
                raise ValueError(f"{name} must be finite")
        if self.md_m < 0.0:
            raise ValueError("md_m must be non-negative")
        if not 0.0 <= self.inclination_rad <= math.pi:
            raise ValueError("inclination_rad must be in [0, pi]")
        if self.dogleg_angle_rad < 0.0 or self.dogleg_severity_rad_per_m < 0.0:
            raise ValueError("dogleg values must be non-negative")
        if not self.source_id:
            raise ValueError("source_id must be non-empty")
        object.__setattr__(self, "azimuth_rad", wrap_azimuth_rad(self.azimuth_rad))

    @property
    def dogleg_severity_deg_per_30m(self) -> float:
        return math.degrees(self.dogleg_severity_rad_per_m * 30.0)

    @property
    def inclination_deg(self) -> float:
        return math.degrees(self.inclination_rad)

    @property
    def azimuth_deg(self) -> float:
        return math.degrees(self.azimuth_rad)


@dataclass(frozen=True)
class TrajectorySegment:
    """Cached geometry for the interval joining two reconstructed stations."""

    start: TrajectoryStation
    end: TrajectoryStation

    @property
    def length_m(self) -> float:
        return self.end.md_m - self.start.md_m

    @property
    def inclination_rad(self) -> float:
        return 0.5 * (self.start.inclination_rad + self.end.inclination_rad)


@dataclass(frozen=True)
class Trajectory:
    """Indexed spatial trajectory returned by a trajectory calculator."""

    name: str
    stations: tuple[TrajectoryStation, ...]
    model_id: str
    source_id: str
    _mds: tuple[float, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.name or not self.model_id or not self.source_id:
            raise ValueError("Trajectory name, model_id, and source_id must be non-empty")
        if not self.stations:
            raise ValueError("Trajectory requires at least one station")
        if any(not isinstance(station, TrajectoryStation) for station in self.stations):
            raise ValueError("Trajectory stations must be TrajectoryStation values")
        mds = tuple(station.md_m for station in self.stations)
        if any(b <= a for a, b in zip(mds, mds[1:])):
            raise ValueError("Trajectory stations must have strictly increasing MD")
        for start, end in zip(self.stations, self.stations[1:]):
            chord_m = math.dist(
                (start.tvd_m, start.northing_m, start.easting_m),
                (end.tvd_m, end.northing_m, end.easting_m),
            )
            interval_md_m = end.md_m - start.md_m
            if chord_m > interval_md_m + 1.0e-9 * max(1.0, interval_md_m):
                raise ValueError(
                    "Trajectory spatial displacement cannot exceed its MD interval"
                )
        object.__setattr__(self, "_mds", mds)

    @property
    def start_md_m(self) -> float:
        return self._mds[0]

    @property
    def end_md_m(self) -> float:
        return self._mds[-1]

    @property
    def mds(self) -> tuple[float, ...]:
        """Immutable MD index for logarithmic station lookup."""

        return self._mds

    def station_at(self, md_m: float, calculator: "TrajectoryCalculator") -> TrajectoryStation:
        """Return a stable minimum-curvature interpolation at a covered MD."""

        return calculator.interpolate(self, md_m)

    def segments_to_md(
        self,
        md_m: float,
        calculator: "TrajectoryCalculator",
    ) -> tuple[TrajectorySegment, ...]:
        """Return complete/interpolated path segments from trajectory start.

        This method creates at most one interpolated endpoint and avoids a
        linear scan through arbitrary station tables in normal lookup paths.
        Torque-and-drag callers can cache its output when geometry is static.
        """

        if not is_finite_real(md_m):
            raise ValueError("requested MD must be finite")
        if md_m < self.start_md_m or md_m > self.end_md_m:
            raise ValueError("requested MD is outside trajectory coverage")
        endpoint = validate_trajectory_station(
            calculator.interpolate(self, md_m),
            boundary="TrajectoryCalculator.interpolate",
            expected_md_m=md_m,
        )
        endpoint_index = bisect_right(self._mds, md_m)
        selected = list(self.stations[:endpoint_index])
        if not selected:
            selected = [self.stations[0]]
        if selected[-1].md_m < endpoint.md_m:
            selected.append(endpoint)
        return tuple(
            TrajectorySegment(start, end)
            for start, end in zip(selected, selected[1:])
        )


@runtime_checkable
class TrajectoryCalculator(Protocol):
    """Small replaceable boundary for survey/trajectory reconstruction."""

    model_id: str

    def calculate(
        self,
        stations: Sequence[DirectionalStation],
        *,
        name: str = "trajectory",
        source_id: str = "DERIVED",
    ) -> Trajectory: ...

    def interpolate(self, trajectory: Trajectory, md_m: float) -> TrajectoryStation: ...


def validate_trajectory_station(
    value: object,
    *,
    boundary: str,
    expected_md_m: float | None = None,
) -> TrajectoryStation:
    """Require a validated station from a replaceable trajectory model."""

    if not isinstance(value, TrajectoryStation):
        raise ValueError(f"{boundary} must return a TrajectoryStation")
    if expected_md_m is not None:
        if not is_finite_real(expected_md_m) or expected_md_m < 0.0:
            raise ValueError("expected trajectory MD must be finite and non-negative")
        if not math.isclose(value.md_m, expected_md_m, rel_tol=0.0, abs_tol=1.0e-9):
            raise ValueError(f"{boundary} returned a station at the wrong MD")
    return value


def validate_trajectory(value: object, *, boundary: str) -> Trajectory:
    """Require a validated trajectory from a replaceable trajectory model."""

    if not isinstance(value, Trajectory):
        raise ValueError(f"{boundary} must return a Trajectory")
    return value


def tangent_from_orientation(inclination_rad: float, azimuth_rad: float) -> tuple[float, float, float]:
    """Return North/East/TVD-down unit tangent from inclination/azimuth."""

    if not is_finite_real(inclination_rad) or not is_finite_real(azimuth_rad):
        raise ValueError("inclination and azimuth must be finite")
    if not 0.0 <= inclination_rad <= math.pi:
        raise ValueError("inclination_rad must be in [0, pi]")
    sine = math.sin(inclination_rad)
    return (
        sine * math.cos(azimuth_rad),
        sine * math.sin(azimuth_rad),
        math.cos(inclination_rad),
    )


def orientation_from_tangent(
    tangent: tuple[float, float, float],
    *,
    azimuth_fallback_rad: float = 0.0,
) -> tuple[float, float]:
    """Convert a unit-ish North/East/TVD-down vector to orientation.

    Azimuth is not observable at vertical.  Returning a caller-provided
    fallback makes that singularity explicit and deterministic.
    """

    north, east, tvd = _normalize(tangent)
    inclination = math.acos(max(-1.0, min(1.0, tvd)))
    horizontal = math.hypot(north, east)
    if horizontal <= 1.0e-12:
        return inclination, wrap_azimuth_rad(azimuth_fallback_rad)
    return inclination, wrap_azimuth_rad(math.atan2(east, north))


class MinimumCurvatureTrajectory:
    """Default circular-arc minimum-curvature survey calculator.

    RESQML describes minimum curvature as the circular-arc interpolation of
    wellbore trajectory knots.  The implementation follows that formulation:
    the dogleg is the angle between station tangents and the ratio factor is
    ``2 tan(dogleg / 2) / dogleg``.  A series limit is used for near-parallel
    tangents rather than dividing by a numerically tiny dogleg.
    """

    model_id = "minimum-curvature-v1"

    def calculate(
        self,
        stations: Sequence[DirectionalStation],
        *,
        name: str = "trajectory",
        source_id: str = "DERIVED",
    ) -> Trajectory:
        if not stations:
            raise ValueError("Minimum curvature requires at least one station")
        resolved = tuple(stations)
        if any(next_.md_m <= current.md_m for current, next_ in zip(resolved, resolved[1:])):
            raise ValueError("Directional stations must have strictly increasing MD")
        first = resolved[0]
        if any(
            value is not None
            for value in (first.tvd_m, first.northing_m, first.easting_m)
        ) and not all(
            value is not None
            for value in (first.tvd_m, first.northing_m, first.easting_m)
        ):
            raise ValueError("Imported starting coordinate must include TVD, northing, and easting")
        result: list[TrajectoryStation] = [
            TrajectoryStation(
                md_m=first.md_m,
                inclination_rad=first.inclination_rad,
                azimuth_rad=first.azimuth_rad,
                tvd_m=0.0 if first.tvd_m is None else first.tvd_m,
                northing_m=0.0 if first.northing_m is None else first.northing_m,
                easting_m=0.0 if first.easting_m is None else first.easting_m,
                source_id=first.source_id,
            )
        ]
        for next_station in resolved[1:]:
            result.append(self._advance(result[-1], next_station))
        return Trajectory(
            name=name,
            stations=tuple(result),
            model_id=self.model_id,
            source_id=source_id,
        )

    def interpolate(self, trajectory: Trajectory, md_m: float) -> TrajectoryStation:
        if not is_finite_real(md_m):
            raise ValueError("MD must be finite")
        if md_m < trajectory.start_md_m - 1.0e-10 or md_m > trajectory.end_md_m + 1.0e-10:
            raise ValueError("requested MD is outside trajectory coverage")
        md_m = min(max(md_m, trajectory.start_md_m), trajectory.end_md_m)
        index = bisect_right(trajectory.mds, md_m)
        if index == 0:
            return trajectory.stations[0]
        if index == len(trajectory.stations) or math.isclose(
            trajectory.stations[index - 1].md_m, md_m, abs_tol=1.0e-12
        ):
            return trajectory.stations[index - 1]
        start = trajectory.stations[index - 1]
        end = trajectory.stations[index]
        fraction = (md_m - start.md_m) / (end.md_m - start.md_m)
        tangent = _slerp(
            tangent_from_orientation(start.inclination_rad, start.azimuth_rad),
            tangent_from_orientation(end.inclination_rad, end.azimuth_rad),
            fraction,
        )
        inclination, azimuth = orientation_from_tangent(
            tangent,
            azimuth_fallback_rad=start.azimuth_rad,
        )
        return self._advance(
            start,
            DirectionalStation(
                md_m=md_m,
                inclination_rad=inclination,
                azimuth_rad=azimuth,
                source_id="DERIVED",
            ),
        )

    def advance(
        self,
        current: TrajectoryStation,
        *,
        next_md_m: float,
        inclination_rad: float,
        azimuth_rad: float,
        source_id: str = "DERIVED",
    ) -> TrajectoryStation:
        """Advance one drilled interval using the same default geometry."""

        return self._advance(
            current,
            DirectionalStation(
                md_m=next_md_m,
                inclination_rad=inclination_rad,
                azimuth_rad=azimuth_rad,
                source_id=source_id,
            ),
        )

    def _advance(
        self,
        start: TrajectoryStation,
        end: DirectionalStation,
    ) -> TrajectoryStation:
        delta_md = end.md_m - start.md_m
        if delta_md <= 0.0:
            raise ValueError("A trajectory increment requires increasing MD")
        dogleg = _dogleg_angle(
            start.inclination_rad,
            start.azimuth_rad,
            end.inclination_rad,
            end.azimuth_rad,
        )
        if dogleg >= math.pi - _REVERSAL_TOLERANCE_RAD:
            raise ValueError(
                "minimum-curvature trajectory is undefined for a 180-degree "
                "directional reversal"
            )
        start_tangent = tangent_from_orientation(start.inclination_rad, start.azimuth_rad)
        end_tangent = tangent_from_orientation(end.inclination_rad, end.azimuth_rad)
        tangent_sum = tuple(a + b for a, b in zip(start_tangent, end_tangent))
        if dogleg < _PARALLEL_TOLERANCE_RAD:
            # The parallel-tangent limit is a straight line.  This branch
            # avoids an unnecessary 0/0 ratio-factor expression.
            delta = tuple(0.5 * delta_md * value for value in tangent_sum)
        else:
            # ``RF * (t1 + t2)`` is algebraically equivalent to the usual
            # minimum-curvature relation.  Expressing it through its unit
            # bisector avoids catastrophic tan/cos cancellation as dogleg
            # approaches 180 degrees.
            bisector = _normalize(tangent_sum)
            displacement_m = 2.0 * delta_md * math.sin(0.5 * dogleg) / dogleg
            delta = tuple(displacement_m * value for value in bisector)
        delta_north, delta_east, delta_tvd = delta
        return TrajectoryStation(
            md_m=end.md_m,
            inclination_rad=end.inclination_rad,
            azimuth_rad=end.azimuth_rad,
            tvd_m=start.tvd_m + delta_tvd,
            northing_m=start.northing_m + delta_north,
            easting_m=start.easting_m + delta_east,
            dogleg_angle_rad=dogleg,
            dogleg_severity_rad_per_m=dogleg / delta_md,
            source_id=end.source_id,
        )


@dataclass(frozen=True)
class WellPlan:
    """Desired directional trajectory, separate from drilled trajectory truth."""

    name: str
    stations: tuple[DirectionalStation, ...]
    source_id: str = "ASSUMED"

    def __post_init__(self) -> None:
        if not self.name or not self.source_id:
            raise ValueError("Well plan name and source_id must be non-empty")
        if len(self.stations) < 2:
            raise ValueError("A well plan requires at least two directional stations")
        if any(not isinstance(station, DirectionalStation) for station in self.stations):
            raise ValueError("Well-plan stations must be DirectionalStation values")
        if any(next_.md_m <= current.md_m for current, next_ in zip(self.stations, self.stations[1:])):
            raise ValueError("Well-plan MD stations must be strictly increasing")

    def trajectory(self, calculator: TrajectoryCalculator | None = None) -> Trajectory:
        """Build the planned spatial trajectory using the selected calculator."""

        model = calculator or MinimumCurvatureTrajectory()
        trajectory = validate_trajectory(
            model.calculate(self.stations, name=self.name, source_id=self.source_id),
            boundary="TrajectoryCalculator.calculate",
        )
        if not math.isclose(trajectory.start_md_m, self.stations[0].md_m, abs_tol=1.0e-9):
            raise ValueError("TrajectoryCalculator.calculate returned the wrong start MD")
        if not math.isclose(trajectory.end_md_m, self.stations[-1].md_m, abs_tol=1.0e-9):
            raise ValueError("TrajectoryCalculator.calculate returned the wrong end MD")
        return trajectory


@dataclass(frozen=True)
class GeneratedWellPlanConfig:
    """Inspectable deterministic simulator-scenario plan generator inputs.

    Rates and angles retain conventional field units *only in this user-facing
    configuration*.  Generated station objects always use radians internally.
    These scenarios are explicitly not trajectory-optimization programs.
    """

    shape: str = "build_horizontal"
    kickoff_md_m: float = 300.0
    build_rate_deg_per_30m: float = 3.0
    target_inclination_deg: float = 90.0
    azimuth_deg: float = 90.0
    lateral_length_m: float = 1_000.0
    hold_length_m: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.shape not in {"vertical", "build_and_hold", "build_horizontal", "s_shape"}:
            raise ValueError("shape must be vertical, build_and_hold, build_horizontal, or s_shape")
        for name, value in (
            ("kickoff_md_m", self.kickoff_md_m),
            ("build_rate_deg_per_30m", self.build_rate_deg_per_30m),
            ("target_inclination_deg", self.target_inclination_deg),
            ("azimuth_deg", self.azimuth_deg),
            ("lateral_length_m", self.lateral_length_m),
            ("hold_length_m", self.hold_length_m),
        ):
            if not is_finite_real(value):
                raise ValueError(f"{name} must be finite")
        if self.kickoff_md_m < 0.0 or self.lateral_length_m < 0.0 or self.hold_length_m < 0.0:
            raise ValueError("lengths must be non-negative")
        if self.shape != "vertical" and self.build_rate_deg_per_30m <= 0.0:
            raise ValueError("build_rate_deg_per_30m must be positive for a directional plan")
        if not 0.0 <= self.target_inclination_deg < 180.0:
            raise ValueError("target_inclination_deg must be in [0, 180)")
        if not is_nonnegative_int(self.seed):
            raise ValueError("seed must be a non-negative integer")


def generate_well_plan(config: GeneratedWellPlanConfig) -> WellPlan:
    """Generate a deterministic, simple directional simulator scenario.

    ``seed`` is retained in configuration/metadata for reproducibility.  The
    current generator intentionally has no random choices; identical explicit
    constraints produce identical inspectable station tables for every seed.
    """

    source_id = "ASSUMED"
    azimuth = math.radians(config.azimuth_deg)
    target_inc = math.radians(
        90.0 if config.shape == "build_horizontal" else config.target_inclination_deg
    )
    stations: list[DirectionalStation] = [
        DirectionalStation(0.0, 0.0, azimuth, source_id=source_id)
    ]

    def add(md_m: float, inclination_rad: float) -> None:
        if md_m > stations[-1].md_m:
            stations.append(DirectionalStation(md_m, inclination_rad, azimuth, source_id=source_id))

    if config.shape == "vertical":
        add(config.kickoff_md_m + config.hold_length_m + config.lateral_length_m, 0.0)
    else:
        add(config.kickoff_md_m, 0.0)
        build_length = math.degrees(target_inc) / config.build_rate_deg_per_30m * 30.0
        build_end = config.kickoff_md_m + build_length
        add(build_end, target_inc)
        if config.shape == "s_shape":
            # A symmetric return-to-vertical is a transparent generic S-shape,
            # not an optimized anti-collision or target-placement design.
            drop_end = build_end + build_length
            add(drop_end, 0.0)
            add(drop_end + config.hold_length_m + config.lateral_length_m, 0.0)
        else:
            add(build_end + config.hold_length_m + config.lateral_length_m, target_inc)
    if len(stations) < 2:
        # A zero-length user request is invalid for a usable generated plan.
        raise ValueError("generated plan must contain a positive MD interval")
    return WellPlan(
        name=f"generated-{config.shape}-seed-{config.seed}",
        stations=tuple(stations),
        source_id=source_id,
    )


def _dogleg_angle(i1: float, a1: float, i2: float, a2: float) -> float:
    dot = (
        math.cos(i1) * math.cos(i2)
        + math.sin(i1) * math.sin(i2) * math.cos(angular_difference_rad(a2, a1))
    )
    return math.acos(max(-1.0, min(1.0, dot)))


def _ratio_factor(dogleg_rad: float) -> float:
    if not is_finite_real(dogleg_rad) or dogleg_rad < 0.0:
        raise ValueError("dogleg_rad must be finite and non-negative")
    if dogleg_rad >= math.pi - _REVERSAL_TOLERANCE_RAD:
        raise ValueError("minimum-curvature ratio factor is undefined at a 180-degree reversal")
    if dogleg_rad < _PARALLEL_TOLERANCE_RAD:
        squared = dogleg_rad * dogleg_rad
        return 1.0 + squared / 12.0 + squared * squared / 120.0
    return 2.0 * math.tan(0.5 * dogleg_rad) / dogleg_rad


def _normalize(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = math.sqrt(sum(component * component for component in vector))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError("direction vector must be finite and non-zero")
    return tuple(component / norm for component in vector)  # type: ignore[return-value]


def _slerp(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    fraction: float,
) -> tuple[float, float, float]:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("interpolation fraction must be in [0, 1]")
    start = _normalize(start)
    end = _normalize(end)
    cosine = max(-1.0, min(1.0, sum(a * b for a, b in zip(start, end))))
    angle = math.acos(cosine)
    if angle >= math.pi - _REVERSAL_TOLERANCE_RAD:
        raise ValueError("trajectory interpolation is undefined for a 180-degree reversal")
    if angle < _PARALLEL_TOLERANCE_RAD:
        return _normalize(tuple((1.0 - fraction) * a + fraction * b for a, b in zip(start, end)))  # type: ignore[arg-type]
    sine = math.sin(angle)
    start_weight = math.sin((1.0 - fraction) * angle) / sine
    end_weight = math.sin(fraction * angle) / sine
    return _normalize(tuple(start_weight * a + end_weight * b for a, b in zip(start, end)))  # type: ignore[arg-type]
