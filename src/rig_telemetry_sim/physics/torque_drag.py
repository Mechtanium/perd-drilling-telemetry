"""Replaceable quasi-static soft-string torque-and-drag model.

The default model is deliberately a segmented soft-string approximation: the
drillstring follows the trajectory centreline, wall contact is represented by
gravity-normal and curvature-normal components, and Coulomb friction acts
opposite the selected operational motion.  It is not a stiff-string, buckling,
or distributed torsional-dynamics solver.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Protocol, runtime_checkable

from .._validation import is_finite_real, is_nonnegative_int
from ..config import FluidConfig
from ..models import DrillStringAssembly
from ..trajectory import (
    MinimumCurvatureTrajectory,
    Trajectory,
    TrajectoryCalculator,
    TrajectoryStation,
    tangent_from_orientation,
)


class TorqueDragMode(str, Enum):
    """Motion state controlling axial-friction direction and rotary demand."""

    PICKUP = "pickup"
    SLACKOFF = "slackoff"
    ROTATING = "rotating"
    SLIDING = "sliding"


@dataclass(frozen=True)
class TorqueDragConfig:
    """Inputs for the reference soft-string approximation.

    Friction factors are scenario calibration inputs, not universal constants.
    The 30 m segmentation ceiling is a numerical discretization parameter;
    geometry is otherwise calculated directly from trajectory stations.
    """

    axial_friction_factor: float = 0.25
    rotational_friction_factor: float | None = None
    maximum_segment_length_m: float = 30.0

    def __post_init__(self) -> None:
        for name, value in (("axial_friction_factor", self.axial_friction_factor),):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if (
            not is_finite_real(self.maximum_segment_length_m)
            or self.maximum_segment_length_m <= 0.0
        ):
            raise ValueError("maximum_segment_length_m must be finite and positive")
        if self.rotational_friction_factor is not None and (
            not is_finite_real(self.rotational_friction_factor)
            or self.rotational_friction_factor < 0.0
        ):
            raise ValueError("rotational_friction_factor must be finite and non-negative")

    @property
    def effective_rotational_friction_factor(self) -> float:
        return (
            self.axial_friction_factor
            if self.rotational_friction_factor is None
            else self.rotational_friction_factor
        )


@dataclass(frozen=True)
class TorqueDragInput:
    """Narrow physical input contract for a torque-and-drag calculation.

    ``nominal_bit_wob_n`` is the vertical/frictionless axial model's available
    WOB for the commanded set-down.  In a slide, the reference model deducts
    axial wall drag before applying the bit boundary; in the vertical limit no
    wall force exists and it returns this value exactly.
    """

    trajectory: Trajectory
    trajectory_calculator: TrajectoryCalculator
    bit_md_m: float
    string_assembly: DrillStringAssembly
    fluid_config: FluidConfig
    nominal_bit_wob_n: float
    bit_torque_nm: float
    mode: TorqueDragMode
    steel_density_kg_per_m3: float = 7_850.0
    # Surface RPM is not used to invent a speed-dependent friction law in the
    # Coulomb approximation.  It supplies only the direction of the signed
    # contact reaction retained for diagnostics; legacy positive-only rotary
    # control continues to consume the non-negative demand magnitude.
    surface_rpm: float = 0.0
    # Internal coordinator-owned cache identity.  These values describe only
    # immutable path geometry; they never authorize reuse of a force result.
    # Direct/custom callers leave them unset and therefore receive an
    # uncached calculation.
    geometry_owner_token: object | None = field(default=None, repr=False, compare=False)
    trajectory_geometry_revision: int | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    trajectory_prefix_revision: int | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    tubular_topology_revision: int | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        for name, value in (
            ("bit_md_m", self.bit_md_m),
            ("steel_density_kg_per_m3", self.steel_density_kg_per_m3),
            ("nominal_bit_wob_n", self.nominal_bit_wob_n),
            ("bit_torque_nm", self.bit_torque_nm),
        ):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not is_finite_real(self.surface_rpm):
            raise ValueError("surface_rpm must be finite")
        cache_fields = (
            self.geometry_owner_token,
            self.trajectory_geometry_revision,
            self.trajectory_prefix_revision,
            self.tubular_topology_revision,
        )
        if any(value is None for value in cache_fields) and any(
            value is not None for value in cache_fields
        ):
            raise ValueError(
                "geometry owner, trajectory revision, prefix revision, and topology revision must be supplied together"
            )
        if self.trajectory_geometry_revision is not None and not is_nonnegative_int(
            self.trajectory_geometry_revision
        ):
            raise ValueError("trajectory_geometry_revision must be a non-negative integer")
        if self.tubular_topology_revision is not None and not is_nonnegative_int(
            self.tubular_topology_revision
        ):
            raise ValueError("tubular_topology_revision must be a non-negative integer")
        if self.trajectory_prefix_revision is not None and not is_nonnegative_int(
            self.trajectory_prefix_revision
        ):
            raise ValueError("trajectory_prefix_revision must be a non-negative integer")
        if self.bit_md_m < self.trajectory.start_md_m or self.bit_md_m > self.trajectory.end_md_m:
            raise ValueError("bit_md_m must lie within trajectory coverage")


@dataclass(frozen=True)
class TorqueDragResult:
    """Resolved load-transfer summary consumed by the plant surface seams.

    A result may carry bounded values with ``valid=False`` when a model has
    reached an applicability limit. The coordinator records that status in
    physical truth; it does not reinterpret a custom model's equations or
    silently replace its outputs with the reference implementation.
    """

    surface_hookload_n: float
    actual_bit_wob_n: float
    surface_reflected_torque_nm: float
    total_normal_force_n: float
    axial_friction_force_n: float
    rotational_friction_torque_nm: float
    segment_count: int
    valid: bool = True
    limit_reason: str | None = None
    # Signed wellbore-contact reaction acting on the rotating string.  The
    # existing surface-drive seam retains the matching non-negative demand
    # magnitude in ``rotational_friction_torque_nm`` for forward-only rotary
    # capability checks.
    rotational_reaction_torque_nm: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("surface_hookload_n", self.surface_hookload_n),
            ("actual_bit_wob_n", self.actual_bit_wob_n),
            ("surface_reflected_torque_nm", self.surface_reflected_torque_nm),
            ("total_normal_force_n", self.total_normal_force_n),
            ("axial_friction_force_n", self.axial_friction_force_n),
            ("rotational_friction_torque_nm", self.rotational_friction_torque_nm),
        ):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not is_nonnegative_int(self.segment_count):
            raise ValueError("segment_count must be a non-negative integer")
        if not isinstance(self.valid, bool):
            raise ValueError("valid must be a bool")
        if self.limit_reason is not None and (
            not isinstance(self.limit_reason, str) or not self.limit_reason
        ):
            raise ValueError("limit_reason must be a non-empty string when provided")
        if not self.valid and self.limit_reason is None:
            raise ValueError("invalid torque-and-drag results must provide a limit_reason")
        if not is_finite_real(self.rotational_reaction_torque_nm):
            raise ValueError("rotational_reaction_torque_nm must be finite")


@runtime_checkable
class TorqueAndDragModel(Protocol):
    """Replaceable boundary between trajectory geometry and plant reactions."""

    model_id: str

    def calculate(self, inputs: TorqueDragInput) -> TorqueDragResult: ...


def validate_torque_drag_result(result: object) -> TorqueDragResult:
    """Validate an extension result before it can enter global plant state."""

    if not isinstance(result, TorqueDragResult):
        raise ValueError("TorqueAndDragModel.calculate must return TorqueDragResult")
    # Dataclass construction already checks fields; this explicit boundary
    # makes duck-typed custom returns fail before output projection.
    return result


@dataclass(frozen=True)
class _StringPathSegment:
    start: TrajectoryStation
    end: TrajectoryStation
    linear_weight_n_per_m: float
    outer_diameter_m: float

    @property
    def length_m(self) -> float:
        return self.end.md_m - self.start.md_m


@dataclass(frozen=True)
class _GeometryCacheEntry:
    """One bounded exact-boundary path-geometry memo."""

    owner_token: object
    trajectory_revision: int
    trajectory_prefix_revision: int
    tubular_topology_revision: int
    trajectory: Trajectory
    bit_md_m: float
    string_assembly: DrillStringAssembly
    trajectory_calculator: TrajectoryCalculator
    maximum_segment_length_m: float
    segments: tuple[_StringPathSegment, ...]


@dataclass(frozen=True)
class _TrajectoryGeometryPiece:
    """One numerically segmented path piece before tubular properties."""

    start: TrajectoryStation
    end: TrajectoryStation


@dataclass(frozen=True)
class _CompiledTrajectorySegment:
    """Immutable discretization of one source trajectory interval."""

    start: TrajectoryStation
    end: TrajectoryStation
    pieces: tuple[_TrajectoryGeometryPiece, ...]


@dataclass(frozen=True)
class _CompiledGeometryCacheEntry:
    """Bounded current-path prefix; dynamic force and tubular splits are absent."""

    owner_token: object
    trajectory_prefix_revision: int
    tubular_topology_revision: int
    string_assembly: DrillStringAssembly
    trajectory_calculator: TrajectoryCalculator
    maximum_segment_length_m: float
    source_segments: tuple[_CompiledTrajectorySegment, ...]


class SoftStringTorqueAndDrag:
    """Reference soft-string model with explicit signs and vertical limit.

    The model integrates *from bit to surface*, using tension-positive axial
    force.  For an interval, the vertical/projection weight contribution is
    ``w_b L cos(I)``.  The wall-normal magnitude combines the gravity normal
    ``w_b L sin(I)`` and the small-angle curvature normal ``|T| dogleg`` in
    quadrature.  This avoids cancellation/negative contact force while keeping
    the two explicitly scoped soft-string mechanisms visible.
    """

    model_id = "soft-string-quasistatic-v1"

    def __init__(self, config: TorqueDragConfig | None = None) -> None:
        self.config = config or TorqueDragConfig()
        self._geometry_cache: _GeometryCacheEntry | None = None
        self._geometry_cache_hits = 0
        self._geometry_cache_misses = 0
        self._compiled_geometry_cache: _CompiledGeometryCacheEntry | None = None
        self._compiled_prefix_reuses = 0
        self._compiled_source_rebuilds = 0

    def calculate(self, inputs: TorqueDragInput) -> TorqueDragResult:
        segments = self._path_segments(inputs)
        buoyancy_factor = 1.0 - (
            inputs.fluid_config.density_kg_per_m3 / inputs.steel_density_kg_per_m3
        )
        # Retain the Phase 5 buoyancy convention by receiving the steel density
        # from its axial configuration rather than introducing a hidden model
        # constant.  A density at/above the string material density is outside
        # this open-tubular approximation.
        if not 0.0 < buoyancy_factor <= 1.0:
            raise ValueError("fluid density is outside the soft-string buoyancy range")

        actual_wob = inputs.nominal_bit_wob_n
        # In sliding/slack-off operation, estimate contact drag against the
        # frictionless commanded WOB, then deduct it.  Re-evaluate once so
        # curvature normal uses the resolved bit compression.  Rotary has no
        # axial sliding friction in this reduced model.
        iterations = 2 if inputs.mode in {TorqueDragMode.SLACKOFF, TorqueDragMode.SLIDING} else 1
        integration: tuple[float, float, float, float] | None = None
        for _ in range(iterations):
            integration = self._integrate(segments, buoyancy_factor, actual_wob, inputs.mode)
            _, total_normal, axial_friction, rotational_torque = integration
            if inputs.mode in {TorqueDragMode.SLACKOFF, TorqueDragMode.SLIDING}:
                actual_wob = max(0.0, inputs.nominal_bit_wob_n - axial_friction)
        if integration is None:  # pragma: no cover - loop has at least one pass
            raise RuntimeError("soft-string torque-and-drag integration did not execute")
        surface_hookload, total_normal, axial_friction, rotational_torque = self._integrate(
            segments,
            buoyancy_factor,
            actual_wob,
            inputs.mode,
        )
        active_rotational_torque = (
            rotational_torque if abs(inputs.surface_rpm) > 1.0e-9 else 0.0
        )
        surface_torque = 0.0
        if inputs.mode == TorqueDragMode.ROTATING:
            surface_torque = inputs.bit_torque_nm + active_rotational_torque
        limit_reasons: list[str] = []
        if actual_wob == 0.0 and inputs.nominal_bit_wob_n > 0.0:
            limit_reasons.append("axial_drag_exceeds_nominal_wob")
        if surface_hookload < 0.0:
            # The reference soft-string relation is tension-only. A negative
            # wellhead value means the imposed load would require compressive
            # string mechanics/buckling treatment, which this model excludes.
            limit_reasons.append("surface_compression_unsupported")
        return TorqueDragResult(
            surface_hookload_n=max(0.0, surface_hookload),
            actual_bit_wob_n=actual_wob,
            surface_reflected_torque_nm=surface_torque,
            total_normal_force_n=total_normal,
            axial_friction_force_n=axial_friction,
            rotational_friction_torque_nm=active_rotational_torque,
            segment_count=len(segments),
            valid=not limit_reasons,
            limit_reason=(None if not limit_reasons else ";".join(limit_reasons)),
            rotational_reaction_torque_nm=(
                0.0
                if abs(inputs.surface_rpm) <= 1.0e-9
                else -math.copysign(active_rotational_torque, inputs.surface_rpm)
            ),
        )

    def _path_segments(
        self,
        inputs: TorqueDragInput,
    ) -> tuple[_StringPathSegment, ...]:
        """Reuse one exact immutable geometry boundary, never a load result."""

        cache_eligible = (
            inputs.geometry_owner_token is not None
            and inputs.trajectory_geometry_revision is not None
            and inputs.trajectory_prefix_revision is not None
            and inputs.tubular_topology_revision is not None
            and type(inputs.trajectory_calculator) is MinimumCurvatureTrajectory
        )
        cached = self._geometry_cache
        if (
            cache_eligible
            and cached is not None
            and cached.owner_token is inputs.geometry_owner_token
            and cached.trajectory_revision == inputs.trajectory_geometry_revision
            and cached.trajectory_prefix_revision
            == inputs.trajectory_prefix_revision
            and cached.tubular_topology_revision
            == inputs.tubular_topology_revision
            and cached.trajectory is inputs.trajectory
            and cached.bit_md_m == inputs.bit_md_m
            and cached.string_assembly is inputs.string_assembly
            and cached.trajectory_calculator is inputs.trajectory_calculator
            and cached.maximum_segment_length_m
            == self.config.maximum_segment_length_m
        ):
            self._geometry_cache_hits += 1
            return cached.segments

        if cache_eligible:
            segments = self._path_segments_from_compiled_prefix(inputs)
        else:
            segments = _string_path_segments(
                inputs,
                self.config.maximum_segment_length_m,
            )
        self._geometry_cache_misses += 1
        if cache_eligible:
            self._geometry_cache = _GeometryCacheEntry(
                owner_token=inputs.geometry_owner_token,
                trajectory_revision=inputs.trajectory_geometry_revision,
                trajectory_prefix_revision=inputs.trajectory_prefix_revision,
                tubular_topology_revision=inputs.tubular_topology_revision,
                trajectory=inputs.trajectory,
                bit_md_m=inputs.bit_md_m,
                string_assembly=inputs.string_assembly,
                trajectory_calculator=inputs.trajectory_calculator,
                maximum_segment_length_m=self.config.maximum_segment_length_m,
                segments=segments,
            )
        else:
            # A custom/direct call must not leave an older coordinator entry
            # apparently current across an ungoverned geometry evaluation.
            self._geometry_cache = None
            self._compiled_geometry_cache = None
        return segments

    def _path_segments_from_compiled_prefix(
        self,
        inputs: TorqueDragInput,
    ) -> tuple[_StringPathSegment, ...]:
        """Reuse unchanged historical interpolation while rebuilding the live suffix.

        The retained entry is exactly the currently represented path, so memory
        is O(current geometry), not O(number of physics steps). Tubular boundary
        locations still move with the bit and are inserted on every call.
        """

        cached = self._compiled_geometry_cache
        cache_matches_owner = (
            cached is not None
            and cached.owner_token is inputs.geometry_owner_token
            and cached.tubular_topology_revision
            == inputs.tubular_topology_revision
            and cached.string_assembly is inputs.string_assembly
            and cached.trajectory_calculator is inputs.trajectory_calculator
            and cached.maximum_segment_length_m
            == self.config.maximum_segment_length_m
            and cached.trajectory_prefix_revision
            == inputs.trajectory_prefix_revision
        )
        previous = cached.source_segments if cache_matches_owner else ()
        trajectory_segments = inputs.trajectory.segments_to_md(
            inputs.bit_md_m,
            inputs.trajectory_calculator,
        )
        compiled: list[_CompiledTrajectorySegment] = []
        for index, trajectory_segment in enumerate(trajectory_segments):
            prior = previous[index] if index < len(previous) else None
            if (
                prior is not None
                and prior.start == trajectory_segment.start
                and prior.end == trajectory_segment.end
            ):
                compiled.append(prior)
                self._compiled_prefix_reuses += 1
                continue
            compiled.append(
                _compile_trajectory_segment(
                    trajectory_segment.start,
                    trajectory_segment.end,
                    inputs.trajectory,
                    inputs.trajectory_calculator,
                    self.config.maximum_segment_length_m,
                )
            )
            self._compiled_source_rebuilds += 1
        source_segments = tuple(compiled)
        self._compiled_geometry_cache = _CompiledGeometryCacheEntry(
            owner_token=inputs.geometry_owner_token,
            trajectory_prefix_revision=inputs.trajectory_prefix_revision,
            tubular_topology_revision=inputs.tubular_topology_revision,
            string_assembly=inputs.string_assembly,
            trajectory_calculator=inputs.trajectory_calculator,
            maximum_segment_length_m=self.config.maximum_segment_length_m,
            source_segments=source_segments,
        )
        return _apply_tubular_geometry(inputs, source_segments)

    @property
    def geometry_cache_stats(self) -> tuple[int, int]:
        """Return internal hit/miss counters for profiling and regression tests."""

        return self._geometry_cache_hits, self._geometry_cache_misses

    @property
    def compiled_geometry_stats(self) -> tuple[int, int]:
        """Return reused/rebuilt source-interval counts for profiling."""

        return self._compiled_prefix_reuses, self._compiled_source_rebuilds

    def _integrate(
        self,
        segments: tuple[_StringPathSegment, ...],
        buoyancy_factor: float,
        bit_wob_n: float,
        mode: TorqueDragMode,
    ) -> tuple[float, float, float, float]:
        tension_n = -bit_wob_n
        total_normal_n = 0.0
        total_axial_friction_n = 0.0
        total_rotational_torque_nm = 0.0
        axial_sign = {
            TorqueDragMode.PICKUP: 1.0,
            TorqueDragMode.SLACKOFF: -1.0,
            TorqueDragMode.SLIDING: -1.0,
            TorqueDragMode.ROTATING: 0.0,
        }[mode]
        for segment in reversed(segments):
            length = segment.length_m
            if length <= 0.0:
                continue
            start_i = segment.start.inclination_rad
            end_i = segment.end.inclination_rad
            mid_inclination = 0.5 * (start_i + end_i)
            buoyed_weight_n = buoyancy_factor * segment.linear_weight_n_per_m * length
            axial_weight_n = buoyed_weight_n * math.cos(mid_inclination)
            gravity_normal_n = abs(buoyed_weight_n * math.sin(mid_inclination))
            average_tension_n = abs(tension_n + 0.5 * axial_weight_n)
            # ``TrajectoryStation.dogleg_angle_rad`` describes the interval
            # ending at that station, which can be the whole source interval
            # when a path is resampled for numerical integration. Resolve the
            # local tangent change here so subdividing a curved interval does
            # not spuriously apply its cumulative dogleg to every piece.
            curvature_normal_n = average_tension_n * _segment_dogleg_rad(segment)
            normal_n = math.hypot(gravity_normal_n, curvature_normal_n)
            axial_friction_n = self.config.axial_friction_factor * normal_n
            rotational_torque_nm = (
                self.config.effective_rotational_friction_factor
                * normal_n
                * (segment.outer_diameter_m / 2.0)
            )
            tension_n += axial_weight_n + axial_sign * axial_friction_n
            total_normal_n += normal_n
            total_axial_friction_n += axial_friction_n
            total_rotational_torque_nm += rotational_torque_nm
        return (
            tension_n,
            total_normal_n,
            total_axial_friction_n,
            total_rotational_torque_nm,
        )


def _string_path_segments(
    inputs: TorqueDragInput,
    maximum_segment_length_m: float,
) -> tuple[_StringPathSegment, ...]:
    trajectory_segments = inputs.trajectory.segments_to_md(
        inputs.bit_md_m,
        inputs.trajectory_calculator,
    )
    result: list[_StringPathSegment] = []
    for trajectory_segment in trajectory_segments:
        pieces = max(1, math.ceil(trajectory_segment.length_m / maximum_segment_length_m))
        boundaries = {
            trajectory_segment.start.md_m,
            trajectory_segment.end.md_m,
            *(
                trajectory_segment.start.md_m
                + piece * trajectory_segment.length_m / pieces
                for piece in range(1, pieces)
            ),
        }
        # A tubular-property boundary is physical geometry, not merely a
        # numerical preference. Split there even when the trajectory segment
        # is otherwise shorter than the chosen soft-string discretization.
        for component_bottom_m in inputs.string_assembly.component_bottoms_m[:-1]:
            boundary_md = inputs.bit_md_m - component_bottom_m
            if trajectory_segment.start.md_m < boundary_md < trajectory_segment.end.md_m:
                boundaries.add(boundary_md)
        ordered_boundaries = sorted(boundaries)
        for start_md, end_md in zip(ordered_boundaries, ordered_boundaries[1:]):
            start = inputs.trajectory_calculator.interpolate(inputs.trajectory, start_md)
            end = inputs.trajectory_calculator.interpolate(inputs.trajectory, end_md)
            midpoint_from_bit_m = inputs.bit_md_m - 0.5 * (start_md + end_md)
            component = _component_from_bit(inputs.string_assembly, midpoint_from_bit_m)
            result.append(
                _StringPathSegment(
                    start=start,
                    end=end,
                    linear_weight_n_per_m=component.air_linear_weight_n_per_m,
                    outer_diameter_m=component.outer_diameter_m,
                )
            )
    return tuple(result)


def _compile_trajectory_segment(
    start: TrajectoryStation,
    end: TrajectoryStation,
    trajectory: Trajectory,
    calculator: TrajectoryCalculator,
    maximum_segment_length_m: float,
) -> _CompiledTrajectorySegment:
    """Compile only trajectory-owned numerical boundaries for one interval."""

    length_m = end.md_m - start.md_m
    pieces = max(1, math.ceil(length_m / maximum_segment_length_m))
    boundaries = sorted(
        {
            start.md_m,
            end.md_m,
            *(
                start.md_m + piece * length_m / pieces
                for piece in range(1, pieces)
            ),
        }
    )
    geometry = tuple(
        _TrajectoryGeometryPiece(
            start=calculator.interpolate(trajectory, start_md),
            end=calculator.interpolate(trajectory, end_md),
        )
        for start_md, end_md in zip(boundaries, boundaries[1:])
    )
    return _CompiledTrajectorySegment(start=start, end=end, pieces=geometry)


def _apply_tubular_geometry(
    inputs: TorqueDragInput,
    source_segments: tuple[_CompiledTrajectorySegment, ...],
) -> tuple[_StringPathSegment, ...]:
    """Insert moving component boundaries and properties into compiled geometry."""

    component_boundaries = tuple(
        inputs.bit_md_m - component_bottom_m
        for component_bottom_m in inputs.string_assembly.component_bottoms_m[:-1]
    )
    result: list[_StringPathSegment] = []
    for source in source_segments:
        for piece in source.pieces:
            boundaries = {
                piece.start.md_m,
                piece.end.md_m,
                *(
                    boundary_md
                    for boundary_md in component_boundaries
                    if piece.start.md_m < boundary_md < piece.end.md_m
                ),
            }
            ordered_boundaries = sorted(boundaries)
            for start_md, end_md in zip(ordered_boundaries, ordered_boundaries[1:]):
                start = (
                    piece.start
                    if start_md == piece.start.md_m
                    else inputs.trajectory_calculator.interpolate(inputs.trajectory, start_md)
                )
                end = (
                    piece.end
                    if end_md == piece.end.md_m
                    else inputs.trajectory_calculator.interpolate(inputs.trajectory, end_md)
                )
                midpoint_from_bit_m = inputs.bit_md_m - 0.5 * (start_md + end_md)
                component = _component_from_bit(inputs.string_assembly, midpoint_from_bit_m)
                result.append(
                    _StringPathSegment(
                        start=start,
                        end=end,
                        linear_weight_n_per_m=component.air_linear_weight_n_per_m,
                        outer_diameter_m=component.outer_diameter_m,
                    )
                )
    return tuple(result)


def _segment_dogleg_rad(segment: _StringPathSegment) -> float:
    """Return the tangent change over this integration piece only."""

    start = tangent_from_orientation(
        segment.start.inclination_rad,
        segment.start.azimuth_rad,
    )
    end = tangent_from_orientation(
        segment.end.inclination_rad,
        segment.end.azimuth_rad,
    )
    dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(start, end))))
    return math.acos(dot)


def _component_from_bit(assembly: DrillStringAssembly, distance_from_bit_m: float):
    if distance_from_bit_m < -1.0e-9 or distance_from_bit_m > assembly.available_length_m:
        raise ValueError("represented drillstring does not cover requested trajectory depth")
    # DrillStringAssembly owns this immutable cumulative-length index. Using
    # it here preserves the inclusive lower-component boundary convention of
    # the original scan while avoiding O(path_segments × components) work.
    index = bisect_left(
        assembly.component_bottoms_m,
        max(0.0, distance_from_bit_m),
    )
    return assembly.components_from_bit[min(index, len(assembly.components_from_bit) - 1)]
