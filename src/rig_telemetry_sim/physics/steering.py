"""Replaceable bent-motor steering and transparent plan-following control."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol, runtime_checkable

from .._validation import is_finite_real
from ..config import DrillingMode
from ..trajectory import (
    DirectionalStation,
    MinimumCurvatureTrajectory,
    Trajectory,
    TrajectoryCalculator,
    TrajectoryStation,
    orientation_from_tangent,
    tangent_from_orientation,
    validate_trajectory,
    validate_trajectory_station,
    wrap_azimuth_rad,
)


@dataclass(frozen=True)
class SteeringConfig:
    """Reference bent-motor steering-tendency parameters.

    The slide dogleg rate and efficiency are explicitly calibrated scenario
    inputs; they do not claim a particular motor bend, BHA, formation, or
    field calibration.  Rotary tendency is separately specified so continuous
    rotation does not silently use the slide steering response.
    """

    slide_dogleg_deg_per_30m: float = 3.0
    rotary_dogleg_fraction: float = 0.0
    steering_efficiency: float = 0.75
    gravity_toolface_min_inclination_deg: float = 3.0

    def __post_init__(self) -> None:
        for name, value in (
            ("slide_dogleg_deg_per_30m", self.slide_dogleg_deg_per_30m),
            ("rotary_dogleg_fraction", self.rotary_dogleg_fraction),
            ("steering_efficiency", self.steering_efficiency),
            ("gravity_toolface_min_inclination_deg", self.gravity_toolface_min_inclination_deg),
        ):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.rotary_dogleg_fraction > 1.0:
            raise ValueError("rotary_dogleg_fraction must be at most one")
        if self.steering_efficiency > 1.0:
            raise ValueError("steering_efficiency must be at most one")

    @property
    def slide_dogleg_rad_per_m(self) -> float:
        return math.radians(self.slide_dogleg_deg_per_30m) / 30.0


@dataclass(frozen=True)
class SteeringInput:
    """Physical directional state and operational intent for one drilled step."""

    inclination_rad: float
    azimuth_rad: float
    toolface_rad: float
    toolface_reference: str
    drilled_distance_m: float
    drilling_mode: DrillingMode

    def __post_init__(self) -> None:
        if not is_finite_real(self.inclination_rad) or not 0.0 <= self.inclination_rad <= math.pi:
            raise ValueError("inclination_rad must be in [0, pi]")
        if not is_finite_real(self.azimuth_rad) or not is_finite_real(self.toolface_rad):
            raise ValueError("azimuth and toolface must be finite")
        if not is_finite_real(self.drilled_distance_m) or self.drilled_distance_m < 0.0:
            raise ValueError("drilled_distance_m must be finite and non-negative")
        if self.toolface_reference not in {"gravity", "magnetic"}:
            raise ValueError("toolface_reference must be gravity or magnetic")
        if not isinstance(self.drilling_mode, DrillingMode):
            raise ValueError("drilling_mode must be a DrillingMode")


@dataclass(frozen=True)
class SteeringUpdate:
    """The steering-model response; this is not a forced plan correction."""

    inclination_rad: float
    azimuth_rad: float
    dogleg_angle_rad: float
    toolface_reference_used: str

    def __post_init__(self) -> None:
        if not is_finite_real(self.inclination_rad) or not 0.0 <= self.inclination_rad <= math.pi:
            raise ValueError("inclination_rad must be in [0, pi]")
        if not is_finite_real(self.azimuth_rad) or not is_finite_real(self.dogleg_angle_rad):
            raise ValueError("azimuth_rad and dogleg_angle_rad must be finite")
        if self.dogleg_angle_rad < 0.0:
            raise ValueError("dogleg_angle_rad must be non-negative")
        if self.toolface_reference_used not in {"gravity", "magnetic"}:
            raise ValueError("toolface_reference_used must be gravity or magnetic")


@runtime_checkable
class SteeringModel(Protocol):
    """Replaceable physical steering-tendency boundary."""

    model_id: str

    def advance(self, inputs: SteeringInput) -> SteeringUpdate: ...


class BentMotorSteering:
    """Gravity/magnetic toolface reduced-order bent-motor steering model."""

    model_id = "reference-bent-motor-toolface-v1"

    def __init__(self, config: SteeringConfig | None = None) -> None:
        self.config = config or SteeringConfig()

    def advance(self, inputs: SteeringInput) -> SteeringUpdate:
        if inputs.drilled_distance_m == 0.0:
            return SteeringUpdate(
                inputs.inclination_rad,
                wrap_azimuth_rad(inputs.azimuth_rad),
                0.0,
                self._reference_used(inputs),
            )
        multiplier = (
            1.0
            if inputs.drilling_mode == DrillingMode.SLIDE
            else self.config.rotary_dogleg_fraction
            if inputs.drilling_mode in {DrillingMode.ROTARY, DrillingMode.MOTOR_ROTATE}
            else 0.0
        )
        dogleg = (
            self.config.slide_dogleg_rad_per_m
            * self.config.steering_efficiency
            * multiplier
            * inputs.drilled_distance_m
        )
        tangent = tangent_from_orientation(inputs.inclination_rad, inputs.azimuth_rad)
        reference, right, reference_used = _toolface_basis(
            tangent,
            inputs.inclination_rad,
            inputs.toolface_reference,
            math.radians(self.config.gravity_toolface_min_inclination_deg),
        )
        toolface = wrap_azimuth_rad(inputs.toolface_rad)
        deflection = tuple(
            math.cos(toolface) * reference[index] + math.sin(toolface) * right[index]
            for index in range(3)
        )
        next_tangent = tuple(
            math.cos(dogleg) * tangent[index] + math.sin(dogleg) * deflection[index]
            for index in range(3)
        )
        inclination, azimuth = orientation_from_tangent(
            next_tangent,
            azimuth_fallback_rad=inputs.azimuth_rad,
        )
        return SteeringUpdate(inclination, azimuth, dogleg, reference_used)

    def _reference_used(self, inputs: SteeringInput) -> str:
        return (
            "gravity"
            if inputs.toolface_reference == "gravity"
            and inputs.inclination_rad >= math.radians(self.config.gravity_toolface_min_inclination_deg)
            else "magnetic"
        )


@dataclass(frozen=True)
class DirectionalControllerConfig:
    """Transparent rule-based plan-following policy configuration."""

    lookahead_m: float = 30.0
    slide_threshold_deg: float = 0.25
    slide_exit_threshold_deg: float | None = None
    rotary_mode: DrillingMode = DrillingMode.MOTOR_ROTATE

    def __post_init__(self) -> None:
        if not is_finite_real(self.lookahead_m) or self.lookahead_m <= 0.0:
            raise ValueError("lookahead_m must be finite and positive")
        if not is_finite_real(self.slide_threshold_deg) or self.slide_threshold_deg < 0.0:
            raise ValueError("slide_threshold_deg must be finite and non-negative")
        if self.slide_exit_threshold_deg is not None:
            if (
                not is_finite_real(self.slide_exit_threshold_deg)
                or self.slide_exit_threshold_deg < 0.0
                or self.slide_exit_threshold_deg > self.slide_threshold_deg
            ):
                raise ValueError(
                    "slide_exit_threshold_deg must be finite and in "
                    "[0, slide_threshold_deg]"
                )
        if self.rotary_mode not in {DrillingMode.ROTARY, DrillingMode.MOTOR_ROTATE}:
            raise ValueError("rotary_mode must be ROTARY or MOTOR_ROTATE")


@dataclass(frozen=True)
class DirectionalDecision:
    """Control intent selected from plan-versus-actual orientation error."""

    drilling_mode: DrillingMode
    toolface_rad: float
    toolface_reference: str
    orientation_error_rad: float


@runtime_checkable
class DirectionalController(Protocol):
    """Replaceable plan-following policy; it does not change trajectory truth."""

    model_id: str

    def decide(
        self,
        actual: TrajectoryStation,
        planned: Trajectory,
        calculator: TrajectoryCalculator,
    ) -> DirectionalDecision: ...


class RuleBasedDirectionalController:
    """Use local orientation error to choose rotate/slide and a toolface."""

    model_id = "rule-based-plan-following-v1"

    def __init__(self, config: DirectionalControllerConfig | None = None) -> None:
        self.config = config or DirectionalControllerConfig()
        self._selected_mode: DrillingMode | None = None

    def decide(
        self,
        actual: TrajectoryStation,
        planned: Trajectory,
        calculator: TrajectoryCalculator,
    ) -> DirectionalDecision:
        target_md = min(actual.md_m + self.config.lookahead_m, planned.end_md_m)
        if target_md < planned.start_md_m:
            target_md = planned.start_md_m
        target = calculator.interpolate(planned, target_md)
        current_tangent = tangent_from_orientation(actual.inclination_rad, actual.azimuth_rad)
        target_tangent = tangent_from_orientation(target.inclination_rad, target.azimuth_rad)
        cosine = max(-1.0, min(1.0, sum(a * b for a, b in zip(current_tangent, target_tangent))))
        error = math.acos(cosine)
        reference, right, reference_used = _toolface_basis(
            current_tangent,
            actual.inclination_rad,
            "gravity",
            math.radians(3.0),
        )
        # Component in the normal plane points toward the target trajectory;
        # toolface zero is highside/build and +90 degrees is right-turn.
        normal_target = tuple(target_tangent[i] - cosine * current_tangent[i] for i in range(3))
        highside_component = sum(a * b for a, b in zip(normal_target, reference))
        right_component = sum(a * b for a, b in zip(normal_target, right))
        toolface = wrap_azimuth_rad(math.atan2(right_component, highside_component))
        enter_slide_rad = math.radians(self.config.slide_threshold_deg)
        exit_slide_deg = (
            self.config.slide_threshold_deg
            if self.config.slide_exit_threshold_deg is None
            else self.config.slide_exit_threshold_deg
        )
        exit_slide_rad = math.radians(exit_slide_deg)
        if self._selected_mode is DrillingMode.SLIDE:
            selected_mode = (
                DrillingMode.SLIDE
                if error > exit_slide_rad
                else self.config.rotary_mode
            )
        else:
            selected_mode = (
                DrillingMode.SLIDE
                if error > enter_slide_rad
                else self.config.rotary_mode
            )
        self._selected_mode = selected_mode
        return DirectionalDecision(selected_mode, toolface, reference_used, error)


def advance_actual_trajectory(
    calculator: TrajectoryCalculator,
    current: TrajectoryStation,
    steering: SteeringModel,
    inputs: SteeringInput,
) -> TrajectoryStation:
    """Advance spatial trajectory after the steering model has set orientation."""

    update = steering.advance(inputs)
    if not isinstance(update, SteeringUpdate):
        raise ValueError("SteeringModel.advance must return SteeringUpdate")
    next_md = current.md_m + inputs.drilled_distance_m
    if isinstance(calculator, MinimumCurvatureTrajectory):
        return calculator.advance(
            current,
            next_md_m=next_md,
            inclination_rad=update.inclination_rad,
            azimuth_rad=update.azimuth_rad,
            source_id="DERIVED",
        )
    # A custom calculator receives the same narrow station contract.  It may
    # employ another trajectory algorithm without plant-side equation changes.
    segment = validate_trajectory(
        calculator.calculate(
            (
                DirectionalStation(
                    current.md_m,
                    current.inclination_rad,
                    current.azimuth_rad,
                    current.tvd_m,
                    current.northing_m,
                    current.easting_m,
                    source_id=current.source_id,
                ),
                DirectionalStation(
                    next_md,
                    update.inclination_rad,
                    update.azimuth_rad,
                    source_id="DERIVED",
                ),
            ),
            name="actual-trajectory-step",
            source_id="DERIVED",
        ),
        boundary="TrajectoryCalculator.calculate",
    )
    return validate_trajectory_station(
        segment.stations[-1],
        boundary="TrajectoryCalculator.calculate",
    )


def _toolface_basis(
    tangent: tuple[float, float, float],
    inclination_rad: float,
    requested_reference: str,
    gravity_min_inclination_rad: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float], str]:
    if requested_reference == "gravity" and inclination_rad >= gravity_min_inclination_rad:
        # Projection of the upward vertical vector onto the plane normal to
        # the borehole tangent. It is the direction of increasing inclination
        # (highside/build) under the stated North/East/TVD-down convention.
        vertical_up = (0.0, 0.0, -1.0)
        dot = sum(a * b for a, b in zip(vertical_up, tangent))
        reference = _normalize(tuple(vertical_up[i] - dot * tangent[i] for i in range(3)))
        used = "gravity"
    else:
        # Magnetic/north reference is used near vertical where highside is
        # singular. A deterministic east fallback handles a north-horizontal
        # tangent without relying on a hidden surface-RPM proxy.
        magnetic_north = (1.0, 0.0, 0.0)
        dot = sum(a * b for a, b in zip(magnetic_north, tangent))
        candidate = tuple(magnetic_north[i] - dot * tangent[i] for i in range(3))
        if math.sqrt(sum(value * value for value in candidate)) < 1.0e-10:
            candidate = (0.0, 1.0, 0.0)
        reference = _normalize(candidate)
        used = "magnetic"
    right = _normalize(_cross(tangent, reference))
    return reference, right, used


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalize(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 0.0:
        raise ValueError("toolface reference is singular")
    return tuple(value / norm for value in vector)  # type: ignore[return-value]
