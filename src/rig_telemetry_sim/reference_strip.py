"""Small, explicit reference-strip calibration for causal simulations.

The module intentionally fits model parameters against simulated outputs. It
does not replay a measured telemetry trace or add output-layer corrections.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from statistics import median
from typing import Callable, Mapping, Sequence

from ._validation import is_finite_real


@dataclass(frozen=True)
class ReferenceStrip:
    """A measured drilling window kept distinct from synthetic operation."""

    source_id: str
    source_kind: str
    start_md_m: float
    end_md_m: float
    channels: Mapping[str, tuple[float, ...]]
    channel_units: Mapping[str, str]
    provenance: str
    license_citation: str | None = None

    def __post_init__(self) -> None:
        if not self.source_id or not self.source_kind or not self.provenance:
            raise ValueError("ReferenceStrip source_id, source_kind, and provenance are required")
        if not is_finite_real(self.start_md_m) or not is_finite_real(self.end_md_m):
            raise ValueError("ReferenceStrip MD bounds must be finite")
        if self.start_md_m < 0.0 or self.end_md_m <= self.start_md_m:
            raise ValueError("ReferenceStrip requires increasing non-negative MD bounds")
        if not self.channels:
            raise ValueError("ReferenceStrip requires at least one channel")
        for channel, values in self.channels.items():
            if not channel or not values:
                raise ValueError("ReferenceStrip channels require names and values")
            if channel not in self.channel_units or not self.channel_units[channel]:
                raise ValueError("ReferenceStrip channel units are required")
            if any(not is_finite_real(value) for value in values):
                raise ValueError("ReferenceStrip channel values must be finite")


@dataclass(frozen=True)
class CalibrationParameter:
    """One named, owned scalar fit target with transparent bounds."""

    name: str
    owner: str
    initial_value: float
    lower_bound: float
    upper_bound: float
    subsystem: str = "unspecified"
    units: str = "1"
    provenance: str = "ASSUMED"
    parameter_kind: str = "steady"

    def __post_init__(self) -> None:
        if not self.name or self.owner not in {
            "GLOBAL_PHYSICS", "EQUIPMENT", "FORMATION", "OPERATIONS", "CALIBRATED_PROXY", "ASSUMED"
        }:
            raise ValueError("CalibrationParameter requires a name and supported owner")
        for value in (self.initial_value, self.lower_bound, self.upper_bound):
            if not is_finite_real(value):
                raise ValueError("CalibrationParameter values must be finite")
        if not self.lower_bound <= self.initial_value <= self.upper_bound or self.lower_bound >= self.upper_bound:
            raise ValueError("CalibrationParameter initial value must lie within increasing bounds")
        if not self.subsystem or not self.units:
            raise ValueError("CalibrationParameter subsystem and units are required")
        if self.provenance not in {
            "STD", "OEM", "LIT", "DERIVED", "CALIBRATED", "CALIBRATED_PROXY", "ASSUMED", "LEGACY"
        }:
            raise ValueError("CalibrationParameter provenance is not supported")
        if self.parameter_kind not in {"steady", "dynamic", "stochastic"}:
            raise ValueError("CalibrationParameter parameter_kind is not supported")


@dataclass(frozen=True)
class CalibrationReport:
    """Inspectable result of a deterministic bounded scalar fit."""

    reference_strip: ReferenceStrip
    parameter: CalibrationParameter
    final_value: float
    objective_initial: float
    objective_final: float
    objective_components: Mapping[str, float]
    channels_used: tuple[str, ...]
    channels_excluded: tuple[str, ...]
    residual_summary: Mapping[str, float]
    warnings: tuple[str, ...]
    evaluations: int
    identifiability: str = "limited"


SimulationProjection = Callable[[float], Mapping[str, Sequence[float]]]


def calibrate_scalar_parameter(
    strip: ReferenceStrip,
    parameter: CalibrationParameter,
    simulate: SimulationProjection,
    *,
    channels: Sequence[str] | None = None,
    evaluations: int = 17,
) -> CalibrationReport:
    """Fit one causal parameter with a deterministic bounded grid search.

    A scalar search is intentionally the first public interface: it exposes
    objectives and identifiability limits without creating an opaque optimizer
    framework. Future calibration targets reuse the same simulation callback.
    """

    if evaluations < 3:
        raise ValueError("calibration evaluations must be at least three")
    selected = tuple(channels or tuple(strip.channels))
    if not selected or any(channel not in strip.channels for channel in selected):
        raise ValueError("calibration channels must be present in the reference strip")
    excluded = tuple(channel for channel in strip.channels if channel not in selected)
    candidates = tuple(
        parameter.lower_bound
        + (parameter.upper_bound - parameter.lower_bound) * index / (evaluations - 1)
        for index in range(evaluations)
    )
    if parameter.initial_value not in candidates:
        candidates = tuple(sorted((*candidates, parameter.initial_value)))
    scored = [
        (value, _objective(strip, simulate(value), selected))
        for value in candidates
    ]
    final_value, final_evaluation = min(scored, key=lambda item: (item[1][0], item[0]))
    final_objective = final_evaluation[0]
    initial_objective, _initial_components, _initial_residuals = _objective(
        strip, simulate(parameter.initial_value), selected
    )
    _unused, components, residuals = _objective(strip, simulate(final_value), selected)
    warnings = (
        "Short reference strips constrain a combined response, not a uniquely identifiable physical property.",
        "A CALIBRATED_PROXY formation result is an effective model response and is not a laboratory UCS measurement.",
    )
    if parameter.parameter_kind in {"dynamic", "stochastic"}:
        warnings = (*warnings, "Dynamic and stochastic response requires transition cadence sufficient to identify it; otherwise retain an explicit assumption.")
    return CalibrationReport(
        reference_strip=strip,
        parameter=parameter,
        final_value=final_value,
        objective_initial=initial_objective,
        objective_final=final_objective,
        objective_components=components,
        channels_used=selected,
        channels_excluded=excluded,
        residual_summary=residuals,
        warnings=warnings,
        evaluations=len(candidates),
        identifiability=(
            "limited" if len(selected) <= 1 else "multi-channel-but-not-unique"
        ),
    )


def calibrate_dynamic_response_parameter(
    strip: ReferenceStrip,
    parameter: CalibrationParameter,
    simulate: SimulationProjection,
    *,
    channels: Sequence[str] | None = None,
    evaluations: int = 17,
) -> CalibrationReport:
    """Fit one observable machinery trajectory parameter with the scalar API.

    This intentionally does not infer acceleration by twice differentiating
    noisy EDR samples.  The supplied simulation callback should project the
    observed trajectory itself (for example SPM(t), RPM(t), or block position
    x(t)).  A caller may then freeze the result in an equipment/procedure
    profile for a full synthetic run.
    """

    if parameter.parameter_kind not in {"dynamic", "stochastic"}:
        raise ValueError("Dynamic response calibration requires a dynamic or stochastic parameter")
    return calibrate_scalar_parameter(
        strip, parameter, simulate, channels=channels, evaluations=evaluations
    )


def calibrate_homogeneous_formation_response(
    scenario: object,
    strip: ReferenceStrip,
    *,
    initial_multiplier: float = 1.0,
    lower_multiplier: float = 0.25,
    upper_multiplier: float = 8.0,
    channels: Sequence[str] = ("rop_m_per_hr",),
    evaluations: int = 17,
) -> CalibrationReport:
    """Fit the existing formation-energy seam using the unified simulator.

    The supplied scenario may be a fast prepositioned reference interval. The
    result is a ``CALIBRATED_PROXY`` multiplier that callers can deliberately
    extend over a larger homogeneous synthetic interval in a full operation.
    """

    from .scenario import Scenario, run_scenario

    if not isinstance(scenario, Scenario):
        raise ValueError("scenario must be a resolved Scenario")
    parameter = CalibrationParameter(
        name="formation.specific_energy_multiplier",
        owner="CALIBRATED_PROXY",
        initial_value=initial_multiplier,
        lower_bound=lower_multiplier,
        upper_bound=upper_multiplier,
        subsystem="formation",
        units="1",
        provenance="CALIBRATED_PROXY",
    )

    def simulate(multiplier: float) -> Mapping[str, Sequence[float]]:
        formation = replace(
            scenario.formation,
            intervals=tuple(
                replace(interval, specific_energy_multiplier=multiplier)
                for interval in scenario.formation.intervals
            ),
        )
        result = run_scenario(
            replace(scenario, formation=formation),
            # Calibration may deliberately use a focused, prepositioned
            # interval fixture. Its fitted parameters are later applied to a
            # separate full surface-to-surface generated operation.
            allow_prepositioned_fixture=scenario.is_prepositioned_fixture,
        ).run_until_terminal()
        observations = tuple(
            sample
            for sample in result.ideal_observations
            if strip.start_md_m - 1.0e-9 <= sample.hole_depth_m <= strip.end_md_m + 1.0e-9
            and sample.on_bottom
        )
        if not observations:
            raise ValueError("Unified simulation produced no on-bottom samples in reference strip")
        return {
            "rop_m_per_hr": tuple(sample.rop_m_per_hr for sample in observations),
            "wob_n": tuple(sample.weight_on_bit_n for sample in observations),
            "hookload_n": tuple(sample.hookload_n for sample in observations),
            "surface_rpm": tuple(sample.actual_surface_rpm for sample in observations),
            "surface_torque_nm": tuple(sample.surface_torque_nm for sample in observations),
            "pump_spm": tuple(sample.actual_pump_spm for sample in observations),
            "flow_rate_m3_per_min": tuple(sample.flow_rate_m3_per_min for sample in observations),
            "spp_kpa": tuple(sample.standpipe_pressure_kpa for sample in observations),
        }

    return calibrate_scalar_parameter(
        strip,
        parameter,
        simulate,
        channels=channels,
        evaluations=evaluations,
    )


def _objective(
    strip: ReferenceStrip,
    simulated: Mapping[str, Sequence[float]],
    channels: Sequence[str],
) -> tuple[float, dict[str, float], dict[str, float]]:
    components: dict[str, float] = {}
    residuals: dict[str, float] = {}
    for channel in channels:
        values = simulated.get(channel)
        if not values:
            raise ValueError(f"Simulation projection did not provide calibration channel {channel}")
        observed = median(strip.channels[channel])
        predicted = median(values)
        scale = max(abs(observed), 1.0)
        residual = predicted - observed
        residuals[f"{channel}_median_residual"] = residual
        components[channel] = (residual / scale) ** 2
    return sum(components.values()), components, residuals
