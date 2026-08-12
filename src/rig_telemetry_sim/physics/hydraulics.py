"""Transparent pump and reduced-order circulating-hydraulics relations.

The original calibrated system-level pressure relation remains available for
backward-compatible scenarios. New field references can select a transparent
quasi-steady pressure budget: surface piping, internal string, BHA, PDM,
bit/nozzle, annular return, and an explicitly named extra loaded restriction.
It is deliberately not CFD or a full mud-rheology package. Flow is in m³/min,
pressure is in kPa, and pump speed is in SPM.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

from .._validation import is_finite_real, is_positive_int
from ..config import FluidConfig, HydraulicConfig
from ..models import ControlIntent


@dataclass(frozen=True)
class HydraulicPressureBudget:
    """Inspectable quasi-steady gauge-pressure decomposition in kPa.

    Every term is zero with pumps stopped. ``total_kpa`` is the sum of the
    named components by construction; this exposes the model's pressure budget
    without presenting the components as independent EDR measurements.
    """

    surface_kpa: float = 0.0
    string_kpa: float = 0.0
    bha_kpa: float = 0.0
    motor_kpa: float = 0.0
    bit_kpa: float = 0.0
    annulus_kpa: float = 0.0
    additional_kpa: float = 0.0

    @property
    def total_kpa(self) -> float:
        return (
            self.surface_kpa
            + self.string_kpa
            + self.bha_kpa
            + self.motor_kpa
            + self.bit_kpa
            + self.annulus_kpa
            + self.additional_kpa
        )


@dataclass(frozen=True)
class PumpDynamicsUpdate:
    """Post-step aggregate pump state; flow remains derived from actual SPM."""

    actual_spm: float
    spm_rate_per_s: float


def _validate_pressure_inputs(
    *,
    flow_rate_m3_per_min: float,
    active_length_m: float,
    motor_differential_pressure_kpa: float,
    additional_loaded_pressure_loss_kpa: float,
) -> None:
    for name, value in (
        ("flow_rate_m3_per_min", flow_rate_m3_per_min),
        ("active_length_m", active_length_m),
        ("motor_differential_pressure_kpa", motor_differential_pressure_kpa),
        ("additional_loaded_pressure_loss_kpa", additional_loaded_pressure_loss_kpa),
    ):
        if not is_finite_real(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")


def _darcy_friction_factor(
    *,
    reynolds_number: float,
    effective_turbulent_friction_factor: float,
) -> float:
    """Return a continuous passive laminar-to-effective-turbulent factor.

    The calibrated turbulent factor is treated as the asymptotic lower bound
    on Darcy friction while ``64/Re`` owns the laminar side.  Their continuous
    maximum meets at ``Re = 64/f_t`` and, because both corresponding pressure
    losses are nondecreasing with flow, cannot create the former pressure drop
    at a hard ``Re=2300`` branch.
    """

    if reynolds_number <= 1.0e-12:
        return 0.0
    return max(
        64.0 / reynolds_number,
        effective_turbulent_friction_factor,
    )


def _darcy_loss_kpa(
    *,
    density_kg_per_m3: float,
    apparent_viscosity_pa_s: float,
    flow_m3_per_s: float,
    area_m2: float,
    hydraulic_diameter_m: float,
    length_m: float,
    effective_turbulent_friction_factor: float,
) -> float:
    """Return a Darcy--Weisbach friction loss for one reduced flow path."""

    if flow_m3_per_s <= 0.0 or length_m <= 0.0:
        return 0.0
    velocity_m_per_s = flow_m3_per_s / area_m2
    reynolds_number = (
        density_kg_per_m3
        * velocity_m_per_s
        * hydraulic_diameter_m
        / apparent_viscosity_pa_s
    )
    friction_factor = _darcy_friction_factor(
        reynolds_number=reynolds_number,
        effective_turbulent_friction_factor=effective_turbulent_friction_factor,
    )
    return (
        friction_factor
        * length_m
        / hydraulic_diameter_m
        * density_kg_per_m3
        * velocity_m_per_s**2
        / 2.0
        / 1_000.0
    )


def decomposed_pressure_budget_kpa(
    *,
    flow_rate_m3_per_min: float,
    active_length_m: float,
    fluid_config: FluidConfig,
    hydraulic_config: HydraulicConfig,
    motor_differential_pressure_kpa: float = 0.0,
    additional_loaded_pressure_loss_kpa: float = 0.0,
) -> HydraulicPressureBudget:
    """Resolve a causal reduced-order SPP budget for a selected geometry.

    ``active_length_m`` is the currently hydraulically active wellbore length,
    normally the simulated hole depth. Gauge frictional pressure is zero at
    zero flow; no hydrostatic term is inserted because this represents a
    closed circulating loop. Motor differential is supplied by the PDM model
    exactly once.
    """

    if not isinstance(fluid_config, FluidConfig):
        raise ValueError("fluid_config must be a FluidConfig")
    if not isinstance(hydraulic_config, HydraulicConfig):
        raise ValueError("hydraulic_config must be a HydraulicConfig")
    _validate_pressure_inputs(
        flow_rate_m3_per_min=flow_rate_m3_per_min,
        active_length_m=active_length_m,
        motor_differential_pressure_kpa=motor_differential_pressure_kpa,
        additional_loaded_pressure_loss_kpa=additional_loaded_pressure_loss_kpa,
    )
    if flow_rate_m3_per_min <= 0.0:
        return HydraulicPressureBudget()

    flow_m3_per_s = flow_rate_m3_per_min / 60.0
    q_squared = flow_rate_m3_per_min**2
    string_area_m2 = math.pi * hydraulic_config.string_inner_diameter_m**2 / 4.0
    annulus_area_m2 = math.pi * (
        hydraulic_config.annulus_hole_diameter_m**2
        - hydraulic_config.annulus_pipe_outer_diameter_m**2
    ) / 4.0
    annular_hydraulic_diameter_m = (
        hydraulic_config.annulus_hole_diameter_m
        - hydraulic_config.annulus_pipe_outer_diameter_m
    )
    string_kpa = _darcy_loss_kpa(
        density_kg_per_m3=fluid_config.density_kg_per_m3,
        apparent_viscosity_pa_s=fluid_config.apparent_viscosity_pa_s,
        flow_m3_per_s=flow_m3_per_s,
        area_m2=string_area_m2,
        hydraulic_diameter_m=hydraulic_config.string_inner_diameter_m,
        length_m=active_length_m * hydraulic_config.string_effective_length_scale,
        effective_turbulent_friction_factor=hydraulic_config.string_friction_factor,
    )
    annulus_kpa = _darcy_loss_kpa(
        density_kg_per_m3=fluid_config.density_kg_per_m3,
        apparent_viscosity_pa_s=fluid_config.apparent_viscosity_pa_s,
        flow_m3_per_s=flow_m3_per_s,
        area_m2=annulus_area_m2,
        hydraulic_diameter_m=annular_hydraulic_diameter_m,
        length_m=active_length_m * hydraulic_config.annulus_effective_length_scale,
        effective_turbulent_friction_factor=hydraulic_config.annulus_friction_factor,
    )
    bit_kpa = 0.0
    if hydraulic_config.effective_bit_nozzle_area_m2 > 0.0:
        nozzle_velocity_m_per_s = flow_m3_per_s / (
            hydraulic_config.bit_nozzle_discharge_coefficient
            * hydraulic_config.effective_bit_nozzle_area_m2
        )
        bit_kpa = (
            fluid_config.density_kg_per_m3 * nozzle_velocity_m_per_s**2 / 2.0 / 1_000.0
        )
    return HydraulicPressureBudget(
        surface_kpa=(
            hydraulic_config.surface_piping_resistance_kpa_per_m3_min_squared
            * q_squared
        ),
        string_kpa=string_kpa,
        bha_kpa=(
            hydraulic_config.bha_resistance_kpa_per_m3_min_squared * q_squared
        ),
        motor_kpa=motor_differential_pressure_kpa,
        bit_kpa=bit_kpa,
        annulus_kpa=annulus_kpa,
        additional_kpa=additional_loaded_pressure_loss_kpa,
    )


def commanded_pump_spm(
    intent: ControlIntent,
    config: HydraulicConfig,
    *,
    operating_deviation_spm: float = 0.0,
) -> float:
    """Return the bounded effective pump target, respecting shutdown.

    ``operating_deviation_spm`` is a bounded, correlated actuator-demand
    perturbation supplied by the unified plant.  It is intentionally applied
    *before* pump dynamics; flow and pressure remain downstream consequences
    of actual machinery speed.  Direct component callers retain the nominal
    command by omitting it.
    """

    if not isinstance(intent, ControlIntent):
        raise ValueError("intent must be a ControlIntent")
    if not is_finite_real(operating_deviation_spm):
        raise ValueError("operating_deviation_spm must be finite")
    if not intent.circulation_enabled:
        return 0.0
    return min(
        max(intent.pump_speed_command_spm + operating_deviation_spm, 0.0),
        config.max_pump_spm,
    )


def advance_pump_spm(
    current_spm: float,
    intent: ControlIntent,
    config: HydraulicConfig,
    dt_ms: int,
) -> float:
    """Move actual pump speed toward its bounded command at a finite rate."""

    if not is_finite_real(current_spm) or current_spm < 0.0:
        raise ValueError("current_spm must be finite and non-negative")
    if not is_positive_int(dt_ms):
        raise ValueError("dt_ms must be a positive integer")
    target_spm = commanded_pump_spm(intent, config)
    maximum_change = config.pump_ramp_rate_spm_per_s * dt_ms / 1_000.0
    difference = target_spm - current_spm
    if abs(difference) <= maximum_change:
        return target_spm
    return current_spm + math.copysign(maximum_change, difference)


def advance_pump_dynamics(
    current_spm: float,
    current_rate_spm_per_s: float,
    intent: ControlIntent,
    config: HydraulicConfig,
    *,
    disturbance_spm_per_s2: float = 0.0,
    target_spm: float | None = None,
    dt_ms: int,
) -> PumpDynamicsUpdate:
    """Advance a bounded acceleration-limited pump train.

    Missing dynamic limits intentionally call the historical first-order
    helper, preserving direct component compatibility.  Unified rig commands
    supply profile-owned acceleration and braking limits.
    """

    if not is_finite_real(current_rate_spm_per_s):
        raise ValueError("current_rate_spm_per_s must be finite")
    if not is_finite_real(disturbance_spm_per_s2):
        raise ValueError("disturbance_spm_per_s2 must be finite")
    if target_spm is not None and (
        not is_finite_real(target_spm) or target_spm < 0.0 or target_spm > config.max_pump_spm
    ):
        raise ValueError("target_spm must be finite and inside the pump speed envelope")
    if intent.pump_acceleration_spm_per_s2 is None or intent.pump_braking_spm_per_s2 is None:
        if target_spm is not None:
            intent = replace(intent, pump_speed_command_spm=target_spm)
        next_spm = advance_pump_spm(current_spm, intent, config, dt_ms)
        return PumpDynamicsUpdate(
            actual_spm=next_spm,
            spm_rate_per_s=(next_spm - current_spm) * 1_000.0 / dt_ms,
        )
    if not is_positive_int(dt_ms):
        raise ValueError("dt_ms must be a positive integer")
    dt_s = dt_ms / 1_000.0
    target = commanded_pump_spm(intent, config) if target_spm is None else target_spm
    difference = target - current_spm
    direction = 0.0 if abs(difference) <= 1.0e-12 else math.copysign(1.0, difference)
    braking = intent.pump_braking_spm_per_s2
    acceleration = intent.pump_acceleration_spm_per_s2
    # The acceleration-limited pump controller has its own speed-rate limit.
    # ``max_pump_spm`` is a speed rating and must not be silently reused with
    # units of SPM/s. Unified rig commands supply this physical rate
    # explicitly. A direct dynamic-component caller that deliberately omits
    # it remains acceleration-limited with no artificial speed-rate ceiling;
    # the target position and braking law still bound the maneuver.
    speed_rate_limit = intent.pump_speed_rate_limit_spm_per_s
    stopping_distance = current_rate_spm_per_s**2 / (2.0 * braking)
    moving_toward_target = direction != 0.0 and current_rate_spm_per_s * direction > 0.0
    if direction == 0.0 or (moving_toward_target and abs(difference) <= stopping_distance):
        desired_rate = 0.0
        acceleration_limit = braking
    else:
        desired_rate = (
            direction * speed_rate_limit
            if speed_rate_limit is not None
            else direction * math.inf
        )
        acceleration_limit = acceleration if current_rate_spm_per_s * direction >= 0.0 else braking
    effective_limit = min(
        max(acceleration_limit + disturbance_spm_per_s2, 0.05 * acceleration_limit),
        1.5 * acceleration_limit,
    )
    rate_delta = desired_rate - current_rate_spm_per_s
    next_rate = (
        desired_rate
        if abs(rate_delta) <= effective_limit * dt_s
        else current_rate_spm_per_s + math.copysign(effective_limit * dt_s, rate_delta)
    )
    next_spm = current_spm + (current_rate_spm_per_s + next_rate) * 0.5 * dt_s
    if direction == 0.0 or (next_spm - target) * direction >= 0.0:
        next_spm = target
        next_rate = 0.0
    return PumpDynamicsUpdate(
        actual_spm=min(max(next_spm, 0.0), config.max_pump_spm),
        spm_rate_per_s=next_rate,
    )


def advance_pressure_toward_target(
    current_pressure_kpa: float,
    target_pressure_kpa: float,
    *,
    response_tau_s: float,
    dt_ms: int,
) -> float:
    """Low-order gauge/manifold storage toward a quasi-steady pressure target."""

    for name, value in (("current_pressure_kpa", current_pressure_kpa), ("target_pressure_kpa", target_pressure_kpa), ("response_tau_s", response_tau_s)):
        if not is_finite_real(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    if not is_positive_int(dt_ms):
        raise ValueError("dt_ms must be a positive integer")
    if response_tau_s <= 0.0:
        return target_pressure_kpa
    retained = math.exp(-(dt_ms / 1_000.0) / response_tau_s)
    return target_pressure_kpa + (current_pressure_kpa - target_pressure_kpa) * retained


def flow_rate_m3_per_min(actual_pump_spm: float, config: HydraulicConfig) -> float:
    """Convert physical pump speed to flow using displacement and efficiency."""

    if not is_finite_real(actual_pump_spm) or actual_pump_spm < 0.0:
        raise ValueError("actual_pump_spm must be finite and non-negative")
    bounded_spm = min(actual_pump_spm, config.max_pump_spm)
    return (
        bounded_spm
        * config.pump_displacement_m3_per_stroke
        * config.volumetric_efficiency
    )


def standpipe_pressure_kpa(
    flow_rate_m3_per_min: float,
    additional_loaded_pressure_loss_kpa: float,
    config: HydraulicConfig,
) -> float:
    """Return quasi-steady gauge SPP from flow and a lumped resistance.

    For positive flow, ``SPP = R × Q² + P_loaded`` where ``R`` has units
    ``kPa / (m³/min)²``.  Gauge SPP is zero without flow; the optional loaded
    loss only represents an extra circulating restriction and cannot create a
    static pressure while pumps are stopped.
    """

    if not is_finite_real(flow_rate_m3_per_min) or flow_rate_m3_per_min < 0.0:
        raise ValueError("flow_rate_m3_per_min must be finite and non-negative")
    if (
        not is_finite_real(additional_loaded_pressure_loss_kpa)
        or additional_loaded_pressure_loss_kpa < 0.0
    ):
        raise ValueError("additional_loaded_pressure_loss_kpa must be finite and non-negative")
    if flow_rate_m3_per_min <= 0.0:
        return 0.0
    return (
        config.lumped_resistance_kpa_per_m3_min_squared
        * flow_rate_m3_per_min**2
        + additional_loaded_pressure_loss_kpa
    )


def pressure_budget_kpa(
    *,
    flow_rate_m3_per_min: float,
    active_length_m: float,
    fluid_config: FluidConfig,
    hydraulic_config: HydraulicConfig,
    motor_differential_pressure_kpa: float = 0.0,
    additional_loaded_pressure_loss_kpa: float = 0.0,
) -> HydraulicPressureBudget:
    """Return the selected pressure-model budget without double counting.

    The legacy lumped mode remains an auditable aggregate ``surface`` term.
    In both modes motor and external loaded losses remain distinct named
    components, so a future PDM or BHA reconstruction can be inspected rather
    than folded into a single pressure multiplier.
    """

    _validate_pressure_inputs(
        flow_rate_m3_per_min=flow_rate_m3_per_min,
        active_length_m=active_length_m,
        motor_differential_pressure_kpa=motor_differential_pressure_kpa,
        additional_loaded_pressure_loss_kpa=additional_loaded_pressure_loss_kpa,
    )
    if hydraulic_config.pressure_model == "decomposed":
        return decomposed_pressure_budget_kpa(
            flow_rate_m3_per_min=flow_rate_m3_per_min,
            active_length_m=active_length_m,
            fluid_config=fluid_config,
            hydraulic_config=hydraulic_config,
            motor_differential_pressure_kpa=motor_differential_pressure_kpa,
            additional_loaded_pressure_loss_kpa=additional_loaded_pressure_loss_kpa,
        )
    if flow_rate_m3_per_min <= 0.0:
        return HydraulicPressureBudget()
    return HydraulicPressureBudget(
        surface_kpa=(
            hydraulic_config.lumped_resistance_kpa_per_m3_min_squared
            * flow_rate_m3_per_min**2
        ),
        motor_kpa=motor_differential_pressure_kpa,
        additional_kpa=additional_loaded_pressure_loss_kpa,
    )


def circulation_established(
    *,
    actual_pump_spm: float,
    flow_rate_m3_per_min: float,
    intent: ControlIntent,
    config: HydraulicConfig,
    target_spm: float | None = None,
) -> bool:
    """Return the semantic pump/flow acknowledgement consumed by the scheduler."""

    if not is_finite_real(actual_pump_spm) or actual_pump_spm < 0.0:
        raise ValueError("actual_pump_spm must be finite and non-negative")
    if not is_finite_real(flow_rate_m3_per_min) or flow_rate_m3_per_min < 0.0:
        raise ValueError("flow_rate_m3_per_min must be finite and non-negative")
    target = commanded_pump_spm(intent, config) if target_spm is None else target_spm
    if not is_finite_real(target) or target < 0.0:
        raise ValueError("target_spm must be finite and non-negative when provided")
    return (
        intent.circulation_path_connected
        and
        target > config.circulation_established_speed_tolerance_spm
        and abs(actual_pump_spm - target)
        <= config.circulation_established_speed_tolerance_spm
        and flow_rate_m3_per_min
        >= config.circulation_established_min_flow_m3_per_min
    )


def circulation_stopped(
    *,
    actual_pump_spm: float,
    flow_rate_m3_per_min: float,
    standpipe_pressure_kpa: float,
    config: HydraulicConfig,
) -> bool:
    """Return the semantic stopped-circulation acknowledgement."""

    for name, value in (
        ("actual_pump_spm", actual_pump_spm),
        ("flow_rate_m3_per_min", flow_rate_m3_per_min),
        ("standpipe_pressure_kpa", standpipe_pressure_kpa),
    ):
        if not is_finite_real(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    return (
        actual_pump_spm <= config.circulation_stopped_speed_tolerance_spm
        and flow_rate_m3_per_min
        <= config.circulation_stopped_flow_tolerance_m3_per_min
        and standpipe_pressure_kpa
        <= config.circulation_stopped_pressure_tolerance_kpa
    )
