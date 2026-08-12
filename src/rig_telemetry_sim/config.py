"""Typed planning, scheduling, and fixed-step simulation configuration."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ._validation import is_finite_real, is_nonnegative_int, is_positive_int


class DrillingMode(str, Enum):
    """Operational drivetrain mode selected for a drilling activity.

    RSS is intentionally reserved as an architectural value only.  Phase 8
    implements ROTARY, SLIDE, and MOTOR_ROTATE; it does not add steering or
    trajectory mechanics.
    """

    ROTARY = "ROTARY"
    SLIDE = "SLIDE"
    MOTOR_ROTATE = "MOTOR_ROTATE"
    RSS = "RSS"


@dataclass(frozen=True)
class OperationalScheduleConfig:
    """Rig-procedure policy, timing, and command defaults.

    These are operational instructions, not physical-model parameters. Actual
    pump speed, flow, pressure, rotary speed, loads, and depth response belong
    to later physical subsystems.
    """

    pickup_bha_duration_s: int = 20 * 60
    laydown_bha_duration_s: int = 20 * 60
    settle_duration_s: int = 40
    tool_window_duration_s: int = 60
    default_survey_procedure_duration_s: int = 120
    survey_off_bottom_m: float = 1.0
    # Generic reduced-order static-survey policy.  ``survey_off_bottom_m`` is
    # the configured survey clearance; it is retained as the public scenario
    # field for backward compatibility.
    work_pipe_cycles_before_survey: int = 1
    maintain_circulation_during_work_pipe: bool = True
    maintain_rotation_during_work_pipe: bool = True
    static_survey_requires_pumps_down: bool = True

    pump_speed_command_spm: float = 120.0
    rotary_speed_command_rpm: float = 70.0
    # Phase 5 defaults to zero rather than silently choosing an operational
    # WOB. Scenarios/future autodriller logic may request a surface set-down.
    drilling_set_down_distance_command_m: float = 0.0
    drilling_mode: DrillingMode = DrillingMode.ROTARY

    pickup_safety_margin_s: int = 300
    laydown_safety_margin_s: int = 600
    idle_survey_safety_margin_s: int = 120
    circulation_transition_timeout_s: int = 600
    movement_timeout_s: int = 7_200
    drilling_timeout_s: int = 14_400

    def __post_init__(self) -> None:
        for name, value in (
            ("pickup_bha_duration_s", self.pickup_bha_duration_s),
            ("laydown_bha_duration_s", self.laydown_bha_duration_s),
            ("settle_duration_s", self.settle_duration_s),
            ("tool_window_duration_s", self.tool_window_duration_s),
            ("default_survey_procedure_duration_s", self.default_survey_procedure_duration_s),
            ("work_pipe_cycles_before_survey", self.work_pipe_cycles_before_survey),
            ("pickup_safety_margin_s", self.pickup_safety_margin_s),
            ("laydown_safety_margin_s", self.laydown_safety_margin_s),
            ("idle_survey_safety_margin_s", self.idle_survey_safety_margin_s),
            ("circulation_transition_timeout_s", self.circulation_transition_timeout_s),
            ("movement_timeout_s", self.movement_timeout_s),
            ("drilling_timeout_s", self.drilling_timeout_s),
        ):
            if not is_nonnegative_int(value):
                raise ValueError(f"{name} must be a non-negative integer")
        for name, value in (
            ("maintain_circulation_during_work_pipe", self.maintain_circulation_during_work_pipe),
            ("maintain_rotation_during_work_pipe", self.maintain_rotation_during_work_pipe),
            ("static_survey_requires_pumps_down", self.static_survey_requires_pumps_down),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a bool")
        for name, value in (
            ("survey_off_bottom_m", self.survey_off_bottom_m),
            ("pump_speed_command_spm", self.pump_speed_command_spm),
            ("rotary_speed_command_rpm", self.rotary_speed_command_rpm),
            ("drilling_set_down_distance_command_m", self.drilling_set_down_distance_command_m),
        ):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not isinstance(self.drilling_mode, DrillingMode):
            raise ValueError("drilling_mode must be a DrillingMode")
        if self.drilling_mode is DrillingMode.RSS:
            raise ValueError("RSS drilling mode is not implemented")


@dataclass(frozen=True)
class HydraulicConfig:
    """Parameters for the quasi-steady circulating-hydraulics model.

    Flow is expressed in ``m³/min``.  The pressure relation is a transparent,
    quasi-steady lumped loss model: ``SPP = R × Q² + loaded_loss`` while flow
    is non-zero.  ``R`` therefore has units ``kPa / (m³/min)²``.  It is a
    system-level calibration coefficient, not a claim about individual BHA,
    motor, MWD, or bit components.  ``pressure_model="decomposed"`` instead
    resolves a reduced-order pressure budget from surface piping, string,
    BHA, motor, bit/nozzle, and annular-return contributions.  The two modes
    are intentionally separate: the lumped coefficient is not silently added
    to a decomposed budget and therefore cannot double-count a calibrated
    motor or bit restriction.

    The Phase 4 pump is one aggregate pumping system. Its displacement is the
    total volume delivered per modeled system stroke; it is not implicitly a
    per-pump value that must be multiplied by an unmodeled pump count.
    """

    pump_displacement_m3_per_stroke: float = 0.012
    volumetric_efficiency: float = 0.95
    max_pump_spm: float = 180.0
    pump_ramp_rate_spm_per_s: float = 30.0
    lumped_resistance_kpa_per_m3_min_squared: float = 5_000.0

    # ``lumped`` preserves the original aggregate model. ``decomposed`` is a
    # reduced-order Darcy/nozzle pressure budget.  Geometry values are only
    # consumed by the latter, but remain validated so a scenario cannot carry
    # malformed dormant equipment data.
    pressure_model: str = "lumped"
    surface_piping_resistance_kpa_per_m3_min_squared: float = 0.0
    string_inner_diameter_m: float = 0.1086
    string_friction_factor: float = 0.020
    string_effective_length_scale: float = 1.0
    bha_resistance_kpa_per_m3_min_squared: float = 0.0
    effective_bit_nozzle_area_m2: float = 0.0
    bit_nozzle_discharge_coefficient: float = 0.95
    annulus_hole_diameter_m: float = 0.22225
    annulus_pipe_outer_diameter_m: float = 0.127
    annulus_friction_factor: float = 0.030
    annulus_effective_length_scale: float = 1.0

    circulation_established_speed_tolerance_spm: float = 0.1
    circulation_established_min_flow_m3_per_min: float = 0.05
    circulation_stopped_speed_tolerance_spm: float = 0.01
    circulation_stopped_flow_tolerance_m3_per_min: float = 0.001
    circulation_stopped_pressure_tolerance_kpa: float = 1.0

    hydraulic_stability_duration_ms: int = 3_000
    # DIFP needs a *comparable*, hydraulically settled off-bottom zero.  The
    # legacy stability duration remains a compatibility alias for callers
    # that configured it before the pressure-slope criterion existed.  A
    # supplied DIFP-specific duration takes precedence.
    difp_baseline_settle_duration_ms: int | None = None
    difp_baseline_spm_tolerance: float = 0.1
    difp_baseline_flow_tolerance_m3_per_min: float = 0.002
    difp_baseline_spp_rate_tolerance_kpa_per_s: float = 5.0
    off_bottom_clearance_m: float = 0.05
    # A material *nominal* pump-demand change starts a new operator-zeroing
    # condition. The plant uses this tolerance at that physical operating-point
    # boundary; ordinary bounded actual-SPM variation remains visible around
    # the captured public SPP zero.
    baseline_operating_point_spm_tolerance: float = 1.0

    @property
    def model_id(self) -> str:
        """Stable provenance identifier for the selected pressure relation."""

        return {
            "lumped": "lumped-q2-v1",
            "decomposed": "decomposed-pressure-budget-v1",
        }[self.pressure_model]

    @property
    def effective_difp_baseline_settle_duration_ms(self) -> int:
        """Return the canonical comparable-circulation dwell duration.

        ``hydraulic_stability_duration_ms`` predates the explicit DIFP
        lifecycle and remains accepted for compatibility.  New profiles can
        name the purpose directly with ``difp_baseline_settle_duration_ms``.
        """

        return (
            self.hydraulic_stability_duration_ms
            if self.difp_baseline_settle_duration_ms is None
            else self.difp_baseline_settle_duration_ms
        )

    def __post_init__(self) -> None:
        positive = (
            ("pump_displacement_m3_per_stroke", self.pump_displacement_m3_per_stroke),
            ("max_pump_spm", self.max_pump_spm),
            ("pump_ramp_rate_spm_per_s", self.pump_ramp_rate_spm_per_s),
            (
                "circulation_established_min_flow_m3_per_min",
                self.circulation_established_min_flow_m3_per_min,
            ),
            ("string_inner_diameter_m", self.string_inner_diameter_m),
            ("string_effective_length_scale", self.string_effective_length_scale),
            ("bit_nozzle_discharge_coefficient", self.bit_nozzle_discharge_coefficient),
            ("annulus_hole_diameter_m", self.annulus_hole_diameter_m),
            ("annulus_pipe_outer_diameter_m", self.annulus_pipe_outer_diameter_m),
            ("annulus_effective_length_scale", self.annulus_effective_length_scale),
        )
        nonnegative = (
            (
                "lumped_resistance_kpa_per_m3_min_squared",
                self.lumped_resistance_kpa_per_m3_min_squared,
            ),
            (
                "surface_piping_resistance_kpa_per_m3_min_squared",
                self.surface_piping_resistance_kpa_per_m3_min_squared,
            ),
            ("string_friction_factor", self.string_friction_factor),
            (
                "bha_resistance_kpa_per_m3_min_squared",
                self.bha_resistance_kpa_per_m3_min_squared,
            ),
            ("effective_bit_nozzle_area_m2", self.effective_bit_nozzle_area_m2),
            ("annulus_friction_factor", self.annulus_friction_factor),
            (
                "circulation_established_speed_tolerance_spm",
                self.circulation_established_speed_tolerance_spm,
            ),
            (
                "circulation_stopped_speed_tolerance_spm",
                self.circulation_stopped_speed_tolerance_spm,
            ),
            (
                "circulation_stopped_flow_tolerance_m3_per_min",
                self.circulation_stopped_flow_tolerance_m3_per_min,
            ),
            (
                "circulation_stopped_pressure_tolerance_kpa",
                self.circulation_stopped_pressure_tolerance_kpa,
            ),
            ("off_bottom_clearance_m", self.off_bottom_clearance_m),
            ("difp_baseline_spm_tolerance", self.difp_baseline_spm_tolerance),
            (
                "difp_baseline_flow_tolerance_m3_per_min",
                self.difp_baseline_flow_tolerance_m3_per_min,
            ),
            (
                "difp_baseline_spp_rate_tolerance_kpa_per_s",
                self.difp_baseline_spp_rate_tolerance_kpa_per_s,
            ),
            (
                "baseline_operating_point_spm_tolerance",
                self.baseline_operating_point_spm_tolerance,
            ),
        )
        for name, value in positive:
            if not is_finite_real(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name, value in nonnegative:
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.pressure_model not in {"lumped", "decomposed"}:
            raise ValueError("pressure_model must be lumped or decomposed")
        if self.annulus_hole_diameter_m <= self.annulus_pipe_outer_diameter_m:
            raise ValueError("annulus_hole_diameter_m must exceed annulus_pipe_outer_diameter_m")
        if not is_finite_real(self.volumetric_efficiency) or not (
            0.0 < self.volumetric_efficiency <= 1.0
        ):
            raise ValueError("volumetric_efficiency must be in (0, 1]")
        if (
            isinstance(self.hydraulic_stability_duration_ms, bool)
            or not isinstance(self.hydraulic_stability_duration_ms, int)
            or self.hydraulic_stability_duration_ms < 0
        ):
            raise ValueError(
                "hydraulic_stability_duration_ms must be a non-negative integer"
            )
        if self.difp_baseline_settle_duration_ms is not None and (
            isinstance(self.difp_baseline_settle_duration_ms, bool)
            or not isinstance(self.difp_baseline_settle_duration_ms, int)
            or self.difp_baseline_settle_duration_ms < 0
        ):
            raise ValueError(
                "difp_baseline_settle_duration_ms must be a non-negative integer when provided"
            )


@dataclass(frozen=True)
class FluidConfig:
    """Shared reduced-order fluid properties.

    Density is consumed by axial buoyancy and by decomposed hydraulic losses.
    ``apparent_viscosity_pa_s`` is only used to select the low-Reynolds-number
    Darcy limit; at drilling flow rates each hydraulic path uses its explicit
    effective turbulent friction factor.  This is intentionally a reduced
    engineering representation, not a full Herschel--Bulkley mud model.
    """

    density_kg_per_m3: float = 1_200.0
    apparent_viscosity_pa_s: float = 0.001

    def __post_init__(self) -> None:
        if not is_finite_real(self.density_kg_per_m3) or self.density_kg_per_m3 <= 0.0:
            raise ValueError("density_kg_per_m3 must be finite and positive")
        if (
            not is_finite_real(self.apparent_viscosity_pa_s)
            or self.apparent_viscosity_pa_s <= 0.0
        ):
            raise ValueError("apparent_viscosity_pa_s must be finite and positive")


@dataclass(frozen=True)
class AxialMechanicsConfig:
    """Phase 5 vertical/quasi-static hoisting and axial-model parameters.

    These values are intentionally modest model inputs, not claims about a
    universal rig. ``surface_suspended_assembly_mass_kg`` is an equipment
    input at the axial observation boundary: it represents travelling-block,
    hook, links, top-drive, and other rig-side mass that remains suspended
    below the relevant surface load-cell reference.  It is deliberately kept
    separate from string force balance and is not a tare or an empirical
    hookload offset.  Its provenance and limits are recorded in
    ``REFERENCES.md``.
    """

    steel_density_kg_per_m3: float = 7_850.0
    steel_youngs_modulus_pa: float = 197.0e9
    max_hoist_speed_m_per_s: float = 1.0
    # Used only by direct axial-component callers that do not supply the
    # unified rig's profile-owned feed envelope.  This is a physical rate,
    # not a historical "one full speed change per simulation step" shortcut.
    max_hoist_acceleration_m_per_s2: float = 1.0
    # Maximum resolved STRING payload. The selected axial model (vertical or
    # directional T&D) is checked only after its final load has been resolved.
    # Gross hook/load-cell capability is separately owned by
    # RigProfile.maximum_hookload_n and includes the rig-side suspended mass.
    max_hookload_n: float = 3.0e6
    max_surface_string_position_m: float = 6_000.0
    surface_suspended_assembly_mass_kg: float = 0.0
    # Serialization/state-consistency tolerance only. Physical contact occurs
    # at geometric feed >= hole depth and is never snapped by this tolerance.
    axial_state_tolerance_m: float = 0.001

    def __post_init__(self) -> None:
        for name, value in (
            ("steel_density_kg_per_m3", self.steel_density_kg_per_m3),
            ("steel_youngs_modulus_pa", self.steel_youngs_modulus_pa),
            ("max_hoist_speed_m_per_s", self.max_hoist_speed_m_per_s),
            ("max_hoist_acceleration_m_per_s2", self.max_hoist_acceleration_m_per_s2),
            ("max_hookload_n", self.max_hookload_n),
            ("max_surface_string_position_m", self.max_surface_string_position_m),
            ("axial_state_tolerance_m", self.axial_state_tolerance_m),
        ):
            if not is_finite_real(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            not is_finite_real(self.surface_suspended_assembly_mass_kg)
            or self.surface_suspended_assembly_mass_kg < 0.0
        ):
            raise ValueError("surface_suspended_assembly_mass_kg must be finite and non-negative")


@dataclass(frozen=True)
class RotaryDriveConfig:
    """Phase 6 lumped surface rotary-drive parameters.

    This configuration applies only to the surface rotary drive and the
    surface drillstring it actuates. It deliberately contains no bit-RPM,
    downhole-motor, toolface, or steering assumption.

    The equipment limits default to the documented output-side continuous
    drilling ratings of the named NOV TDS-10SH simulator reference drive:
    182 RPM and 22,288 ft·lbf continuous torque. NOV also publishes 85 RPM at
    maximum continuous torque, so the default continuous output-power envelope
    is *derived* from that output-side pair. The separate 400 hp motor rating
    is retained in the source ledger but is not assumed to be a continuous
    surface-output curve. The larger make-up/breakout ratings are not used for
    continuous rotary drilling. ``effective_rotary_inertia_kg_m2`` is an explicitly
    assumed lumped drive-plus-coupled-string response parameter; it is not an
    OEM inertia or a distributed torsional-string calculation.  Provenance and
    scope are recorded in ``REFERENCES.md``.
    """

    maximum_surface_rpm: float = 182.0
    maximum_continuous_torque_nm: float = 30_218.470_432_410_25
    maximum_continuous_power_w: float = 268_980.020_020_677_8
    effective_rotary_inertia_kg_m2: float = 10_000.0

    def __post_init__(self) -> None:
        for name, value in (
            ("maximum_surface_rpm", self.maximum_surface_rpm),
            ("maximum_continuous_torque_nm", self.maximum_continuous_torque_nm),
            ("maximum_continuous_power_w", self.maximum_continuous_power_w),
            ("effective_rotary_inertia_kg_m2", self.effective_rotary_inertia_kg_m2),
        ):
            if not is_finite_real(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class BitConfig:
    """Consumed parameters for the initial Phase 7 PDC bit-rock model.

    This is a deliberately transparent *generic reference PDC bit*, not an
    OEM bit design or a universal operating envelope.  The model consumes
    diameter, a declared WOB/RPM calibration range, an explicit flow
    applicability condition, and two clearly calibrated cutting coefficients.
    The WOB/RPM range is *not* an equipment rating and does not silently clip
    the equations: an out-of-range result is flagged for model-validity review.
    Their source classification and calibration point are recorded in
    ``REFERENCES.md``.
    """

    name: str = "generic-8p5in-pdc-energy-balance-v1"
    bit_type: str = "PDC"
    diameter_m: float = 0.2159
    minimum_calibrated_wob_n: float = 15_000.0
    maximum_calibrated_wob_n: float = 150_000.0
    minimum_calibrated_bit_rpm: float = 30.0
    maximum_calibrated_bit_rpm: float = 250.0
    # This is a declared applicability condition of the reduced cutting and
    # cleaning proxy, not a claim that a physical bit cannot turn/cut below it.
    minimum_modeled_hydraulic_flow_m3_per_min: float = 0.50
    reference_hydraulic_flow_m3_per_min: float = 1.00
    # The generic UCS-to-rotary-specific-energy closure is intentionally not
    # extrapolated toward zero-strength material.  This is a model-validity
    # boundary, not a physical formation-strength threshold or ROP limit.
    minimum_valid_formation_ucs_pa: float = 1.0e6
    cutting_efficiency: float = 0.85
    torque_wob_radius_factor: float = 0.30

    def __post_init__(self) -> None:
        if not self.name or not self.bit_type:
            raise ValueError("BitConfig name and bit_type must be non-empty")
        for name, value in (
            ("diameter_m", self.diameter_m),
            ("minimum_calibrated_wob_n", self.minimum_calibrated_wob_n),
            ("maximum_calibrated_wob_n", self.maximum_calibrated_wob_n),
            ("minimum_calibrated_bit_rpm", self.minimum_calibrated_bit_rpm),
            ("maximum_calibrated_bit_rpm", self.maximum_calibrated_bit_rpm),
            (
                "minimum_modeled_hydraulic_flow_m3_per_min",
                self.minimum_modeled_hydraulic_flow_m3_per_min,
            ),
            ("reference_hydraulic_flow_m3_per_min", self.reference_hydraulic_flow_m3_per_min),
            ("minimum_valid_formation_ucs_pa", self.minimum_valid_formation_ucs_pa),
            ("torque_wob_radius_factor", self.torque_wob_radius_factor),
        ):
            if not is_finite_real(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.maximum_calibrated_wob_n < self.minimum_calibrated_wob_n:
            raise ValueError("maximum_calibrated_wob_n must be at least the minimum")
        if self.maximum_calibrated_bit_rpm < self.minimum_calibrated_bit_rpm:
            raise ValueError("maximum_calibrated_bit_rpm must be at least the minimum")
        if (
            self.reference_hydraulic_flow_m3_per_min
            < self.minimum_modeled_hydraulic_flow_m3_per_min
        ):
            raise ValueError(
                "reference_hydraulic_flow_m3_per_min must be at least the modeled minimum"
            )
        if not is_finite_real(self.cutting_efficiency) or not (
            0.0 < self.cutting_efficiency <= 1.0
        ):
            raise ValueError("cutting_efficiency must be in (0, 1]")


@dataclass(frozen=True)
class SurfaceRotaryBitCouplingConfig:
    """Explicit Phase 7 surface-string-to-bit coupling for one configuration.

    This is an ideal, torsionally rigid surface-rotary BHA assumption used only
    when a scenario selects the Phase 7 surface-rotary drilling configuration.
    It is intentionally not an invariant of ``PhysicalState`` and is replaced
    by a configuration-specific downhole drive path in Phase 8.
    """

    surface_to_bit_speed_ratio: float = 1.0
    surface_to_bit_torque_efficiency: float = 1.0

    def __post_init__(self) -> None:
        for name, value in (
            ("surface_to_bit_speed_ratio", self.surface_to_bit_speed_ratio),
            ("surface_to_bit_torque_efficiency", self.surface_to_bit_torque_efficiency),
        ):
            if not is_finite_real(value) or not (0.0 < value <= 1.0):
                raise ValueError(f"{name} must be in (0, 1]")


@dataclass(frozen=True)
class PDMConfig:
    """Consumed Phase 8 positive-displacement-motor configuration.

    The named reference preset uses publicly reported output-side figures for
    one Baker Hughes conventional motor power section.  The finite torque and
    power envelope is a transparent simulator construction, not a reproduced
    OEM curve.  A maximum operating differential is treated as this model's
    bounded overload/stall threshold because a public stall curve is not used.
    """

    name: str
    outer_diameter_m: float
    minimum_flow_m3_per_min: float
    maximum_flow_m3_per_min: float
    output_speed_per_litre: float
    maximum_operating_differential_pressure_kpa: float
    maximum_output_torque_nm: float
    maximum_output_power_w: float
    motor_to_bit_speed_ratio: float = 1.0
    motor_to_bit_torque_efficiency: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("PDMConfig name must be non-empty")
        for name, value in (
            ("outer_diameter_m", self.outer_diameter_m),
            ("minimum_flow_m3_per_min", self.minimum_flow_m3_per_min),
            ("maximum_flow_m3_per_min", self.maximum_flow_m3_per_min),
            ("output_speed_per_litre", self.output_speed_per_litre),
            (
                "maximum_operating_differential_pressure_kpa",
                self.maximum_operating_differential_pressure_kpa,
            ),
            ("maximum_output_torque_nm", self.maximum_output_torque_nm),
            ("maximum_output_power_w", self.maximum_output_power_w),
            ("motor_to_bit_speed_ratio", self.motor_to_bit_speed_ratio),
            ("motor_to_bit_torque_efficiency", self.motor_to_bit_torque_efficiency),
        ):
            if not is_finite_real(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.maximum_flow_m3_per_min < self.minimum_flow_m3_per_min:
            raise ValueError("maximum_flow_m3_per_min must be at least the minimum")
        if not (0.0 < self.motor_to_bit_speed_ratio <= 1.0):
            raise ValueError("motor_to_bit_speed_ratio must be in (0, 1]")
        if not (0.0 < self.motor_to_bit_torque_efficiency <= 1.0):
            raise ValueError("motor_to_bit_torque_efficiency must be in (0, 1]")


@dataclass(frozen=True)
class SimulationSettings:
    """Fixed-step kernel settings with an integer-millisecond timebase.

    Hoist rate and axial limits belong to ``AxialMechanicsConfig``.  The fixed
    integration clock deliberately remains independent of telemetry cadence.
    """

    physics_dt_ms: int = 1_000
    telemetry_dt_ms: int = 5_000
    max_physics_steps: int = 100_000
    seed: int = 42
    model_version: str = "phase8-pdm-drilling-v1"

    def __post_init__(self) -> None:
        for name, value in (
            ("physics_dt_ms", self.physics_dt_ms),
            ("telemetry_dt_ms", self.telemetry_dt_ms),
            ("max_physics_steps", self.max_physics_steps),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.telemetry_dt_ms % self.physics_dt_ms != 0:
            raise ValueError(
                "telemetry_dt_ms must be an integer multiple of physics_dt_ms"
            )
        if not is_nonnegative_int(self.seed):
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(self.model_version, str) or not self.model_version:
            raise ValueError("model_version must be non-empty")

    @property
    def physics_dt_s(self) -> float:
        """Physics interval in seconds, derived exactly from milliseconds."""

        return self.physics_dt_ms / 1_000.0

    @property
    def telemetry_dt_s(self) -> float:
        """Ideal-observation cadence in seconds, derived from milliseconds."""

        return self.telemetry_dt_ms / 1_000.0

    @property
    def telemetry_steps(self) -> int:
        """Number of physics steps between due ideal observations."""

        return self.telemetry_dt_ms // self.physics_dt_ms
