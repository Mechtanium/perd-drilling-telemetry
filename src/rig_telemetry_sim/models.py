"""Typed run-planning and physical-foundation domain values."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import math
from typing import Literal

from ._validation import is_finite_real, is_nonnegative_int, is_positive_int
from .config import DrillingMode


Section = Literal["vertical", "build", "lateral"]


@dataclass(frozen=True)
class RunPlan:
    """A resolved drilling run plan."""

    well_id: str
    run_id: str
    job_number: str
    section: Section
    start_time: datetime
    start_md_m: float
    end_md_m: float
    rop_m_hr: float
    pipe_length_m: float
    anomaly: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("well_id", self.well_id),
            ("run_id", self.run_id),
            ("job_number", self.job_number),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        if self.section not in {"vertical", "build", "lateral"}:
            raise ValueError("section must be vertical, build, or lateral")
        if not isinstance(self.start_time, datetime):
            raise ValueError("start_time must be a datetime")
        for name, value in (
            ("start_md_m", self.start_md_m),
            ("end_md_m", self.end_md_m),
            ("rop_m_hr", self.rop_m_hr),
            ("pipe_length_m", self.pipe_length_m),
        ):
            if not is_finite_real(value):
                raise ValueError(f"{name} must be finite")
        if self.start_md_m < 0.0 or self.end_md_m <= self.start_md_m:
            raise ValueError("run MD must be non-negative and end_md_m must exceed start_md_m")
        if self.rop_m_hr <= 0.0 or self.pipe_length_m <= 0.0:
            raise ValueError("rop_m_hr and pipe_length_m must be positive")


@dataclass(frozen=True)
class PipeJoint:
    """One immutable physical drill-pipe joint.

    ``top_md_m`` and ``bottom_md_m`` are retained for the alpha planning API.
    In a composed rig simulation they are cumulative pipe-tally coordinates,
    not a second source of downhole deployment truth.  The joint's sampled
    ``joint_length_m`` is authoritative for inventory and stand geometry.
    """

    well_id: str
    run_id: str
    job_number: str
    section: Section
    joint_number: int
    joint_length_m: float
    top_md_m: float
    bottom_md_m: float
    planned_survey: bool
    joint_id: str | None = None
    source_classification: str = "SYNTHETIC"

    def __post_init__(self) -> None:
        if not is_positive_int(self.joint_number):
            raise ValueError("joint_number must be a positive integer")
        for name, value in (
            ("joint_length_m", self.joint_length_m),
            ("top_md_m", self.top_md_m),
            ("bottom_md_m", self.bottom_md_m),
        ):
            if not is_finite_real(value):
                raise ValueError(f"{name} must be finite")
        if self.joint_length_m <= 0.0 or self.top_md_m < 0.0 or self.bottom_md_m <= self.top_md_m:
            raise ValueError("PipeJoint requires positive length and increasing non-negative MD")
        if not math.isclose(
            self.joint_length_m,
            self.bottom_md_m - self.top_md_m,
            rel_tol=0.0,
            abs_tol=1.0e-9,
        ):
            raise ValueError("PipeJoint length must equal bottom_md_m - top_md_m")
        if not isinstance(self.planned_survey, bool):
            raise ValueError("planned_survey must be a bool")
        resolved_id = self.joint_id or f"J-{self.joint_number:04d}"
        if not isinstance(resolved_id, str) or not resolved_id:
            raise ValueError("PipeJoint joint_id must be a non-empty string")
        if not isinstance(self.source_classification, str) or not self.source_classification:
            raise ValueError("PipeJoint source_classification must be non-empty")
        object.__setattr__(self, "joint_id", resolved_id)


ActivityName = Literal[
    "pickup_bha",
    "trip_in",
    "drilling",
    "work_pipe",
    "connection",
    "survey",
    "trip_out",
    "laydown_bha",
]
HoistMode = Literal["hold", "move_to_depth", "maintain_on_bottom"]
ConnectionState = Literal["surface", "none", "connection", "survey", "terminal"]
StringComponentType = Literal["drill_pipe", "drill_collar"]


@dataclass(frozen=True)
class ControlIntent:
    """Physical boundary commands requested by the rig, never measurements.

    ``rotary_speed_command_rpm`` is a forward surface rotary-drive/drillstring
    speed request only.  A zero request means only that this Phase 6 surface
    drive is not commanded to rotate; it makes no claim about future downhole
    motor or bit rotation during a slide.

    ``hoist_target_depth_m`` is an effective surface string-feed target in a
    positive-down coordinate.  Off bottom it maps one-to-one to bit depth; at
    bottom it may instead become elastic set-down.  It is deliberately not a
    travelling-block coordinate.  The rig owns that distinct, field-facing
    position and supplies the feed envelope below.

    ``set_down_distance_command_m`` is a surface displacement request, not a
    WOB target.  The axial plant decides whether contact exists and derives
    actual WOB and hookload.
    """

    circulation_enabled: bool
    pump_speed_command_spm: float
    rotary_speed_command_rpm: float
    hoist_mode: HoistMode
    hoist_target_depth_m: float | None
    set_down_enabled: bool
    connection_state: ConnectionState
    set_down_distance_command_m: float = 0.0
    drilling_mode: DrillingMode = DrillingMode.ROTARY
    # The rig procedure, not an activity label, authorizes bit-rock removal.
    # A target is a rig-derived available-travel boundary, never a requested
    # hole-depth assignment.
    drilling_enabled: bool = False
    drilling_target_depth_m: float | None = None
    # Oriented slide penetration is physically inhibited until the surface
    # string has stopped within this explicit rig-owned tolerance.
    slide_stopped_rotation_tolerance_rpm: float = 0.1
    # ``baseline_interval_id`` identifies an intentionally requested operator
    # re-zero interval.  It is capture provenance only: procedure labels never
    # directly enable, suppress, or invalidate the derived public DIFP signal.
    baseline_interval_id: int | None = None
    # The axial plant receives the actual support boundary.  The rig owns the
    # support topology; the plant owns the resulting load response.
    string_support_mode: Literal["hook", "slips"] = "hook"
    # Rig-owned equipment limits bound this interval's string-feed response.
    # They are absent only for direct low-level plant calls that intentionally
    # exercise the plant without a RigSimulation.
    maximum_string_feed_speed_m_per_s: float | None = None
    maximum_string_feed_acceleration_m_per_s2: float | None = None
    maximum_string_feed_braking_m_per_s2: float | None = None
    # A disconnected top drive cannot transmit surface rotary torque or
    # provide hook-supported axial movement.  This is topology, not a
    # telemetry control.
    top_drive_connected: bool = True
    # The following are rig-equipment boundary parameters, not independent
    # telemetry dynamics.  They are optional so direct component callers keep
    # the historic deterministic behaviour.  ``RigProcedureExecutor`` owns
    # the values used by a unified operational run.
    circulation_path_connected: bool = True
    maneuver_id: str = "legacy"
    pump_acceleration_spm_per_s2: float | None = None
    pump_braking_spm_per_s2: float | None = None
    # Controller speed-rate ceiling for the acceleration-limited pump model.
    # It is distinct from max pump SPM: the former is SPM/s, the latter SPM.
    pump_speed_rate_limit_spm_per_s: float | None = None
    pump_disturbance_sigma_spm_per_s2: float = 0.0
    pump_disturbance_tau_s: float = 1.0
    pump_operating_target_sigma_spm: float = 0.0
    pump_operating_target_max_deviation_spm: float = 0.0
    pump_operating_target_tau_s: float = 1.0
    rotary_acceleration_rpm_per_s2: float | None = None
    rotary_braking_rpm_per_s2: float | None = None
    rotary_disturbance_sigma_rpm_per_s2: float = 0.0
    rotary_disturbance_tau_s: float = 1.0
    rotary_operating_target_sigma_rpm: float = 0.0
    rotary_operating_target_max_deviation_rpm: float = 0.0
    rotary_operating_target_tau_s: float = 1.0
    string_feed_disturbance_sigma_m_per_s2: float = 0.0
    string_feed_disturbance_tau_s: float = 1.0
    hydraulic_settle_tau_s: float = 0.0
    open_path_vent_tau_s: float = 0.0
    # Directional intent is independent of surface rotary RPM.  The scheduler
    # may leave these defaults untouched; a plan-following controller may
    # replace them for a drilling interval without becoming trajectory physics.
    toolface_rad: float = 0.0
    toolface_reference: Literal["gravity", "magnetic"] = "gravity"

    def __post_init__(self) -> None:
        if not isinstance(self.circulation_enabled, bool):
            raise ValueError("circulation_enabled must be a bool")
        if not is_finite_real(self.pump_speed_command_spm) or self.pump_speed_command_spm < 0.0:
            raise ValueError("pump_speed_command_spm must be finite and non-negative")
        if not is_finite_real(self.rotary_speed_command_rpm):
            raise ValueError("rotary_speed_command_rpm must be finite")
        if self.hoist_mode not in {"hold", "move_to_depth", "maintain_on_bottom"}:
            raise ValueError("hoist_mode is not supported")
        if self.hoist_target_depth_m is not None and (
            not is_finite_real(self.hoist_target_depth_m) or self.hoist_target_depth_m < 0.0
        ):
            raise ValueError("hoist_target_depth_m must be finite and non-negative when provided")
        if not isinstance(self.set_down_enabled, bool):
            raise ValueError("set_down_enabled must be a bool")
        if self.connection_state not in {"surface", "none", "connection", "survey", "terminal"}:
            raise ValueError("connection_state is not supported")
        if not is_finite_real(self.set_down_distance_command_m) or self.set_down_distance_command_m < 0.0:
            raise ValueError("set_down_distance_command_m must be finite and non-negative")
        if not isinstance(self.drilling_mode, DrillingMode):
            raise ValueError("drilling_mode must be a DrillingMode")
        if not isinstance(self.drilling_enabled, bool):
            raise ValueError("drilling_enabled must be a bool")
        if self.drilling_target_depth_m is not None and (
            not is_finite_real(self.drilling_target_depth_m)
            or self.drilling_target_depth_m < 0.0
        ):
            raise ValueError("drilling_target_depth_m must be finite and non-negative")
        if (
            not is_finite_real(self.slide_stopped_rotation_tolerance_rpm)
            or self.slide_stopped_rotation_tolerance_rpm < 0.0
        ):
            raise ValueError(
                "slide_stopped_rotation_tolerance_rpm must be finite and non-negative"
            )
        if self.baseline_interval_id is not None and not is_positive_int(
            self.baseline_interval_id
        ):
            raise ValueError("baseline_interval_id must be a positive integer when provided")
        if self.string_support_mode not in {"hook", "slips"}:
            raise ValueError("string_support_mode must be hook or slips")
        for name, value in (
            ("maximum_string_feed_speed_m_per_s", self.maximum_string_feed_speed_m_per_s),
            ("maximum_string_feed_acceleration_m_per_s2", self.maximum_string_feed_acceleration_m_per_s2),
            ("maximum_string_feed_braking_m_per_s2", self.maximum_string_feed_braking_m_per_s2),
        ):
            if value is not None and (not is_finite_real(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive when provided")
        if not isinstance(self.top_drive_connected, bool):
            raise ValueError("top_drive_connected must be a bool")
        if not isinstance(self.circulation_path_connected, bool):
            raise ValueError("circulation_path_connected must be a bool")
        if not isinstance(self.maneuver_id, str) or not self.maneuver_id:
            raise ValueError("maneuver_id must be a non-empty string")
        for name, value in (
            ("pump_acceleration_spm_per_s2", self.pump_acceleration_spm_per_s2),
            ("pump_braking_spm_per_s2", self.pump_braking_spm_per_s2),
            ("pump_speed_rate_limit_spm_per_s", self.pump_speed_rate_limit_spm_per_s),
            ("rotary_acceleration_rpm_per_s2", self.rotary_acceleration_rpm_per_s2),
            ("rotary_braking_rpm_per_s2", self.rotary_braking_rpm_per_s2),
        ):
            if value is not None and (not is_finite_real(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive when provided")
        for name, value in (
            ("pump_disturbance_sigma_spm_per_s2", self.pump_disturbance_sigma_spm_per_s2),
            ("pump_operating_target_sigma_spm", self.pump_operating_target_sigma_spm),
            (
                "pump_operating_target_max_deviation_spm",
                self.pump_operating_target_max_deviation_spm,
            ),
            ("rotary_disturbance_sigma_rpm_per_s2", self.rotary_disturbance_sigma_rpm_per_s2),
            ("rotary_operating_target_sigma_rpm", self.rotary_operating_target_sigma_rpm),
            (
                "rotary_operating_target_max_deviation_rpm",
                self.rotary_operating_target_max_deviation_rpm,
            ),
            ("string_feed_disturbance_sigma_m_per_s2", self.string_feed_disturbance_sigma_m_per_s2),
            ("hydraulic_settle_tau_s", self.hydraulic_settle_tau_s),
            ("open_path_vent_tau_s", self.open_path_vent_tau_s),
        ):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name, value in (
            ("pump_disturbance_tau_s", self.pump_disturbance_tau_s),
            ("pump_operating_target_tau_s", self.pump_operating_target_tau_s),
            ("rotary_disturbance_tau_s", self.rotary_disturbance_tau_s),
            ("rotary_operating_target_tau_s", self.rotary_operating_target_tau_s),
            ("string_feed_disturbance_tau_s", self.string_feed_disturbance_tau_s),
        ):
            if not is_finite_real(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not is_finite_real(self.toolface_rad):
            raise ValueError("toolface_rad must be finite")
        if self.toolface_reference not in {"gravity", "magnetic"}:
            raise ValueError("toolface_reference must be gravity or magnetic")


@dataclass(frozen=True)
class StringComponent:
    """One contiguous steel tubular section in a vertical string model.

    ``air_linear_weight_n_per_m`` is intentionally a force-per-length, not a
    mass.  It may originate from a published adjusted/assembly weight.  The
    annular geometry is used only for the simple axial-compliance calculation;
    it does not overwrite the published assembly weight with a naive tube-body
    mass calculation.
    """

    name: str
    component_type: StringComponentType
    length_m: float
    air_linear_weight_n_per_m: float
    outer_diameter_m: float
    inner_diameter_m: float
    is_bha_weight: bool
    source_id: str

    def __post_init__(self) -> None:
        if not self.name or not self.source_id:
            raise ValueError("String component name and source_id must be non-empty")
        for name, value in (
            ("length_m", self.length_m),
            ("air_linear_weight_n_per_m", self.air_linear_weight_n_per_m),
            ("outer_diameter_m", self.outer_diameter_m),
            ("inner_diameter_m", self.inner_diameter_m),
        ):
            if not is_finite_real(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.inner_diameter_m >= self.outer_diameter_m:
            raise ValueError("String component ID must be smaller than OD")
        if self.component_type == "drill_pipe" and self.is_bha_weight:
            raise ValueError("Drill pipe cannot be marked as BHA WOB weight")

    @property
    def axial_area_m2(self) -> float:
        """Nominal pipe-body annular area for ``EA/L`` compliance."""

        return math.pi / 4.0 * (
            self.outer_diameter_m**2 - self.inner_diameter_m**2
        )


@dataclass(frozen=True)
class DrillStringAssembly:
    """A finite reference string ordered from the bit upward.

    At a given bit depth the Phase 5 model consumes contiguous component length
    from the bit upward.  The final drill-pipe section is an available inventory
    bound, not an automatic pipe-handling/tally simulation.
    """

    name: str
    components_from_bit: tuple[StringComponent, ...]
    _component_bottoms_m: tuple[float, ...] = field(init=False, repr=False, compare=False)
    _prefix_air_weight_n: tuple[float, ...] = field(init=False, repr=False, compare=False)
    _prefix_bha_air_weight_n: tuple[float, ...] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _prefix_axial_compliance_area_inverse_m2_m: tuple[float, ...] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("DrillStringAssembly name must be non-empty")
        if not self.components_from_bit:
            raise ValueError("DrillStringAssembly requires at least one component")
        if not any(component.is_bha_weight for component in self.components_from_bit):
            raise ValueError("DrillStringAssembly requires BHA weight for WOB limits")
        bottoms_m: list[float] = []
        prefix_air_weight_n: list[float] = [0.0]
        prefix_bha_air_weight_n: list[float] = [0.0]
        prefix_axial_compliance_area_inverse_m2_m: list[float] = [0.0]
        accumulated_length_m = 0.0
        for component in self.components_from_bit:
            accumulated_length_m += component.length_m
            bottoms_m.append(accumulated_length_m)
            component_air_weight_n = (
                component.air_linear_weight_n_per_m * component.length_m
            )
            prefix_air_weight_n.append(prefix_air_weight_n[-1] + component_air_weight_n)
            prefix_bha_air_weight_n.append(
                prefix_bha_air_weight_n[-1]
                + (component_air_weight_n if component.is_bha_weight else 0.0)
            )
            prefix_axial_compliance_area_inverse_m2_m.append(
                prefix_axial_compliance_area_inverse_m2_m[-1]
                + component.length_m / component.axial_area_m2
            )
        # These are immutable derived indexes, not a second drillstring model.
        # They make repeated vertical suspended-length evaluations logarithmic
        # in component count while leaving the component data and Phase 5
        # equations unchanged.
        object.__setattr__(self, "_component_bottoms_m", tuple(bottoms_m))
        object.__setattr__(self, "_prefix_air_weight_n", tuple(prefix_air_weight_n))
        object.__setattr__(
            self,
            "_prefix_bha_air_weight_n",
            tuple(prefix_bha_air_weight_n),
        )
        object.__setattr__(
            self,
            "_prefix_axial_compliance_area_inverse_m2_m",
            tuple(prefix_axial_compliance_area_inverse_m2_m),
        )

    @property
    def available_length_m(self) -> float:
        """Maximum represented surface-to-bit length."""

        return self._component_bottoms_m[-1]

    @property
    def component_bottoms_m(self) -> tuple[float, ...]:
        """Cumulative bit-up component lengths for mechanics lookup."""

        return self._component_bottoms_m

    @property
    def prefix_air_weight_n(self) -> tuple[float, ...]:
        """Air-weight prefix sums aligned before each component index."""

        return self._prefix_air_weight_n

    @property
    def prefix_bha_air_weight_n(self) -> tuple[float, ...]:
        """BHA-only air-weight prefix sums aligned before each index."""

        return self._prefix_bha_air_weight_n

    @property
    def prefix_axial_compliance_area_inverse_m2_m(self) -> tuple[float, ...]:
        """Prefix of ``length / area``; mechanics applies Young's modulus."""

        return self._prefix_axial_compliance_area_inverse_m2_m


@dataclass(frozen=True)
class FormationInterval:
    """One measured-depth interval consumed by the Phase 7 bit-rock model.

    UCS is the deliberately small serious formation-strength representation;
    it is a physical quantity rather than a synthetic hardness index.  The
    two multipliers are interval-specific calibration seams for a generic bit
    model.  They are not rock classifications or universal correlations.
    """

    name: str
    top_md_m: float
    bottom_md_m: float
    unconfined_compressive_strength_pa: float
    specific_energy_multiplier: float = 1.0
    torque_multiplier: float = 1.0
    source_id: str = "ASSUMED"

    def __post_init__(self) -> None:
        if not self.name or not self.source_id:
            raise ValueError("Formation interval name and source_id must be non-empty")
        for name, value in (
            ("top_md_m", self.top_md_m),
            ("bottom_md_m", self.bottom_md_m),
            ("unconfined_compressive_strength_pa", self.unconfined_compressive_strength_pa),
            ("specific_energy_multiplier", self.specific_energy_multiplier),
            ("torque_multiplier", self.torque_multiplier),
        ):
            if not is_finite_real(value) or (
                value < 0.0 if name == "top_md_m" else value <= 0.0
            ):
                qualifier = "finite and non-negative" if name == "top_md_m" else "finite and positive"
                raise ValueError(f"{name} must be {qualifier}")
        if self.bottom_md_m <= self.top_md_m:
            raise ValueError("Formation interval bottom_md_m must exceed top_md_m")


@dataclass(frozen=True)
class FormationProfile:
    """Ordered non-overlapping measured-depth formation intervals."""

    name: str
    intervals: tuple[FormationInterval, ...]
    _interval_tops_md_m: tuple[float, ...] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not self.name or not self.intervals:
            raise ValueError("FormationProfile requires a name and at least one interval")
        previous_bottom: float | None = None
        for interval in self.intervals:
            # A profile is a partition of measured depth, not an approximate
            # lookup hint.  Accepting even a tiny unrepresented gap/overlap
            # makes boundary ownership ambiguous to the segmented drilling
            # integrator, so configuration values must meet exactly.
            if previous_bottom is not None and interval.top_md_m != previous_bottom:
                raise ValueError("Formation intervals must be contiguous and ordered")
            previous_bottom = interval.bottom_md_m
        # Formation lookup occurs at least once per physics evaluation.  This
        # immutable index is derived once, not a second source of formation
        # truth; it avoids allocating an O(number_of_intervals) tuple each
        # tick while preserving the profile's frozen public configuration.
        object.__setattr__(
            self,
            "_interval_tops_md_m",
            tuple(interval.top_md_m for interval in self.intervals),
        )

    @property
    def interval_tops_md_m(self) -> tuple[float, ...]:
        """Immutable bisect index derived from ``intervals``."""

        return self._interval_tops_md_m


@dataclass(frozen=True)
class GroundTruthEvent:
    """A completed rig-procedure action in the simulator's truth timeline."""

    event_id: str
    run_id: str
    activity_id: int
    activity: ActivityName
    activity_phase: str
    # These identify a drilling interval only.  Rig-first events that handle
    # an entire stand deliberately leave them unset rather than overloading a
    # drilling-joint number to mean a stand.
    joint_number: int | None
    joint_length_m: float | None
    planned_survey: bool
    start_time: datetime
    end_time: datetime
    duration_s: float
    terminal: bool
    completion_reason: str = "completed"
    # Rig-procedure context is additive privileged truth.  The historical
    # scheduler produces only joint-based events and therefore leaves the
    # stand fields unset.  A rig-first stand action supplies stand identity;
    # drilling/work/survey actions supply the drilling-interval identity.
    stand_id: str | None = None
    stand_number: int | None = None
    stand_length_m: float | None = None
    joint_id: str | None = None
    drilling_interval_id: int | None = None
    constituent_joint_ids: tuple[str, ...] = ()
    drilled_footage_m: float | None = None


@dataclass(frozen=True)
class SurveyEvent:
    """Generic scheduler truth for one connection survey window."""

    survey_id: str
    run_id: str
    joint_number: int
    planned_survey_depth_m: float
    connection_idle_start_time: datetime
    tool_window_start_time: datetime
    tool_window_end_time: datetime
    survey_start_time: datetime
    survey_end_time: datetime
    idle_duration_s: float
    planned_survey: bool = True
    drilling_interval_id: int | None = None
    stand_id: str | None = None
    constituent_joint_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunContext:
    """Immutable run-level inputs and deterministic simulation identity."""

    plan: RunPlan
    pipe_joints: tuple[PipeJoint, ...]
    simulation_start_time: datetime
    seed: int
    model_version: str
    pipe_tally_source: str = "generated_synthetic"
    pipe_length_distribution: str = "bounded_normal"
    pipe_length_mean_m: float | None = None
    pipe_length_std_m: float | None = None
    pipe_length_min_m: float | None = None
    pipe_length_max_m: float | None = None
    scenario_name: str = "programmatic"
    scenario_schema_version: int | None = None
    canonical_scenario_hash: str | None = None
    rig_profile_id: str | None = None
    procedure_profile_id: str | None = None
    equipment_profile_id: str | None = None
    formation_source_ids: tuple[str, ...] = ()
    calibration_ledger_id: str | None = None
    calibration_ledger_hash: str | None = None
    reference_id: str | None = None
    public_source_url: str | None = None
    public_source_license: str | None = None
    measured_anchor_bounds_m: tuple[float, float] | None = None
    synthetic_region_bounds_m: tuple[tuple[float, float], ...] = ()
    surrounding_operations_are_historical_reconstruction: bool = False
    reduced_order_limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.pipe_tally_source not in {"generated_synthetic", "user_supplied"}:
            raise ValueError(
                "pipe_tally_source must be 'generated_synthetic' or 'user_supplied'"
            )
        if not self.pipe_joints:
            raise ValueError("RunContext requires a nonempty physical pipe tally")
        ids = [joint.joint_id for joint in self.pipe_joints]
        if len(ids) != len(set(ids)):
            raise ValueError("Physical pipe tally joint IDs must be unique")
        if tuple(joint.joint_number for joint in self.pipe_joints) != tuple(
            range(1, len(self.pipe_joints) + 1)
        ):
            raise ValueError("Physical pipe tally joint numbers must be contiguous from one")
        previous_bottom = 0.0
        for joint in self.pipe_joints:
            if not math.isclose(joint.top_md_m, previous_bottom, abs_tol=1.0e-9):
                raise ValueError("Physical pipe tally coordinates must be ordered and contiguous")
            previous_bottom = joint.bottom_md_m


@dataclass(frozen=True)
class DifferentialPressureBaseline:
    """Operator-zeroed off-bottom circulating pressure and provenance.

    ``standpipe_pressure_kpa`` records the actual observed off-bottom SPP at
    capture. It is the immutable public EDR DIFP zero. Consequently, ordinary
    later flow variation can appear as small signed public DIFP variation,
    just as it can around an operator-zeroed field trace.

    ``comparable_standpipe_pressure_kpa`` is a separately evolved *unloaded
    equivalent* at current flow and hydraulic geometry. It is retained only
    for privileged hydraulic diagnostics: it isolates modeled load-dependent
    pressure from ordinary flow variation without changing public DIFP.
    """

    valid: bool = False
    standpipe_pressure_kpa: float | None = None
    comparable_standpipe_pressure_kpa: float | None = None
    pump_spm: float | None = None
    nominal_pump_target_spm: float | None = None
    flow_rate_m3_per_min: float | None = None
    bit_depth_m: float | None = None
    captured_at: datetime | None = None
    drilling_interval_joint_number: int | None = None
    invalidated_at: datetime | None = None
    invalidation_reason: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("standpipe_pressure_kpa", self.standpipe_pressure_kpa),
            (
                "comparable_standpipe_pressure_kpa",
                self.comparable_standpipe_pressure_kpa,
            ),
            ("pump_spm", self.pump_spm),
            ("nominal_pump_target_spm", self.nominal_pump_target_spm),
            ("flow_rate_m3_per_min", self.flow_rate_m3_per_min),
            ("bit_depth_m", self.bit_depth_m),
        ):
            if value is not None and (not is_finite_real(value) or value < 0.0):
                raise ValueError(f"{name} must be finite and non-negative when provided")
        if self.drilling_interval_joint_number is not None and not is_positive_int(
            self.drilling_interval_joint_number
        ):
            raise ValueError("drilling_interval_joint_number must be a positive integer when provided")
        if self.valid:
            if not all(
                value is not None
                for value in (
                    self.standpipe_pressure_kpa,
                    self.pump_spm,
                    self.flow_rate_m3_per_min,
                    self.bit_depth_m,
                    self.captured_at,
                    self.drilling_interval_joint_number,
                )
            ):
                raise ValueError("A valid differential-pressure baseline requires complete capture data")
        if not isinstance(self.valid, bool):
            raise ValueError("valid must be a bool")


@dataclass(frozen=True)
class PhysicalState:
    """Implemented plant state, owned exclusively by the physical plant.

    ``hole_depth_m`` is drilled history and deliberately does not follow bit
    position during trip/work movement.  Phase 5 adds an effective surface
    string-feed/block coordinate, vertical contact state, and quasi-static
    axial reactions.  Hydraulic values are ideal physical state, not sensor
    values. ``pump_speed_target_spm`` is the last bounded aggregate actuator
    target, used to evaluate hydraulic stability.
    ``additional_loaded_pressure_loss_kpa`` is the
    explicit Phase 4 coupling seam that a future drilling/motor model will
    calculate; it is not a scheduler command or sampled telemetry target.

    ``hookload_n`` is the modeled buoyed drillstring/BHA force contribution
    after the Phase 5 implicit tare. ``surface_hookload_n`` is the separate
    load-cell-facing quantity: string contribution plus any explicitly
    configured rig-side suspended assembly.  The latter is an equipment
    observation term, never part of string/WOB equilibrium.
    """

    timestamp: datetime
    bit_depth_m: float
    hole_depth_m: float
    # Effective positive-down hook/string-feed coordinate. It maps one-to-one
    # to bit depth only while off bottom; it is not a block position and does
    # not model pipe handling or mechanical advantage. The sole authoritative
    # travelling-block coordinate lives in ``RigState.block_position_m``.
    string_feed_position_m: float = 0.0
    string_feed_velocity_m_per_s: float = 0.0
    string_feed_acceleration_m_per_s2: float = 0.0
    string_feed_disturbance_m_per_s2: float = 0.0
    # The support boundary selected by the rig procedure.
    string_support_mode: Literal["hook", "slips", "surface"] = "hook"
    bit_bottom_clearance_m: float = 0.0
    on_bottom: bool = False
    suspended_buoyed_weight_n: float = 0.0
    available_bha_buoyed_weight_n: float = 0.0
    axial_stiffness_n_per_m: float = 0.0
    axial_compression_m: float = 0.0
    hookload_n: float = 0.0
    surface_hookload_n: float = 0.0
    weight_on_bit_n: float = 0.0
    hoist_limit_active: bool = False
    actual_pump_spm: float = 0.0
    # The nominal procedure demand remains in ControlIntent.  These two
    # physical fields retain the bounded, correlated operating-target offset
    # and the resulting effective machinery target separately from actual
    # pump speed.
    pump_operating_deviation_spm: float = 0.0
    # Operating-target variation is machinery state, not an activity-local
    # decoration. It becomes active only after an operator-zero baseline exists,
    # then persists across compatible procedure phases until the machine stops
    # or its nominal operating point materially changes.
    pump_operating_variation_active: bool = False
    pump_speed_target_spm: float = 0.0
    pump_spm_rate_per_s: float = 0.0
    pump_disturbance_spm_per_s2: float = 0.0
    flow_rate_m3_per_min: float = 0.0
    standpipe_pressure_kpa: float = 0.0
    standpipe_pressure_rate_kpa_per_s: float = 0.0
    additional_loaded_pressure_loss_kpa: float = 0.0
    # Internal reduced-order hydraulic truth. These terms are not automatically
    # exported as rig channels; they allow pressure-budget inspection and keep
    # the PDM contribution distinct from the rest of SPP.
    delta_p_surface_kpa: float = 0.0
    delta_p_string_kpa: float = 0.0
    delta_p_bha_kpa: float = 0.0
    delta_p_motor_kpa: float = 0.0
    delta_p_bit_kpa: float = 0.0
    delta_p_annulus_kpa: float = 0.0
    delta_p_additional_kpa: float = 0.0
    hydraulic_stable_elapsed_ms: int = 0
    differential_pressure_baseline: DifferentialPressureBaseline = (
        DifferentialPressureBaseline()
    )
    # Phase 6 surface-drive state. ``actual_surface_rpm`` is the rotary-drive
    # output/drillstring speed at surface, not bit or downhole-motor RPM.
    # Positive RPM is the only supported forward direction. The non-negative
    # ``external_reaction_torque_nm`` is a downstream torque *demand reflected
    # to the surface drive*, never a scheduler command or direct bit torque.
    # ``surface_torque_nm`` is signed total drive output torque: positive
    # drives forward rotation (including inertial acceleration), negative is
    # explicit active braking.
    actual_surface_rpm: float = 0.0
    rotary_operating_deviation_rpm: float = 0.0
    rotary_operating_variation_active: bool = False
    surface_rpm_target_rpm: float = 0.0
    surface_rpm_rate_per_s: float = 0.0
    rotary_disturbance_rpm_per_s2: float = 0.0
    surface_torque_nm: float = 0.0
    # Privileged decomposition of the modeled top-drive demand.  The public
    # surface channel remains ``surface_torque_nm`` only.
    rotary_inertial_torque_nm: float = 0.0
    # End-of-step drilling reports use the just-resolved bit/T&D load to keep
    # sampled source and bit powers coherent. This explicit one-pass staging
    # residual is separate from physical rotor inertia.
    rotary_staged_load_adjustment_torque_nm: float = 0.0
    available_drive_torque_nm: float = 0.0
    rotary_power_w: float = 0.0
    # Reaction actually consumed by the rotary integrator during this interval.
    # The staged T&D/bit solve publishes the next interval's demand in
    # ``external_reaction_torque_nm``.
    rotary_applied_reaction_torque_nm: float = 0.0
    external_reaction_torque_nm: float = 0.0
    rotary_limit_active: bool = False
    # Phase 7 bit-side response. These fields are deliberately distinct from
    # Phase 6 surface-drive state: a selected drivetrain resolves bit RPM and
    # available torque before this module records the resulting bit-rock load.
    bit_rpm: float = 0.0
    bit_torque_nm: float = 0.0
    bit_torque_demand_nm: float = 0.0
    surface_reflected_bit_torque_nm: float = 0.0
    rop_m_per_hr: float = 0.0
    mechanical_specific_energy_pa: float | None = None
    active_formation_name: str | None = None
    # A torque limit is a delivered-drive constraint. A validity warning is a
    # separate declaration that the generic bit calibration is being used
    # outside its stated WOB/RPM/flow/formation applicability range.
    drilling_torque_limited: bool = False
    drilling_model_validity_warning: bool = False
    # Compatibility summary for consumers that only need to know whether a
    # drilling result was constrained or outside the generic model range.
    drilling_limit_active: bool = False
    # Phase 8 downhole PDM state. This is a separate hydraulic-to-mechanical
    # actuator; it never aliases surface RPM/torque and is not projected as a
    # surface channel by default.
    motor_rpm: float = 0.0
    motor_torque_nm: float = 0.0
    motor_differential_pressure_kpa: float = 0.0
    motor_power_w: float = 0.0
    motor_hydraulic_power_w: float = 0.0
    motor_internal_loss_w: float = 0.0
    motor_stalled: bool = False
    motor_limit_active: bool = False
    # Drivetrain truth is separate from observed top-drive torque.  It records
    # the energy partition at the bit coordinate for reference diagnostics.
    bit_mechanical_power_w: float = 0.0
    drivetrain_surface_path_power_w: float = 0.0
    drivetrain_motor_path_power_w: float = 0.0
    terminal: bool = False
    completion_status: str = "in_progress"
    # Actual directional state is physical drilled-path truth. Planned geometry
    # is deliberately not stored here. Angles are radians, coordinates follow
    # North/East/TVD-down, and dogleg is the most recent drilled increment.
    actual_inclination_rad: float = 0.0
    actual_azimuth_rad: float = 0.0
    actual_tvd_m: float = 0.0
    actual_northing_m: float = 0.0
    actual_easting_m: float = 0.0
    actual_dogleg_angle_rad: float = 0.0
    actual_dogleg_severity_rad_per_m: float = 0.0
    toolface_rad: float = 0.0
    toolface_reference: str = "gravity"
    # Summary from the selected torque-and-drag model. The underlying vertical
    # axial values remain separately owned by hoisting for the vertical limit.
    torque_drag_normal_force_n: float = 0.0
    torque_drag_axial_friction_n: float = 0.0
    torque_drag_rotational_friction_torque_nm: float = 0.0
    # Signed reaction exerted by string/wellbore contact on the rotating
    # string.  Positive RPM therefore produces a negative reaction here;
    # ``torque_drag_rotational_friction_torque_nm`` remains its non-negative
    # magnitude for compatibility with existing T&D diagnostics.
    torque_drag_rotational_reaction_torque_nm: float = 0.0
    torque_drag_applied: bool = False
    torque_drag_model_valid: bool = True
    torque_drag_limit_reason: str | None = None


@dataclass(frozen=True)
class IdealSurfaceValues:
    """Sparse, immutable projection of currently implemented physical state.

    ``hookload_n`` is the generated rig load-cell-facing value. The distinct
    ``string_hookload_n`` retains the Phase 5 force-balance contribution for
    inspection; a configured rig-side suspended assembly is never folded into
    WOB or torque-and-drag. ``actual_surface_rpm`` and
    ``surface_torque_nm`` retain their Phase 6 surface-drive meanings; this
    projection includes implemented bit/motor truth where a compact field
    reference has a semantically comparable diagnostic.  These values remain
    generated state, never observed telemetry supplied to the plant.
    """

    timestamp: datetime
    bit_depth_m: float
    hole_depth_m: float
    string_feed_position_m: float
    string_feed_velocity_m_per_s: float
    on_bottom: bool
    hookload_n: float
    string_hookload_n: float
    weight_on_bit_n: float
    actual_pump_spm: float
    flow_rate_m3_per_min: float
    standpipe_pressure_kpa: float
    differential_pressure_kpa: float | None
    differential_pressure_baseline_valid: bool
    actual_surface_rpm: float
    surface_torque_nm: float
    rotary_power_w: float
    rotary_limit_active: bool
    bit_rpm: float
    bit_torque_nm: float
    rop_m_per_hr: float
    mechanical_specific_energy_pa: float | None
    drilling_torque_limited: bool
    drilling_model_validity_warning: bool
    drilling_limit_active: bool
    motor_rpm: float = 0.0
    motor_torque_nm: float = 0.0
    motor_differential_pressure_kpa: float = 0.0
    motor_power_w: float = 0.0
    motor_hydraulic_power_w: float = 0.0
    motor_internal_loss_w: float = 0.0
    bit_mechanical_power_w: float = 0.0
    drivetrain_surface_path_power_w: float = 0.0
    drivetrain_motor_path_power_w: float = 0.0
    terminal: bool = False
    completion_status: str = "in_progress"
