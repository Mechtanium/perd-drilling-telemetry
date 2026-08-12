"""Semi-idealized rig machinery, inventory, and procedure execution.

This module deliberately sits *above* the wellbore plant.  It owns procedure
meaning, tubular ownership, support topology, and a real travelling-block
coordinate.  It emits only physical boundary commands; it never assigns well
depth, WOB, pressure, torque, or telemetry values.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
import math
from typing import Literal, Mapping, Sequence

from ._validation import is_finite_real
from .config import AxialMechanicsConfig, DrillingMode, FluidConfig, HydraulicConfig, OperationalScheduleConfig, RotaryDriveConfig
from .dynamics import advance_ou_disturbance, bounded_maneuver_value
from .models import (
    ActivityName,
    ControlIntent,
    GroundTruthEvent,
    PhysicalState,
    PipeJoint,
    RunContext,
    SurveyEvent,
)
from .physics.hoisting import equilibrate_hoisting_at_position, surface_hookload_n
from .plant import initial_physical_state


SupportMode = Literal["hook", "slips", "surface"]
InitializationMode = Literal["full_operation", "prepositioned_interval"]
SlipActuatorState = Literal["released", "setting", "set", "releasing"]


@dataclass(frozen=True)
class MachineryDynamicsProfile:
    """Reduced-order, profile-owned machinery response assumptions.

    The current public profiles do not claim field-specific transient curves.
    Means and dispersions are therefore explicitly ``ASSUMED`` until a lawful
    reference strip identifies a particular parameter.  They vary maneuver
    response, not derived telemetry channels.
    """

    block_acceleration_std_m_per_s2: float = 0.025
    block_braking_std_m_per_s2: float = 0.025
    block_disturbance_sigma_m_per_s2: float = 0.008
    block_disturbance_tau_s: float = 6.0
    pump_acceleration_spm_per_s2: float = 12.0
    pump_braking_spm_per_s2: float = 15.0
    pump_speed_rate_limit_spm_per_s: float = 180.0
    pump_acceleration_std_spm_per_s2: float = 0.75
    pump_braking_std_spm_per_s2: float = 0.75
    pump_disturbance_sigma_spm_per_s2: float = 0.25
    pump_disturbance_tau_s: float = 5.0
    # These are *operating-demand* variations, intentionally distinct from
    # maneuver acceleration forcing.  They remain profile-owned ASSUMED
    # reduced-order values until a lawful reference strip identifies them.
    pump_operating_target_sigma_spm: float = 0.20
    pump_operating_target_max_deviation_spm: float = 0.60
    pump_operating_target_tau_s: float = 30.0
    rotary_acceleration_rpm_per_s2: float = 18.0
    rotary_braking_rpm_per_s2: float = 24.0
    rotary_acceleration_std_rpm_per_s2: float = 1.0
    rotary_braking_std_rpm_per_s2: float = 1.0
    rotary_disturbance_sigma_rpm_per_s2: float = 0.3
    rotary_disturbance_tau_s: float = 4.0
    rotary_operating_target_sigma_rpm: float = 0.25
    rotary_operating_target_max_deviation_rpm: float = 0.75
    rotary_operating_target_tau_s: float = 25.0
    pressure_response_tau_s: float = 1.5
    open_circulation_vent_tau_s: float = 0.35

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in (
            "block_disturbance_tau_s",
            "pump_acceleration_spm_per_s2",
            "pump_braking_spm_per_s2",
            "pump_speed_rate_limit_spm_per_s",
            "pump_disturbance_tau_s",
            "pump_operating_target_max_deviation_spm",
            "pump_operating_target_tau_s",
            "rotary_acceleration_rpm_per_s2",
            "rotary_braking_rpm_per_s2",
            "rotary_disturbance_tau_s",
            "rotary_operating_target_max_deviation_rpm",
            "rotary_operating_target_tau_s",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class RigProfile:
    """Physical capability/geometry for a semi-idealized rig.

    Values not directly supplied by a manufacturer are intentionally marked in
    ``parameter_classification``.  The profile is a capability envelope, not
    an automation implementation or a claimed digital twin.
    """

    profile_id: str
    rig_type: str
    stand_joint_count: int
    nominal_joint_length_m: float
    block_travel_m: float
    maximum_block_speed_m_per_s: float
    block_acceleration_m_per_s2: float
    block_braking_m_per_s2: float
    # Gross load-cell-boundary capacity.  This includes the separately
    # modeled rig-side suspended assembly as well as string hookload.
    maximum_hookload_n: float
    slips_capacity_n: float
    maximum_connection_makeup_torque_nm: float = 100_000.0
    machinery_dynamics: MachineryDynamicsProfile | None = field(default_factory=MachineryDynamicsProfile)
    parameter_classification: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.profile_id or not self.rig_type:
            raise ValueError("Rig profile ID and rig type must be non-empty")
        if self.stand_joint_count <= 0:
            raise ValueError("stand_joint_count must be positive")
        for name, value in (
            ("nominal_joint_length_m", self.nominal_joint_length_m),
            ("block_travel_m", self.block_travel_m),
            ("maximum_block_speed_m_per_s", self.maximum_block_speed_m_per_s),
            ("block_acceleration_m_per_s2", self.block_acceleration_m_per_s2),
            ("block_braking_m_per_s2", self.block_braking_m_per_s2),
            ("maximum_hookload_n", self.maximum_hookload_n),
            ("slips_capacity_n", self.slips_capacity_n),
            ("maximum_connection_makeup_torque_nm", self.maximum_connection_makeup_torque_nm),
        ):
            if not is_finite_real(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.machinery_dynamics is not None and not isinstance(
            self.machinery_dynamics, MachineryDynamicsProfile
        ):
            raise ValueError("machinery_dynamics must be a MachineryDynamicsProfile or None")

    @property
    def nominal_stand_length_m(self) -> float:
        return self.stand_joint_count * self.nominal_joint_length_m


@dataclass(frozen=True)
class ProcedureProfile:
    """Operational policy and semi-idealized action timings for one rig."""

    profile_id: str
    pump_speed_command_spm: float
    rotary_speed_command_rpm: float
    set_down_distance_command_m: float
    drilling_mode: DrillingMode
    off_bottom_clearance_m: float
    work_pipe_cycles_before_survey: int = 1
    maintain_circulation_during_work_pipe: bool = True
    maintain_rotation_during_work_pipe: bool = True
    static_survey_requires_pumps_down: bool = True
    stationary_velocity_tolerance_m_per_s: float = 0.002
    off_bottom_wob_tolerance_n: float = 1.0
    stopped_rpm_tolerance: float = 0.1
    stopped_pump_spm_tolerance: float = 0.01
    # A generic operational safety boundary, deliberately an ASSUMED profile
    # value rather than a universal IADC/OEM threshold.
    safe_disconnect_pressure_kpa: float = 25.0
    acquire_stand_duration_s: int = 20
    align_duration_s: int = 10
    spin_in_duration_s: int = 10
    make_up_duration_s: int = 15
    slips_actuation_duration_s: int = 8
    transfer_duration_s: int = 5
    disconnect_duration_s: int = 8
    raise_clear_duration_s: int = 12
    survey_duration_s: int = 120
    survey_settle_duration_s: int = 0
    survey_tool_window_duration_s: int = 0
    pickup_bha_duration_s: int = 1_200
    laydown_bha_duration_s: int = 1_200
    action_timeout_s: int = 900
    drilling_timeout_s: int = 14_400
    connection_makeup_torque_nm: float = 50_000.0

    def __post_init__(self) -> None:
        if not self.profile_id:
            raise ValueError("Procedure profile ID must be non-empty")
        if not isinstance(self.drilling_mode, DrillingMode):
            raise ValueError("drilling_mode must be a DrillingMode")
        for name, value in (
            ("pump_speed_command_spm", self.pump_speed_command_spm),
            ("rotary_speed_command_rpm", self.rotary_speed_command_rpm),
            ("set_down_distance_command_m", self.set_down_distance_command_m),
            ("off_bottom_clearance_m", self.off_bottom_clearance_m),
            ("off_bottom_wob_tolerance_n", self.off_bottom_wob_tolerance_n),
            ("stationary_velocity_tolerance_m_per_s", self.stationary_velocity_tolerance_m_per_s),
            ("stopped_rpm_tolerance", self.stopped_rpm_tolerance),
            ("stopped_pump_spm_tolerance", self.stopped_pump_spm_tolerance),
            ("safe_disconnect_pressure_kpa", self.safe_disconnect_pressure_kpa),
            ("connection_makeup_torque_nm", self.connection_makeup_torque_nm),
        ):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name, value in (
            ("acquire_stand_duration_s", self.acquire_stand_duration_s),
            ("align_duration_s", self.align_duration_s),
            ("spin_in_duration_s", self.spin_in_duration_s),
            ("make_up_duration_s", self.make_up_duration_s),
            ("slips_actuation_duration_s", self.slips_actuation_duration_s),
            ("transfer_duration_s", self.transfer_duration_s),
            ("disconnect_duration_s", self.disconnect_duration_s),
            ("raise_clear_duration_s", self.raise_clear_duration_s),
            ("survey_duration_s", self.survey_duration_s),
            ("survey_settle_duration_s", self.survey_settle_duration_s),
            ("survey_tool_window_duration_s", self.survey_tool_window_duration_s),
            ("pickup_bha_duration_s", self.pickup_bha_duration_s),
            ("laydown_bha_duration_s", self.laydown_bha_duration_s),
            ("action_timeout_s", self.action_timeout_s),
            ("drilling_timeout_s", self.drilling_timeout_s),
            ("work_pipe_cycles_before_survey", self.work_pipe_cycles_before_survey),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if (
            self.survey_settle_duration_s + self.survey_tool_window_duration_s
            > self.survey_duration_s
        ):
            raise ValueError("Survey component durations exceed total survey duration")
        for name, value in (
            ("maintain_circulation_during_work_pipe", self.maintain_circulation_during_work_pipe),
            ("maintain_rotation_during_work_pipe", self.maintain_rotation_during_work_pipe),
            ("static_survey_requires_pumps_down", self.static_survey_requires_pumps_down),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a bool")


@dataclass(frozen=True)
class RigInitialization:
    """Explicit surface or prepositioned interval initial condition."""

    mode: InitializationMode
    prehistory_omitted: bool
    initial_bit_depth_m: float | None = None
    initial_connected_length_m: float | None = None
    initial_deployed_length_m: float | None = None
    initial_support_mode: SupportMode = "hook"
    initial_top_drive_connected: bool = True
    initial_block_position_m: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"full_operation", "prepositioned_interval"}:
            raise ValueError("Rig initialization mode is not supported")
        if not isinstance(self.prehistory_omitted, bool):
            raise ValueError("prehistory_omitted must be a bool")
        if self.mode == "full_operation" and self.prehistory_omitted:
            raise ValueError("Full-operation start cannot omit prehistory")
        if self.mode == "full_operation" and any(
            value is not None
            for value in (
                self.initial_bit_depth_m,
                self.initial_connected_length_m,
                self.initial_deployed_length_m,
                self.initial_block_position_m,
            )
        ):
            raise ValueError(
                "Full-operation initialization cannot contain prepositioned geometry"
            )
        if self.mode == "full_operation" and not self.initial_top_drive_connected:
            raise ValueError(
                "Full-operation initialization cannot override surface top-drive state"
            )
        if self.mode == "full_operation" and self.initial_support_mode != "hook":
            raise ValueError(
                "Full-operation initialization cannot override surface support state"
            )
        for name, value in (
            ("initial_bit_depth_m", self.initial_bit_depth_m),
            ("initial_connected_length_m", self.initial_connected_length_m),
            ("initial_deployed_length_m", self.initial_deployed_length_m),
            ("initial_block_position_m", self.initial_block_position_m),
        ):
            if value is not None and (not is_finite_real(value) or value < 0.0):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.initial_support_mode not in {"hook", "slips"}:
            raise ValueError("initial_support_mode must be hook or slips")
        if not isinstance(self.initial_top_drive_connected, bool):
            raise ValueError("initial_top_drive_connected must be a bool")
        if self.mode == "prepositioned_interval":
            if not self.prehistory_omitted:
                raise ValueError("Prepositioned interval must declare omitted prehistory")
            if any(
                value is None
                for value in (
                    self.initial_bit_depth_m,
                    self.initial_connected_length_m,
                    self.initial_deployed_length_m,
                    self.initial_block_position_m,
                )
            ):
                raise ValueError("Prepositioned interval requires complete initial rig geometry")
            assert self.initial_bit_depth_m is not None
            assert self.initial_connected_length_m is not None
            assert self.initial_deployed_length_m is not None
            if self.initial_deployed_length_m < self.initial_bit_depth_m:
                raise ValueError("Initial deployed length cannot be less than bit depth")
            if self.initial_connected_length_m < self.initial_deployed_length_m:
                raise ValueError("Initial connected length cannot be less than deployed length")
            if self.initial_support_mode == "hook" and not self.initial_top_drive_connected:
                raise ValueError("Hook-supported prepositioned string requires top drive connection")


@dataclass(frozen=True)
class TubularJoint:
    joint_id: str
    length_m: float

    def __post_init__(self) -> None:
        if not self.joint_id or not is_finite_real(self.length_m) or self.length_m <= 0.0:
            raise ValueError("Tubular joint requires an ID and positive finite length")


@dataclass(frozen=True)
class Stand:
    stand_id: str
    joints: tuple[TubularJoint, ...]
    planned_survey_after: bool = True

    def __post_init__(self) -> None:
        if not self.stand_id or not self.joints:
            raise ValueError("Stand requires an ID and at least one joint")

    @property
    def length_m(self) -> float:
        return sum(joint.length_m for joint in self.joints)


@dataclass
class TubularInventory:
    """Conserved ordered BHA/joint/stand ownership model."""

    bha_length_m: float
    stands: dict[str, Stand]
    locations: dict[str, str]
    bha_connected: bool = False
    handled_stand_id: str | None = None

    def __post_init__(self) -> None:
        if not is_finite_real(self.bha_length_m) or self.bha_length_m <= 0.0:
            raise ValueError("BHA length must be finite and positive")
        if set(self.stands) != set(self.locations):
            raise ValueError("Every stand must have exactly one location")
        if any(location not in {"setback", "connected", "handled", "laid_down"} for location in self.locations.values()):
            raise ValueError("Unsupported tubular location")
        handled = [stand_id for stand_id, location in self.locations.items() if location == "handled"]
        if self.handled_stand_id is None and handled:
            raise ValueError("Handled stand location lacks handled_stand_id")
        if self.handled_stand_id is not None and handled != [self.handled_stand_id]:
            raise ValueError("Handled stand ownership is contradictory")

    @property
    def total_tubular_length_m(self) -> float:
        return self.bha_length_m + sum(stand.length_m for stand in self.stands.values())

    @property
    def connected_stand_ids(self) -> tuple[str, ...]:
        return tuple(stand_id for stand_id in self.stands if self.locations[stand_id] == "connected")

    @property
    def connected_length_m(self) -> float:
        return (self.bha_length_m if self.bha_connected else 0.0) + sum(
            self.stands[stand_id].length_m for stand_id in self.connected_stand_ids
        )

    @property
    def total_joint_count(self) -> int:
        return sum(len(stand.joints) for stand in self.stands.values())

    def acquire_next_stand(self) -> str:
        if self.handled_stand_id is not None:
            raise RuntimeError("A stand is already being handled")
        for stand_id, location in self.locations.items():
            if location == "setback":
                self.locations[stand_id] = "handled"
                self.handled_stand_id = stand_id
                return stand_id
        raise RuntimeError("No stand remains in setback inventory")

    def next_setback_stand(self) -> Stand:
        for stand_id, location in self.locations.items():
            if location == "setback":
                return self.stands[stand_id]
        raise RuntimeError("No stand remains in setback inventory")

    def top_connected_stand(self) -> Stand:
        connected = self.connected_stand_ids
        if not connected:
            raise RuntimeError("No stand is connected")
        return self.stands[connected[-1]]

    def connect_handled_stand(self) -> str:
        stand_id = self.handled_stand_id
        if stand_id is None or self.locations.get(stand_id) != "handled":
            raise RuntimeError("No correctly owned stand is available for connection")
        self.locations[stand_id] = "connected"
        self.handled_stand_id = None
        return stand_id

    def remove_top_stand(self) -> str:
        connected = self.connected_stand_ids
        if not connected:
            raise RuntimeError("Cannot remove a stand from an empty string")
        stand_id = connected[-1]
        self.locations[stand_id] = "handled"
        self.handled_stand_id = stand_id
        return stand_id

    def rack_handled_stand(self) -> str:
        stand_id = self.handled_stand_id
        if stand_id is None or self.locations.get(stand_id) != "handled":
            raise RuntimeError("No correctly owned stand is available for racking")
        self.locations[stand_id] = "setback"
        self.handled_stand_id = None
        return stand_id

    def assert_conserved(self) -> None:
        if set(self.stands) != set(self.locations):
            raise RuntimeError("Tubular inventory lost a stand")
        if sum(1 for location in self.locations.values() if location == "handled") > 1:
            raise RuntimeError("More than one stand is simultaneously handled")
        if self.handled_stand_id is not None and self.locations.get(self.handled_stand_id) != "handled":
            raise RuntimeError("Handled stand location is inconsistent")


class _ImmutableDict(dict):
    """Small read-only dict preserving mapping-shaped snapshot/export APIs."""

    @staticmethod
    def _immutable(*args, **kwargs):
        del args, kwargs
        raise TypeError("Simulation result snapshot mappings are immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable


@dataclass(frozen=True)
class TubularInventorySnapshot:
    """Immutable result-facing inventory ownership snapshot."""

    bha_length_m: float
    stands: Mapping[str, Stand]
    locations: Mapping[str, str]
    bha_connected: bool
    handled_stand_id: str | None

    @property
    def connected_stand_ids(self) -> tuple[str, ...]:
        return tuple(
            stand_id
            for stand_id in self.stands
            if self.locations[stand_id] == "connected"
        )

    @property
    def connected_length_m(self) -> float:
        return (self.bha_length_m if self.bha_connected else 0.0) + sum(
            self.stands[stand_id].length_m
            for stand_id in self.connected_stand_ids
        )


def snapshot_inventory(inventory: TubularInventory) -> TubularInventorySnapshot:
    return TubularInventorySnapshot(
        bha_length_m=inventory.bha_length_m,
        stands=_ImmutableDict(inventory.stands),
        locations=_ImmutableDict(inventory.locations),
        bha_connected=inventory.bha_connected,
        handled_stand_id=inventory.handled_stand_id,
    )


@dataclass(frozen=True)
class RigAction:
    """One condition-driven rig procedure action."""

    name: str
    activity: ActivityName
    phase: str
    duration_s: int = 0
    timeout_s: int = 900
    target_depth_m: float | None = None
    # A work-up endpoint is governed by the authoritative travelling-block
    # coordinate; its target bit depth only commands the intervening plant.
    target_block_position_m: float | None = None
    planned_survey: bool = False
    requires_circulation: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.phase:
            raise ValueError("Rig action name and phase must be non-empty")
        if self.duration_s < 0 or self.timeout_s <= 0:
            raise ValueError("Rig action durations require non-negative duration and positive timeout")
        if self.target_depth_m is not None and (
            not is_finite_real(self.target_depth_m) or self.target_depth_m < 0.0
        ):
            raise ValueError("Rig action target depth must be finite and non-negative")
        if self.target_block_position_m is not None and (
            not is_finite_real(self.target_block_position_m)
            or self.target_block_position_m < 0.0
        ):
            raise ValueError("Rig action target block position must be finite and non-negative")
        if not isinstance(self.requires_circulation, bool):
            raise ValueError("requires_circulation must be a bool")


@dataclass
class RigState:
    """Privileged machinery truth. It is not the normal EDR schema.

    In a normal operation ``deployed_length_m`` is the connected tubular
    centreline below the surface datum. It is therefore equal to bit MD:
    ``min(bit_md, bha_length)`` is deployed BHA and the remainder is deployed
    pipe. Connected inventory above that coordinate remains explicit surface
    handling geometry; the BHA is never added to bit MD a second time.
    """

    timestamp: datetime
    action_started_at: datetime
    current_action: RigAction | None
    inventory: TubularInventory
    deployed_length_m: float
    block_position_m: float
    block_velocity_m_per_s: float = 0.0
    block_acceleration_m_per_s2: float = 0.0
    block_disturbance_m_per_s2: float = 0.0
    support_mode: SupportMode = "hook"
    slips_set: bool = False
    slips_actuator_state: SlipActuatorState = "released"
    top_drive_connected: bool = True
    # Whether the surface pressure gauge still sees a mechanically closed
    # drilling circulation path.  Pumps and connection topology are distinct.
    circulation_path_connected: bool = True
    action_elapsed_ms: int = 0
    terminal: bool = False
    action_count: int = 0
    failure_reason: str | None = None
    drilling_interval_id: int = 1

    @property
    def connected_length_m(self) -> float:
        return self.inventory.connected_length_m

    @property
    def connection_topology(self) -> str:
        """Compact privileged topology derived from support and ownership."""

        if self.inventory.handled_stand_id is not None:
            return (
                "top_drive_to_handled_stand"
                if self.top_drive_connected
                else "handled_stand_unconnected"
            )
        if self.support_mode == "slips":
            return "string_in_slips_top_drive_connected" if self.top_drive_connected else "string_in_slips"
        if self.inventory.bha_connected:
            return "top_drive_to_active_string"
        return "surface_no_string"

    def assert_valid(self, physical_state: PhysicalState, profile: RigProfile) -> None:
        self.inventory.assert_conserved()
        if self.support_mode not in {"hook", "slips", "surface"}:
            raise RuntimeError("Unsupported string support mode")
        if self.support_mode == "slips" and not self.slips_set:
            raise RuntimeError("Slips support requires slips to be set")
        if self.support_mode == "hook" and not self.top_drive_connected:
            raise RuntimeError("Hook support requires a connected top drive")
        if self.support_mode == "surface":
            if not self.terminal:
                raise RuntimeError("Surface/no-string support is terminal-only")
            if (
                self.inventory.bha_connected
                or self.inventory.connected_stand_ids
                or self.inventory.handled_stand_id is not None
            ):
                raise RuntimeError("Surface/no-string state retains connected tubulars")
            if self.top_drive_connected or self.slips_set:
                raise RuntimeError("Surface/no-string state retains an active support path")
        if self.slips_set and self.support_mode != "slips":
            # A short load-transfer overlap is represented by action order:
            # accept hook first, then release slips in the next discrete action.
            if self.current_action is None or self.current_action.name not in {
                "transfer_to_slips", "accept_hook_load", "release_slips"
            }:
                raise RuntimeError("Slips are set without a matching support state")
        if self.slips_set != (self.slips_actuator_state in {"set", "releasing"}):
            raise RuntimeError("Slips latch state contradicts field-facing slips state")
        if self.deployed_length_m > self.connected_length_m + 1.0e-9:
            raise RuntimeError("Deployed tubular length exceeds connected length")
        if physical_state.bit_depth_m > self.deployed_length_m + 1.0e-6:
            raise RuntimeError("Bit depth exceeds physically deployed tubular length")
        if self.block_position_m < -1.0e-9 or self.block_position_m > profile.block_travel_m + 1.0e-9:
            raise RuntimeError("True block position exceeds rig travel")
        if (
            physical_state.surface_hookload_n > profile.maximum_hookload_n
            and self.support_mode == "hook"
        ):
            raise RuntimeError("Gross hook load exceeds rig profile capability")
        if physical_state.suspended_buoyed_weight_n > profile.slips_capacity_n and self.support_mode == "slips":
            raise RuntimeError("Slips load exceeds rig profile capability")
        if self.support_mode == "slips" and physical_state.string_support_mode != "slips":
            raise RuntimeError("Plant did not receive slips support boundary")
        if self.support_mode == "hook" and physical_state.string_support_mode != "hook":
            raise RuntimeError("Plant did not receive hook support boundary")
        if (
            self.support_mode == "surface"
            and physical_state.string_support_mode != "surface"
        ):
            raise RuntimeError("Plant did not receive surface/no-string boundary")
        if self.support_mode == "slips" and abs(physical_state.hookload_n) > 1.0e-6:
            raise RuntimeError("Slips support contradicts the solved unloaded hook path")


@dataclass(frozen=True)
class RigStateSnapshot:
    """Immutable, temporally consistent result-facing rig truth."""

    timestamp: datetime
    action_started_at: datetime
    current_action: RigAction | None
    inventory: TubularInventorySnapshot
    deployed_length_m: float
    block_position_m: float
    block_velocity_m_per_s: float
    block_acceleration_m_per_s2: float
    block_disturbance_m_per_s2: float
    support_mode: SupportMode
    slips_set: bool
    slips_actuator_state: SlipActuatorState
    top_drive_connected: bool
    circulation_path_connected: bool
    action_elapsed_ms: int
    terminal: bool
    action_count: int
    failure_reason: str | None
    drilling_interval_id: int

    @property
    def connected_length_m(self) -> float:
        return self.inventory.connected_length_m

    @property
    def connection_topology(self) -> str:
        if self.inventory.handled_stand_id is not None:
            return (
                "top_drive_to_handled_stand"
                if self.top_drive_connected
                else "handled_stand_unconnected"
            )
        if self.support_mode == "slips":
            return (
                "string_in_slips_top_drive_connected"
                if self.top_drive_connected
                else "string_in_slips"
            )
        if self.inventory.bha_connected:
            return "top_drive_to_active_string"
        return "surface_no_string"


def snapshot_rig_state(state: RigState) -> RigStateSnapshot:
    return RigStateSnapshot(
        timestamp=state.timestamp,
        action_started_at=state.action_started_at,
        current_action=state.current_action,
        inventory=snapshot_inventory(state.inventory),
        deployed_length_m=state.deployed_length_m,
        block_position_m=state.block_position_m,
        block_velocity_m_per_s=state.block_velocity_m_per_s,
        block_acceleration_m_per_s2=state.block_acceleration_m_per_s2,
        block_disturbance_m_per_s2=state.block_disturbance_m_per_s2,
        support_mode=state.support_mode,
        slips_set=state.slips_set,
        slips_actuator_state=state.slips_actuator_state,
        top_drive_connected=state.top_drive_connected,
        circulation_path_connected=state.circulation_path_connected,
        action_elapsed_ms=state.action_elapsed_ms,
        terminal=state.terminal,
        action_count=state.action_count,
        failure_reason=state.failure_reason,
        drilling_interval_id=state.drilling_interval_id,
    )


@dataclass(frozen=True)
class RigTelemetryState:
    """Field-facing rig observations sampled alongside ideal telemetry."""

    timestamp: datetime
    block_position_m: float
    slips_set: bool
    block_velocity_m_per_s: float = 0.0
    block_acceleration_m_per_s2: float = 0.0
    support_mode: SupportMode = "hook"
    circulation_path_connected: bool = True
    slips_actuator_state: SlipActuatorState = "released"
    pump_spm_rate_per_s: float = 0.0
    surface_rpm_rate_per_s: float = 0.0


def rig_profile(profile_id: str, *, nominal_joint_length_m: float) -> RigProfile:
    """Return an explicitly registered generic or synthetic-conditioned profile."""

    forge_profiles = {
        "forge_16a_synthetic_conditioned_rig_v1",
        "forge_16b_synthetic_conditioned_rig_v1",
        "forge_56_synthetic_conditioned_rig_v1",
        "forge_58_synthetic_conditioned_rig_v1",
        "forge_78b_synthetic_conditioned_rig_v1",
    }
    if profile_id not in {
        "precision_st1200_v1",
        "generic_conventional_v1",
        *forge_profiles,
    }:
        raise ValueError(f"Unknown rig profile ID: {profile_id}")

    if profile_id == "precision_st1200_v1":
        return RigProfile(
            profile_id=profile_id,
            rig_type="conventional_ac_super_triple",
            stand_joint_count=3,
            nominal_joint_length_m=nominal_joint_length_m,
            block_travel_m=36.0,
            maximum_block_speed_m_per_s=1.2,
            block_acceleration_m_per_s2=0.35,
            block_braking_m_per_s2=0.45,
            maximum_hookload_n=2.224e6,
            slips_capacity_n=2.224e6,
            parameter_classification=(
                ("drawworks_power", "OEM"),
                ("top_drive", "OEM"),
                ("pump_package", "OEM"),
                ("stand_joint_count", "DERIVED"),
                ("block_speed", "ASSUMED"),
                ("machinery_transient_response", "ASSUMED"),
                ("connection_makeup_torque", "ASSUMED"),
            ),
        )
    if profile_id in forge_profiles:
        # Field rig hardware is not asserted. Single-joint handling is a
        # synthetic, field-conditioned operating convention.
        return RigProfile(
            profile_id=profile_id,
            rig_type="conventional_synthetic_conditioned",
            stand_joint_count=1,
            nominal_joint_length_m=nominal_joint_length_m,
            block_travel_m=max(14.0, nominal_joint_length_m + 3.0),
            maximum_block_speed_m_per_s=1.0,
            block_acceleration_m_per_s2=0.25,
            block_braking_m_per_s2=0.35,
            maximum_hookload_n=3.0e6,
            slips_capacity_n=3.0e6,
            parameter_classification=(
                ("rig_identity", "UNKNOWN"),
                ("stand_joint_count", "DERIVED"),
                ("handling_timing", "CALIBRATED"),
                ("machinery_transient_response", "ASSUMED"),
                ("connection_makeup_torque", "ASSUMED"),
            ),
        )
    return RigProfile(
        profile_id=profile_id,
        rig_type="conventional_generic",
        stand_joint_count=1,
        nominal_joint_length_m=nominal_joint_length_m,
        block_travel_m=max(14.0, nominal_joint_length_m + 3.0),
        maximum_block_speed_m_per_s=1.0,
        block_acceleration_m_per_s2=0.25,
        block_braking_m_per_s2=0.35,
        maximum_hookload_n=3.0e6,
        slips_capacity_n=3.0e6,
        # Direct programmatic coordinators intentionally retain the legacy
        # deterministic plant response unless the caller selects a named
        # dynamic equipment profile.  Public shipped scenarios do so.
        machinery_dynamics=None,
        parameter_classification=(
            ("all_capabilities", "ASSUMED"),
            ("machinery_transient_response", "ASSUMED"),
        ),
    )


def procedure_profile(profile_id: str, schedule: OperationalScheduleConfig) -> ProcedureProfile:
    """Adapt existing scenario schedule values into an explicit procedure."""

    # Programmatic component tests may name an explicitly constructed
    # ProcedureProfile. Scenario composition applies the registered-ID gate;
    # this pure adapter does not silently select different equations by name.
    return ProcedureProfile(
        profile_id=profile_id,
        pump_speed_command_spm=schedule.pump_speed_command_spm,
        rotary_speed_command_rpm=schedule.rotary_speed_command_rpm,
        set_down_distance_command_m=schedule.drilling_set_down_distance_command_m,
        drilling_mode=schedule.drilling_mode,
        off_bottom_clearance_m=schedule.survey_off_bottom_m,
        work_pipe_cycles_before_survey=schedule.work_pipe_cycles_before_survey,
        maintain_circulation_during_work_pipe=schedule.maintain_circulation_during_work_pipe,
        maintain_rotation_during_work_pipe=schedule.maintain_rotation_during_work_pipe,
        static_survey_requires_pumps_down=schedule.static_survey_requires_pumps_down,
        survey_duration_s=(
            schedule.settle_duration_s
            + schedule.tool_window_duration_s
            + schedule.default_survey_procedure_duration_s
        ),
        survey_settle_duration_s=schedule.settle_duration_s,
        survey_tool_window_duration_s=schedule.tool_window_duration_s,
        pickup_bha_duration_s=schedule.pickup_bha_duration_s,
        laydown_bha_duration_s=schedule.laydown_bha_duration_s,
        action_timeout_s=max(schedule.movement_timeout_s, schedule.circulation_transition_timeout_s),
        drilling_timeout_s=schedule.drilling_timeout_s,
    )


def make_inventory(
    context: RunContext,
    profile: RigProfile,
    initialization: RigInitialization,
    *,
    bha_length_m: float = 30.0,
) -> TubularInventory:
    """Group the authoritative physical joint tally into rig stands."""

    initial_connected = (
        0.0
        if initialization.mode == "full_operation"
        else initialization.initial_connected_length_m or 0.0
    )
    stands: dict[str, Stand] = {}
    locations: dict[str, str] = {}
    connected_remaining = max(initial_connected - bha_length_m, 0.0)
    for stand_index, start in enumerate(
        range(0, len(context.pipe_joints), profile.stand_joint_count),
        start=1,
    ):
        physical_joints = context.pipe_joints[
            start : start + profile.stand_joint_count
        ]
        joints = tuple(
            TubularJoint(joint_id=joint.joint_id or f"J-{joint.joint_number:04d}", length_m=joint.joint_length_m)
            for joint in physical_joints
        )
        stand = Stand(
            stand_id=f"STAND-{stand_index:04d}",
            joints=joints,
            planned_survey_after=any(joint.planned_survey for joint in physical_joints),
        )
        stands[stand.stand_id] = stand
        if connected_remaining > 1.0e-9:
            locations[stand.stand_id] = "connected"
            connected_remaining -= stand.length_m
        else:
            locations[stand.stand_id] = "setback"
    inventory = TubularInventory(
        bha_length_m=bha_length_m,
        stands=stands,
        locations=locations,
        bha_connected=initialization.mode == "prepositioned_interval",
    )
    required_connected_m = max(context.plan.end_md_m, initial_connected)
    if inventory.total_tubular_length_m + 1.0e-9 < required_connected_m:
        raise ValueError(
            "Physical pipe tally is too short to reach the configured final depth"
        )
    if initialization.mode == "prepositioned_interval" and inventory.connected_length_m + 1.0e-9 < initial_connected:
        raise RuntimeError("Generated prepositioned inventory is too short")
    return inventory


def initial_physical_state_for_rig(
    context: RunContext,
    initialization: RigInitialization,
    *,
    inventory: TubularInventory,
    fluid_config: FluidConfig,
    axial_config: AxialMechanicsConfig,
    rotary_config: RotaryDriveConfig,
    string_assembly,
) -> PhysicalState:
    """Create a validated plant state for explicit rig initialization."""

    base = initial_physical_state(context, rotary_config, axial_config)
    if initialization.mode == "full_operation":
        return base
    assert initialization.initial_bit_depth_m is not None
    assert initialization.initial_deployed_length_m is not None
    depth = initialization.initial_bit_depth_m
    if depth > context.plan.start_md_m + 1.0e-9:
        raise ValueError("Prepositioned bit depth cannot exceed initial hole depth")
    if depth > initialization.initial_deployed_length_m + 1.0e-9:
        raise ValueError("Prepositioned bit depth exceeds deployed tubular length")
    if initialization.initial_connected_length_m is None or depth > initialization.initial_connected_length_m + 1.0e-9:
        raise ValueError("Prepositioned bit depth exceeds connected tubular length")
    update = equilibrate_hoisting_at_position(
        hole_depth_m=context.plan.start_md_m,
        string_feed_position_m=depth,
        string_feed_velocity_m_per_s=0.0,
        assembly=string_assembly,
        fluid_config=fluid_config,
        axial_config=axial_config,
    )
    state = replace(
        base,
        bit_depth_m=update.bit_depth_m,
        hole_depth_m=context.plan.start_md_m,
        string_feed_position_m=update.string_feed_position_m,
        string_feed_velocity_m_per_s=0.0,
        bit_bottom_clearance_m=update.bit_bottom_clearance_m,
        on_bottom=update.on_bottom,
        suspended_buoyed_weight_n=update.suspended_buoyed_weight_n,
        available_bha_buoyed_weight_n=update.available_bha_buoyed_weight_n,
        axial_stiffness_n_per_m=update.axial_stiffness_n_per_m,
        axial_compression_m=update.axial_compression_m,
        hookload_n=update.hookload_n,
        surface_hookload_n=surface_hookload_n(update.hookload_n, axial_config),
        weight_on_bit_n=update.weight_on_bit_n,
        string_support_mode=initialization.initial_support_mode,
    )
    if initialization.initial_support_mode == "slips":
        if state.on_bottom:
            raise ValueError("Prepositioned slips start must be off bottom")
        state = replace(
            state,
            hookload_n=0.0,
            surface_hookload_n=surface_hookload_n(0.0, axial_config),
            weight_on_bit_n=0.0,
            axial_compression_m=0.0,
        )
    return state


class RigProcedureExecutor:
    """State machine that makes rig procedures causal and deterministic."""

    def __init__(
        self,
        context: RunContext,
        profile: RigProfile,
        procedure: ProcedureProfile,
        initialization: RigInitialization,
        *,
        inventory: TubularInventory | None = None,
        survey_transport_required: bool = False,
        survey_transport_requires_circulation: bool = False,
        bha_length_m: float = 30.0,
    ) -> None:
        self.context = context
        self.profile = profile
        self.procedure = procedure
        self.initialization = initialization
        self.survey_transport_required = survey_transport_required
        self.survey_transport_requires_circulation = (
            survey_transport_requires_circulation
        )
        self.inventory = inventory or make_inventory(
            context,
            profile,
            initialization,
            bha_length_m=bha_length_m,
        )
        initial_depth = 0.0 if initialization.mode == "full_operation" else initialization.initial_bit_depth_m or 0.0
        initial_block = (
            profile.block_travel_m
            if initialization.mode == "full_operation"
            else initialization.initial_block_position_m
        )
        assert initial_block is not None
        first = RigAction(
            name="pickup_bha" if initialization.mode == "full_operation" else "ramp_pumps_up",
            activity="pickup_bha" if initialization.mode == "full_operation" else "drilling",
            phase="surface" if initialization.mode == "full_operation" else "pumps_up",
            duration_s=procedure.pickup_bha_duration_s if initialization.mode == "full_operation" else 0,
            timeout_s=max(procedure.action_timeout_s, procedure.pickup_bha_duration_s + 1),
        )
        self.state = RigState(
            timestamp=context.simulation_start_time,
            action_started_at=context.simulation_start_time,
            current_action=first,
            inventory=self.inventory,
            deployed_length_m=0.0 if initialization.mode == "full_operation" else initialization.initial_deployed_length_m or 0.0,
            block_position_m=initial_block,
            support_mode="hook" if initialization.mode == "full_operation" else initialization.initial_support_mode,
            slips_set=False if initialization.mode == "full_operation" else initialization.initial_support_mode == "slips",
            slips_actuator_state=(
                "released"
                if initialization.mode == "full_operation" or initialization.initial_support_mode == "hook"
                else "set"
            ),
            top_drive_connected=True if initialization.mode == "full_operation" else initialization.initial_top_drive_connected,
            circulation_path_connected=(
                initialization.mode == "prepositioned_interval"
                and initialization.initial_top_drive_connected
            ),
        )
        self._events: list[GroundTruthEvent] = []
        self._survey_events: list[SurveyEvent] = []
        self._pending: list[RigAction] = []
        self._last_physical_state: PhysicalState | None = None
        self._drill_target_m: float | None = None
        self._drilling_interval_start_md_m: float | None = None
        self._last_drilled_footage_m: float | None = None
        self._active_drilling_stand_id: str | None = None
        self._survey_sequence = 0
        self._survey_resume: Literal["connection", "trip_out"] = "connection"
        if initialization.mode == "prepositioned_interval":
            self._begin_drill_ahead()

    @property
    def current_activity(self) -> RigAction | None:
        return self.state.current_action

    @property
    def events(self) -> tuple[GroundTruthEvent, ...]:
        return tuple(self._events)

    @property
    def survey_events(self) -> tuple[SurveyEvent, ...]:
        return tuple(self._survey_events)

    def current_intent_for(self, physical_state: PhysicalState) -> ControlIntent:
        """Return one causal equipment boundary for the supplied plant state.

        The procedure names an action, but the rig geometry constrains its
        realizable string motion. This is the only route that transfers the
        travelling-block travel envelope into the physical plant.
        """

        action = self.state.current_action
        if action is None:
            return self._safe_intent("terminal")
        return self._bound_intent_to_rig(self._intent_for(action), physical_state)

    @property
    def current_intent(self) -> ControlIntent:
        """Compatibility view using the latest plant feedback when available."""

        state = self._last_physical_state
        if state is None:
            action = self.state.current_action
            return self._safe_intent("terminal") if action is None else self._intent_for(action)
        return self.current_intent_for(state)

    def activity_projection(self) -> tuple[str, str]:
        action = self.state.current_action
        return ("terminal", "terminal") if action is None else (action.activity, action.phase)

    def telemetry_state(self, physical: PhysicalState | None = None) -> RigTelemetryState:
        return RigTelemetryState(
            timestamp=self.state.timestamp,
            block_position_m=self.state.block_position_m,
            slips_set=self.state.slips_set,
            block_velocity_m_per_s=self.state.block_velocity_m_per_s,
            block_acceleration_m_per_s2=self.state.block_acceleration_m_per_s2,
            support_mode=self.state.support_mode,
            circulation_path_connected=self.state.circulation_path_connected,
            slips_actuator_state=self.state.slips_actuator_state,
            pump_spm_rate_per_s=0.0 if physical is None else physical.pump_spm_rate_per_s,
            surface_rpm_rate_per_s=0.0 if physical is None else physical.surface_rpm_rate_per_s,
        )

    def advance(
        self,
        elapsed_ms: int,
        physical_state: PhysicalState,
        *,
        survey_telemetry_complete: bool = True,
    ) -> GroundTruthEvent | None:
        """Consume post-plant feedback and complete at most one exact action."""

        if self.state.terminal or self.state.current_action is None:
            raise RuntimeError("Cannot advance a terminal rig procedure")
        if isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, int) or elapsed_ms < 0:
            raise ValueError("elapsed_ms must be a non-negative integer")
        action = self.state.current_action
        self._update_deployed_and_block(physical_state, elapsed_ms)
        self._last_physical_state = physical_state
        # This validates the rig state that issued the just-completed plant
        # command, before a discrete completion changes the next boundary.
        self.state.assert_valid(physical_state, self.profile)
        if action.activity == "survey":
            self._require_static_survey_state(physical_state)
        self.state.timestamp = physical_state.timestamp
        self.state.action_elapsed_ms += elapsed_ms
        self._advance_slips_actuator(action)
        if self.state.action_elapsed_ms > action.timeout_s * 1_000:
            self._fail(f"{action.activity}/{action.phase} exceeded {action.timeout_s}s timeout")
        if not self._complete_when_ready(
            action,
            physical_state,
            survey_telemetry_complete=survey_telemetry_complete,
        ):
            return None
        return self._complete_action(action, physical_state)

    def assert_valid(self, physical_state: PhysicalState) -> None:
        self.state.assert_valid(physical_state, self.profile)
        if (
            self.state.current_action is not None
            and self.state.current_action.activity == "survey"
        ):
            self._require_static_survey_state(physical_state)
        if self.initialization.mode != "full_operation":
            return
        # A normal generated operation has one non-negotiable lifecycle: it
        # starts with no deployed BHA at surface and ends there again. Existing
        # hole depth belongs to the well, not to the initial rig deployment.
        if self.state.action_count == 0:
            if self.state.current_action is None or self.state.current_action.name != "pickup_bha":
                raise RuntimeError("Full operation must begin with pickup_bha")
            if (
                abs(physical_state.bit_depth_m) > 1.0e-9
                or self.state.deployed_length_m > 1.0e-9
                or self.inventory.bha_connected
            ):
                raise RuntimeError("Full operation initial state must retain BHA at surface")
        elif self.inventory.bha_connected:
            expected_deployed_m = physical_state.bit_depth_m
            if not math.isclose(
                self.state.deployed_length_m,
                expected_deployed_m,
                abs_tol=1.0e-6,
            ):
                raise RuntimeError(
                    "Normal deployed tubular length does not equal physical bit MD"
                )
            deployed_pipe_m = max(
                physical_state.bit_depth_m - self.inventory.bha_length_m,
                0.0,
            )
            connected_pipe_m = sum(
                self.inventory.stands[stand_id].length_m
                for stand_id in self.inventory.connected_stand_ids
            )
            surface_pipe_m = connected_pipe_m - deployed_pipe_m
            if surface_pipe_m < -1.0e-6:
                raise RuntimeError("Deployed pipe exceeds connected physical pipe")
            active_stand_m = (
                self.inventory.top_connected_stand().length_m
                if self.inventory.connected_stand_ids
                else 0.0
            )
            if surface_pipe_m > (
                self.profile.block_travel_m + active_stand_m + 1.0e-6
            ):
                raise RuntimeError(
                    "Connected pipe above surface exceeds active stand/rig/block geometry"
                )
        if self.state.terminal:
            if self.inventory.bha_connected or self.inventory.connected_stand_ids:
                raise RuntimeError("Terminal full operation retains deployed tubular inventory")
            if (
                abs(physical_state.bit_depth_m) > 1.0e-6
                or self.state.deployed_length_m > 1.0e-6
                or self.state.circulation_path_connected
                or self.state.top_drive_connected
                or abs(physical_state.actual_pump_spm) > self.procedure.stopped_pump_spm_tolerance
                or abs(physical_state.actual_surface_rpm) > self.procedure.stopped_rpm_tolerance
                or abs(physical_state.weight_on_bit_n) > self.procedure.off_bottom_wob_tolerance_n
                or abs(physical_state.motor_torque_nm) > 1.0e-9
                or abs(physical_state.motor_differential_pressure_kpa) > 1.0e-9
            ):
                raise RuntimeError("Full operation terminal state is not a safe surface state")

    def _safe_intent(self, connection_state: str) -> ControlIntent:
        return ControlIntent(
            circulation_enabled=False,
            pump_speed_command_spm=0.0,
            rotary_speed_command_rpm=0.0,
            hoist_mode="hold",
            hoist_target_depth_m=None,
            set_down_enabled=False,
            connection_state=connection_state,  # type: ignore[arg-type]
            drilling_mode=self.procedure.drilling_mode,
            slide_stopped_rotation_tolerance_rpm=self.procedure.stopped_rpm_tolerance,
            string_support_mode=self.state.support_mode,
            maximum_string_feed_speed_m_per_s=self.profile.maximum_block_speed_m_per_s,
            maximum_string_feed_acceleration_m_per_s2=self.profile.block_acceleration_m_per_s2,
            maximum_string_feed_braking_m_per_s2=self.profile.block_braking_m_per_s2,
            top_drive_connected=self.state.top_drive_connected,
        )

    def _intent_for(self, action: RigAction) -> ControlIntent:
        state = self.state
        physical = self._last_physical_state
        support = state.support_mode
        dynamics = self.profile.machinery_dynamics
        maneuver_id = f"{state.action_count + 1}:{action.name}"
        if dynamics is None:
            pump_acceleration = None
            pump_braking = None
            rotary_acceleration = None
            rotary_braking = None
            dynamic_base = dict(
                pump_acceleration_spm_per_s2=None,
                pump_braking_spm_per_s2=None,
                pump_speed_rate_limit_spm_per_s=None,
                pump_disturbance_sigma_spm_per_s2=0.0,
                pump_disturbance_tau_s=1.0,
                pump_operating_target_sigma_spm=0.0,
                pump_operating_target_max_deviation_spm=0.0,
                pump_operating_target_tau_s=1.0,
                rotary_acceleration_rpm_per_s2=None,
                rotary_braking_rpm_per_s2=None,
                rotary_disturbance_sigma_rpm_per_s2=0.0,
                rotary_disturbance_tau_s=1.0,
                rotary_operating_target_sigma_rpm=0.0,
                rotary_operating_target_max_deviation_rpm=0.0,
                rotary_operating_target_tau_s=1.0,
                string_feed_disturbance_sigma_m_per_s2=0.0,
                string_feed_disturbance_tau_s=1.0,
                hydraulic_settle_tau_s=0.0,
                open_path_vent_tau_s=0.0,
            )
        else:
            pump_acceleration = bounded_maneuver_value(
            seed=self.context.seed,
            subsystem="pumps",
            maneuver_id=maneuver_id,
            parameter="acceleration",
            mean=dynamics.pump_acceleration_spm_per_s2,
            standard_deviation=dynamics.pump_acceleration_std_spm_per_s2,
            minimum=0.25 * dynamics.pump_acceleration_spm_per_s2,
            maximum=2.0 * dynamics.pump_acceleration_spm_per_s2,
            )
            pump_braking = bounded_maneuver_value(
            seed=self.context.seed,
            subsystem="pumps",
            maneuver_id=maneuver_id,
            parameter="braking",
            mean=dynamics.pump_braking_spm_per_s2,
            standard_deviation=dynamics.pump_braking_std_spm_per_s2,
            minimum=0.25 * dynamics.pump_braking_spm_per_s2,
            maximum=2.0 * dynamics.pump_braking_spm_per_s2,
            )
            rotary_acceleration = bounded_maneuver_value(
            seed=self.context.seed,
            subsystem="top_drive",
            maneuver_id=maneuver_id,
            parameter="acceleration",
            mean=dynamics.rotary_acceleration_rpm_per_s2,
            standard_deviation=dynamics.rotary_acceleration_std_rpm_per_s2,
            minimum=0.25 * dynamics.rotary_acceleration_rpm_per_s2,
            maximum=2.0 * dynamics.rotary_acceleration_rpm_per_s2,
            )
            rotary_braking = bounded_maneuver_value(
            seed=self.context.seed,
            subsystem="top_drive",
            maneuver_id=maneuver_id,
            parameter="braking",
            mean=dynamics.rotary_braking_rpm_per_s2,
            standard_deviation=dynamics.rotary_braking_std_rpm_per_s2,
            minimum=0.25 * dynamics.rotary_braking_rpm_per_s2,
            maximum=2.0 * dynamics.rotary_braking_rpm_per_s2,
            )
            dynamic_base = dict(
                pump_acceleration_spm_per_s2=pump_acceleration,
                pump_braking_spm_per_s2=pump_braking,
                pump_speed_rate_limit_spm_per_s=dynamics.pump_speed_rate_limit_spm_per_s,
                pump_disturbance_sigma_spm_per_s2=dynamics.pump_disturbance_sigma_spm_per_s2,
                pump_disturbance_tau_s=dynamics.pump_disturbance_tau_s,
                pump_operating_target_sigma_spm=dynamics.pump_operating_target_sigma_spm,
                pump_operating_target_max_deviation_spm=dynamics.pump_operating_target_max_deviation_spm,
                pump_operating_target_tau_s=dynamics.pump_operating_target_tau_s,
                rotary_acceleration_rpm_per_s2=rotary_acceleration,
                rotary_braking_rpm_per_s2=rotary_braking,
                rotary_disturbance_sigma_rpm_per_s2=dynamics.rotary_disturbance_sigma_rpm_per_s2,
                rotary_disturbance_tau_s=dynamics.rotary_disturbance_tau_s,
                rotary_operating_target_sigma_rpm=dynamics.rotary_operating_target_sigma_rpm,
                rotary_operating_target_max_deviation_rpm=dynamics.rotary_operating_target_max_deviation_rpm,
                rotary_operating_target_tau_s=dynamics.rotary_operating_target_tau_s,
                string_feed_disturbance_sigma_m_per_s2=dynamics.block_disturbance_sigma_m_per_s2,
                string_feed_disturbance_tau_s=dynamics.block_disturbance_tau_s,
                hydraulic_settle_tau_s=dynamics.pressure_response_tau_s,
                open_path_vent_tau_s=dynamics.open_circulation_vent_tau_s,
            )
        base = dict(
            circulation_enabled=False,
            pump_speed_command_spm=0.0,
            rotary_speed_command_rpm=0.0,
            hoist_mode="hold",
            hoist_target_depth_m=None,
            set_down_enabled=False,
            connection_state="connection",
            drilling_mode=self.procedure.drilling_mode,
            slide_stopped_rotation_tolerance_rpm=(
                self.procedure.stopped_rpm_tolerance
            ),
            string_support_mode=support,
            maximum_string_feed_speed_m_per_s=self.profile.maximum_block_speed_m_per_s,
            maximum_string_feed_acceleration_m_per_s2=self.profile.block_acceleration_m_per_s2,
            maximum_string_feed_braking_m_per_s2=self.profile.block_braking_m_per_s2,
            top_drive_connected=state.top_drive_connected,
            circulation_path_connected=state.circulation_path_connected,
            maneuver_id=maneuver_id,
            **dynamic_base,
        )
        if action.name in {"pickup_bha", "laydown_bha"}:
            base["connection_state"] = "surface"
        if action.name in {
            "lower_trip_stand",
            "lower_bha_into_hole",
            "pick_up_trip_stand",
            "pull_bha_to_surface",
            "pick_up_off_bottom",
            "return_to_bottom",
            "tag_bottom",
            "work_up",
            "work_down",
        }:
            base["hoist_mode"] = "move_to_depth"
            base["hoist_target_depth_m"] = action.target_depth_m
        if action.name in {"stop_feed", "work_pipe_stop_feed", "pick_up_off_bottom"}:
            base.update(
                circulation_enabled=True,
                pump_speed_command_spm=self.procedure.pump_speed_command_spm,
            )
        if (
            action.activity == "survey"
            and action.name in {"stop_block", "survey_acquire"}
            and not self.procedure.static_survey_requires_pumps_down
        ):
            # A circulation-dependent survey retains the established flow
            # through its static settle/acquisition window. A later connection
            # explicitly pumps down before mechanical breakout.
            base.update(
                circulation_enabled=True,
                pump_speed_command_spm=self.procedure.pump_speed_command_spm,
            )
        if action.name == "work_pipe_stop_feed":
            base["rotary_speed_command_rpm"] = (
                self.procedure.rotary_speed_command_rpm
                if self.procedure.maintain_rotation_during_work_pipe
                and self.procedure.drilling_mode != DrillingMode.SLIDE
                else 0.0
            )
        if action.name == "ramp_rotary_down":
            # A normal connection or trip begins with circulation still
            # established.  A static survey that has already completed a
            # pump-down must not spuriously spin pumps back up just to stop
            # rotary again before trip-out.
            retain_circulation = (
                action.activity != "trip_out"
                or physical is None
                or physical.actual_pump_spm > self.procedure.stopped_pump_spm_tolerance
            )
            if retain_circulation:
                base.update(
                    circulation_enabled=True,
                    pump_speed_command_spm=self.procedure.pump_speed_command_spm,
                )
        if action.name in {"ramp_pumps_up", "survey_pumps_up"}:
            base.update(
                circulation_enabled=True,
                pump_speed_command_spm=self.procedure.pump_speed_command_spm,
                baseline_interval_id=state.drilling_interval_id,
            )
        if action.name == "re_zero_off_bottom":
            # Hold a physically off-bottom, unloaded circulating condition
            # until the plant confirms a settled comparable DIFP baseline.
            base.update(
                circulation_enabled=True,
                pump_speed_command_spm=self.procedure.pump_speed_command_spm,
                rotary_speed_command_rpm=(
                    0.0
                    if self.procedure.drilling_mode == DrillingMode.SLIDE
                    else self.procedure.rotary_speed_command_rpm
                ),
                connection_state="none",
                baseline_interval_id=state.drilling_interval_id,
            )
        if action.name in {"tag_bottom", "return_to_bottom"}:
            # These are physical approach actions between already established
            # drilling states. They must not accidentally command a pump-down
            # simply because the procedure changed names.
            base.update(
                circulation_enabled=True,
                pump_speed_command_spm=self.procedure.pump_speed_command_spm,
                baseline_interval_id=state.drilling_interval_id,
            )
        if action.name in {"tag_bottom", "return_to_bottom"}:
            # A qualified off-bottom baseline has already been captured.  Do
            # not brake the top drive during the short causal return to bottom
            # only to re-accelerate it in establish-WOB on the next tick.
            base["rotary_speed_command_rpm"] = (
                0.0
                if self.procedure.drilling_mode == DrillingMode.SLIDE
                else self.procedure.rotary_speed_command_rpm
            )
        if action.name == "ramp_pumps_down":
            base.update(circulation_enabled=False, pump_speed_command_spm=0.0)
        if action.name == "ramp_rotary_up":
            base.update(
                circulation_enabled=True,
                pump_speed_command_spm=self.procedure.pump_speed_command_spm,
                rotary_speed_command_rpm=(
                    0.0 if self.procedure.drilling_mode == DrillingMode.SLIDE else self.procedure.rotary_speed_command_rpm
                ),
                baseline_interval_id=state.drilling_interval_id,
            )
        if action.name == "establish_wob":
            base.update(
                circulation_enabled=True,
                pump_speed_command_spm=self.procedure.pump_speed_command_spm,
                rotary_speed_command_rpm=(
                    0.0 if self.procedure.drilling_mode == DrillingMode.SLIDE else self.procedure.rotary_speed_command_rpm
                ),
                hoist_mode="maintain_on_bottom",
                set_down_enabled=True,
                set_down_distance_command_m=self.procedure.set_down_distance_command_m,
                connection_state="none",
                baseline_interval_id=state.drilling_interval_id,
            )
        if action.name == "drill_available_travel":
            base.update(
                circulation_enabled=True,
                pump_speed_command_spm=self.procedure.pump_speed_command_spm,
                rotary_speed_command_rpm=(
                    0.0 if self.procedure.drilling_mode == DrillingMode.SLIDE else self.procedure.rotary_speed_command_rpm
                ),
                hoist_mode="maintain_on_bottom",
                set_down_enabled=True,
                set_down_distance_command_m=self.procedure.set_down_distance_command_m,
                connection_state="none",
                drilling_enabled=True,
                drilling_target_depth_m=self._drill_target_m,
                baseline_interval_id=state.drilling_interval_id,
            )
        if action.name in {"work_up", "work_down"}:
            base.update(
                circulation_enabled=self.procedure.maintain_circulation_during_work_pipe,
                pump_speed_command_spm=(
                    self.procedure.pump_speed_command_spm
                    if self.procedure.maintain_circulation_during_work_pipe
                    else 0.0
                ),
                rotary_speed_command_rpm=(
                    self.procedure.rotary_speed_command_rpm
                    if self.procedure.maintain_rotation_during_work_pipe
                    and self.procedure.drilling_mode != DrillingMode.SLIDE
                    else 0.0
                ),
                connection_state="survey",
            )
        if action.name in {
            "survey_settle",
            "survey_tool_window",
            "survey_acquire",
            "survey_transmit",
        }:
            base["connection_state"] = "survey"
        if action.requires_circulation:
            base.update(
                circulation_enabled=True,
                pump_speed_command_spm=self.procedure.pump_speed_command_spm,
                connection_state="survey",
            )
        if action.name in {"set_slips", "transfer_to_slips", "break_out_top_drive", "raise_top_drive_clear", "acquire_stand", "align_stand", "spin_in_top", "make_up_top", "spin_in_bottom", "make_up_bottom", "disconnect_removed_stand", "rack_stand"}:
            base["connection_state"] = "connection"
        # `physical` is intentionally not used to set an observed value; the
        # executor only selects physical commands and boundaries.
        del physical
        return ControlIntent(**base)

    def _bound_intent_to_rig(
        self,
        intent: ControlIntent,
        physical: PhysicalState,
    ) -> ControlIntent:
        """Bound hook-supported feed by the sole rig block coordinate.

        ``string_feed_position_m`` is a separate axial-compliance coordinate;
        it is never exported as a block position. While the hook carries the
        string, each metre of bit motion consumes one metre of true block
        travel. Slips isolate the lower string, allowing an explicit free-block
        reposition action to move the block without moving the bit.
        """

        if self.state.support_mode != "hook":
            return replace(intent, top_drive_connected=self.state.top_drive_connected)
        downward_available_m = max(self.state.block_position_m, 0.0)
        upward_available_m = max(self.profile.block_travel_m - self.state.block_position_m, 0.0)
        target = intent.hoist_target_depth_m
        if intent.hoist_mode == "move_to_depth" and target is not None:
            if target >= physical.bit_depth_m:
                target = min(target, physical.bit_depth_m + downward_available_m)
            else:
                target = max(target, physical.bit_depth_m - upward_available_m)
            intent = replace(intent, hoist_target_depth_m=target)
        if intent.drilling_enabled:
            requested = intent.drilling_target_depth_m
            if requested is not None:
                # Penetration follows the controlled hook/feed while the bit
                # remains on bottom; no travel means no more hole growth.
                requested = min(requested, physical.hole_depth_m + downward_available_m)
                intent = replace(intent, drilling_target_depth_m=requested)
        return replace(intent, top_drive_connected=self.state.top_drive_connected)

    def _complete_when_ready(
        self,
        action: RigAction,
        physical: PhysicalState,
        *,
        survey_telemetry_complete: bool = True,
    ) -> bool:
        elapsed = self.state.action_elapsed_ms >= action.duration_s * 1_000
        if action.name in {
            "lower_trip_stand",
            "lower_bha_into_hole",
            "pick_up_trip_stand",
            "pull_bha_to_surface",
            "pick_up_off_bottom",
            "return_to_bottom",
            "tag_bottom",
            "work_up",
            "work_down",
        }:
            target_reached = (
                action.target_depth_m is not None
                and math.isclose(physical.bit_depth_m, action.target_depth_m, abs_tol=1.0e-6)
            )
            settled = (
                abs(physical.string_feed_velocity_m_per_s)
                <= self.procedure.stationary_velocity_tolerance_m_per_s
                and abs(self.state.block_velocity_m_per_s)
                <= self.procedure.stationary_velocity_tolerance_m_per_s
            )
            work_topology_valid = (
                self.state.support_mode == "hook" and self.state.top_drive_connected
            )
            if action.name == "work_down":
                return (
                    target_reached
                    and settled
                    and work_topology_valid
                    and not physical.on_bottom
                    and physical.weight_on_bit_n <= self.procedure.off_bottom_wob_tolerance_n
                )
            if action.name == "work_up":
                return (
                    action.target_block_position_m is not None
                    and math.isclose(
                        self.state.block_position_m,
                        action.target_block_position_m,
                        abs_tol=1.0e-6,
                    )
                    and settled
                    and work_topology_valid
                )
            return target_reached and settled
        if action.name in {"ramp_pumps_up", "survey_pumps_up"}:
            return (
                physical.actual_pump_spm >= self.procedure.pump_speed_command_spm - 0.1
                and physical.flow_rate_m3_per_min > 0.0
                and elapsed
            )
        if action.name == "ramp_pumps_down":
            return (
                physical.actual_pump_spm <= 0.01
                and physical.flow_rate_m3_per_min <= 0.001
                and physical.standpipe_pressure_kpa <= self.procedure.safe_disconnect_pressure_kpa
                and elapsed
            )
        if action.name == "ramp_rotary_down":
            return abs(physical.actual_surface_rpm) <= 0.1 and elapsed
        if action.name == "ramp_rotary_up":
            target = 0.0 if self.procedure.drilling_mode == DrillingMode.SLIDE else self.procedure.rotary_speed_command_rpm
            return physical.actual_surface_rpm >= target - 0.1 and elapsed
        if action.name == "re_zero_off_bottom":
            return (
                elapsed
                and physical.differential_pressure_baseline.valid
                and not physical.on_bottom
                and physical.weight_on_bit_n <= self.procedure.off_bottom_wob_tolerance_n
                and abs(physical.string_feed_velocity_m_per_s)
                <= self.procedure.stationary_velocity_tolerance_m_per_s
                and abs(self.state.block_velocity_m_per_s)
                <= self.procedure.stationary_velocity_tolerance_m_per_s
            )
        if action.name in {"stop_block", "work_pipe_stop_feed"}:
            return (
                abs(physical.string_feed_velocity_m_per_s)
                <= self.procedure.stationary_velocity_tolerance_m_per_s
                and abs(self.state.block_velocity_m_per_s)
                <= self.procedure.stationary_velocity_tolerance_m_per_s
                and elapsed
            )
        if action.name == "set_slips":
            return elapsed and self.state.slips_actuator_state == "set"
        if action.name == "transfer_to_slips":
            return elapsed and self.state.slips_actuator_state == "set"
        if action.name == "release_slips":
            return elapsed and self.state.slips_actuator_state == "released"
        if action.name in {"break_out_top_drive", "disconnect_top_drive"}:
            return (
                elapsed
                and self.state.support_mode == "slips"
                and self.state.slips_actuator_state == "set"
                and abs(physical.actual_surface_rpm) <= self.procedure.stopped_rpm_tolerance
                and physical.actual_pump_spm <= self.procedure.stopped_pump_spm_tolerance
                and physical.standpipe_pressure_kpa <= self.procedure.safe_disconnect_pressure_kpa
            )
        if action.name == "survey_acquire":
            mechanically_ready = (
                self.state.support_mode == "slips"
                and self.state.slips_set
                and self.state.slips_actuator_state == "set"
                and not physical.on_bottom
                and physical.weight_on_bit_n <= self.procedure.off_bottom_wob_tolerance_n
                and abs(physical.string_feed_velocity_m_per_s)
                <= self.procedure.stationary_velocity_tolerance_m_per_s
                and abs(self.state.block_velocity_m_per_s)
                <= self.procedure.stationary_velocity_tolerance_m_per_s
                and abs(physical.actual_surface_rpm) <= self.procedure.stopped_rpm_tolerance
            )
            hydraulically_ready = (
                not self.procedure.static_survey_requires_pumps_down
                or (
                    physical.actual_pump_spm <= self.procedure.stopped_pump_spm_tolerance
                    and physical.flow_rate_m3_per_min <= 0.001
                    and physical.standpipe_pressure_kpa <= self.procedure.safe_disconnect_pressure_kpa
                )
            )
            return elapsed and mechanically_ready and hydraulically_ready
        if action.name == "survey_transmit":
            return elapsed and survey_telemetry_complete
        if action.name == "raise_top_drive_clear":
            return (
                elapsed
                and math.isclose(self.state.block_position_m, self.profile.block_travel_m, abs_tol=1.0e-6)
                and abs(self.state.block_velocity_m_per_s) <= self.procedure.stationary_velocity_tolerance_m_per_s
            )
        if action.name == "lower_top_drive_for_pickup":
            return (
                elapsed
                and math.isclose(self.state.block_position_m, 0.0, abs_tol=1.0e-6)
                and abs(self.state.block_velocity_m_per_s) <= self.procedure.stationary_velocity_tolerance_m_per_s
            )
        if action.name == "establish_wob":
            # A finite-braking feed reaches contact before it reaches the
            # commanded elastic set-down.  Completing on the first positive
            # WOB would therefore turn the action label into a hidden load
            # command and carry an arbitrary partial WOB into drill-ahead.
            # The hoisting solver saturates the requested position at the BHA
            # neutral point when necessary, so zero feed/block velocity is the
            # physical terminal condition for either the requested set-down
            # or that explicit mechanics limit.
            return (
                physical.on_bottom
                and physical.weight_on_bit_n > 0.0
                and abs(physical.string_feed_velocity_m_per_s)
                <= self.procedure.stationary_velocity_tolerance_m_per_s
                and abs(self.state.block_velocity_m_per_s)
                <= self.procedure.stationary_velocity_tolerance_m_per_s
                and elapsed
            )
        if action.name == "drill_available_travel":
            return self._drill_target_m is not None and physical.hole_depth_m >= self._drill_target_m - 1.0e-7
        return elapsed

    def _complete_action(self, action: RigAction, physical: PhysicalState) -> GroundTruthEvent:
        if action.name == "drill_available_travel":
            if self._drilling_interval_start_md_m is None:
                self._fail("Drilling interval has no physical start boundary")
            self._last_drilled_footage_m = (
                physical.hole_depth_m - self._drilling_interval_start_md_m
            )
        stand_id_before_completion = self._stand_id_for_event(action)
        self._apply_discrete_completion(action, physical)
        # A completion can move a handled stand into the connected or setback
        # inventory.  The pre-completion owner is therefore the authoritative
        # action context (not the next stand that happens to be available).
        stand_id = stand_id_before_completion or self._stand_id_for_event(action)
        has_drilling_interval = self._action_has_drilling_interval_context(action)
        drilling_interval_id = (
            self.state.drilling_interval_id if has_drilling_interval else None
        )
        event = GroundTruthEvent(
            event_id=f"{self.context.plan.run_id}:rig-action:{self.state.action_count + 1:04d}",
            run_id=self.context.plan.run_id,
            activity_id=self.state.action_count + 1,
            activity=action.activity,
            activity_phase=action.phase,
            joint_number=(
                self._associated_joint_number(stand_id)
                if drilling_interval_id is not None
                else None
            ),
            joint_length_m=(
                self._last_drilled_footage_m
                if drilling_interval_id is not None
                else None
            ),
            planned_survey=action.planned_survey,
            start_time=self.state.action_started_at,
            end_time=physical.timestamp,
            duration_s=self.state.action_elapsed_ms / 1_000.0,
            terminal=self.state.terminal,
            completion_reason="physical_condition" if action.duration_s == 0 else "procedure_action_complete",
            stand_id=stand_id,
            stand_number=self._stand_number(stand_id),
            stand_length_m=(
                None if stand_id is None else self.inventory.stands[stand_id].length_m
            ),
            joint_id=(
                self._associated_joint_id(stand_id)
                if drilling_interval_id is not None
                else None
            ),
            drilling_interval_id=drilling_interval_id,
            constituent_joint_ids=self._constituent_joint_ids(stand_id),
            drilled_footage_m=(
                self._last_drilled_footage_m
                if action.name == "drill_available_travel"
                else None
            ),
        )
        self._events.append(event)
        if action.planned_survey:
            self._survey_sequence += 1
            settle_event = next(
                (
                    prior
                    for prior in reversed(self._events)
                    if prior.activity == "survey" and prior.activity_phase == "settle"
                ),
                event,
            )
            tool_event = next(
                (
                    prior
                    for prior in reversed(self._events)
                    if prior.activity == "survey"
                    and prior.activity_phase == "tool_window"
                ),
                event,
            )
            self._survey_events.append(
                SurveyEvent(
                    survey_id=(
                        f"{self.context.plan.run_id}-S-{self._survey_sequence:04d}"
                    ),
                    run_id=self.context.plan.run_id,
                    joint_number=self._associated_joint_number(stand_id) or 1,
                    planned_survey_depth_m=physical.bit_depth_m,
                    connection_idle_start_time=settle_event.start_time,
                    tool_window_start_time=tool_event.start_time,
                    tool_window_end_time=tool_event.end_time,
                    survey_start_time=event.start_time,
                    survey_end_time=physical.timestamp,
                    idle_duration_s=(
                        physical.timestamp - settle_event.start_time
                    ).total_seconds(),
                    drilling_interval_id=self.state.drilling_interval_id,
                    stand_id=stand_id,
                    constituent_joint_ids=self._constituent_joint_ids(stand_id),
                )
            )
        self.state.action_count += 1
        self._advance_procedure_after(action, physical)
        return replace(event, terminal=self.state.terminal)

    def _apply_discrete_completion(self, action: RigAction, physical: PhysicalState) -> None:
        if action.name == "pickup_bha":
            self.inventory.bha_connected = True
            self.state.deployed_length_m = physical.bit_depth_m
            self.state.support_mode = "hook"
            self.state.top_drive_connected = True
            self.state.circulation_path_connected = True
        elif action.name == "set_slips":
            if abs(physical.string_feed_velocity_m_per_s) > self.procedure.stationary_velocity_tolerance_m_per_s:
                self._fail("Cannot set slips on materially moving pipe")
            if physical.suspended_buoyed_weight_n > self.profile.slips_capacity_n:
                self._fail("Slips capacity exceeded")
            if self.state.slips_actuator_state != "set" or not self.state.slips_set:
                self._fail("Slips did not latch before support transfer")
        elif action.name == "transfer_to_slips":
            if not self.state.slips_set or self.state.slips_actuator_state != "set":
                self._fail("Cannot transfer load without set slips")
            self.state.support_mode = "slips"
        elif action.name in {"break_out_top_drive", "disconnect_top_drive"}:
            if self.state.support_mode != "slips" or not self.state.slips_set:
                self._fail("Top-drive breakout requires lower-string slips support")
            if abs(physical.actual_surface_rpm) > 0.1:
                self._fail("Top-drive breakout requires stopped rotary")
            if physical.actual_pump_spm > self.procedure.stopped_pump_spm_tolerance:
                self._fail("Top-drive breakout requires compatible pump state")
            if physical.standpipe_pressure_kpa > self.procedure.safe_disconnect_pressure_kpa:
                self._fail("Top-drive breakout requires pressure-safe circulation")
            self.state.top_drive_connected = False
            self.state.circulation_path_connected = False
        elif action.name == "acquire_stand":
            self.inventory.acquire_next_stand()
        elif action.name == "spin_in_top":
            if self.inventory.handled_stand_id is None:
                self._fail("Top spin-in requires an aligned handled stand")
            if self.state.top_drive_connected:
                self._fail("Top spin-in requires the top drive to be disconnected from the lower string")
        elif action.name == "make_up_top":
            if self.inventory.handled_stand_id is None:
                self._fail("Top make-up requires a handled stand")
            self._require_connection_torque_within_limit()
            self.state.top_drive_connected = True
        elif action.name == "spin_in_bottom":
            if self.inventory.handled_stand_id is None:
                self._fail("Bottom spin-in requires a handled stand")
            if self.state.support_mode != "slips" or not self.state.top_drive_connected:
                self._fail("Bottom spin-in requires slips support and a top-connected stand")
        elif action.name == "make_up_bottom":
            if self.state.support_mode != "slips" or not self.state.top_drive_connected:
                self._fail("Bottom make-up requires slips support and connected top drive")
            self._require_connection_torque_within_limit()
            self.inventory.connect_handled_stand()
            self.state.circulation_path_connected = True
            if action.activity == "connection":
                self.state.drilling_interval_id += 1
        elif action.name in {"accept_hook_load", "connect_remaining_top_drive"}:
            if not self.state.top_drive_connected:
                if action.name == "connect_remaining_top_drive":
                    self.state.top_drive_connected = True
                    self.state.circulation_path_connected = True
                else:
                    self._fail("Cannot accept load without connected top drive")
            if not self.state.top_drive_connected:
                self._fail("Cannot accept load without connected top drive")
            self.state.support_mode = "hook"
        elif action.name == "release_slips":
            if self.state.support_mode != "hook" or not self.state.top_drive_connected:
                self._fail("Cannot release slips before hook accepts load")
            if self.state.slips_actuator_state != "released" or self.state.slips_set:
                self._fail("Slips did not release before procedure advanced")
        elif action.name == "disconnect_removed_stand":
            if self.state.support_mode != "slips" or not self.state.slips_set:
                self._fail("Removing a stand requires slips support")
            self.inventory.remove_top_stand()
            self.state.top_drive_connected = False
            self.state.circulation_path_connected = False
        elif action.name == "rack_stand":
            self.inventory.rack_handled_stand()
        elif action.name == "laydown_bha":
            if self.inventory.connected_stand_ids:
                self._fail("Cannot lay down BHA while stands remain connected")
            self.inventory.bha_connected = False
            self.state.support_mode = "surface"
            self.state.slips_set = False
            self.state.slips_actuator_state = "released"
            self.state.top_drive_connected = False
            self.state.circulation_path_connected = False
            self.state.deployed_length_m = 0.0
            self.state.block_velocity_m_per_s = 0.0
            self.state.block_acceleration_m_per_s2 = 0.0
            self.state.current_action = None
            self.state.terminal = True
            self.state.action_started_at = physical.timestamp
            self.state.action_elapsed_ms = 0
        self.inventory.assert_conserved()

    def _advance_procedure_after(self, action: RigAction, physical: PhysicalState) -> None:
        if action.name == "pickup_bha":
            if self.initialization.mode == "full_operation" and self.context.plan.start_md_m > 0.0:
                self._begin_bha_trip_in()
            else:
                self._begin_drill_ahead()
            return
        if action.name == "lower_bha_into_hole":
            destination = max(
                0.0,
                self.context.plan.start_md_m - self.procedure.off_bottom_clearance_m,
            )
            bha_target = min(destination, self.inventory.bha_length_m)
            if physical.bit_depth_m >= bha_target - 1.0e-6:
                if physical.bit_depth_m >= destination - 1.0e-6:
                    self._begin_drill_ahead()
                else:
                    self._start_actions(
                        self._trip_in_reposition_then_cycle_actions(destination)
                    )
            else:
                self._start_actions(self._bha_trip_in_reposition_actions(bha_target))
            return
        if action.name == "lower_trip_stand":
            assert action.target_depth_m is not None
            trip_destination = max(
                0.0,
                self.context.plan.start_md_m - self.procedure.off_bottom_clearance_m,
            )
            if math.isclose(action.target_depth_m, trip_destination, abs_tol=1.0e-6):
                self._begin_drill_ahead()
            else:
                self._start_actions(self._trip_in_reposition_then_cycle_actions())
            return
        if action.name == "establish_wob":
            self._start_actions((self._drill_action(),))
            return
        if action.name == "drill_available_travel":
            if physical.hole_depth_m >= self.context.plan.end_md_m - 1.0e-7:
                if self._survey_due():
                    self._begin_final_survey(physical)
                else:
                    self._begin_trip_out()
            else:
                self._begin_connection(physical)
            return
        if action.name == "survey_acquire":
            if self.survey_transport_required:
                self._start_actions(
                    (
                        self._action(
                            "survey_transmit",
                            "survey",
                            "transmit",
                            0,
                            requires_circulation=(
                                self.survey_transport_requires_circulation
                            ),
                        ),
                    )
                )
            else:
                self._resume_connection_after_survey()
            return
        if action.name == "survey_transmit":
            self._resume_connection_after_survey()
            return
        if action.name == "survey_pumps_up":
            self._begin_trip_out()
            return
        if action.name == "rack_stand":
            if physical.bit_depth_m <= 1.0e-6 and len(self.inventory.connected_stand_ids) == 0:
                self._start_actions((self._action("laydown_bha", "laydown_bha", "surface", self.procedure.laydown_bha_duration_s),))
            else:
                self._start_actions(self._trip_out_reconnect_then_cycle_actions())
            return
        if action.name == "pull_bha_to_surface":
            if physical.bit_depth_m <= 1.0e-6:
                self._start_actions((self._action("laydown_bha", "laydown_bha", "surface", self.procedure.laydown_bha_duration_s),))
            else:
                self._start_actions(self._bha_pull_reposition_actions())
            return
        if action.name == "laydown_bha":
            return
        if self._pending:
            self._activate(self._pending.pop(0), physical.timestamp)
            return
        self._fail(f"Procedure has no successor after {action.name}")

    def _begin_trip_in(self) -> None:
        target = max(0.0, self.context.plan.start_md_m - self.procedure.off_bottom_clearance_m)
        current_bit_depth_m = (
            0.0
            if self._last_physical_state is None
            else self._last_physical_state.bit_depth_m
        )
        if target <= current_bit_depth_m + 1.0e-9:
            self._begin_drill_ahead()
            return
        self._start_actions(self._trip_in_reposition_then_cycle_actions(target))

    def _begin_bha_trip_in(self) -> None:
        """Causally lower the resolved BHA before adding physical pipe.

        The BHA is a single equipment-owned geometry, but a long assembly is
        handed through the rotary table in legal block-travel strokes. This is
        the trip-in mirror of the existing multi-stroke BHA pull on trip-out;
        no nominal pipe segment or deployment teleport is introduced.
        """

        destination = max(
            0.0,
            self.context.plan.start_md_m - self.procedure.off_bottom_clearance_m,
        )
        target = min(destination, self.inventory.bha_length_m)
        if target <= 1.0e-9:
            self._begin_drill_ahead()
            return
        self._start_actions((self._bha_lower_action(target),))

    def _bha_lower_action(
        self,
        target: float,
        *,
        available_block_travel_m: float | None = None,
    ) -> RigAction:
        physical = self._last_physical_state
        current_depth_m = 0.0 if physical is None else physical.bit_depth_m
        available_m = (
            max(self.state.block_position_m, 0.0)
            if available_block_travel_m is None
            else available_block_travel_m
        )
        reachable_m = current_depth_m + available_m
        return self._action(
            "lower_bha_into_hole",
            "trip_in",
            "lower_bha",
            0,
            target=min(target, reachable_m),
        )

    def _bha_trip_in_reposition_actions(self, target: float) -> tuple[RigAction, ...]:
        """Reset the free block and accept the next section of a long BHA."""

        return (
            self._action("stop_block", "trip_in", "stop_block", 0),
            self._action("set_slips", "trip_in", "set_slips", self.procedure.slips_actuation_duration_s),
            self._action("transfer_to_slips", "trip_in", "transfer_to_slips", self.procedure.transfer_duration_s),
            self._action("break_out_top_drive", "trip_in", "disconnect_top_drive", self.procedure.disconnect_duration_s),
            self._action("raise_top_drive_clear", "trip_in", "raise_top_drive_clear", self.procedure.raise_clear_duration_s),
            self._action("connect_remaining_top_drive", "trip_in", "connect_bha", self.procedure.make_up_duration_s),
            self._action("release_slips", "trip_in", "release_slips", self.procedure.slips_actuation_duration_s),
            self._bha_lower_action(
                target,
                available_block_travel_m=self.profile.block_travel_m,
            ),
        )

    def _trip_in_reposition_then_cycle_actions(self, target: float | None = None) -> tuple[RigAction, ...]:
        prefix: list[RigAction] = []
        if self.state.support_mode == "hook":
            prefix.extend(
                (
                    self._action("stop_block", "trip_in", "stop_block", 0),
                    self._action("set_slips", "trip_in", "set_slips", self.procedure.slips_actuation_duration_s),
                    self._action("transfer_to_slips", "trip_in", "transfer_to_slips", self.procedure.transfer_duration_s),
                    self._action("break_out_top_drive", "trip_in", "disconnect_top_drive", self.procedure.disconnect_duration_s),
                    self._action("raise_top_drive_clear", "trip_in", "raise_top_drive_clear", self.procedure.raise_clear_duration_s),
                )
            )
        return tuple(prefix) + self._trip_in_cycle_actions(target)

    def _trip_in_cycle_actions(self, target: float | None = None) -> tuple[RigAction, ...]:
        destination = target if target is not None else max(0.0, self.context.plan.start_md_m - self.procedure.off_bottom_clearance_m)
        current_bit_depth_m = (
            0.0
            if self._last_physical_state is None
            else self._last_physical_state.bit_depth_m
        )
        next_depth = min(
            destination,
            current_bit_depth_m + self.inventory.next_setback_stand().length_m,
        )
        return (
            self._action("acquire_stand", "trip_in", "acquire_stand", self.procedure.acquire_stand_duration_s),
            self._action("align_stand", "trip_in", "align_stand", self.procedure.align_duration_s),
            self._action("spin_in_top", "trip_in", "spin_in_top", self.procedure.spin_in_duration_s),
            self._action("make_up_top", "trip_in", "make_up_top", self.procedure.make_up_duration_s),
            self._action("spin_in_bottom", "trip_in", "spin_in_bottom", self.procedure.spin_in_duration_s),
            self._action("make_up_bottom", "trip_in", "make_up_bottom", self.procedure.make_up_duration_s),
            self._action("accept_hook_load", "trip_in", "transfer_to_hook", self.procedure.transfer_duration_s),
            self._action("release_slips", "trip_in", "release_slips", self.procedure.slips_actuation_duration_s),
            self._action("lower_trip_stand", "trip_in", "lower_stand", 0, target=next_depth),
        )

    def _begin_drill_ahead(self) -> None:
        self._start_actions(
            (
                self._action("ramp_pumps_up", "drilling", "pumps_up", 0),
                self._action("ramp_rotary_up", "drilling", "rotary_up", 0),
                self._action("re_zero_off_bottom", "drilling", "re_zero_stabilize", 0),
                self._action("tag_bottom", "drilling", "tag_bottom", 0, target=self.context.plan.start_md_m if self._last_physical_state is None else self._last_physical_state.hole_depth_m),
                self._action("establish_wob", "drilling", "establish_wob", 0),
            )
        )

    def _drill_action(self) -> RigAction:
        current_depth = self._last_physical_state.hole_depth_m if self._last_physical_state is not None else self.context.plan.start_md_m
        self._drilling_interval_start_md_m = current_depth
        self._last_drilled_footage_m = None
        self._active_drilling_stand_id = (
            self.inventory.connected_stand_ids[-1]
            if self.inventory.connected_stand_ids
            else None
        )
        available_interval_length_m = (
            self.inventory.top_connected_stand().length_m
            if self.inventory.connected_stand_ids
            else self.context.plan.end_md_m - current_depth
        )
        connected_bit_reach_m = self.state.connected_length_m
        self._drill_target_m = min(
            self.context.plan.end_md_m,
            current_depth + available_interval_length_m,
            # Connected BHA plus pipe is the one physical reach authority.
            connected_bit_reach_m,
            # Establishing WOB consumes the commanded elastic set-down before
            # rock penetration can consume any remaining true block travel.
            current_depth + max(
                self.state.block_position_m - self.procedure.set_down_distance_command_m,
                0.0,
            ),
        )
        if self._drill_target_m <= current_depth + 1.0e-9:
            self._fail("Drilling travel exhausted before a stand was connected")
        return self._action("drill_available_travel", "drilling", "drill_ahead", 0, timeout=self.procedure.drilling_timeout_s)

    def _work_up_target_m(self, physical: PhysicalState) -> float:
        """Return the highest hook-supported endpoint available without topology change."""

        if self.state.support_mode != "hook" or not self.state.top_drive_connected:
            self._fail("Work pipe requires hook support and a connected top drive")
            return physical.bit_depth_m
        upward_available_m = max(
            self.profile.block_travel_m - self.state.block_position_m,
            0.0,
        )
        # The rig boundary will enforce the same relation while moving.  This
        # target merely states the geometry-derived endpoint; it never edits
        # bit depth directly.
        return max(0.0, physical.bit_depth_m - upward_available_m)

    def _survey_position_target_m(self, physical: PhysicalState) -> float:
        target = physical.hole_depth_m - self.procedure.off_bottom_clearance_m
        if target < -1.0e-9:
            self._fail(
                "Survey clearance exceeds available hole depth; cannot work down to a valid survey position"
            )
            return 0.0
        return max(0.0, target)

    def _work_pipe_actions(self, physical: PhysicalState) -> tuple[RigAction, ...]:
        """Build complete, hook-supported work cycles before a static survey."""

        if self.procedure.work_pipe_cycles_before_survey == 0:
            return ()
        upper_target_m = self._work_up_target_m(physical)
        lower_target_m = self._survey_position_target_m(physical)
        if self.state.terminal:
            return ()
        actions: list[RigAction] = [
            # A completed drilling interval can still carry a finite downward
            # feed velocity at the elastic neutral-point boundary. Settle that
            # physical motion before asking the block to reverse upward.
            self._action("work_pipe_stop_feed", "work_pipe", "stop_feed", 0),
        ]
        for _ in range(self.procedure.work_pipe_cycles_before_survey):
            actions.extend(
                (
                    self._action(
                        "work_up",
                        "work_pipe",
                        "work_up",
                        0,
                        target=upper_target_m,
                        block_target=self.profile.block_travel_m,
                    ),
                    self._action("work_down", "work_pipe", "work_down", 0, target=lower_target_m),
                )
            )
        return tuple(actions)

    def _pre_survey_positioning_actions(self, physical: PhysicalState) -> tuple[RigAction, ...]:
        """Reach a valid off-bottom survey position with optional pipe working.

        A zero-cycle profile deliberately omits the work stroke, but it does
        not waive the physical need to lift the bit clear of bottom before a
        static survey or any slips-supported connection work.
        """

        actions = self._work_pipe_actions(physical)
        if actions:
            return actions
        return (
            self._action("stop_feed", "work_pipe", "stop_feed", 0),
            self._action(
                "pick_up_off_bottom",
                "work_pipe",
                "return_off_bottom",
                0,
                target=self._survey_position_target_m(physical),
            ),
        )

    def _static_survey_preparation_actions(self) -> tuple[RigAction, ...]:
        """Prepare stationary support without prematurely labelling a survey."""

        actions: list[RigAction] = [
            self._action("ramp_rotary_down", "work_pipe", "rotary_down", 0),
        ]
        if self.procedure.static_survey_requires_pumps_down:
            actions.append(self._action("ramp_pumps_down", "work_pipe", "pumps_down", 0))
        actions.extend(
            (
                self._action(
                    "stop_block",
                    "work_pipe",
                    "stop_block",
                    0,
                    requires_circulation=(
                        self.survey_transport_requires_circulation
                        and not self.procedure.static_survey_requires_pumps_down
                    ),
                ),
                self._action(
                    "set_slips",
                    "connection",
                    "set_slips",
                    self.procedure.slips_actuation_duration_s,
                    requires_circulation=(
                        self.survey_transport_requires_circulation
                    ),
                ),
                self._action(
                    "transfer_to_slips",
                    "connection",
                    "transfer_to_slips",
                    self.procedure.transfer_duration_s,
                    requires_circulation=(
                        self.survey_transport_requires_circulation
                    ),
                ),
            )
        )
        return tuple(actions)

    def _static_survey_measurement_actions(self) -> tuple[RigAction, ...]:
        """Return only measurement actions entered after slips support exists."""

        return (
            self._action(
                "survey_settle",
                "survey",
                "settle",
                self.procedure.survey_settle_duration_s,
                requires_circulation=(
                    self.survey_transport_requires_circulation
                    and not self.procedure.static_survey_requires_pumps_down
                ),
            ),
            self._action(
                "survey_tool_window",
                "survey",
                "tool_window",
                self.procedure.survey_tool_window_duration_s,
                requires_circulation=(
                    self.survey_transport_requires_circulation
                    and not self.procedure.static_survey_requires_pumps_down
                ),
            ),
        )

    def _require_static_survey_state(self, physical: PhysicalState) -> None:
        """Enforce the physical boundary represented by a static-survey label."""

        if (
            self.state.support_mode != "slips"
            or not self.state.slips_set
            or self.state.slips_actuator_state != "set"
        ):
            raise RuntimeError("Static survey activity requires latched slips support")
        tolerance = self.procedure.stationary_velocity_tolerance_m_per_s
        if (
            abs(physical.string_feed_velocity_m_per_s) > tolerance
            or abs(self.state.block_velocity_m_per_s) > tolerance
        ):
            raise RuntimeError("Static survey activity requires a stationary string and block")
        if abs(physical.actual_surface_rpm) > self.procedure.stopped_rpm_tolerance:
            raise RuntimeError("Static survey activity requires stopped surface rotation")

    def _begin_connection(self, physical: PhysicalState) -> None:
        self._survey_resume = "connection"
        if self._survey_due():
            actions = list(self._pre_survey_positioning_actions(physical))
            if self.state.terminal:
                return
            actions.extend(self._static_survey_preparation_actions())
            actions.extend(self._static_survey_measurement_actions())
            actions.append(
                self._action(
                    "survey_acquire",
                    "survey",
                    "acquire",
                    self.procedure.survey_duration_s
                    - self.procedure.survey_settle_duration_s
                    - self.procedure.survey_tool_window_duration_s,
                    survey=True,
                    requires_circulation=(
                        self.survey_transport_requires_circulation
                        and not self.procedure.static_survey_requires_pumps_down
                    ),
                )
            )
        else:
            actions = [
                self._action("stop_feed", "connection", "stop_feed", 0),
                self._action("ramp_rotary_down", "connection", "rotary_down", 0),
                self._action("pick_up_off_bottom", "connection", "pick_up_off_bottom", 0, target=max(0.0, physical.hole_depth_m - self.procedure.off_bottom_clearance_m)),
                self._action("ramp_pumps_down", "connection", "pumps_down", 0),
                self._action("stop_block", "connection", "stop_block", 0),
                self._action("set_slips", "connection", "set_slips", self.procedure.slips_actuation_duration_s),
                self._action("transfer_to_slips", "connection", "transfer_to_slips", self.procedure.transfer_duration_s),
            ]
        actions.extend(self._connection_after_survey_actions())
        self._start_actions(tuple(actions))

    def _connection_after_survey_actions(self) -> tuple[RigAction, ...]:
        return (
            self._action("break_out_top_drive", "connection", "break_out", self.procedure.disconnect_duration_s),
            self._action("raise_top_drive_clear", "connection", "raise_top_drive_clear", self.procedure.raise_clear_duration_s),
            self._action("acquire_stand", "connection", "acquire_stand", self.procedure.acquire_stand_duration_s),
            self._action("align_stand", "connection", "align_stand", self.procedure.align_duration_s),
            self._action("spin_in_top", "connection", "spin_in_top", self.procedure.spin_in_duration_s),
            self._action("make_up_top", "connection", "make_up_top", self.procedure.make_up_duration_s),
            self._action("spin_in_bottom", "connection", "spin_in_bottom", self.procedure.spin_in_duration_s),
            self._action("make_up_bottom", "connection", "make_up_bottom", self.procedure.make_up_duration_s),
            self._action("accept_hook_load", "connection", "transfer_to_hook", self.procedure.transfer_duration_s),
            self._action("release_slips", "connection", "release_slips", self.procedure.slips_actuation_duration_s),
            self._action("ramp_pumps_up", "connection", "pumps_up", 0),
            # Re-establish rotary motion as its own physically gated
            # maneuver.  The following re-zero phase is an off-bottom
            # hydraulic/DIFP stabilization hold; it must not hide a top-drive
            # acceleration that started after a connection.
            self._action("ramp_rotary_up", "connection", "rotary_up", 0),
            self._action("re_zero_off_bottom", "connection", "re_zero_stabilize", 0),
            self._action("return_to_bottom", "connection", "return_to_bottom", 0, target=(self._last_physical_state.hole_depth_m if self._last_physical_state is not None else self.context.plan.start_md_m)),
            self._action("establish_wob", "connection", "establish_wob", 0),
        )

    def _resume_connection_after_survey(self) -> None:
        if self._survey_resume == "trip_out":
            # Final-survey acquisition retained the established circulating
            # state; immediately ramping it up only to command it down for the
            # following trip is a non-causal transition artifact.
            self._begin_trip_out()
        else:
            actions: tuple[RigAction, ...] = self._connection_after_survey_actions()
            if not self.procedure.static_survey_requires_pumps_down:
                actions = (
                    self._action("ramp_pumps_down", "connection", "pumps_down", 0),
                    *actions,
                )
            self._start_actions(actions)

    def _begin_final_survey(self, physical: PhysicalState) -> None:
        """Acquire a planned end-of-run survey without adding unneeded pipe."""

        self._survey_resume = "trip_out"
        actions = list(self._pre_survey_positioning_actions(physical))
        if self.state.terminal:
            return
        actions.extend(self._static_survey_preparation_actions())
        actions.extend(self._static_survey_measurement_actions())
        actions.append(
            self._action(
                "survey_acquire",
                "survey",
                "acquire",
                self.procedure.survey_duration_s
                - self.procedure.survey_settle_duration_s
                - self.procedure.survey_tool_window_duration_s,
                survey=True,
                requires_circulation=(
                    self.survey_transport_requires_circulation
                    and not self.procedure.static_survey_requires_pumps_down
                ),
            )
        )
        self._start_actions(tuple(actions))

    def _begin_trip_out(self) -> None:
        physical = self._last_physical_state
        if physical is None:
            self._fail("Trip out cannot begin without plant state")
            return
        survey_position_m = max(0.0, physical.hole_depth_m - self.procedure.off_bottom_clearance_m)
        already_off_bottom = (
            not physical.on_bottom
            and physical.bit_depth_m <= survey_position_m + 1.0e-6
        )
        actions: list[RigAction] = [
            self._action("ramp_rotary_down", "trip_out", "rotary_down", 0),
        ]
        if self.state.support_mode == "slips":
            # A final static survey already established stationary slips
            # support. Preserve that physical state and proceed directly to
            # circulation shutdown and breakout instead of trying to set the
            # already-latched slips a second time.
            actions.extend(
                (
                    self._action("ramp_pumps_down", "trip_out", "pumps_down", 0),
                    self._action(
                        "break_out_top_drive",
                        "trip_out",
                        "disconnect_top_drive",
                        self.procedure.disconnect_duration_s,
                    ),
                    *self._trip_out_reconnect_then_cycle_actions(),
                )
            )
            self._start_actions(tuple(actions))
            return
        if not already_off_bottom:
            actions.append(
                self._action(
                    "pick_up_off_bottom",
                    "trip_out",
                    "pick_up_off_bottom",
                    0,
                    target=survey_position_m,
                )
            )
        actions.extend(
            (
                self._action("ramp_pumps_down", "trip_out", "pumps_down", 0),
                # The initial trip-out pickup may begin with the block partway
                # down its travel after drilling. Transfer the stationary
                # string to slips and physically reset the free block before
                # asking it to pick up a complete stand.
                self._action("stop_block", "trip_out", "stop_block", 0),
                self._action("set_slips", "trip_out", "set_slips", self.procedure.slips_actuation_duration_s),
                self._action("transfer_to_slips", "trip_out", "transfer_to_slips", self.procedure.transfer_duration_s),
                self._action("break_out_top_drive", "trip_out", "disconnect_top_drive", self.procedure.disconnect_duration_s),
                *self._trip_out_reconnect_then_cycle_actions(),
            )
        )
        self._start_actions(tuple(actions))

    def _trip_out_cycle_actions(self) -> tuple[RigAction, ...]:
        physical = self._last_physical_state
        if physical is None:
            self._fail("Trip-out cycle requires plant state")
            return ()
        if not self.inventory.connected_stand_ids:
            return (self._action("laydown_bha", "laydown_bha", "surface", self.procedure.laydown_bha_duration_s),)
        target = max(
            0.0,
            physical.bit_depth_m - self.inventory.top_connected_stand().length_m,
        )
        return (
            self._action("pick_up_trip_stand", "trip_out", "pick_up_stand", 0, target=target),
            self._action("stop_block", "trip_out", "stop_block", 0),
            self._action("set_slips", "trip_out", "set_slips", self.procedure.slips_actuation_duration_s),
            self._action("transfer_to_slips", "trip_out", "transfer_to_slips", self.procedure.transfer_duration_s),
            self._action("disconnect_removed_stand", "trip_out", "break_out", self.procedure.disconnect_duration_s),
            self._action("rack_stand", "trip_out", "rack_stand", self.procedure.raise_clear_duration_s),
        )

    def _trip_out_reconnect_then_cycle_actions(self) -> tuple[RigAction, ...]:
        if not self.inventory.connected_stand_ids:
            if self._last_physical_state is not None and self._last_physical_state.bit_depth_m > 1.0e-6:
                return (
                    self._action("lower_top_drive_for_pickup", "trip_out", "reposition_block", 0),
                    self._action("connect_remaining_top_drive", "trip_out", "connect_bha", self.procedure.make_up_duration_s),
                    self._action("release_slips", "trip_out", "release_slips", self.procedure.slips_actuation_duration_s),
                    self._action("pull_bha_to_surface", "trip_out", "pull_bha", 0, target=self._bha_pickup_target()),
                )
            return (self._action("laydown_bha", "laydown_bha", "surface", self.procedure.laydown_bha_duration_s),)
        return (
            self._action("lower_top_drive_for_pickup", "trip_out", "reposition_block", 0),
            self._action("connect_remaining_top_drive", "trip_out", "connect_remaining_string", self.procedure.make_up_duration_s),
            self._action("release_slips", "trip_out", "release_slips", self.procedure.slips_actuation_duration_s),
            *self._trip_out_cycle_actions(),
        )

    def _bha_pickup_target(self) -> float:
        physical = self._last_physical_state
        if physical is None:
            self._fail("BHA pickup target requires plant state")
            return 0.0
        return max(0.0, physical.bit_depth_m - self.profile.block_travel_m)

    def _bha_pull_reposition_actions(self) -> tuple[RigAction, ...]:
        """Hand over a long BHA through legal block-travel increments."""

        return (
            self._action("stop_block", "trip_out", "stop_block", 0),
            self._action("set_slips", "trip_out", "set_slips", self.procedure.slips_actuation_duration_s),
            self._action("transfer_to_slips", "trip_out", "transfer_to_slips", self.procedure.transfer_duration_s),
            self._action("break_out_top_drive", "trip_out", "disconnect_top_drive", self.procedure.disconnect_duration_s),
            self._action("lower_top_drive_for_pickup", "trip_out", "reposition_block", 0),
            self._action("connect_remaining_top_drive", "trip_out", "connect_bha", self.procedure.make_up_duration_s),
            self._action("release_slips", "trip_out", "release_slips", self.procedure.slips_actuation_duration_s),
            self._action("pull_bha_to_surface", "trip_out", "pull_bha", 0, target=self._bha_pickup_target()),
        )

    def _survey_due(self) -> bool:
        if self._active_drilling_stand_id is None:
            return self.initialization.mode == "prepositioned_interval"
        return self.inventory.stands[
            self._active_drilling_stand_id
        ].planned_survey_after

    def _action(
        self,
        name: str,
        activity: ActivityName,
        phase: str,
        duration: int,
        *,
        target: float | None = None,
        block_target: float | None = None,
        timeout: int | None = None,
        survey: bool = False,
        requires_circulation: bool = False,
    ) -> RigAction:
        return RigAction(
            name=name,
            activity=activity,
            phase=phase,
            duration_s=duration,
            timeout_s=timeout or self.procedure.action_timeout_s,
            target_depth_m=target,
            target_block_position_m=block_target,
            planned_survey=survey,
            requires_circulation=requires_circulation,
        )

    def _start_actions(self, actions: Sequence[RigAction]) -> None:
        if not actions:
            self._fail("Procedure attempted to start an empty action sequence")
            return
        self._pending = list(actions[1:])
        self._activate(actions[0], self.state.timestamp)

    def _activate(self, action: RigAction, timestamp: datetime) -> None:
        if action.activity == "survey":
            if self._last_physical_state is None:
                self._fail("Static survey activity requires current physical state")
            self._require_static_survey_state(self._last_physical_state)
        self.state.current_action = action
        self.state.action_started_at = timestamp
        self.state.action_elapsed_ms = 0
        if action.name == "set_slips":
            if self.state.slips_actuator_state != "released":
                self._fail("Cannot set slips from a non-released actuator state")
            self.state.slips_actuator_state = "setting"
        elif action.name == "release_slips":
            if self.state.support_mode != "hook" or self.state.slips_actuator_state != "set":
                self._fail("Cannot release slips before hook support and a set latch")
            self.state.slips_actuator_state = "releasing"

    def _advance_slips_actuator(self, action: RigAction) -> None:
        """Advance only the binary support-device actuator, never load itself."""

        duration_ms = self.procedure.slips_actuation_duration_s * 1_000
        if action.name == "set_slips" and self.state.slips_actuator_state == "setting":
            if self.state.action_elapsed_ms >= duration_ms:
                self.state.slips_actuator_state = "set"
                self.state.slips_set = True
        elif action.name == "release_slips" and self.state.slips_actuator_state == "releasing":
            if self.state.action_elapsed_ms >= duration_ms:
                self.state.slips_actuator_state = "released"
                self.state.slips_set = False

    def _update_deployed_and_block(self, physical: PhysicalState, elapsed_ms: int) -> None:
        """Advance the single travelling-block coordinate from physical motion.

        Hook-supported string motion is constrained before it reaches the
        plant, then mirrored here from the actual feed displacement. Slips
        support isolates the lower string and permits only named free-block
        reposition actions. Clipping is deliberately forbidden: a limit breach
        is a causal defect, not a telemetry condition to hide.
        """

        prior = self._last_physical_state
        if self.state.support_mode == "hook":
            prior_depth = physical.bit_depth_m if prior is None else prior.bit_depth_m
            bit_delta_m = physical.bit_depth_m - prior_depth
            self.state.deployed_length_m = max(self.state.deployed_length_m + bit_delta_m, physical.bit_depth_m)
            prior_feed_m = physical.string_feed_position_m if prior is None else prior.string_feed_position_m
            feed_delta_m = physical.string_feed_position_m - prior_feed_m
            next_block = self.state.block_position_m - feed_delta_m
            if next_block < -1.0e-8 or next_block > self.profile.block_travel_m + 1.0e-8:
                self._fail("Hook/string feed exceeded travelling-block travel")
            next_block = min(max(next_block, 0.0), self.profile.block_travel_m)
            prior_velocity = self.state.block_velocity_m_per_s
            self.state.block_velocity_m_per_s = (
                (next_block - self.state.block_position_m) * 1_000.0 / elapsed_ms
                if elapsed_ms > 0 else 0.0
            )
            self.state.block_acceleration_m_per_s2 = (
                (self.state.block_velocity_m_per_s - prior_velocity) * 1_000.0 / elapsed_ms
                if elapsed_ms > 0 else 0.0
            )
            self.state.block_disturbance_m_per_s2 = -physical.string_feed_disturbance_m_per_s2
            self.state.block_position_m = next_block
        else:
            action = self.state.current_action
            target = (
                self.profile.block_travel_m
                if action is not None and action.name == "raise_top_drive_clear"
                else 0.0
                if action is not None and action.name == "lower_top_drive_for_pickup"
                else None
            )
            if target is None:
                self.state.block_velocity_m_per_s = 0.0
                self.state.block_acceleration_m_per_s2 = 0.0
            else:
                self._advance_free_block(target, elapsed_ms)

    def _advance_free_block(self, target_position_m: float, elapsed_ms: int) -> None:
        """Move a disconnected/slips-isolated block with rig capability limits."""

        dt_s = elapsed_ms / 1_000.0
        if dt_s <= 0.0:
            return
        position = self.state.block_position_m
        velocity = self.state.block_velocity_m_per_s
        profile = self.profile.machinery_dynamics
        if profile is None:
            # Compatibility path for direct generic coordinators.  Named
            # public scenarios always select a profile-owned dynamic layer.
            profile = MachineryDynamicsProfile(
                block_acceleration_std_m_per_s2=0.0,
                block_braking_std_m_per_s2=0.0,
                block_disturbance_sigma_m_per_s2=0.0,
            )
        action = self.state.current_action
        maneuver_id = f"{self.state.action_count + 1}:{'free_block' if action is None else action.name}"
        disturbance = advance_ou_disturbance(
            previous=self.state.block_disturbance_m_per_s2,
            sigma=profile.block_disturbance_sigma_m_per_s2,
            correlation_time_s=profile.block_disturbance_tau_s,
            dt_s=dt_s,
            seed=self.context.seed,
            subsystem="block",
            maneuver_id=maneuver_id,
            step_index=self.state.action_elapsed_ms // max(elapsed_ms, 1),
        )
        acceleration = bounded_maneuver_value(
            seed=self.context.seed,
            subsystem="block",
            maneuver_id=maneuver_id,
            parameter="acceleration",
            mean=self.profile.block_acceleration_m_per_s2,
            standard_deviation=profile.block_acceleration_std_m_per_s2,
            minimum=0.25 * self.profile.block_acceleration_m_per_s2,
            maximum=2.0 * self.profile.block_acceleration_m_per_s2,
        )
        braking = bounded_maneuver_value(
            seed=self.context.seed,
            subsystem="block",
            maneuver_id=maneuver_id,
            parameter="braking",
            mean=self.profile.block_braking_m_per_s2,
            standard_deviation=profile.block_braking_std_m_per_s2,
            minimum=0.25 * self.profile.block_braking_m_per_s2,
            maximum=2.0 * self.profile.block_braking_m_per_s2,
        )
        difference = target_position_m - position
        direction = 0.0 if abs(difference) <= 1.0e-12 else math.copysign(1.0, difference)
        stopping_distance = velocity * velocity / (2.0 * braking)
        moving_toward_target = direction != 0.0 and velocity * direction > 0.0
        if direction == 0.0 or (moving_toward_target and abs(difference) <= stopping_distance):
            desired = 0.0
            rate = braking
        else:
            desired = direction * self.profile.maximum_block_speed_m_per_s
            rate = acceleration if velocity * direction >= 0.0 else braking
        delta_velocity = desired - velocity
        # The disturbance perturbs actuator acceleration but cannot reverse a
        # commanded maneuver or breach its profile envelope.
        effective_rate = min(max(rate + disturbance, 0.05 * rate), 1.5 * rate)
        max_delta_velocity = effective_rate * dt_s
        next_velocity = (
            desired
            if abs(delta_velocity) <= max_delta_velocity
            else velocity + math.copysign(max_delta_velocity, delta_velocity)
        )
        next_position = position + (velocity + next_velocity) * 0.5 * dt_s
        if direction == 0.0 or (next_position - target_position_m) * direction >= 0.0:
            next_position = target_position_m
            next_velocity = 0.0
        self.state.block_acceleration_m_per_s2 = (next_velocity - velocity) / dt_s
        self.state.block_disturbance_m_per_s2 = disturbance
        self.state.block_position_m = next_position
        self.state.block_velocity_m_per_s = next_velocity

    def _constituent_joint_ids(self, stand_id: str | None) -> tuple[str, ...]:
        if stand_id is None:
            return ()
        return tuple(joint.joint_id for joint in self.inventory.stands[stand_id].joints)

    def _associated_joint_id(self, stand_id: str | None) -> str | None:
        ids = self._constituent_joint_ids(stand_id)
        return ids[0] if ids else None

    def _associated_joint_number(self, stand_id: str | None) -> int | None:
        joint_id = self._associated_joint_id(stand_id)
        if joint_id is None:
            return None
        for joint in self.context.pipe_joints:
            if joint.joint_id == joint_id:
                return joint.joint_number
        raise RuntimeError("Stand joint is absent from authoritative physical tally")

    def _stand_id_for_event(self, action: RigAction) -> str | None:
        """Return the actual stand associated with a rig-handling action.

        A stand can be handled, newly connected, or about to be removed.  This
        helper deliberately returns ``None`` for procedure phases that do not
        manipulate a particular stand instead of carrying a stale last-drilled
        joint number into trip and connection events.
        """

        if action.activity in {"drilling", "work_pipe", "survey"}:
            return self._active_drilling_stand_id

        if action.activity == "trip_in":
            if self.inventory.handled_stand_id is not None:
                return self.inventory.handled_stand_id
            if action.name in {
                "lower_trip_stand",
                "accept_hook_load",
                "release_slips",
            } and self.inventory.connected_stand_ids:
                return self.inventory.connected_stand_ids[-1]
            for stand_id, location in self.inventory.locations.items():
                if location == "setback":
                    return stand_id
            return None

        if action.activity == "trip_out":
            if action.name in {
                "pick_up_trip_stand",
                "stop_block",
                "set_slips",
                "transfer_to_slips",
                "break_out_top_drive",
                "disconnect_removed_stand",
                "rack_stand",
            }:
                if self.inventory.handled_stand_id is not None:
                    return self.inventory.handled_stand_id
                if self.inventory.connected_stand_ids:
                    return self.inventory.connected_stand_ids[-1]
            return None

        if action.activity == "connection" and action.name in {
            "acquire_stand",
            "align_stand",
            "spin_in_top",
            "make_up_top",
            "spin_in_bottom",
            "make_up_bottom",
            "accept_hook_load",
            "release_slips",
        }:
            if self.inventory.handled_stand_id is not None:
                return self.inventory.handled_stand_id
            if action.name in {"accept_hook_load", "release_slips"} and self.inventory.connected_stand_ids:
                return self.inventory.connected_stand_ids[-1]
            for stand_id, location in self.inventory.locations.items():
                if location == "setback":
                    return stand_id
        return None

    @staticmethod
    def _stand_number(stand_id: str | None) -> int | None:
        """Parse the stable numerical suffix of generated ``STAND-####`` IDs."""

        if stand_id is None:
            return None
        prefix, separator, suffix = stand_id.rpartition("-")
        if not prefix or not separator or not suffix.isdigit():
            return None
        return int(suffix)

    @staticmethod
    def _action_has_drilling_interval_context(action: RigAction) -> bool:
        """Whether an event truthfully describes a specific drilled interval."""

        if action.activity in {"drilling", "work_pipe", "survey"}:
            return True
        return action.activity == "connection" and action.name in {
            "ramp_pumps_up",
            "ramp_rotary_up",
            "re_zero_off_bottom",
            "return_to_bottom",
            "establish_wob",
        }

    def _fail(self, reason: str) -> None:
        self.state.failure_reason = reason
        self.state.terminal = True
        self.state.current_action = None
        raise RuntimeError(reason)

    def _require_connection_torque_within_limit(self) -> None:
        if self.procedure.connection_makeup_torque_nm > self.profile.maximum_connection_makeup_torque_nm:
            self._fail("Connection make-up torque exceeds rig profile capability")
