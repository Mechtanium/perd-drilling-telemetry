"""Machine checks for bundled calibration ledgers and executable scenarios."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

from .scenario import Scenario, run_scenario


_PATH_PART = re.compile(r"^(?P<name>[^\[]+)(?:\[(?P<index>\d+)\])?$")
_CALIBRATION_CLASSIFICATION_FIELDS = ("fitted", "assumed", "held_fixed")
_PROVENANCE_CLASSES = frozenset(
    {
        "STD",
        "OEM",
        "LIT",
        "DERIVED",
        "CALIBRATED",
        "CALIBRATED_PROXY",
        "ASSUMED",
        "LEGACY",
    }
)
_PDM_ENVELOPE_PATHS = frozenset(
    {
        "pdm.outer_diameter_m",
        "pdm.minimum_flow_m3_per_min",
        "pdm.maximum_flow_m3_per_min",
        "pdm.maximum_operating_differential_pressure_kpa",
        "pdm.maximum_output_torque_nm",
        "pdm.maximum_output_power_w",
    }
)
_EFFECTIVE_ASSEMBLY_PATHS = frozenset(
    f"string_assembly.components_from_bit[{index}].{field}"
    for index in (0, 1)
    for field in (
        "length_m",
        "air_linear_weight_n_per_m",
        "outer_diameter_m",
        "inner_diameter_m",
        "is_bha_weight",
    )
)

_REQUIRED_CONDITIONED_PATHS: dict[str, frozenset[str]] = {
    "forge_78b_32_motor_vertical_v1": frozenset(
        {
            "hydraulics.pump_displacement_m3_per_stroke",
            "pdm.output_speed_per_litre",
            "bit.torque_wob_radius_factor",
            "formation.intervals[0].ucs_pa",
            "equipment_profile",
            "axial.surface_suspended_assembly_mass_kg",
            "schedule.pump_speed_command_spm",
            "schedule.rotary_speed_command_rpm",
            "schedule.drilling_set_down_distance_command_m",
        }
    ) | _PDM_ENVELOPE_PATHS | _EFFECTIVE_ASSEMBLY_PATHS,
    "forge_58_32_vertical_v1": frozenset(
        {
            "schedule.pump_speed_command_spm",
            "schedule.rotary_speed_command_rpm",
            "schedule.drilling_set_down_distance_command_m",
            "bit.torque_wob_radius_factor",
        }
    ),
    "forge_16a_build_hold_v1": frozenset(
        {
            "schedule.pump_speed_command_spm",
            "schedule.rotary_speed_command_rpm",
            "schedule.drilling_set_down_distance_command_m",
            "bit.torque_wob_radius_factor",
            "pdm.output_speed_per_litre",
            "formation.intervals[0].specific_energy_multiplier",
            "formation.intervals[1].specific_energy_multiplier",
            "torque_drag.rotational_friction_factor",
            "directional.steering.slide_dogleg_deg_per_30m",
            "axial.surface_suspended_assembly_mass_kg",
        }
    ) | _PDM_ENVELOPE_PATHS | _EFFECTIVE_ASSEMBLY_PATHS,
    "forge_56_32_vertical_v1": frozenset(
        {
            "formation.intervals[0].specific_energy_multiplier",
            "schedule.drilling_set_down_distance_command_m",
            "schedule.rotary_speed_command_rpm",
            "bit.torque_wob_radius_factor",
            "axial.surface_suspended_assembly_mass_kg",
            "equipment_profile",
        }
    ) | _EFFECTIVE_ASSEMBLY_PATHS,
    "forge_16b_directional_v2": frozenset(
        {
            "well_plan.stations[0].azimuth_rad",
            "well_plan.stations[1].md_m",
            "well_plan.stations[2].md_m",
            "well_plan.stations[2].inclination_rad",
            "well_plan.stations[2].azimuth_rad",
            "well_plan.stations[3].md_m",
            "well_plan.stations[3].inclination_rad",
            "well_plan.stations[3].azimuth_rad",
            "hydraulics.annulus_hole_diameter_m",
            "bit.diameter_m",
            "schedule.rotary_speed_command_rpm",
            "schedule.drilling_set_down_distance_command_m",
        }
    ),
}


def validate_calibration_ledger(
    scenario: Scenario,
    ledger_path: str | Path,
) -> tuple[str, ...]:
    """Require every active ledger path/value to resolve against execution."""

    path = Path(ledger_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    entries = document.get("parameters", document.get("calibrated_parameters"))
    if not isinstance(entries, list):
        raise ValueError("Calibration ledger requires a parameter list")
    coordinator = run_scenario(
        scenario,
        allow_prepositioned_fixture=scenario.is_prepositioned_fixture,
    )
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("Calibration parameter entries must be objects")
        status = entry.get("status")
        if status not in {"active", "inactive_baseline"}:
            raise ValueError(
                "Calibration parameter status must be active or inactive_baseline"
            )
        source = entry.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Calibration parameter requires a source/reference")
        if entry.get("provenance_class") not in _PROVENANCE_CLASSES:
            raise ValueError(
                "Calibration parameter requires a recognized provenance_class"
            )
        conditioned = entry.get("conditioned_from_target_channel")
        if not isinstance(conditioned, bool):
            raise ValueError(
                "Calibration parameter requires boolean "
                "conditioned_from_target_channel"
            )
        classifications = tuple(
            entry.get(field) for field in _CALIBRATION_CLASSIFICATION_FIELDS
        )
        if any(not isinstance(value, bool) for value in classifications):
            raise ValueError(
                "Calibration parameter requires boolean fitted, assumed, and "
                "held_fixed classifications"
            )
        classification_count = sum(bool(value) for value in classifications)
        if status == "active" and classification_count != 1:
            raise ValueError(
                "An active calibration parameter must be classified exactly once "
                "as fitted, assumed, or held_fixed"
            )
        if status == "inactive_baseline" and classification_count != 0:
            raise ValueError(
                "An inactive baseline parameter cannot be classified as active"
            )
        if status == "inactive_baseline":
            continue
        parameter = entry.get("parameter")
        if not isinstance(parameter, str) or not parameter:
            raise ValueError("Calibration parameter requires an executable path")
        if parameter in seen:
            raise ValueError(f"Duplicate calibration path: {parameter}")
        seen.add(parameter)
        expected = entry.get("value", entry.get("after"))
        actual = _resolve_parameter(scenario, coordinator, parameter)
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            if not isinstance(actual, (int, float)) or not math.isclose(
                float(actual), float(expected), rel_tol=1.0e-12, abs_tol=1.0e-12
            ):
                raise ValueError(
                    f"Calibration value mismatch for {parameter}: "
                    f"ledger={expected!r}, executable={actual!r}"
                )
        elif actual != expected:
            raise ValueError(
                f"Calibration value mismatch for {parameter}: "
                f"ledger={expected!r}, executable={actual!r}"
            )
    required = _REQUIRED_CONDITIONED_PATHS.get(path.stem, frozenset())
    missing = sorted(required - seen)
    if missing:
        raise ValueError(
            "Calibration ledger omits conditioned executable paths: "
            + ", ".join(missing)
        )
    return tuple(sorted(seen))


def _resolve_parameter(scenario: Scenario, coordinator: Any, path: str) -> Any:
    if path == "equipment_profile":
        return scenario.equipment_profile
    aliases: dict[str, Any] = {
        "hydraulics": scenario.hydraulic,
        "fluid": scenario.fluid,
        "axial": scenario.axial,
        "bit": scenario.bit,
        "formation": scenario.formation,
        "schedule": scenario.schedule,
        "torque_drag": scenario.torque_drag_config,
        "well_plan": scenario.well_plan,
        "pdm": coordinator.pdm_config,
        "string_assembly": coordinator.string_assembly,
    }
    parts = path.split(".")
    if parts[:2] == ["directional", "steering"]:
        value: Any = scenario.steering_config
        parts = parts[2:]
    else:
        value = aliases.get(parts[0])
        parts = parts[1:]
    if value is None:
        raise ValueError(f"Unknown or inactive calibration root in {path}")
    for raw_part in parts:
        match = _PATH_PART.fullmatch(raw_part)
        if match is None:
            raise ValueError(f"Unknown executable calibration path: {path}")
        attribute = match.group("name")
        if attribute == "ucs_pa" and hasattr(
            value, "unconfined_compressive_strength_pa"
        ):
            attribute = "unconfined_compressive_strength_pa"
        if not hasattr(value, attribute):
            raise ValueError(f"Unknown executable calibration path: {path}")
        value = getattr(value, attribute)
        if match.group("index") is not None:
            value = value[int(match.group("index"))]
    return value
