"""Installed runner for compact, generative field-reference cases."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from typing import Any, Iterable

from .field_reference import (
    compare_ideal_surface_to_field_target,
    compare_trajectory_to_survey,
    load_field_channel_targets,
    load_field_comparison_selection,
    load_reference_manifest,
    load_survey_comparison_targets,
    load_survey_targets,
)
from .resources import bundled_data_path
from .scenario import (
    full_operation_from_prepositioned_fixture,
    load_scenario,
    run_scenario,
)


def bundled_reference_manifest() -> object:
    """Return the installed compact manifest resource."""

    return bundled_data_path("reference_data/reference_manifest.json")


def bundled_example_names() -> tuple[str, ...]:
    """Return installed JSON examples in stable discovery order."""

    from .resources import bundled_data_directory

    return tuple(sorted(item.name for item in bundled_data_directory("examples").iterdir() if item.name.endswith(".json")))


def bundled_reference_entries() -> tuple[object, ...]:
    """Load the installed reference manifest without a repository checkout."""

    return load_reference_manifest(bundled_reference_manifest())


def run_reference_suite(
    *,
    reference_ids: Iterable[str] = (),
    quick_steps: int | None = None,
    execution_mode: str = "full_operation",
) -> dict[str, object]:
    """Run selected installed cases and compare only after simulation.

    ``quick_steps`` is intentionally an incomplete smoke mode.  Omit it for
    terminal reference generation; no target data are supplied to runtime
    plant, controls, or trajectory state.
    """

    if quick_steps is not None and quick_steps <= 0:
        raise ValueError("quick_steps must be positive when provided")
    if execution_mode not in {"fast_physics", "full_operation"}:
        raise ValueError("execution_mode must be fast_physics or full_operation")
    selected = set(reference_ids)
    entries = bundled_reference_entries()
    known = {entry.reference_id for entry in entries}
    unknown = selected - known
    if unknown:
        raise ValueError(f"Unknown reference id(s): {', '.join(sorted(unknown))}")
    if selected:
        entries = tuple(entry for entry in entries if entry.reference_id in selected)
    reports = [_run_reference(entry, quick_steps=quick_steps, execution_mode=execution_mode) for entry in entries]
    return {
        "harness_version": "forge-multiwell-active-v3",
        "run_mode": "quick" if quick_steps is not None else "full",
        "execution_mode": execution_mode,
        "manifest": "package:data/reference_data/reference_manifest.json",
        "references": reports,
    }


def _run_reference(entry: Any, *, quick_steps: int | None, execution_mode: str) -> dict[str, object]:
    declared_full_path = entry.full_operation_scenario_path
    scenario_path = (
        entry.scenario_path
        if execution_mode == "fast_physics"
        else declared_full_path or entry.scenario_path
    )
    scenario_resource = bundled_data_path(scenario_path)
    target_resource = bundled_data_path(entry.target_path)
    scenario = load_scenario(scenario_resource)
    full_operation_synthesized_from_fixture = False
    if execution_mode == "full_operation" and scenario.is_prepositioned_fixture:
        # Older compact reference fixtures remain useful for fast calibration,
        # but a normal reference run must never reuse their downhole state.
        # This general conversion retains only effective model parameters and
        # starts a new unified rig operation at surface.
        scenario = full_operation_from_prepositioned_fixture(scenario)
        full_operation_synthesized_from_fixture = True
    coordinator = run_scenario(
        scenario,
        # Fast reference runs are intentionally focused prepositioned
        # fixtures. Full-operation references retain the normal generated
        # surface-to-surface contract.
        allow_prepositioned_fixture=execution_mode == "fast_physics",
    )
    if quick_steps is None:
        result = coordinator.run_until_terminal()
        complete = True
    else:
        for _ in range(quick_steps):
            if coordinator.rig.state.terminal:
                break
            coordinator.step()
        result = coordinator.result()
        complete = coordinator.rig.state.terminal
    selection = load_field_comparison_selection(target_resource)
    calibration_evaluation = _calibration_evaluation(entry)
    return {
        "reference_id": entry.reference_id,
        "well": entry.well,
        "role": entry.role,
        "archetype": entry.archetype,
        "status": "COMPLETE" if complete else "INCOMPLETE_QUICK_RUN",
        "reference_execution_mode": execution_mode,
        "full_operation_synthesized_from_fixture": full_operation_synthesized_from_fixture,
        "model_version": scenario.settings.model_version,
        "physics_steps": result.clock.physics_step_index,
        "asset_provenance": _asset_provenance(entry, scenario_path=scenario_path),
        "calibration_evaluation": calibration_evaluation,
        "telemetry_selection": asdict(selection),
        "trajectory": _trajectory_metrics(result, target_resource, complete),
        "telemetry": _telemetry_metrics(result, target_resource, selection, complete),
    }


def _trajectory_metrics(result: Any, target_resource: object, complete: bool) -> dict[str, object]:
    if not complete or result.actual_trajectory is None:
        return {"status": "INCOMPLETE"}
    try:
        comparison = compare_trajectory_to_survey(
            result.actual_trajectory,
            load_survey_comparison_targets(target_resource),
        )
    except ValueError as error:
        return {"status": "NOT_AVAILABLE", "reason": str(error)}
    return {
        "status": "AVAILABLE",
        "metrics": {
            name: asdict(getattr(comparison, name))
            for name in (
                "inclination_deg",
                "azimuth_deg",
                "tvd_m",
                "northing_m",
                "easting_m",
                "dogleg_severity_deg_per_30m",
            )
        },
    }


def _telemetry_metrics(
    result: Any,
    target_resource: object,
    selection: object,
    complete: bool,
) -> dict[str, object]:
    if not complete:
        return {"status": "INCOMPLETE"}
    targets = load_field_channel_targets(target_resource)
    if not targets:
        return {"status": "NOT_AVAILABLE"}
    comparisons = compare_ideal_surface_to_field_target(
        result.ideal_observations,
        targets,
        selection=selection,
    )
    rows = []
    for comparison in comparisons:
        item = asdict(comparison)
        item["field"] = asdict(comparison.field)
        rows.append(item)
    return {"status": "AVAILABLE", "channels": rows}


def _asset_provenance(entry: Any, *, scenario_path: str) -> dict[str, str | None]:
    paths = {
        "scenario": scenario_path,
        "target": entry.target_path,
        "calibration_profile": entry.calibration_profile,
    }
    return {
        name: None if path is None else sha256(bundled_data_path(path).read_bytes()).hexdigest()
        for name, path in paths.items()
    }


def _calibration_evaluation(entry: Any) -> dict[str, object]:
    """Expose ledger semantics beside comparison metrics.

    A reference comparison is not automatically independent validation.  The
    installed report therefore carries the parameter classifications and the
    ledger's held-out/identifiability statement instead of relying on the
    legacy ``references validate`` command name.
    """

    if entry.calibration_profile is None:
        return {
            "calibration_profile": None,
            "evaluation_status": "no_calibration_profile",
            "in_sample": False,
            "held_out_evaluation_available": False,
            "identifiability": "not established",
            "parameter_classifications": [],
        }
    profile_path = bundled_data_path(entry.calibration_profile)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    parameters = profile.get("parameters", profile.get("calibrated_parameters", []))
    classifications = [
        {
            "parameter": parameter["parameter"],
            "status": parameter["status"],
            "provenance_class": parameter["provenance_class"],
            "conditioned_from_target_channel": parameter[
                "conditioned_from_target_channel"
            ],
            "fitted": parameter["fitted"],
            "assumed": parameter["assumed"],
            "held_fixed": parameter["held_fixed"],
            "source": parameter["source"],
        }
        for parameter in parameters
    ]
    evaluation_status = profile.get(
        "evaluation_status", "in_sample_reference_closure"
    )
    held_out = profile.get("held_out_evaluation_available", False)
    return {
        "calibration_profile": entry.calibration_profile,
        "evaluation_status": evaluation_status,
        "in_sample": "in_sample" in evaluation_status,
        "held_out_evaluation_available": held_out,
        "identifiability": profile.get(
            "identifiability",
            "parameter identifiability is not established; no held-out validation is claimed",
        ),
        "parameter_classifications": classifications,
    }
