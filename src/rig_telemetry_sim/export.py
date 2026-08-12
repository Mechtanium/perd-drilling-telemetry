"""Deterministic output boundary for surface telemetry, surveys, and truth."""

from __future__ import annotations

import csv
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from importlib.metadata import PackageNotFoundError, distribution, version
import math
from pathlib import Path
import shutil
import tempfile
from typing import Iterable, Mapping

from .simulation import SimulationResult
from .witsml1411 import WITSML_1411_DIRECTORY, write_witsml1411_export


OUTPUT_SCHEMA_VERSION = 5


def _installed_distribution_version() -> str:
    try:
        return version("rig-telemetry-sim")
    except PackageNotFoundError:
        return "uninstalled-source-tree"


def _source_build_identifier() -> str:
    """Identify the exact installed package content without relying on Git.

    Wheels expose their file hashes through ``RECORD``.  Source-tree execution
    has no distribution record, so the fallback hashes the importable package
    source and bundled data.  Both forms are content identities, not a
    scenario-controlled model label.
    """

    package_root = Path(__file__).resolve().parent
    try:
        installed = distribution("rig-telemetry-sim")
    except PackageNotFoundError:
        installed = None
    if (
        installed is not None
        and Path(installed.locate_file("rig_telemetry_sim")).resolve()
        == package_root
    ):
        records = []
        for item in installed.files or ():
            item_text = str(item)
            if not item_text.startswith("rig_telemetry_sim/") or item.hash is None:
                continue
            records.append(
                f"{item_text}:{item.hash.mode}={item.hash.value}:{item.size}"
            )
        if records:
            digest = sha256("\n".join(sorted(records)).encode("utf-8")).hexdigest()
            return f"installed-record-sha256:{digest}"

    digest = sha256()
    included = 0
    for path in sorted(package_root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if path.suffix not in {".py", ".json"}:
            continue
        relative = path.relative_to(package_root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
        included += 1
    if included == 0:
        raise RuntimeError("Unable to determine package source/build identity")
    return f"source-tree-sha256:{digest.hexdigest()}"

FIELD_SURFACE_PROFILE = "field_surface_v1"
CANONICAL_SI_PROFILE = "canonical_si_v1"
FIELD_SURVEY_PROFILE = "field_survey_v1"

_PIPE_TALLY_COLUMNS = (
    "joint_id",
    "joint_number",
    "joint_length_m",
    "stand_id",
    "stand_number",
    "position_in_stand",
    "stand_length_m",
    "cumulative_pipe_length_m",
)

_FIELD_SURFACE_COLUMNS = (
    "timestamp",
    "activity",
    "activity_phase",
    "terminal",
    "completion_status",
    "on_bottom",
    "observation_quality",
    "hole_depth_m",
    "bit_depth_m",
    "block_position_m",
    "slips_set",
    "rop_m_per_hr",
    "wob_n",
    "hookload_n",
    "surface_rpm",
    "surface_torque_nm",
    "pump_spm",
    "flow_rate_m3_per_min",
    "spp_kpa",
    "difp_kpa",
)

_FIELD_SURVEY_COLUMNS = (
    "survey_id",
    "drilling_interval_id",
    "stand_id",
    "constituent_joint_ids",
    "planned_survey_association",
    "acquired_at",
    "received_at",
    "md_m",
    "inclination_deg",
    "azimuth_deg",
    "tvd_from_reference_m",
    "northing_from_reference_m",
    "easting_from_reference_m",
    "dls_deg_per_30m",
    "quality",
    "transport_method",
    "decode_status",
)

# Public field rows are observations, not the floating-point state store.  A
# channel-specific zero tolerance removes numerical residue at a physically
# unambiguous zero without mutating ``PhysicalState`` or diagnostic truth.
# CSV formatting is presentation only; Parquet retains these projected values
# at normal numeric precision.
_FIELD_NUMERIC_OUTPUT_POLICY: dict[str, tuple[float, int]] = {
    "hole_depth_m": (1.0e-9, 3),
    "bit_depth_m": (1.0e-9, 3),
    "block_position_m": (1.0e-9, 3),
    "rop_m_per_hr": (1.0e-6, 3),
    "wob_n": (1.0e-3, 1),
    "hookload_n": (1.0e-3, 1),
    "surface_rpm": (1.0e-4, 2),
    "surface_torque_nm": (1.0e-2, 1),
    "pump_spm": (1.0e-4, 2),
    "flow_rate_m3_per_min": (1.0e-8, 3),
    "spp_kpa": (1.0e-5, 1),
    "difp_kpa": (1.0e-5, 1),
}

# These are simulator trajectory truth, not values measured at the surface.
# They remain available in ground_truth.json and surveys.csv. Keeping this
# allowlist at the export boundary prevents an ideal or custom sensor snapshot
# from accidentally turning ordinary surface rows into target-leaking ML data.
_LATENT_TRAJECTORY_FIELDS = frozenset(
    {
        "actual_inclination_rad",
        "actual_azimuth_rad",
        "actual_tvd_m",
        "actual_northing_m",
        "actual_easting_m",
        "actual_dogleg_severity_rad_per_m",
    }
)

# Internal motor/bit power accounting supports field-reference diagnostics and
# ground-truth inspection, but it is not a normal rig EDR surface channel.
_LATENT_DRIVETRAIN_FIELDS = frozenset(
    {
        "motor_rpm",
        "motor_torque_nm",
        "motor_differential_pressure_kpa",
        "motor_power_w",
        "motor_hydraulic_power_w",
        "motor_internal_loss_w",
        "bit_mechanical_power_w",
        "drivetrain_surface_path_power_w",
        "drivetrain_motor_path_power_w",
    }
)


def surface_records(result: SimulationResult, *, observed: bool = False) -> list[dict[str, object]]:
    """Return the canonical SI/diagnostic projection for programmatic users.

    Directional truth is deliberately emitted only through the separate survey
    and ground-truth schemas. This applies equally to ideal and custom
    observed sensor snapshots so a sensor implementation cannot accidentally
    leak the actual trajectory into a nominal surface dataset.
    """

    if observed and result.observed_telemetry:
        records = [dict(sample.values) for sample in result.observed_telemetry]
    else:
        records = [asdict(sample) for sample in result.ideal_observations]
    for index, record in enumerate(records):
        for field in _LATENT_TRAJECTORY_FIELDS | _LATENT_DRIVETRAIN_FIELDS:
            record.pop(field, None)
        timestamp = record["timestamp"]
        if not isinstance(timestamp, datetime):
            raise RuntimeError("Telemetry record timestamp must be a datetime")
        activity, phase = _reported_activity(result, timestamp, index)
        record["activity"] = activity
        record["activity_phase"] = phase
        if index < len(result.ideal_observations):
            record["terminal"] = result.ideal_observations[index].terminal
            record["completion_status"] = result.ideal_observations[
                index
            ].completion_status
        if index < len(result.rig_telemetry):
            rig = result.rig_telemetry[index]
            record["block_position_m"] = rig.block_position_m
            record["slips_set"] = rig.slips_set
        record["output_schema_version"] = OUTPUT_SCHEMA_VERSION
    return records


def field_surface_records(result: SimulationResult, *, observed: bool = False) -> list[dict[str, object]]:
    """Return the stable field-facing surface projection used by CSV exports.

    This is deliberately separate from :func:`surface_records`, whose SI and
    diagnostic fields suit programmatic work.  Review tools and integrations
    can therefore inspect precisely the public field-oriented names without
    duplicating the adapter or reaching into a private export implementation.
    """

    return _field_surface_records(result, observed=observed)


def survey_records(result: SimulationResult) -> list[dict[str, object]]:
    """Return received field-facing survey rows without leaking toolface truth.

    Acquisition and receipt are different operations.  A survey carried over
    EM or mud-pulse is exported only after a decoded transmission completes;
    failed/in-flight frames remain transport truth rather than pretending to
    be a received directional observation.  With no transport model, the
    ideal instrument-stage measurement has an explicit immediate receipt.
    """

    completed = {item.sequence: item for item in result.telemetry_transmissions}
    transport_enabled = any(
        name == "telemetry_transport" and model_id != "disabled"
        for name, model_id in result.model_metadata
    )
    rows: list[dict[str, object]] = []
    for sequence, measurement in enumerate(result.survey_measurements):
        transmission = completed.get(sequence)
        if transport_enabled:
            if (
                transmission is None
                or transmission.decode_status != "decoded"
                or transmission.decoded_survey is None
                or transmission.decode_time is None
            ):
                continue
            received_at = transmission.decode_time
            transport_method = transmission.method
            decode_status = transmission.decode_status
        else:
            received_at = measurement.timestamp
            transport_method = "IDEAL_DIRECT"
            decode_status = "not_applicable"
        rows.append(
            {
                "survey_id": measurement.survey_id,
                "drilling_interval_id": measurement.drilling_interval_id,
                "stand_id": measurement.stand_id,
                "constituent_joint_ids": measurement.constituent_joint_ids,
                "planned_survey_association": measurement.planned_survey_association,
                "acquired_at": measurement.timestamp,
                "received_at": received_at,
                "md_m": measurement.md_m,
                "inclination_deg": math.degrees(measurement.inclination_rad),
                "azimuth_deg": math.degrees(measurement.azimuth_rad),
                "tvd_from_reference_m": measurement.tvd_m,
                "northing_from_reference_m": measurement.northing_m,
                "easting_from_reference_m": measurement.easting_m,
                "dls_deg_per_30m": math.degrees(
                    measurement.dogleg_severity_rad_per_m * 30.0
                ),
                "quality": measurement.quality,
                "transport_method": transport_method,
                "decode_status": decode_status,
            }
        )
    return rows


def export_run_result(
    result: SimulationResult,
    output_dir: str | Path,
    *,
    include_parquet: bool = True,
    observed_surface: bool = False,
    export_profile: str = FIELD_SURFACE_PROFILE,
    include_witsml1411: bool = False,
    allow_partial: bool = False,
) -> dict[str, Path]:
    """Write a deterministic field-facing export set plus privileged truth.

    Parquet uses the project ``pyarrow`` dependency through pandas.  CSV and
    JSON remain standard-library outputs and do not depend on that engine.
    """

    terminal = _is_completed_terminal_result(result)
    if not terminal and not allow_partial:
        raise ValueError(
            "Default export requires a successfully completed terminal result; "
            "pass allow_partial=True for an explicitly marked partial artifact"
        )
    directory = Path(output_dir).expanduser().resolve()
    # Fail before creating a partial export set when the requested declared
    # engine is absent from a developer/runtime environment.
    if include_parquet:
        _ensure_parquet_engine()
    if export_profile not in {FIELD_SURFACE_PROFILE, CANONICAL_SI_PROFILE}:
        raise ValueError(
            f"Unsupported export_profile {export_profile!r}; choose "
            f"{FIELD_SURFACE_PROFILE!r} or {CANONICAL_SI_PROFILE!r}"
        )
    if include_witsml1411 and export_profile != FIELD_SURFACE_PROFILE:
        raise ValueError(
            "WITSML 1.4.1.1 export requires the field-facing "
            f"{FIELD_SURFACE_PROFILE!r} profile"
        )
    if directory.exists():
        raise FileExistsError(
            f"Output directory already exists: {directory}. "
            "Choose a new directory rather than mixing export sets."
        )
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging_directory = Path(
        tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent)
    )
    try:
        outputs = _write_export_set(
            result,
            staging_directory,
            include_parquet=include_parquet,
            observed_surface=observed_surface,
            export_profile=export_profile,
            include_witsml1411=include_witsml1411,
        )
        staging_directory.replace(directory)
    except BaseException:
        # Cleanup is intentionally broad, including an interrupted process;
        # the exception is immediately re-raised and never converted into a
        # successful-looking export.
        shutil.rmtree(staging_directory, ignore_errors=True)
        raise
    return {
        name: directory / path.relative_to(staging_directory)
        for name, path in outputs.items()
    }


def _write_export_set(
    result: SimulationResult,
    directory: Path,
    *,
    include_parquet: bool,
    observed_surface: bool,
    export_profile: str,
    include_witsml1411: bool,
) -> dict[str, Path]:
    """Write one complete export set into an unexposed staging directory."""

    outputs: dict[str, Path] = {}
    surface = (
        _field_surface_records(result, observed=observed_surface)
        if export_profile == FIELD_SURFACE_PROFILE
        else surface_records(result, observed=observed_surface)
    )
    surface_csv = directory / "surface_telemetry.csv"
    _write_csv(surface_csv, surface)
    outputs["surface_csv"] = surface_csv
    surveys = survey_records(result)
    surveys_csv = directory / "surveys.csv"
    _write_csv(surveys_csv, surveys, fieldnames=_FIELD_SURVEY_COLUMNS)
    outputs["surveys_csv"] = surveys_csv
    tally = pipe_tally_records(result)
    pipe_tally_csv = directory / "pipe_tally.csv"
    _write_csv(pipe_tally_csv, tally)
    outputs["pipe_tally_csv"] = pipe_tally_csv
    pipe_tally_sha256 = _file_sha256(pipe_tally_csv)
    truth_json = directory / "ground_truth.json"
    _write_json(truth_json, _ground_truth_document(result))
    outputs["ground_truth_json"] = truth_json
    events_json = directory / "events.json"
    _write_json(events_json, [_json_value(event) for event in result.ground_truth_events])
    outputs["events_json"] = events_json
    # Reuse exactly the public row projections written above.  The WITSML
    # adapter must not see any latent trajectory, drivetrain, or scheduler
    # truth beyond the ordinary field-facing activity annotation.
    if include_witsml1411:
        outputs.update(
            write_witsml1411_export(
                directory,
                result=result,
                surface_rows=surface,
                survey_rows=surveys,
            )
        )
    metadata_json = directory / "run_metadata.json"
    _write_json(
        metadata_json,
        _metadata_document(
            result,
            export_profile=export_profile,
            observed_surface=observed_surface,
            include_witsml1411=include_witsml1411,
            pipe_tally_sha256=pipe_tally_sha256,
        ),
    )
    outputs["run_metadata_json"] = metadata_json
    if include_parquet:
        parquet = directory / "surface_telemetry.parquet"
        _write_parquet(parquet, surface)
        outputs["surface_parquet"] = parquet
    return outputs


def _field_surface_records(
    result: SimulationResult,
    *,
    observed: bool,
) -> list[dict[str, object]]:
    """Adapt internal ideal/observed values to a stable surface-file schema."""

    if observed and result.observed_telemetry:
        source_rows = [dict(sample.values) for sample in result.observed_telemetry]
        qualities = [sample.quality for sample in result.observed_telemetry]
    else:
        source_rows = [asdict(sample) for sample in result.ideal_observations]
        qualities = ["ideal" for _ in source_rows]
    rows: list[dict[str, object]] = []
    for index, (source, quality) in enumerate(zip(source_rows, qualities)):
        timestamp = source.get("timestamp")
        if not isinstance(timestamp, datetime):
            raise RuntimeError("Telemetry record timestamp must be a datetime")
        activity, phase = _reported_activity(result, timestamp, index)
        rig = result.rig_telemetry[index] if index < len(result.rig_telemetry) else None
        raw_row = {
                "timestamp": timestamp,
                "activity": activity,
                "activity_phase": phase,
                "terminal": (
                    result.ideal_observations[index].terminal
                    if index < len(result.ideal_observations)
                    else False
                ),
                "completion_status": (
                    result.ideal_observations[index].completion_status
                    if index < len(result.ideal_observations)
                    else "in_progress"
                ),
                "on_bottom": source.get("on_bottom"),
                "observation_quality": quality,
                "hole_depth_m": source.get("hole_depth_m"),
                "bit_depth_m": source.get("bit_depth_m"),
                "block_position_m": (
                    # A legacy/pre-rig result has no travelling-block state.
                    # Its explicitly named plant feed coordinate is the best
                    # available diagnostic fallback; unified runs always use
                    # RigTelemetry.block_position_m above.
                    source.get("string_feed_position_m")
                    if rig is None
                    else rig.block_position_m
                ),
                "slips_set": False if rig is None else rig.slips_set,
                "rop_m_per_hr": source.get("rop_m_per_hr"),
                "wob_n": source.get("weight_on_bit_n"),
                "hookload_n": source.get("hookload_n"),
                "surface_rpm": source.get("actual_surface_rpm"),
                "surface_torque_nm": source.get("surface_torque_nm"),
                "pump_spm": source.get("actual_pump_spm"),
                "flow_rate_m3_per_min": source.get("flow_rate_m3_per_min"),
                "spp_kpa": source.get("standpipe_pressure_kpa"),
                "difp_kpa": source.get("differential_pressure_kpa"),
        }
        rows.append(_project_field_surface_row(raw_row))
    return rows


def _project_field_surface_row(row: Mapping[str, object]) -> dict[str, object]:
    """Apply public zero semantics without display-rounding physics truth."""

    projected = dict(row)
    # DIFP is always a numeric public EDR channel.  Internal ideal truth keeps
    # its separate baseline-validity fact, but an unavailable comparison must
    # never turn into a blank/NaN/stale field value in CSV, Parquet, or WITSML.
    if projected.get("difp_kpa") is None:
        projected["difp_kpa"] = 0.0
    for field, (zero_tolerance, _) in _FIELD_NUMERIC_OUTPUT_POLICY.items():
        value = projected.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(value):
            raise ValueError(f"Field-facing {field} must be finite when present")
        if abs(value) <= zero_tolerance:
            projected[field] = 0.0
    return projected


def _reported_activity(
    result: SimulationResult,
    timestamp: datetime,
    sample_index: int,
) -> tuple[str, str]:
    if sample_index < len(result.telemetry_activity):
        return result.telemetry_activity[sample_index]
    # Compatibility path for results created by earlier public constructors.
    for event in result.ground_truth_events:
        if event.start_time <= timestamp <= event.end_time:
            return event.activity, event.activity_phase
    return "unknown", "unknown"


def _write_csv(
    path: Path,
    records: Iterable[Mapping[str, object]],
    *,
    fieldnames: Iterable[str] | None = None,
) -> None:
    rows = list(records)
    fields = list(fieldnames) if fieldnames is not None else _ordered_fields(rows)
    is_field_surface = tuple(fields) == _FIELD_SURFACE_COLUMNS
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: _csv_value(
                        row.get(key),
                        decimal_places=(
                            _FIELD_NUMERIC_OUTPUT_POLICY[key][1]
                            if is_field_surface and key in _FIELD_NUMERIC_OUTPUT_POLICY
                            else None
                        ),
                    )
                    for key in fields
                }
            )


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pipe_tally_records(result: SimulationResult) -> list[dict[str, object]]:
    """Project the immutable physical tally and its exact rig stand grouping."""

    if result.rig_state is None:
        raise RuntimeError("Physical pipe-tally export requires rig inventory truth")
    context_joints = tuple(result.context.pipe_joints)
    by_id = {joint.joint_id: joint for joint in context_joints}
    if len(by_id) != len(context_joints):
        raise RuntimeError("Physical pipe tally contains duplicate joint IDs")

    rows: list[dict[str, object]] = []
    flattened_ids: list[str] = []
    cumulative_m = 0.0
    for stand_number, (stand_id, stand) in enumerate(
        result.rig_state.inventory.stands.items(),
        start=1,
    ):
        if not stand_id:
            raise RuntimeError("Physical pipe tally contains an empty stand ID")
        stand_length_m = sum(joint.length_m for joint in stand.joints)
        if not math.isclose(stand.length_m, stand_length_m, abs_tol=1.0e-12):
            raise RuntimeError("Physical stand length does not equal its joint sum")
        for position_in_stand, inventory_joint in enumerate(stand.joints, start=1):
            joint = by_id.get(inventory_joint.joint_id)
            if joint is None:
                raise RuntimeError("Rig inventory contains a joint outside the physical tally")
            if not math.isclose(
                inventory_joint.length_m,
                joint.joint_length_m,
                abs_tol=1.0e-12,
            ):
                raise RuntimeError("Rig inventory joint length contradicts physical tally")
            flattened_ids.append(joint.joint_id)
            cumulative_m += joint.joint_length_m
            rows.append(
                {
                    "joint_id": joint.joint_id,
                    "joint_number": joint.joint_number,
                    "joint_length_m": joint.joint_length_m,
                    "stand_id": stand_id,
                    "stand_number": stand_number,
                    "position_in_stand": position_in_stand,
                    "stand_length_m": stand_length_m,
                    "cumulative_pipe_length_m": cumulative_m,
                }
            )
    expected_ids = [joint.joint_id for joint in context_joints]
    if flattened_ids != expected_ids:
        raise RuntimeError(
            "Rig stand grouping does not preserve authoritative physical tally order"
        )
    if not math.isclose(
        cumulative_m,
        sum(joint.joint_length_m for joint in context_joints),
        abs_tol=1.0e-9,
    ):
        raise RuntimeError("Exported physical tally length does not close")
    return rows


def _write_parquet(path: Path, records: list[dict[str, object]]) -> None:
    _ensure_parquet_engine()
    import pandas as pd

    # Keep the public tabular schema identical across CSV and Parquet.  The
    # field-facing adapter owns a deliberate order; custom canonical rows add
    # any previously unseen fields after the first-record order.
    fields = _ordered_fields(records)
    frame = pd.DataFrame([_json_value(record) for record in records], columns=fields)
    frame.to_parquet(path, index=False, engine="pyarrow")


def _ensure_parquet_engine() -> None:
    """Verify the declared Parquet engine before writing any output files."""

    try:
        import pandas as pd
        import pyarrow  # noqa: F401 - import is the dependency availability check
    except ImportError as error:  # pragma: no cover - depends on install extras
        raise RuntimeError("Parquet export requires the project pyarrow dependency") from error


def _write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_json_value(value), handle, indent=2, sort_keys=True)
        handle.write("\n")


def _csv_value(value: object, *, decimal_places: int | None = None) -> object:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return _rfc3339_timestamp(value)
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, bool):
        return str(value).lower()
    if decimal_places is not None and isinstance(value, (int, float)):
        return f"{float(value):.{decimal_places}f}"
    return value


def _json_value(value: object) -> object:
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_value(nested) for key, nested in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(nested) for nested in value]
    if isinstance(value, datetime):
        return _rfc3339_timestamp(value)
    if isinstance(value, bytes):
        return value.hex()
    if hasattr(value, "value"):
        return value.value
    return value


def _ground_truth_document(result: SimulationResult) -> dict[str, object]:
    return {
        "output_schema_version": OUTPUT_SCHEMA_VERSION,
        "run": _json_value(result.context),
        "models": dict(result.model_metadata),
        "planned_trajectory": None if result.planned_trajectory is None else _json_value(result.planned_trajectory.stations),
        "actual_trajectory": None if result.actual_trajectory is None else _json_value(result.actual_trajectory.stations),
        "final_physical_state": _json_value(result.physical_state),
        "final_rig_state": None if result.rig_state is None else _json_value(result.rig_state),
        "surveys": _json_value(result.survey_measurements),
        "telemetry_transmissions": _json_value(result.telemetry_transmissions),
    }


def _metadata_document(
    result: SimulationResult,
    *,
    export_profile: str,
    observed_surface: bool,
    include_witsml1411: bool,
    pipe_tally_sha256: str,
) -> dict[str, object]:
    """Describe the public file contract without repeating metadata per row."""

    field_surface = export_profile == FIELD_SURFACE_PROFILE
    files: dict[str, object] = {
        "surface_telemetry.csv": {
            "role": "field-facing surface projection" if field_surface else "canonical SI diagnostic projection",
            "columns": _field_surface_column_metadata() if field_surface else None,
        },
        "surface_telemetry.parquet": {
            "role": "same logical schema as surface_telemetry.csv when requested",
        },
        "surveys.csv": {
            "role": "received directional surveys",
            "profile": FIELD_SURVEY_PROFILE,
            "columns": _field_survey_column_metadata(),
            "coordinate_reference": {
                "kind": "local_to_declared_plan_reference",
                "vertical_datum": "not supplied by the generic scenario contract",
                "azimuth_reference": "scenario plan convention; not a surveyed magnetic/grid declaration",
            },
        },
        "pipe_tally.csv": {
            "role": "authoritative immutable physical pipe inventory and exact stand grouping",
            "columns": list(_PIPE_TALLY_COLUMNS),
        },
        "events.json": {"role": "privileged rig procedure truth timeline"},
        "ground_truth.json": {"role": "privileged simulator truth and diagnostics"},
    }
    if include_witsml1411:
        files[f"{WITSML_1411_DIRECTORY}/"] = {
            "role": "optional static WITSML 1.4.1.1 interchange adapter",
            "source": "field_surface_v1 and field_survey_v1 received-survey rows only",
            "limitations": (
                "not a WITSML server, ETP stream, or vendor-mnemonic-equivalent export; "
                "see witsml_1411/manifest.json"
            ),
        }
    terminal = _is_completed_terminal_result(result)
    pipe_tally_source = (
        "user_supplied"
        if result.context.pipe_tally_source == "user_supplied"
        else "generated"
    )
    return {
        "output_schema_version": OUTPUT_SCHEMA_VERSION,
        "export_profile": export_profile,
        "observation_mode": (
            "sensor_observed"
            if observed_surface and result.observed_telemetry
            else "ideal_surface_projection"
        ),
        "timestamp_basis": "synthetic UTC; timestamps are exported as RFC 3339 UTC",
        "physics_timestep_s": result.clock.physics_dt_ms / 1_000.0,
        "telemetry_timestep_s": result.clock.telemetry_dt_ms / 1_000.0,
        # Backward-compatible aliases retained for consumers of schema v3.
        "telemetry_cadence_s": result.clock.telemetry_dt_ms / 1_000.0,
        "physics_cadence_s": result.clock.physics_dt_ms / 1_000.0,
        "field_surface_projection": {
            "zero_tolerance_by_channel": {
                field: tolerance
                for field, (tolerance, _) in _FIELD_NUMERIC_OUTPUT_POLICY.items()
            },
            "csv_decimal_places_by_channel": {
                field: decimal_places
                for field, (_, decimal_places) in _FIELD_NUMERIC_OUTPUT_POLICY.items()
            },
            "parquet": "projected numeric values retain floating-point precision",
        },
        "seed": result.context.seed,
        "pipe_tally_file": "pipe_tally.csv",
        "pipe_tally_sha256": pipe_tally_sha256,
        "pipe_tally_source": pipe_tally_source,
        "distribution": {
            "name": "rig-telemetry-sim",
            "installed_version": _installed_distribution_version(),
            "source_build_identifier": _source_build_identifier(),
        },
        "provenance": {
            "scenario_name": result.context.scenario_name,
            "scenario_schema_version": result.context.scenario_schema_version,
            "canonical_scenario_hash": result.context.canonical_scenario_hash,
            "rig_profile_id": result.context.rig_profile_id,
            "procedure_profile_id": result.context.procedure_profile_id,
            "equipment_profile_id": result.context.equipment_profile_id,
            "formation_source_ids": result.context.formation_source_ids,
            "calibration_ledger_id": result.context.calibration_ledger_id,
            "calibration_ledger_hash": result.context.calibration_ledger_hash,
            "reference_id": result.context.reference_id,
            "public_source_url": result.context.public_source_url,
            "public_source_license": result.context.public_source_license,
            "measured_anchor_bounds_m": result.context.measured_anchor_bounds_m,
            "synthetic_region_bounds_m": result.context.synthetic_region_bounds_m,
            "surrounding_operations_are_historical_reconstruction": (
                result.context.surrounding_operations_are_historical_reconstruction
            ),
            "reduced_order_limitations": result.context.reduced_order_limitations,
            "pipe_tally": {
                "source": result.context.pipe_tally_source,
                "public_source_kind": pipe_tally_source,
                "distribution_model_id": (
                    result.context.pipe_length_distribution
                    if pipe_tally_source == "generated"
                    else None
                ),
                "distribution": (
                    result.context.pipe_length_distribution
                    if pipe_tally_source == "generated"
                    else None
                ),
                "mean_joint_length_m": (
                    result.context.pipe_length_mean_m
                    if pipe_tally_source == "generated"
                    else None
                ),
                "standard_deviation_m": (
                    result.context.pipe_length_std_m
                    if pipe_tally_source == "generated"
                    else None
                ),
                "minimum_joint_length_m": (
                    result.context.pipe_length_min_m
                    if pipe_tally_source == "generated"
                    else None
                ),
                "maximum_joint_length_m": (
                    result.context.pipe_length_max_m
                    if pipe_tally_source == "generated"
                    else None
                ),
                "bounds_policy": (
                    "normal samples clipped to configured joint bounds and remaining stand capacity"
                    if pipe_tally_source == "generated"
                    else None
                ),
                "user_supplied_validation_policy": (
                    "strict positive finite lengths, unique ordered joint IDs, and exact stand grouping"
                    if pipe_tally_source == "user_supplied"
                    else None
                ),
                "deterministic_seed_identity": (
                    result.context.seed if pipe_tally_source == "generated" else None
                ),
                "seed": (
                    result.context.seed if pipe_tally_source == "generated" else None
                ),
                "joint_count": len(result.context.pipe_joints),
                "artifact_file": "pipe_tally.csv",
                "artifact_sha256": pipe_tally_sha256,
                "measurement_claim": (
                    "synthetic physical inventory; not a measured field tally"
                    if pipe_tally_source == "generated"
                    else "user-supplied physical inventory; source claim remains user-owned"
                ),
            },
        },
        "completion_status": "complete" if terminal else "partial",
        "terminal": terminal,
        "partial": not terminal,
        "last_physical_timestamp": result.physical_state.timestamp,
        "failure_reason": (
            None if result.rig_state is None else result.rig_state.failure_reason
        ),
        "event_count": len(result.ground_truth_events),
        "surface_sample_count": len(result.ideal_observations),
        "survey_count": len(result.survey_measurements),
        "model_version": result.context.model_version,
        "run": _json_value(result.context),
        "models": dict(result.model_metadata),
        "files": files,
        "surface_torque_convention": (
            "signed N m; positive drives forward rotation and negative is active braking"
        ),
        "semantic_contract": (
            "Neutral SI field-facing profile informed by public drilling-data practice; "
            "it is not a native GDR, Pason, RigCLOUD, or WITS export. The optional "
            "WITSML 1.4.1.1 adapter is a separate static interchange package."
        ),
    }


def _is_completed_terminal_result(result: SimulationResult) -> bool:
    """Require mutually consistent immutable completion truth for export."""

    if result.rig_state is None or not result.rig_state.terminal:
        return False
    if result.rig_state.failure_reason is not None:
        return False
    if result.rig_state is None or not result.rig_state.terminal:
        return False
    if (
        not result.physical_state.terminal
        or result.physical_state.completion_status != "complete"
    ):
        return False
    terminal_events = [event for event in result.ground_truth_events if event.terminal]
    if len(terminal_events) != 1:
        return False
    if (
        result.ground_truth_events[-1] != terminal_events[0]
        or terminal_events[0].end_time != result.physical_state.timestamp
    ):
        return False
    if not result.ideal_observations:
        return False
    final_observation = result.ideal_observations[-1]
    return (
        final_observation.timestamp == result.physical_state.timestamp
        and final_observation.terminal
        and final_observation.completion_status == "complete"
    )


def _field_surface_column_metadata() -> list[dict[str, str]]:
    units = {
        "timestamp": "RFC 3339 UTC",
        "activity": "enum",
        "activity_phase": "enum",
        "terminal": "boolean",
        "completion_status": "enum",
        "on_bottom": "boolean",
        "observation_quality": "enum",
        "hole_depth_m": "m",
        "bit_depth_m": "m",
        "block_position_m": "m above rig-floor datum",
        "slips_set": "boolean",
        "rop_m_per_hr": "m/h",
        "wob_n": "N",
        "hookload_n": "N",
        "surface_rpm": "rpm",
        "surface_torque_nm": "N m",
        "pump_spm": "SPM",
        "flow_rate_m3_per_min": "m3/min",
        "spp_kpa": "kPa",
        "difp_kpa": "kPa; current SPP minus captured off-bottom SPP zero; numeric zero when that baseline is invalid or unavailable",
    }
    annotations = {
        "activity",
        "activity_phase",
        "terminal",
        "completion_status",
        "on_bottom",
        "observation_quality",
        "slips_set",
    }
    derived = {"hole_depth_m", "bit_depth_m", "rop_m_per_hr", "wob_n", "difp_kpa"}
    definitions = {
        "timestamp": "Synthetic UTC sample time.",
        "activity": (
            "Neutral reported operational activity from the simulator schedule; "
            "not a vendor Rig State value or a telemetry-derived classifier."
        ),
        "activity_phase": "Neutral subphase of the reported operational activity.",
        "terminal": "True only for the explicit completed physical terminal snapshot.",
        "completion_status": "Explicit in-progress or complete run state at this sample.",
        "on_bottom": "Whether the simulated bit is in contact with the current hole bottom.",
        "observation_quality": "Whether the row is an ideal projection or a sensor-observed value.",
        "hole_depth_m": (
            "Drilled-hole measured depth (MD) from the scenario reference, not TVD."
        ),
        "bit_depth_m": (
            "Simulated bit measured depth from the same reference; equals hole depth while on bottom."
        ),
        "block_position_m": (
            "Travelling-block/hook position above the rig-floor datum; positive upward. "
            "It is distinct from the plant's internal effective string-feed coordinate."
        ),
        "slips_set": "Whether the rig procedure has confirmed slips engaged at the rig floor.",
        "rop_m_per_hr": "Simulated net drilled-hole measured-depth advance rate.",
        "wob_n": "Surface-derived simulated weight transferred to the bit.",
        "hookload_n": "Simulated surface hookload under the selected hoisting/torque-and-drag model.",
        "surface_rpm": "Simulated surface rotary/top-drive rotational speed, not bit RPM.",
        "surface_torque_nm": "Simulated signed surface-drive torque, not bit torque.",
        "pump_spm": "Aggregate simulated mud-pump stroke rate.",
        "flow_rate_m3_per_min": "Simulated total pump flow into the hole.",
        "spp_kpa": "Simulated gauge standpipe pressure.",
        "difp_kpa": (
            "Current simulated SPP minus the captured, settled, off-bottom SPP reference. "
            "It retains small physical pump/flow variation around that operator-style zero and "
            "exports as numeric zero when the internal baseline is invalid or unavailable."
        ),
    }
    return [
        {
            "name": name,
            "unit": units[name],
            "definition": definitions[name],
            "classification": (
                "simulator_annotation"
                if name in annotations
                else "derived_surface"
                if name in derived
                else "surface_observable"
            ),
        }
        for name in _FIELD_SURFACE_COLUMNS
    ]


def _field_survey_column_metadata() -> list[dict[str, str]]:
    units = {
        "survey_id": "identifier",
        "drilling_interval_id": "identifier",
        "stand_id": "identifier",
        "constituent_joint_ids": "identifier list",
        "planned_survey_association": "boolean",
        "acquired_at": "RFC 3339 UTC",
        "received_at": "RFC 3339 UTC",
        "md_m": "m",
        "inclination_deg": "degree",
        "azimuth_deg": "degree",
        "tvd_from_reference_m": "m",
        "northing_from_reference_m": "m",
        "easting_from_reference_m": "m",
        "dls_deg_per_30m": "degree/30 m",
        "quality": "enum",
        "transport_method": "enum",
        "decode_status": "enum",
    }
    definitions = {
        "survey_id": "Run-unique monotonic survey acquisition identifier.",
        "drilling_interval_id": "Independent physical drilling interval associated with acquisition.",
        "stand_id": "Physical stand associated with acquisition.",
        "constituent_joint_ids": "Physical joint identities belonging to the associated stand.",
        "planned_survey_association": "Whether this acquisition satisfies an attached physical-tally survey request.",
        "acquired_at": "Synthetic UTC time at which the simulated MWD survey was acquired.",
        "received_at": "Synthetic UTC time at which a decoded survey became available at surface.",
        "md_m": "Survey measured depth from the scenario reference.",
        "inclination_deg": "Survey inclination from vertical.",
        "azimuth_deg": "Survey azimuth in the scenario plan convention.",
        "tvd_from_reference_m": "Survey TVD relative to the declared scenario reference.",
        "northing_from_reference_m": "Survey northing relative to the declared scenario reference.",
        "easting_from_reference_m": "Survey easting relative to the declared scenario reference.",
        "dls_deg_per_30m": "Survey dogleg severity over the conventional 30 m normalization.",
        "quality": "Survey-model quality designation.",
        "transport_method": "Method that delivered the survey to surface.",
        "decode_status": "Outcome of the modeled telemetry decode.",
    }
    return [
        {
            "name": name,
            "unit": units[name],
            "definition": definitions[name],
            "classification": (
                "simulator_annotation"
                if name
                in {
                    "drilling_interval_id",
                    "stand_id",
                    "constituent_joint_ids",
                    "planned_survey_association",
                }
                else "received_downhole"
            ),
        }
        for name in _FIELD_SURVEY_COLUMNS
    ]


def _ordered_fields(records: Iterable[Mapping[str, object]]) -> list[str]:
    fields: list[str] = []
    seen: set[str] = set()
    for record in records:
        for key in record:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    return fields


def _rfc3339_timestamp(value: datetime) -> str:
    """Render internal synthetic-naive time as explicitly declared UTC."""

    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
