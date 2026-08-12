"""Small, static WITSML 1.4.1.1 export adapter.

The simulator's CSV/Parquet profiles remain its canonical tabular products.
This module is an opt-in interchange boundary for users who need a compact
set of schema-shaped WITSML files.  It intentionally does not implement a
WITSML server, ETP, growing-object updates, or an invented BHA inventory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Mapping, Sequence
import xml.etree.ElementTree as ElementTree

from .simulation import SimulationResult


WITSML_1411_VERSION = "1.4.1.1"
WITSML_1411_NAMESPACE = "http://www.witsml.org/schemas/1series"
WITSML_1411_DIRECTORY = "witsml_1411"

ElementTree.register_namespace("", WITSML_1411_NAMESPACE)


# Values are WITSML-facing mnemonics, not an assertion that a simulator field
# is a particular vendor's mnemonic.  The exact canonical CSV field remains
# available in the manifest for unambiguous reverse mapping.
_SURFACE_CURVES: tuple[tuple[str, str, str | None, str], ...] = (
    ("timestamp", "TIME", None, "date time"),
    ("activity", "ACTIVITY", None, "string"),
    ("activity_phase", "ACT_PHASE", None, "string"),
    ("on_bottom", "ON_BOTTOM", None, "string"),
    ("observation_quality", "OBS_QUAL", None, "string"),
    ("hole_depth_m", "HOLE_MD", "m", "double"),
    ("bit_depth_m", "BIT_MD", "m", "double"),
    ("block_position_m", "BLKPOS", "m", "double"),
    ("slips_set", "SLIPS", None, "string"),
    ("rop_m_per_hr", "ROP", "m/h", "double"),
    ("wob_n", "WOB", "N", "double"),
    ("hookload_n", "HKLD", "N", "double"),
    ("surface_rpm", "SRPM", "rpm", "double"),
    ("surface_torque_nm", "STORQ", "N.m", "double"),
    ("pump_spm", "SPM", "SPM", "double"),
    ("flow_rate_m3_per_min", "FLOWIN", "m3/min", "double"),
    ("spp_kpa", "SPP", "kPa", "double"),
    ("difp_kpa", "DIFP", "kPa", "double"),
)


def write_witsml1411_export(
    directory: Path,
    *,
    result: SimulationResult,
    surface_rows: Sequence[Mapping[str, object]],
    survey_rows: Sequence[Mapping[str, object]],
) -> dict[str, Path]:
    """Write static, schema-oriented WITSML 1.4.1.1 files below ``directory``.

    ``surface_rows`` must be the field-surface projection, so this adapter
    cannot expose any privileged trajectory or drivetrain truth.  Survey data
    is deliberately limited to the received-survey projection; a WITSML
    trajectory must not turn a planned or internal actual path into an
    observed directional survey.
    """

    if not surface_rows:
        raise ValueError("WITSML 1.4.1.1 export requires at least one surface row")
    plan = result.context.plan
    well_name = _witsml_name(plan.well_id, "run.well_id")
    wellbore_name = _witsml_name(plan.run_id, "run.run_id")
    surface_timestamps = [_timestamp(row["timestamp"]) for row in surface_rows]
    if surface_timestamps != sorted(surface_timestamps):
        raise ValueError("WITSML 1.4.1.1 surface log requires ordered timestamps")

    identifiers = _identifiers(well_name, wellbore_name)
    output_directory = directory / WITSML_1411_DIRECTORY
    output_directory.mkdir()
    outputs: dict[str, Path] = {}

    outputs["witsml1411_well"] = _write_xml(
        output_directory / "well.xml",
        _well_document(well_name, identifiers["well"]),
    )
    outputs["witsml1411_wellbore"] = _write_xml(
        output_directory / "wellbore.xml",
        _wellbore_document(well_name, wellbore_name, identifiers),
    )
    outputs["witsml1411_tubular"] = _write_xml(
        output_directory / "tubular.xml",
        _tubular_document(well_name, wellbore_name, identifiers, plan.section),
    )
    outputs["witsml1411_bha_run"] = _write_xml(
        output_directory / "bha_run.xml",
        _bha_run_document(result, well_name, wellbore_name, identifiers),
    )
    outputs["witsml1411_surface_log"] = _write_xml(
        output_directory / "surface_log.xml",
        _surface_log_document(
            well_name,
            wellbore_name,
            identifiers,
            surface_rows,
            surface_timestamps,
        ),
    )
    if survey_rows:
        outputs["witsml1411_received_surveys"] = _write_xml(
            output_directory / "received_surveys.xml",
            _trajectory_document(well_name, wellbore_name, identifiers, survey_rows),
        )
    manifest = output_directory / "manifest.json"
    _write_manifest(
        manifest,
        result=result,
        survey_rows=survey_rows,
        identifiers=identifiers,
        has_received_surveys="witsml1411_received_surveys" in outputs,
    )
    outputs["witsml1411_manifest"] = manifest
    outputs["witsml1411_directory"] = output_directory
    return outputs


def _well_document(well_name: str, well_uid: str) -> ElementTree.Element:
    root = _root("wells")
    well = _child(root, "well", uid=well_uid)
    _child(well, "name", well_name)
    return root


def _wellbore_document(
    well_name: str,
    wellbore_name: str,
    identifiers: Mapping[str, str],
) -> ElementTree.Element:
    root = _root("wellbores")
    wellbore = _child(
        root,
        "wellbore",
        uid=identifiers["wellbore"],
        uidWell=identifiers["well"],
    )
    _child(wellbore, "nameWell", well_name)
    _child(wellbore, "name", wellbore_name)
    return root


def _tubular_document(
    well_name: str,
    wellbore_name: str,
    identifiers: Mapping[str, str],
    section: str,
) -> ElementTree.Element:
    root = _root("tubulars")
    tubular = _context_object(
        root,
        "tubular",
        well_name,
        wellbore_name,
        "Simulator BHA assembly",
        identifiers["tubular"],
        identifiers,
    )
    # The model identifies an operational direction but does not carry a
    # component-by-component manufacturer BHA inventory.  This metadata stays
    # at the standard assembly level rather than fabricating components.
    _child(
        tubular,
        "typeTubularAssy",
        "directional drilling" if section in {"build", "lateral"} else "drilling",
    )
    return root


def _bha_run_document(
    result: SimulationResult,
    well_name: str,
    wellbore_name: str,
    identifiers: Mapping[str, str],
) -> ElementTree.Element:
    root = _root("bhaRuns")
    bha_run = _context_object(
        root,
        "bhaRun",
        well_name,
        wellbore_name,
        "Simulator BHA run",
        identifiers["bha_run"],
        identifiers,
    )
    _child(
        bha_run,
        "tubular",
        "Simulator BHA assembly",
        uidRef=identifiers["tubular"],
    )
    _child(bha_run, "dTimStart", _timestamp(result.context.simulation_start_time))
    _child(bha_run, "dTimStop", _timestamp(result.clock.timestamp))
    drilling = [event for event in result.ground_truth_events if event.activity == "drilling"]
    if drilling:
        _child(bha_run, "dTimStartDrilling", _timestamp(drilling[0].start_time))
        _child(bha_run, "dTimStopDrilling", _timestamp(drilling[-1].end_time))
    _child(bha_run, "numStringRun", "1")
    _child(bha_run, "objectiveBha", "Synthetic drilling simulation run")
    return root


def _surface_log_document(
    well_name: str,
    wellbore_name: str,
    identifiers: Mapping[str, str],
    surface_rows: Sequence[Mapping[str, object]],
    timestamps: Sequence[str],
) -> ElementTree.Element:
    root = _root("logs")
    log = _context_object(
        root,
        "log",
        well_name,
        wellbore_name,
        "Surface telemetry",
        identifiers["surface_log"],
        identifiers,
    )
    _child(log, "bhaRunNumber", "1")
    _child(log, "creationDate", timestamps[0])
    _child(log, "description", "Static synthetic field-surface telemetry projection.")
    _child(log, "dataDelimiter", ",")
    _child(log, "indexType", "date time")
    _child(log, "startDateTimeIndex", timestamps[0])
    _child(log, "endDateTimeIndex", timestamps[-1])
    _child(log, "direction", "increasing")
    _child(log, "indexCurve", "TIME")
    for _source_name, mnemonic, unit, data_type in _SURFACE_CURVES:
        curve = _child(log, "logCurveInfo", uid=f"curve-{mnemonic.lower()}")
        _child(curve, "mnemonic", mnemonic, namingSystem="rig-telemetry-sim-field_surface_v1")
        if unit is not None:
            _child(curve, "unit", unit)
        _child(curve, "dataSource", "rig-telemetry-sim")
        _child(curve, "typeLogData", data_type)
    log_data = _child(log, "logData")
    _child(log_data, "mnemonicList", ",".join(item[1] for item in _SURFACE_CURVES))
    _child(log_data, "unitList", ",".join(item[2] or "" for item in _SURFACE_CURVES))
    for row in surface_rows:
        values = [_log_value(row.get(source_name)) for source_name, *_ in _SURFACE_CURVES]
        _child(log_data, "data", ",".join(values))
    return root


def _trajectory_document(
    well_name: str,
    wellbore_name: str,
    identifiers: Mapping[str, str],
    survey_rows: Sequence[Mapping[str, object]],
) -> ElementTree.Element:
    root = _root("trajectorys")
    trajectory = _context_object(
        root,
        "trajectory",
        well_name,
        wellbore_name,
        "Received surveys",
        identifiers["trajectory"],
        identifiers,
    )
    acquired = [_timestamp(row["acquired_at"]) for row in survey_rows]
    _child(trajectory, "dTimTrajStart", acquired[0])
    _child(trajectory, "dTimTrajEnd", acquired[-1])
    _measure(trajectory, "mdMn", float(survey_rows[0]["md_m"]), "m")
    _measure(trajectory, "mdMx", float(survey_rows[-1]["md_m"]), "m")
    # No azimuth reference is declared by the generic scenario contract.  The
    # optional aziRef is intentionally omitted instead of claiming magnetic,
    # grid, or true north.  A receiving client can retain that limitation.
    for row in survey_rows:
        survey_id = row.get("survey_id")
        if not isinstance(survey_id, str) or not survey_id:
            raise ValueError("WITSML survey rows require a non-empty survey_id")
        # Preserve the run-unique acquisition identity at the interchange
        # boundary. Per-document enumeration loses identity across repeated
        # exports and can turn distinct acquisitions into the same UID.
        station = _child(trajectory, "trajectoryStation", uid=survey_id)
        _child(station, "dTimStn", _timestamp(row["acquired_at"]))
        _child(station, "typeTrajStation", "unknown")
        _measure(station, "md", float(row["md_m"]), "m")
        _measure(station, "tvd", float(row["tvd_from_reference_m"]), "m")
        _measure(station, "incl", float(row["inclination_deg"]), "dega")
        _measure(station, "azi", float(row["azimuth_deg"]), "dega")
        _measure(station, "dispNs", float(row["northing_from_reference_m"]), "m")
        _measure(station, "dispEw", float(row["easting_from_reference_m"]), "m")
        _measure(station, "dls", float(row["dls_deg_per_30m"]) / 30.0, "dega/m")
    return root


def _context_object(
    root: ElementTree.Element,
    tag: str,
    well_name: str,
    wellbore_name: str,
    name: str,
    uid: str,
    identifiers: Mapping[str, str],
) -> ElementTree.Element:
    element = _child(
        root,
        tag,
        uid=uid,
        uidWell=identifiers["well"],
        uidWellbore=identifiers["wellbore"],
    )
    _child(element, "nameWell", well_name)
    _child(element, "nameWellbore", wellbore_name)
    _child(element, "name", name)
    return element


def _root(tag: str) -> ElementTree.Element:
    return ElementTree.Element(_tag(tag), {"version": WITSML_1411_VERSION})


def _child(
    parent: ElementTree.Element,
    tag: str,
    text: str | None = None,
    **attributes: str,
) -> ElementTree.Element:
    element = ElementTree.SubElement(parent, _tag(tag), attributes)
    if text is not None:
        element.text = text
    return element


def _measure(parent: ElementTree.Element, tag: str, value: float, unit: str) -> None:
    _child(parent, tag, _number(value), uom=unit)


def _tag(name: str) -> str:
    return f"{{{WITSML_1411_NAMESPACE}}}{name}"


def _identifiers(well_name: str, wellbore_name: str) -> dict[str, str]:
    seed = f"{well_name}\x1f{wellbore_name}"
    return {
        "well": _uid("well", well_name),
        "wellbore": _uid("wellbore", seed),
        "tubular": _uid("tubular", seed),
        "bha_run": _uid("bha-run", seed),
        "surface_log": _uid("surface-log", seed),
        "trajectory": _uid("trajectory", seed),
    }


def _uid(kind: str, value: str) -> str:
    return f"rts-{kind}-{sha256(value.encode('utf-8')).hexdigest()[:16]}"


def _witsml_name(value: str, source: str) -> str:
    if not value or len(value) > 64:
        raise ValueError(f"WITSML 1.4.1.1 requires {source} to be 1-64 characters")
    return value


def _timestamp(value: object) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, datetime):
        raise ValueError("WITSML 1.4.1.1 timestamps must be datetimes or RFC 3339 strings")
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _number(value: float) -> str:
    return format(value, ".15g")


def _log_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, datetime):
        return _timestamp(value)
    if isinstance(value, float):
        return _number(value)
    return str(value)


def _write_xml(path: Path, root: ElementTree.Element) -> Path:
    ElementTree.indent(root, space="  ")
    ElementTree.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def _write_manifest(
    path: Path,
    *,
    result: SimulationResult,
    survey_rows: Sequence[Mapping[str, object]],
    identifiers: Mapping[str, str],
    has_received_surveys: bool,
) -> None:
    payload = {
        "adapter": "rig-telemetry-sim static WITSML 1.4.1.1 export",
        "schema_version": WITSML_1411_VERSION,
        "interoperability_scope": [
            "static XML object files",
            "well and wellbore context",
            "timestamp-indexed field-surface log",
            "received survey trajectory when available",
            "minimal BHA run and tubular assembly context",
        ],
        "not_implemented": [
            "WITSML server API",
            "ETP streaming",
            "growing-object updates",
            "vendor mnemonic equivalence",
            "invented component-level BHA metadata",
        ],
        "surface_log": {
            "source_profile": "field_surface_v1",
            "index": "timestamp",
            "curves": [
                {
                    "source_field": source_name,
                    "witsml_mnemonic": mnemonic,
                    "unit": unit,
                    "data_type": data_type,
                }
                for source_name, mnemonic, unit, data_type in _SURFACE_CURVES
            ],
        },
        "trajectory": {
            "present": has_received_surveys,
            "source": "field_survey_v1 received surveys only",
            "station_count": len(survey_rows),
            "station_time": "acquired_at",
            "receipt_time": "retained in surveys.csv; no WITSML 1.4.1.1 trajectory equivalent is asserted",
            "azimuth_reference": "not declared by generic scenario contract; omitted from XML",
            "coordinate_reference": "local to declared scenario plan reference",
            "dls_mapping": "input deg/30 m is converted to WITSML dega/m",
        },
        "bha_metadata": {
            "tubular_assembly_type": (
                "directional drilling"
                if result.context.plan.section in {"build", "lateral"}
                else "drilling"
            ),
            "component_inventory": "omitted: SimulationResult does not carry authoritative component metadata",
        },
        "object_uids": dict(identifiers),
        "official_reference": "https://energistics.org/sites/default/files/witsml_data_schema_overview.html",
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
