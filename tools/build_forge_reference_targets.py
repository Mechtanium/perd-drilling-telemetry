"""Inspect official raw FORGE files and emit a source-specific normalization audit.

This development tool is intentionally separate from runtime and never reads a
raw file unless an explicit external path is supplied.  It prints JSON to
stdout; checked-in compact targets are reviewed/adapted artifacts, not an
automatic raw-data import.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import median
from typing import Iterable
import io
import zipfile

from rig_telemetry_sim.units import psi_to_kilopascals


SENTINELS = {-999.25}


def _summary(values: Iterable[float]) -> dict[str, float | int]:
    items = sorted(values)
    if not items:
        return {"count": 0}
    quantile = lambda fraction: items[round(fraction * (len(items) - 1))]
    return {
        "count": len(items),
        "minimum": items[0],
        "p05": quantile(0.05),
        "median": median(items),
        "p95": quantile(0.95),
        "maximum": items[-1],
    }


def _distribution(values: Iterable[float]) -> dict[str, float | int]:
    """Return audit quantiles without deleting high source observations."""

    items = sorted(value for value in values if value is not None)
    if not items:
        return {"count": 0}

    def quantile(fraction: float) -> float:
        return items[round(fraction * (len(items) - 1))]

    return {
        "count": len(items),
        "minimum": items[0],
        "p01": quantile(0.01),
        "p05": quantile(0.05),
        "p25": quantile(0.25),
        "median": median(items),
        "p75": quantile(0.75),
        "p95": quantile(0.95),
        "p99": quantile(0.99),
        "maximum": items[-1],
    }


def _finite(value: str) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result not in SENTINELS else None


def inspect_56(path: Path) -> dict[str, object]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = next(reader)
        units = next(reader)
        rows = list(reader)
    return {
        "adapter": "forge_56_standard_10s_v1",
        "rows": len(rows),
        "timestamp": {"source": "Date", "cadence": "10 seconds", "status": "CONFIRMED"},
        "canonical_mapping": {
            "bit_depth_m": ["Bit Depth", dict(zip(columns, units))["Bit Depth"]],
            "hookload_n": ["Hookload", dict(zip(columns, units))["Hookload"]],
            "wob_n": ["Weight on Bit", dict(zip(columns, units))["Weight on Bit"]],
            "rop_m_per_hr": ["Rate of Penetration (Depth/Hour)", dict(zip(columns, units))["Rate of Penetration (Depth/Hour)"]],
        },
        "quality": {"sentinel": -999.25, "blanks_preserved_as_unavailable": True},
    }


def inspect_58(path: Path) -> dict[str, object]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        next(reader)
        next(reader)
        columns = next(reader)
        rows = list(reader)
    return {
        "adapter": "forge_58_depth_1ft_v1",
        "rows": len(rows),
        "index": {"source": "Depth", "unit": "ft", "kind": "depth-indexed, not timestamped"},
        "canonical_mapping": {
            "rop_m_per_hr": ["ROP(1 ft)", "ft/hr"],
            "hookload_n": ["Hookload (k-lbs)", "klbf"],
            "spp_kpa": ["Pump Press (psi)", "psi"],
            "surface_rpm": ["Rotary Speed (rpm)", "rpm"],
            "flow_m3_per_min": ["Flow In (gpm)", "gpm"],
            "surface_torque_nm": ["Surface Torque (psi)", "UNRESOLVED header/semantic conflict"],
        },
        "source_columns": columns,
        "quality": {"sentinel": -999.25, "selected_wob_zero_means_unavailable": True},
    }


def inspect_58_pason(path: Path) -> dict[str, object]:
    """Audit the native 58 one-second export without creating a target.

    Pason's header contains comma-separated display labels, so the native row
    positions are deliberately listed rather than trusting a naive CSV header
    dictionary.  The selected 6,508--6,551 ft window isolates the documented
    Smith F67ODR bit run immediately before the 6,552 ft bit/BHA change.  It
    has overlapping Hole Depth, total SPM, Flow In, and Pump Pressure in the
    same authoritative export.
    """

    selected: list[dict[str, float]] = []
    with zipfile.ZipFile(path) as archive:
        with archive.open("Pason_Logs/9-01-17.csv") as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"))
            for row in reader:
                try:
                    depth_ft = float(row[2])
                    bit_depth_ft = float(row[4])
                    rop_ft_per_hr = float(row[6])
                    hookload_klbf = float(row[7])
                    pressure_psi = float(row[8])
                    rotary_rpm = float(row[10])
                    total_spm = float(row[11]) + float(row[12])
                    flow_in_gpm = float(row[14])
                except (IndexError, ValueError):
                    continue
                if not (
                    6_508.0 <= depth_ft <= 6_551.0
                    and bit_depth_ft > 0.0
                    and rop_ft_per_hr > 0.0
                    and rotary_rpm > 1.0
                    and total_spm > 1.0
                    and flow_in_gpm > 0.0
                    and pressure_psi > 0.0
                ):
                    continue
                selected.append(
                    {
                        "hole_depth_ft": depth_ft,
                        "bit_depth_ft": bit_depth_ft,
                        "rop_ft_per_hr": rop_ft_per_hr,
                        "hookload_klbf": hookload_klbf,
                        "pump_pressure_psi": pressure_psi,
                        "surface_rpm": rotary_rpm,
                        "total_spm": total_spm,
                        "flow_in_gpm": flow_in_gpm,
                    }
                )
    if not selected:
        raise ValueError("No usable 58 Pason rows were found in the documented overlap window")
    gpm_per_spm = [row["flow_in_gpm"] / row["total_spm"] for row in selected]
    pressure_coefficient = [
        row["pump_pressure_psi"] / row["flow_in_gpm"] ** 2 for row in selected
    ]
    return {
        "adapter": "forge_58_native_pason_1s_v2",
        "source_member": "Pason_Logs/9-01-17.csv",
        "rows": len(selected),
        "timestamp": {"source": "Date + Time", "cadence": "nominal one second", "status": "CONFIRMED within file"},
        "selected_interval": {"hole_depth_ft": [6_508.0, 6_551.0], "selector": "positive ROP, RPM, SPM, Flow In, and Pump Pressure"},
        "canonical_mapping": {
            "hole_depth_m": ["row[2] Depth", "ft"],
            "bit_depth_m": ["row[4] Bit Depth", "ft"],
            "rop_m_per_hr": ["row[6] ROP (1 min)", "ft/hr"],
            "hookload_n": ["row[7] Hookload", "klbf"],
            "spp_kpa": ["row[8] Pump Pressure", "psi"],
            "surface_rpm": ["row[10] Rotary Speed", "rpm"],
            "pump_spm": ["row[11] Pump 1 SPM + row[12] Pump 2 SPM", "spm"],
            "flow_m3_per_min": ["row[14] Flow In", "gpm"],
        },
        "derived_relationships": {
            "gpm_per_total_spm": _summary(gpm_per_spm),
            "psi_per_gpm_squared": _summary(pressure_coefficient),
        },
        "quality": {
            "sentinel": -999.25,
            "no_global_percentile_clipping": True,
            "surface_torque": "UNRESOLVED: native header's torque unit is inconsistent",
            "wob": "UNAVAILABLE: native 58 export does not contain a WOB channel",
        },
    }


def inspect_16b_survey(path: Path) -> dict[str, object]:
    stations = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        try:
            parsed = list(map(float, values[:11]))
        except ValueError:
            continue
        if len(parsed) == 11:
            stations.append(parsed)
    return {
        "adapter": "forge_16b_final_survey_v1",
        "stations": len(stations),
        "index": {"source": "MD", "unit": "ft", "kind": "minimum-curvature directional survey"},
        "canonical_mapping": {
            "md_m": ["MD", "ft"], "inclination_rad": ["INC", "deg"],
            "azimuth_rad": ["AZI", "deg"], "tvd_m": ["TVD", "ft"],
            "northing_m": ["N/S", "ft"], "easting_m": ["E/W", "ft"],
            "dogleg_severity_rad_per_m": ["DLS", "deg/100 ft"],
        },
        "quality": {"survey_is_target_only": True, "pason_sentinel": -999.25},
    }


def inspect_16a_difp(path: Path) -> dict[str, object]:
    """Audit lawful raw 16A DIFP without importing it into the package.

    The selector is deliberately operational rather than percentile-based:
    explicit ``On Bottom``/``Rig Mode`` conditions, finite positive drilling
    channels, then seven consecutive 10 s rows whose pump pressure, flow, and
    total SPM each remain within five percent of their local median.  The
    latter yields comparable stable operating windows while retaining their
    real source distribution and any remaining high values.
    """

    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        units = next(reader)
        rows = list(reader)
    expected_units = {
        "Differential Pressure": "pounds per square inch (psi)",
        "Pump Pressure": "pounds per square inch (psi)",
        "Flow In": "gallons per minute (GPM)",
        "Weight on Bit": "kilopounds (klbs)",
        "Hookload": "kilopounds (klbs)",
    }
    actual_units = {column: units.get(column) for column in expected_units}
    if actual_units != expected_units:
        raise ValueError(f"Unexpected 16A unit row: {actual_units!r}")

    required = (
        "Differential Pressure",
        "Pump Pressure",
        "Flow In",
        "Total Strokes per Minute",
        "Weight on Bit",
        "Rate of Penetration (Depth/Hour)",
        "Top Drive Revolutions per Minute",
        "Bit Revolutions per Minute",
    )
    candidates: list[tuple[int, dict[str, float | str]]] = []
    for source_index, row in enumerate(rows):
        values = {name: _finite(row.get(name, "")) for name in required}
        if (
            row.get("On Bottom") != "1.0"
            or row.get("Rig Mode") != "1.0"
            or (values["Weight on Bit"] or 0.0) < 10.0
            or any(values[name] is None or values[name] <= 0.0 for name in required)
        ):
            continue
        candidates.append((source_index, {"Date": row["Date"], **values}))

    stable_indices: set[int] = set()
    window_size = 7
    for start in range(len(candidates) - window_size + 1):
        window = candidates[start : start + window_size]
        # Source timestamps must remain a contiguous nominal 10-second trace.
        # The standardized rows are ISO-shaped and lexicographically ordered;
        # no interpolation or filling is performed here.
        if not all(
            right[0] == left[0] + 1
            for left, right in zip(window, window[1:])
        ):
            continue
        stable = True
        for channel in ("Pump Pressure", "Flow In", "Total Strokes per Minute"):
            values = [float(item[1][channel]) for item in window]
            local_median = median(values)
            if local_median <= 0.0 or (max(values) - min(values)) > 0.05 * local_median:
                stable = False
                break
        if stable:
            stable_indices.update(item[0] for item in window)
    stable = [row for source_index, row in candidates if source_index in stable_indices]
    differential_psi = [float(row["Differential Pressure"]) for row in stable]
    motor_assisted = [
        row
        for row in stable
        if float(row["Bit Revolutions per Minute"])
        > float(row["Top Drive Revolutions per Minute"]) + 30.0
    ]
    return {
        "adapter": "forge_16a_standard_10s_difp_sanity_v1",
        "source_file": path.name,
        "raw_rows": len(rows),
        "source_channel": {
            "difp": "Differential Pressure",
            "unit": actual_units["Differential Pressure"],
            "sentinel": -999.25,
            "blank": "unavailable",
        },
        "selector": {
            "on_bottom": "On Bottom == 1.0",
            "rig_mode": "Rig Mode == 1.0",
            "required_positive_channels": list(required),
            "minimum_wob_klbf": 10.0,
            "stable_window": "7 ordered source rows; Pump Pressure, Flow In, and Total Strokes per Minute span <= 5% of local median",
            "candidate_rows": len(candidates),
            "stable_rows": len(stable),
        },
        "differential_pressure_psi": _distribution(differential_psi),
        "differential_pressure_kpa": _distribution(
            psi_to_kilopascals(value) for value in differential_psi
        ),
        "motor_assisted_proxy": {
            "criterion": "Bit RPM > Top Drive RPM + 30 RPM",
            "rows": len(motor_assisted),
            "differential_pressure_psi": _distribution(
                float(row["Differential Pressure"]) for row in motor_assisted
            ),
        },
        "quality": {
            "raw_data_policy": "explicit external source path only; no raw rows are packaged",
            "interpretation": "Pason calculated/zero-sensitive differential-pressure channel; not assumed to be a direct PDM transducer",
        },
    }


def inspect_78b(path: Path) -> dict[str, object]:
    """Audit the 78B standardized 10-second export without creating a target.

    The official standardized file has a two-row header and a large padded
    tail of blank rows.  This adapter preserves that distinction and uses the
    explicit source ``On Bottom`` plus named operational/motor conditions for
    the compact shallow motor-reference selector; it never uses percentile
    clipping as a cleaning rule.
    """

    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        units = next(reader)
        physical_rows = 0
        populated = []
        for row in reader:
            physical_rows += 1
            if row.get("Depth Hole Total Vertical Depth"):
                populated.append(row)
    selected = []
    for row in populated:
        values = {
            name: _finite(row.get(name, ""))
            for name in (
                "Depth Hole Total Vertical Depth",
                "On Bottom",
                "Rate of Penetration (Depth/Hour)",
                "Hookload",
                "Weight on Bit",
                "Top Drive Revolutions per Minute",
                "Flow In",
                "Mud Motor Revolutions per Minute",
                "Differential Pressure",
                "Mud Motor Maximum Differential Pressure",
                "Mud Motor Maximum Torque",
            )
        }
        if (
            values["On Bottom"] == 1.0
            and (values["Weight on Bit"] or 0.0) >= 10.0
            and (values["Top Drive Revolutions per Minute"] or 0.0) >= 80.0
            and (values["Flow In"] or 0.0) >= 700.0
            and (values["Mud Motor Revolutions per Minute"] or 0.0) >= 1_000.0
            and (values["Hookload"] or 0.0) >= 80.0
        ):
            selected.append(row)
    return {
        "adapter": "forge_78b_standard_10s_motor_interval_v1",
        "rows": {"physical": physical_rows, "populated": len(populated)},
        "timestamp": {"source": "Date", "cadence": "10 seconds", "status": "CONFIRMED in populated rows"},
        "canonical_mapping": {
            "hole_depth_m": ["Depth Hole Total Vertical Depth", units["Depth Hole Total Vertical Depth"]],
            "rop_m_per_hr": ["Rate of Penetration (Depth/Hour)", units["Rate of Penetration (Depth/Hour)"]],
            "wob_n": ["Weight on Bit", units["Weight on Bit"]],
            "hookload_n": ["Hookload", units["Hookload"]],
            "surface_rpm": ["Top Drive Revolutions per Minute", units["Top Drive Revolutions per Minute"]],
            "surface_torque_nm": ["Top Drive Torque", units["Top Drive Torque"]],
            "flow_m3_per_min": ["Flow In", units["Flow In"]],
            "bit_rpm": ["Bit Revolutions per Minute", units["Bit Revolutions per Minute"]],
            "differential_pressure_kpa": [
                "Differential Pressure",
                units["Differential Pressure"],
            ],
            "motor_maximum_differential_pressure_kpa": [
                "Mud Motor Maximum Differential Pressure",
                units["Mud Motor Maximum Differential Pressure"],
            ],
            "motor_maximum_torque": [
                "Mud Motor Maximum Torque",
                units["Mud Motor Maximum Torque"],
            ],
        },
        "selected_motor_interval": {
            "rows": len(selected),
            "timestamp": [selected[0]["Date"], selected[-1]["Date"]] if selected else None,
            "depth_ft": _summary(
                _finite(row["Depth Hole Total Vertical Depth"])
                for row in selected
            ),
            "differential_pressure_psi": _summary(
                _finite(row["Differential Pressure"])
                for row in selected
            ),
            "maximum_differential_pressure_psi": _summary(
                _finite(row["Mud Motor Maximum Differential Pressure"])
                for row in selected
            ),
            "maximum_torque_display_value": _summary(
                _finite(row["Mud Motor Maximum Torque"])
                for row in selected
            ),
        },
        "quality": {
            "blank_padded_tail": len(populated) < physical_rows,
            "on_bottom": "explicit source flag",
            "downhole_torque": "zero/blank in selected rows; excluded from calibration",
            "differential_pressure": (
                "Pason calculated/zero-sensitive motor-load diagnostic; retained "
                "for post-run comparison, never passed into runtime controls"
            ),
            "maximum_motor_torque": (
                "display unit says ft-lbs but the selected 1.9 value is physically "
                "consistent only with kft-lbf; target marks the resulting torque "
                "diagnostic as derived rather than an OEM curve"
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("well", choices=("56", "58", "58_pason", "16a_difp", "16b", "78b"))
    parser.add_argument("source", type=Path, help="explicit raw source path outside the repository")
    args = parser.parse_args()
    inspectors = {"56": inspect_56, "58": inspect_58, "58_pason": inspect_58_pason, "16a_difp": inspect_16a_difp, "16b": inspect_16b_survey, "78b": inspect_78b}
    print(json.dumps(inspectors[args.well](args.source), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
