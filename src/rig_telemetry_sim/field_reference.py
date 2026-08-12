"""Compact, attributable field-reference targets and trajectory comparison.

The simulator deliberately does not read raw field telemetry at runtime.  This
module instead consumes a compact, derived target artifact and compares a
*simulated* trajectory to independently observed survey stations.  It is a
calibration/validation seam, not a trajectory replay mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from ._validation import is_finite_real
from .trajectory import (
    MinimumCurvatureTrajectory,
    Trajectory,
    TrajectoryCalculator,
    angular_difference_rad,
)


REFERENCE_TARGET_SCHEMA_VERSION = 1
REFERENCE_MANIFEST_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ReferenceManifestEntry:
    """One installed, attributable field-reference case.

    The manifest names scenarios and compact *targets* only.  It intentionally
    contains no local raw-data paths and does not provide raw telemetry to a
    running simulation.
    """

    reference_id: str
    well: str
    archetype: str
    role: str
    provider: str
    license: str
    official_source: str
    scenario_path: str
    full_operation_scenario_path: str | None
    target_path: str
    calibration_profile: str | None
    comparison_domains: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class FieldChannelTarget:
    """A compact state-conditional field distribution in one confirmed unit."""

    channel: str
    unit: str
    count: int
    minimum: float
    p05: float
    median: float
    p95: float
    maximum: float


@dataclass(frozen=True)
class FieldChannelComparison:
    """Non-opaque field-versus-generated summary for one available channel."""

    channel: str
    unit: str
    field: FieldChannelTarget
    simulated_count: int
    simulated_median: float | None
    simulated_p05: float | None
    simulated_p95: float | None


@dataclass(frozen=True)
class FieldComparisonSelection:
    """Explicit generated-row selector for a compact field target.

    Compact source summaries are state conditional.  Keeping their generated
    counterpart selection with the target prevents a report from silently
    comparing a selected field hold interval with every simulated on-bottom
    row from a build-and-hold run.
    """

    on_bottom: bool = True
    minimum_hole_depth_m: float | None = None
    maximum_hole_depth_m: float | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("minimum_hole_depth_m", self.minimum_hole_depth_m),
            ("maximum_hole_depth_m", self.maximum_hole_depth_m),
        ):
            if value is not None and (
                not is_finite_real(value) or value < 0.0
            ):
                raise ValueError(f"{name} must be finite and non-negative when provided")
        if (
            self.minimum_hole_depth_m is not None
            and self.maximum_hole_depth_m is not None
            and self.maximum_hole_depth_m < self.minimum_hole_depth_m
        ):
            raise ValueError("maximum_hole_depth_m must be at least minimum_hole_depth_m")


@dataclass(frozen=True)
class SurveyTargetStation:
    """One observed survey station expressed in SI field coordinates.

    ``md_support_m`` is the physical MD support assigned to a station for
    weighted metrics.  It prevents a closely surveyed interval from receiving
    more objective weight merely because it contains more reporting rows.
    """

    md_m: float
    inclination_rad: float
    azimuth_rad: float
    tvd_m: float
    northing_m: float
    easting_m: float
    dogleg_severity_rad_per_m: float
    md_support_m: float

    def __post_init__(self) -> None:
        for name, value in (
            ("md_m", self.md_m),
            ("inclination_rad", self.inclination_rad),
            ("azimuth_rad", self.azimuth_rad),
            ("tvd_m", self.tvd_m),
            ("northing_m", self.northing_m),
            ("easting_m", self.easting_m),
            ("dogleg_severity_rad_per_m", self.dogleg_severity_rad_per_m),
            ("md_support_m", self.md_support_m),
        ):
            if not is_finite_real(value):
                raise ValueError(f"{name} must be finite")
        if self.md_m < 0.0:
            raise ValueError("md_m must be non-negative")
        if not 0.0 <= self.inclination_rad <= math.pi:
            raise ValueError("inclination_rad must be in [0, pi]")
        if self.dogleg_severity_rad_per_m < 0.0:
            raise ValueError("dogleg_severity_rad_per_m must be non-negative")
        if self.md_support_m <= 0.0:
            raise ValueError("md_support_m must be positive")


@dataclass(frozen=True)
class SurveyComparisonRow:
    """Observed-minus-simulated comparison at one exact observed MD."""

    target: SurveyTargetStation
    simulated_inclination_rad: float
    simulated_azimuth_rad: float
    simulated_tvd_m: float
    simulated_northing_m: float
    simulated_easting_m: float
    simulated_dogleg_severity_rad_per_m: float
    inclination_residual_rad: float
    azimuth_residual_rad: float
    tvd_residual_m: float
    northing_residual_m: float
    easting_residual_m: float
    dogleg_severity_residual_rad_per_m: float

    @property
    def inclination_residual_deg(self) -> float:
        return math.degrees(self.inclination_residual_rad)

    @property
    def azimuth_residual_deg(self) -> float:
        return math.degrees(self.azimuth_residual_rad)

    @property
    def dogleg_severity_residual_deg_per_30m(self) -> float:
        return math.degrees(self.dogleg_severity_residual_rad_per_m * 30.0)


@dataclass(frozen=True)
class ErrorSummary:
    """Inspectable absolute-error summary for one physical quantity."""

    median_absolute_error: float
    md_weighted_mean_absolute_error: float
    md_weighted_rmse: float
    md_weighted_p90_absolute_error: float
    maximum_absolute_error: float
    terminal_absolute_error: float


@dataclass(frozen=True)
class TrajectoryComparison:
    """Full station-level comparison plus non-opaque component metrics."""

    rows: tuple[SurveyComparisonRow, ...]
    inclination_deg: ErrorSummary
    azimuth_deg: ErrorSummary
    tvd_m: ErrorSummary
    northing_m: ErrorSummary
    easting_m: ErrorSummary
    dogleg_severity_deg_per_30m: ErrorSummary


def load_survey_targets(path: str | Path) -> tuple[SurveyTargetStation, ...]:
    """Load the compact ``reference_data`` survey target schema.

    The artifact is intentionally restricted to derived targets and source
    attribution.  It never attempts to locate or ingest the raw field export.
    """

    data = load_reference_target(path)
    columns = data.get("survey_columns")
    rows = data.get("survey_stations")
    expected_columns = (
        "md_m",
        "inclination_rad",
        "azimuth_rad",
        "tvd_m",
        "northing_m",
        "easting_m",
        "dogleg_severity_rad_per_m",
        "md_support_m",
    )
    if columns is None and rows is None:
        raise ValueError("reference target has no machine-readable survey stations")
    if not isinstance(columns, list) or tuple(columns) != expected_columns:
        raise ValueError("reference target survey_columns do not match schema")
    if not isinstance(rows, list) or not rows:
        raise ValueError("reference target requires non-empty survey_stations")
    targets: list[SurveyTargetStation] = []
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != len(expected_columns):
            raise ValueError(f"survey_stations[{index}] has invalid shape")
        targets.append(SurveyTargetStation(*(_finite_float(value) for value in row)))
    if any(next_.md_m <= current.md_m for current, next_ in zip(targets, targets[1:])):
        raise ValueError("reference target survey stations must have increasing MD")
    return tuple(targets)


def load_survey_comparison_targets(path: object) -> tuple[SurveyTargetStation, ...]:
    """Load survey rows eligible for predictive headline metrics.

    A compact target may declare an initial station as a conditioned boundary
    needed to initialize an assumed existing-hole comparison.  It remains
    inspectable through ``load_survey_targets`` but is not silently scored as
    a forecast.
    """

    targets = load_survey_targets(path)
    data = load_reference_target(path)
    comparison = data.get("survey_comparison", {})
    if comparison is None:
        comparison = {}
    if not isinstance(comparison, Mapping):
        raise ValueError("survey_comparison must be an object when present")
    exclude_initial = comparison.get("exclude_initial_conditioned_station", False)
    if not isinstance(exclude_initial, bool):
        raise ValueError("survey_comparison.exclude_initial_conditioned_station must be a boolean")
    if exclude_initial:
        if len(targets) < 2:
            raise ValueError("cannot exclude the only survey comparison station")
        return targets[1:]
    return targets


def load_reference_target(path: object) -> Mapping[str, Any]:
    """Load one compact field target without locating raw source data."""

    target_path = _readable_text_resource(path, "reference target")
    data = json.loads(target_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("reference target root must be an object")
    if data.get("schema_version") != REFERENCE_TARGET_SCHEMA_VERSION:
        raise ValueError("unsupported reference target schema_version")
    return data


def load_reference_manifest(path: object) -> tuple[ReferenceManifestEntry, ...]:
    """Load the installed reference suite manifest with deliberate validation."""

    manifest_path = _readable_text_resource(path, "reference manifest")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("reference manifest root must be an object")
    if data.get("schema_version") != REFERENCE_MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported reference manifest schema_version")
    entries = data.get("references")
    if not isinstance(entries, list) or not entries:
        raise ValueError("reference manifest requires a non-empty references list")
    required = (
        "reference_id",
        "well",
        "archetype",
        "role",
        "provider",
        "license",
        "official_source",
        "scenario_path",
        "target_path",
        "available_comparison_domains",
        "status",
    )
    loaded: list[ReferenceManifestEntry] = []
    for index, item in enumerate(entries):
        if not isinstance(item, Mapping):
            raise ValueError(f"references[{index}] must be an object")
        missing = [key for key in required if key not in item]
        if missing:
            raise ValueError(f"references[{index}] is missing {', '.join(missing)}")
        role = _reference_string(item["role"], f"references[{index}].role")
        if role not in {
            "active_development",
            "active_reference",
            "secondary_validation",
        }:
            raise ValueError("reference role is not supported")
        domains = item["available_comparison_domains"]
        if not isinstance(domains, list) or not all(
            isinstance(domain, str) and domain for domain in domains
        ):
            raise ValueError("available_comparison_domains must be a string list")
        profile = item.get("calibration_profile")
        if profile is not None and (not isinstance(profile, str) or not profile):
            raise ValueError("calibration_profile must be a non-empty string or null")
        full_operation = item.get("full_operation_scenario_path")
        if full_operation is not None and (not isinstance(full_operation, str) or not full_operation):
            raise ValueError("full_operation_scenario_path must be a non-empty string or null")
        loaded.append(
            ReferenceManifestEntry(
                reference_id=_reference_string(item["reference_id"], f"references[{index}].reference_id"),
                well=_reference_string(item["well"], f"references[{index}].well"),
                archetype=_reference_string(item["archetype"], f"references[{index}].archetype"),
                role=role,
                provider=_reference_string(item["provider"], f"references[{index}].provider"),
                license=_reference_string(item["license"], f"references[{index}].license"),
                official_source=_reference_string(item["official_source"], f"references[{index}].official_source"),
                scenario_path=_reference_string(item["scenario_path"], f"references[{index}].scenario_path"),
                full_operation_scenario_path=full_operation,
                target_path=_reference_string(item["target_path"], f"references[{index}].target_path"),
                calibration_profile=profile,
                comparison_domains=tuple(domains),
                status=_reference_string(item["status"], f"references[{index}].status"),
            )
        )
    if len({entry.reference_id for entry in loaded}) != len(loaded):
        raise ValueError("reference manifest ids must be unique")
    return tuple(loaded)


def load_field_channel_targets(path: str | Path) -> tuple[FieldChannelTarget, ...]:
    """Load compact SI channel summaries, retaining unavailable channels as absent.

    Target generation can only populate this section after a source channel's
    unit and semantics are understood.  Ambiguous raw values are documented in
    ``channel_inventory`` instead of being converted here.
    """

    data = load_reference_target(path)
    values = data.get("telemetry_summary", {})
    if not values and isinstance(data.get("telemetry_targets"), Mapping):
        # The original 16A artifact predates the common top-level summary
        # shape.  Read its documented high-angle segment without changing the
        # compact target or treating segment values as runtime inputs.
        legacy = data["telemetry_targets"].get("high_angle_hold")
        if not isinstance(legacy, Mapping) or not isinstance(legacy.get("summary"), Mapping):
            raise ValueError("legacy telemetry_targets lacks high_angle_hold.summary")
        legacy_name = {
            "pump_pressure_kpa": "spp_kpa",
            "total_spm": "pump_spm",
        }
        legacy_unit = {
            "wob_n": "N",
            "hookload_n": "N",
            "rop_m_per_hr": "m/h",
            "surface_rpm": "rpm",
            "surface_torque_nm": "N m",
            "flow_m3_per_min": "m3/min",
            "pump_pressure_kpa": "kPa",
            "total_spm": "SPM",
        }
        values = {
            legacy_name.get(name, name): {
                "unit": legacy_unit[name],
                "count": summary["valid_count"],
                "minimum": summary["minimum"],
                "p05": summary["p05"],
                "median": summary["median"],
                "p95": summary["p95"],
                "maximum": summary["maximum"],
            }
            for name, summary in legacy["summary"].items()
        }
    if not isinstance(values, Mapping):
        raise ValueError("telemetry_summary must be an object when present")
    targets: list[FieldChannelTarget] = []
    for channel, summary in values.items():
        if not isinstance(channel, str) or not channel:
            raise ValueError("telemetry_summary channel names must be non-empty strings")
        if not isinstance(summary, Mapping):
            raise ValueError(f"telemetry_summary.{channel} must be an object")
        unit = _reference_string(summary.get("unit"), f"telemetry_summary.{channel}.unit")
        count = summary.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"telemetry_summary.{channel}.count must be positive")
        numeric = {
            name: _finite_float(summary.get(name))
            for name in ("minimum", "p05", "median", "p95", "maximum")
        }
        if not (
            numeric["minimum"] <= numeric["p05"] <= numeric["median"]
            <= numeric["p95"] <= numeric["maximum"]
        ):
            raise ValueError(f"telemetry_summary.{channel} quantiles are not ordered")
        targets.append(FieldChannelTarget(channel=channel, unit=unit, count=count, **numeric))
    return tuple(targets)


def load_field_comparison_selection(path: object) -> FieldComparisonSelection:
    """Load the generated-side selector declared by one compact target.

    Older compact vertical targets do not repeat a selector because their
    whole selected interval is the comparison window.  Their declared
    ``selected_interval`` therefore supplies the generated MD bounds.  The
    16A artifact explicitly overrides that default with its high-angle hold
    bounds.
    """

    data = load_reference_target(path)
    raw = data.get("generated_selection")
    if raw is None:
        selected_interval = data.get("selected_interval")
        raw = {
            "on_bottom": True,
            "hole_depth_m": (
                {
                    "minimum": selected_interval.get("start_md_m"),
                    "maximum": selected_interval.get("end_md_m"),
                }
                if isinstance(selected_interval, Mapping)
                else None
            ),
        }
    if not isinstance(raw, Mapping):
        raise ValueError("generated_selection must be an object")
    on_bottom = raw.get("on_bottom", True)
    if not isinstance(on_bottom, bool):
        raise ValueError("generated_selection.on_bottom must be a boolean")
    depth = raw.get("hole_depth_m")
    if depth is not None and not isinstance(depth, Mapping):
        raise ValueError("generated_selection.hole_depth_m must be an object")
    minimum = None if depth is None else depth.get("minimum")
    maximum = None if depth is None else depth.get("maximum")
    return FieldComparisonSelection(
        on_bottom=on_bottom,
        minimum_hole_depth_m=(None if minimum is None else _finite_float(minimum)),
        maximum_hole_depth_m=(None if maximum is None else _finite_float(maximum)),
    )


def compare_ideal_surface_to_field_target(
    observations: Iterable[object],
    targets: Sequence[FieldChannelTarget],
    *,
    selection: FieldComparisonSelection | None = None,
) -> tuple[FieldChannelComparison, ...]:
    """Compare generated ideal values to compact field summaries.

    This function only projects simulator observations after a run.  It has no
    reverse path into plant, steering, controls, or trajectory state.
    """

    channel_attributes = {
        "bit_depth_m": "bit_depth_m",
        "hole_depth_m": "hole_depth_m",
        "rop_m_per_hr": "rop_m_per_hr",
        "wob_n": "weight_on_bit_n",
        "hookload_n": "hookload_n",
        "surface_rpm": "actual_surface_rpm",
        "surface_torque_nm": "surface_torque_nm",
        "pump_spm": "actual_pump_spm",
        "flow_m3_per_min": "flow_rate_m3_per_min",
        "spp_kpa": "standpipe_pressure_kpa",
        "differential_pressure_kpa": "differential_pressure_kpa",
        "bit_rpm": "bit_rpm",
        # These are generated internal drivetrain truth, included only when a
        # target explicitly documents a semantically comparable field-derived
        # quantity. They are never controls or raw telemetry inputs.
        "motor_rpm": "motor_rpm",
        "motor_torque_nm": "motor_torque_nm",
        "motor_differential_pressure_kpa": "motor_differential_pressure_kpa",
        "motor_power_w": "motor_power_w",
        "bit_mechanical_power_w": "bit_mechanical_power_w",
    }
    resolved_selection = selection or FieldComparisonSelection()
    result: list[FieldChannelComparison] = []
    all_observations = tuple(observations)
    for target in targets:
        attribute = channel_attributes.get(target.channel)
        if attribute is None:
            continue
        values = [
            float(getattr(observation, attribute))
            for observation in all_observations
            if _matches_field_selection(observation, resolved_selection)
            and is_finite_real(getattr(observation, attribute, None))
        ]
        values.sort()
        if not values:
            result.append(
                FieldChannelComparison(
                    channel=target.channel,
                    unit=target.unit,
                    field=target,
                    simulated_count=0,
                    simulated_median=None,
                    simulated_p05=None,
                    simulated_p95=None,
                )
            )
            continue
        result.append(
            FieldChannelComparison(
                channel=target.channel,
                unit=target.unit,
                field=target,
                simulated_count=len(values),
                simulated_median=_quantile(values, 0.50),
                simulated_p05=_quantile(values, 0.05),
                simulated_p95=_quantile(values, 0.95),
            )
        )
    return tuple(result)


def _matches_field_selection(
    observation: object,
    selection: FieldComparisonSelection,
) -> bool:
    if selection.on_bottom and not getattr(observation, "on_bottom", False):
        return False
    depth = getattr(observation, "hole_depth_m", None)
    if (
        selection.minimum_hole_depth_m is not None
        and (not is_finite_real(depth) or depth < selection.minimum_hole_depth_m)
    ):
        return False
    if (
        selection.maximum_hole_depth_m is not None
        and (not is_finite_real(depth) or depth > selection.maximum_hole_depth_m)
    ):
        return False
    return True


def _readable_text_resource(path: object, label: str) -> Any:
    """Accept a filesystem path or importlib ``Traversable`` resource."""

    if hasattr(path, "read_text"):
        return path
    if isinstance(path, (str, Path)):
        return Path(path)
    raise ValueError(f"{label} must be a path or readable package resource")


def compare_trajectory_to_survey(
    simulated: Trajectory,
    targets: Sequence[SurveyTargetStation],
    calculator: TrajectoryCalculator | None = None,
) -> TrajectoryComparison:
    """Evaluate simulated trajectory truth at the exact target station MDs.

    A target survey does not enter the simulation.  It is only interpolated
    against here after the simulation has generated its own physical path.
    """

    if not targets:
        raise ValueError("at least one survey target is required")
    model = calculator or MinimumCurvatureTrajectory()
    coverage_tolerance_m = 1.0e-9
    if (
        targets[0].md_m < simulated.start_md_m - coverage_tolerance_m
        or targets[-1].md_m > simulated.end_md_m + coverage_tolerance_m
    ):
        raise ValueError("simulated trajectory does not cover the survey target MD range")
    rows: list[SurveyComparisonRow] = []
    for target in targets:
        station = model.interpolate(simulated, target.md_m)
        rows.append(
            SurveyComparisonRow(
                target=target,
                simulated_inclination_rad=station.inclination_rad,
                simulated_azimuth_rad=station.azimuth_rad,
                simulated_tvd_m=station.tvd_m,
                simulated_northing_m=station.northing_m,
                simulated_easting_m=station.easting_m,
                simulated_dogleg_severity_rad_per_m=station.dogleg_severity_rad_per_m,
                inclination_residual_rad=(
                    station.inclination_rad - target.inclination_rad
                ),
                azimuth_residual_rad=angular_difference_rad(
                    station.azimuth_rad,
                    target.azimuth_rad,
                ),
                tvd_residual_m=station.tvd_m - target.tvd_m,
                northing_residual_m=station.northing_m - target.northing_m,
                easting_residual_m=station.easting_m - target.easting_m,
                dogleg_severity_residual_rad_per_m=(
                    station.dogleg_severity_rad_per_m
                    - target.dogleg_severity_rad_per_m
                ),
            )
        )
    frozen_rows = tuple(rows)
    return TrajectoryComparison(
        rows=frozen_rows,
        inclination_deg=_summarize(
            (row.inclination_residual_deg for row in frozen_rows), frozen_rows
        ),
        azimuth_deg=_summarize(
            (row.azimuth_residual_deg for row in frozen_rows), frozen_rows
        ),
        tvd_m=_summarize((row.tvd_residual_m for row in frozen_rows), frozen_rows),
        northing_m=_summarize(
            (row.northing_residual_m for row in frozen_rows), frozen_rows
        ),
        easting_m=_summarize(
            (row.easting_residual_m for row in frozen_rows), frozen_rows
        ),
        dogleg_severity_deg_per_30m=_summarize(
            (row.dogleg_severity_residual_deg_per_30m for row in frozen_rows),
            frozen_rows,
        ),
    )


def _finite_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("reference target values must be numeric")
    result = float(value)
    if not is_finite_real(result):
        raise ValueError("reference target values must be finite")
    return result


def _reference_string(value: object, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{location} must be a non-empty string")
    return value


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values or not 0.0 <= probability <= 1.0:
        raise ValueError("quantile requires non-empty values and probability in [0, 1]")
    return values[round(probability * (len(values) - 1))]


def _summarize(
    residuals: Iterable[float],
    rows: Sequence[SurveyComparisonRow],
) -> ErrorSummary:
    values = [abs(value) for value in residuals]
    if len(values) != len(rows) or not values:
        raise ValueError("comparison residuals must match non-empty rows")
    weights = [row.target.md_support_m for row in rows]
    total_weight = sum(weights)
    weighted_mae = sum(value * weight for value, weight in zip(values, weights)) / total_weight
    weighted_rmse = math.sqrt(
        sum(value * value * weight for value, weight in zip(values, weights))
        / total_weight
    )
    return ErrorSummary(
        median_absolute_error=median(values),
        md_weighted_mean_absolute_error=weighted_mae,
        md_weighted_rmse=weighted_rmse,
        md_weighted_p90_absolute_error=_weighted_quantile(values, weights, 0.90),
        maximum_absolute_error=max(values),
        terminal_absolute_error=values[-1],
    )


def _weighted_quantile(values: Sequence[float], weights: Sequence[float], probability: float) -> float:
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    pairs = sorted(zip(values, weights), key=lambda pair: pair[0])
    threshold = probability * sum(weights)
    cumulative = 0.0
    for value, weight in pairs:
        cumulative += weight
        if cumulative >= threshold:
            return value
    return pairs[-1][0]
