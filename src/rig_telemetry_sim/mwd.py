"""MWD directional-survey measurement boundary.

Trajectory truth, ideal instrument output, and later received telemetry are
separate objects.  The initial reference model is intentionally ideal; it
does not inject sensor error into drilled geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from typing import Protocol, runtime_checkable

from ._validation import is_finite_real
from .trajectory import TrajectoryStation


@dataclass(frozen=True)
class SurveyMeasurement:
    """One MWD directional result acquired at a physical survey location."""

    survey_id: str
    timestamp: datetime
    md_m: float
    inclination_rad: float
    azimuth_rad: float
    tvd_m: float
    northing_m: float
    easting_m: float
    dogleg_angle_rad: float
    dogleg_severity_rad_per_m: float
    toolface_rad: float
    toolface_reference: str
    quality: str
    provenance: str
    planned_md_m: float | None = None
    drilling_interval_id: int | None = None
    stand_id: str | None = None
    constituent_joint_ids: tuple[str, ...] = ()
    planned_survey_association: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.survey_id, str) or not self.survey_id:
            raise ValueError("survey_id must be a non-empty string")
        if not isinstance(self.timestamp, datetime):
            raise ValueError("survey timestamp must be a datetime")
        for name, value in (
            ("md_m", self.md_m),
            ("inclination_rad", self.inclination_rad),
            ("azimuth_rad", self.azimuth_rad),
            ("tvd_m", self.tvd_m),
            ("northing_m", self.northing_m),
            ("easting_m", self.easting_m),
            ("dogleg_angle_rad", self.dogleg_angle_rad),
            ("dogleg_severity_rad_per_m", self.dogleg_severity_rad_per_m),
            ("toolface_rad", self.toolface_rad),
        ):
            if not is_finite_real(value):
                raise ValueError(f"{name} must be finite")
        if self.md_m < 0.0:
            raise ValueError("md_m must be non-negative")
        if not 0.0 <= self.inclination_rad <= math.pi:
            raise ValueError("inclination_rad must be in [0, pi]")
        if self.dogleg_angle_rad < 0.0 or self.dogleg_severity_rad_per_m < 0.0:
            raise ValueError("survey dogleg values must be non-negative")
        if self.toolface_reference not in {"gravity", "magnetic"}:
            raise ValueError("toolface_reference must be gravity or magnetic")
        if not isinstance(self.quality, str) or not self.quality:
            raise ValueError("quality must be a non-empty string")
        if not isinstance(self.provenance, str) or not self.provenance:
            raise ValueError("provenance must be a non-empty string")
        if self.planned_md_m is not None and (
            not is_finite_real(self.planned_md_m) or self.planned_md_m < 0.0
        ):
            raise ValueError("planned_md_m must be finite and non-negative when provided")
        if self.drilling_interval_id is not None and (
            isinstance(self.drilling_interval_id, bool)
            or not isinstance(self.drilling_interval_id, int)
            or self.drilling_interval_id <= 0
        ):
            raise ValueError("drilling_interval_id must be a positive integer when present")
        if self.stand_id is not None and (
            not isinstance(self.stand_id, str) or not self.stand_id
        ):
            raise ValueError("stand_id must be a non-empty string when present")
        if any(
            not isinstance(joint_id, str) or not joint_id
            for joint_id in self.constituent_joint_ids
        ):
            raise ValueError("constituent_joint_ids must contain non-empty strings")
        if not isinstance(self.planned_survey_association, bool):
            raise ValueError("planned_survey_association must be a bool")


@runtime_checkable
class SurveyModel(Protocol):
    """Replaceable MWD survey-model contract."""

    model_id: str

    def measure(
        self,
        *,
        survey_id: str,
        timestamp: datetime,
        actual_station: TrajectoryStation,
        toolface_rad: float,
        toolface_reference: str,
        planned_md_m: float | None,
    ) -> SurveyMeasurement: ...


def validate_survey_measurement(
    measurement: object,
    *,
    survey_id: str,
    timestamp: datetime,
    actual_station: TrajectoryStation,
) -> SurveyMeasurement:
    """Validate a replaceable survey-model result at the truth boundary.

    The current public contract is a bit-colocated directional station, so a
    replacement may alter observed directional values but cannot silently
    relabel the scheduler event, time, or physical station depth.  Depth-offset
    survey models require a future explicit sensor-offset contract.
    """

    if not isinstance(measurement, SurveyMeasurement):
        raise ValueError("SurveyModel.measure must return SurveyMeasurement")
    if measurement.survey_id != survey_id:
        raise ValueError("SurveyModel.measure returned a mismatched survey_id")
    if measurement.timestamp != timestamp:
        raise ValueError("SurveyModel.measure returned a mismatched timestamp")
    if not math.isclose(measurement.md_m, actual_station.md_m, abs_tol=1.0e-9):
        raise ValueError(
            "SurveyModel.measure must report the bit-colocated actual station MD"
        )
    return measurement


class IdealMWDSurvey:
    """Reference ideal MWD directional survey from actual trajectory truth.

    This model represents the error-free instrument stage only.  It is not a
    claim that field MWD has no accelerometer, magnetometer, magnetic
    interference, sag, vibration, or station-depth errors.
    """

    model_id = "ideal-mwd-directional-v1"

    def measure(
        self,
        *,
        survey_id: str,
        timestamp: datetime,
        actual_station: TrajectoryStation,
        toolface_rad: float,
        toolface_reference: str,
        planned_md_m: float | None,
    ) -> SurveyMeasurement:
        return SurveyMeasurement(
            survey_id=survey_id,
            timestamp=timestamp,
            md_m=actual_station.md_m,
            inclination_rad=actual_station.inclination_rad,
            azimuth_rad=actual_station.azimuth_rad,
            tvd_m=actual_station.tvd_m,
            northing_m=actual_station.northing_m,
            easting_m=actual_station.easting_m,
            dogleg_angle_rad=actual_station.dogleg_angle_rad,
            dogleg_severity_rad_per_m=actual_station.dogleg_severity_rad_per_m,
            toolface_rad=toolface_rad,
            toolface_reference=toolface_reference,
            quality="ideal",
            provenance="DERIVED",
            planned_md_m=planned_md_m,
        )
