"""Run the FORGE 16A reference and write target-comparison artifacts.

This is a development/reporting utility.  It consumes only the committed
compact target artifact, never the raw FORGE export.  It is deliberately not a
runtime dependency or a calibration optimizer.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from rig_telemetry_sim.field_reference import (
    compare_trajectory_to_survey,
    load_survey_targets,
)
from rig_telemetry_sim.scenario import load_scenario, run_scenario
from rig_telemetry_sim.resources import bundled_data_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, help="optional external scenario override")
    parser.add_argument("--target", type=Path, help="optional external compact target override")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--plot",
        action="store_true",
        help="also write depth-indexed PNG plots; requires matplotlib",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.output.exists():
        raise FileExistsError(f"output directory already exists: {args.output}")
    args.output.mkdir(parents=True)

    scenario_path = args.scenario or bundled_data_path("examples/forge_16a_build_hold_reference.json")
    target_path = args.target or bundled_data_path("reference_data/forge_16a_build_hold_targets.json")
    scenario = load_scenario(scenario_path)
    result = run_scenario(
        scenario,
        allow_prepositioned_fixture=scenario.is_prepositioned_fixture,
    ).run_until_terminal()
    comparison = compare_trajectory_to_survey(
        result.actual_trajectory,
        load_survey_targets(target_path),
    )
    rows = [
        {
            "md_m": row.target.md_m,
            "field_inclination_deg": row.target.inclination_rad * 180.0 / 3.141592653589793,
            "simulated_inclination_deg": row.simulated_inclination_rad * 180.0 / 3.141592653589793,
            "field_azimuth_deg": row.target.azimuth_rad * 180.0 / 3.141592653589793,
            "simulated_azimuth_deg": row.simulated_azimuth_rad * 180.0 / 3.141592653589793,
            "field_tvd_m": row.target.tvd_m,
            "simulated_tvd_m": row.simulated_tvd_m,
            "field_northing_m": row.target.northing_m,
            "simulated_northing_m": row.simulated_northing_m,
            "field_easting_m": row.target.easting_m,
            "simulated_easting_m": row.simulated_easting_m,
            "inclination_residual_deg": row.inclination_residual_deg,
            "azimuth_residual_deg": row.azimuth_residual_deg,
            "tvd_residual_m": row.tvd_residual_m,
            "northing_residual_m": row.northing_residual_m,
            "easting_residual_m": row.easting_residual_m,
            "dls_residual_deg_per_30m": row.dogleg_severity_residual_deg_per_30m,
        }
        for row in comparison.rows
    ]
    metrics = {
        name: asdict(getattr(comparison, name))
        for name in (
            "inclination_deg",
            "azimuth_deg",
            "tvd_m",
            "northing_m",
            "easting_m",
            "dogleg_severity_deg_per_30m",
        )
    }
    (args.output / "trajectory_comparison.json").write_text(
        json.dumps(
            {
                "source_target": str(target_path),
                "scenario": scenario.name,
                "metrics": metrics,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if args.plot:
        _write_plots(rows, args.output)
    return 0


def _write_plots(rows: list[dict[str, float]], output: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError("--plot requires matplotlib") from error

    md = [row["md_m"] for row in rows]
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    for axis, field, label in (
        (axes[0], "inclination_deg", "Inclination (deg)"),
        (axes[1], "azimuth_deg", "Azimuth (deg)"),
        (axes[2], "tvd_m", "TVD (m)"),
    ):
        axis.plot(md, [row[f"field_{field}"] for row in rows], label="FORGE actual")
        axis.plot(md, [row[f"simulated_{field}"] for row in rows], label="simulated")
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.25)
        axis.legend()
    axes[-1].set_xlabel("MD (m)")
    fig.tight_layout()
    fig.savefig(output / "trajectory_vs_md.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 8))
    axis.plot(
        [row["field_easting_m"] for row in rows],
        [row["field_northing_m"] for row in rows],
        label="FORGE actual",
    )
    axis.plot(
        [row["simulated_easting_m"] for row in rows],
        [row["simulated_northing_m"] for row in rows],
        label="simulated",
    )
    axis.set_xlabel("Easting (m)")
    axis.set_ylabel("Northing (m)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "trajectory_plan_view.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
