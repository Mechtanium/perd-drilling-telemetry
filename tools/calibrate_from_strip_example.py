"""Run the documented synthetic reference-strip calibration demonstration.

The strip is intentionally labelled illustrative rather than field evidence.
It shows how a lawful measured strip would constrain a causal parameter before
the full operation is generated around that window.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from rig_telemetry_sim.export import export_run_result
from rig_telemetry_sim.reference_strip import ReferenceStrip, calibrate_homogeneous_formation_response
from rig_telemetry_sim.resources import bundled_data_path
from rig_telemetry_sim.scenario import load_scenario, run_scenario


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("output/calibration-strip-demo"))
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to mix calibration output into existing {args.output}")
    fast = load_scenario(bundled_data_path("examples/calibration_strip_fast_reference.json"))
    strip = ReferenceStrip(
        source_id="illustrative-homogeneous-strip-v1",
        source_kind="SYNTHETIC_DEMONSTRATION",
        start_md_m=60.0,
        end_md_m=70.0,
        channels={"rop_m_per_hr": (352.29004015793635,)},
        channel_units={"rop_m_per_hr": "m/h"},
        provenance=(
            "Illustrative calibration observation generated solely for this public API example; "
            "it is not a FORGE observation or a formation measurement."
        ),
    )
    report = calibrate_homogeneous_formation_response(
        fast,
        strip,
        initial_multiplier=1.0,
        lower_multiplier=0.25,
        upper_multiplier=8.0,
        evaluations=32,
    )
    full = load_scenario(bundled_data_path("examples/calibration_strip_full_operation.json"))
    calibrated_formation = replace(
        full.formation,
        intervals=tuple(
            replace(interval, specific_energy_multiplier=report.final_value)
            for interval in full.formation.intervals
        ),
    )
    result = run_scenario(replace(full, formation=calibrated_formation)).run_until_terminal()
    args.output.mkdir(parents=True)
    (args.output / "calibration_report.json").write_text(
        json.dumps(asdict(report), indent=2, default=str) + "\n", encoding="utf-8"
    )
    export_run_result(result, args.output / "full_operation", include_parquet=False)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
