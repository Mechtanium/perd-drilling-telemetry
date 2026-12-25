"""The page of the drilling telemetry test bed, with the scenario and the settings on the left.

The tabs hold a simulated operation with its live telemetry, the FORGE reference check beside the cross-well benchmark, the comparison of telemetry of one's own with a FORGE target, and a lock-step run.
"""

import csv
import io
from pathlib import Path

import perdlit as pl

from workflow import check_reference, compare_telemetry, generate_dataset, simulate, step_rig

EXAMPLES = {
    "precision_st1200_rig_first_example.json": "Vertical rotary, 60 m below 300 m (about 2 s)",
    "substantial_trip_rig_first_example.json": "Deep trip to 600 m, 10 m drilled (about 4 s)",
    "substantial_trip_100m_drilling_example.json": "Deep trip, 100 m with connections and surveys (about 9 s)",
    "build_and_hold_motor_full_operation.json": "Motor build and hold to 20 degrees, 150 m (about 18 s)",
    "calibration_strip_full_operation.json": "Synthetic calibration strip, 30 m (about 2 s)",
    "forge_78b_32_full_operation_reference.json": "FORGE 78B-32 motor interval in a full operation (about 4 s)",
}
END_DEPTHS = {
    "precision_st1200_rig_first_example.json": 360.0,
    "substantial_trip_rig_first_example.json": 610.0,
    "substantial_trip_100m_drilling_example.json": 700.0,
    "build_and_hold_motor_full_operation.json": 250.0,
    "calibration_strip_full_operation.json": 90.0,
    "forge_78b_32_full_operation_reference.json": 122.62104,
}
REFERENCES = {
    "forge_78b_32_motor_vertical": "FORGE 78B-32, shallow motor interval (about 4 s)",
    "forge_58_32_vertical": "FORGE 58-32, vertical hydraulics (about 15 s)",
    "forge_56_32_vertical": "FORGE 56-32, deep vertical, full operation (about 60 s)",
    "forge_16b_directional": "FORGE 16B, high-angle survey (about 75 s)",
}
EXAMPLE_ROWS = Path(__file__).resolve().parent / "data" / "example_telemetry_78b.csv"
SAMPLE_LABELS = [
    "Rig time (s)",
    "Activity",
    "Hole depth (m)",
    "Bit depth (m)",
    "ROP (m/h)",
    "WOB (kN)",
    "Hookload (kN)",
    "Surface RPM",
    "Torque (kN m)",
    "Flow (m3/min)",
    "SPP (kPa)",
    "DIFP (kPa)",
]


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.0f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


#: The fields of a telemetry record, in the order of the operation's rows.
TELEMETRY = ["hole_depth_m", "rop_m_per_hr", "wob_n", "hookload_n", "surface_rpm", "flow_m3_per_min"]


def example_rows() -> list[list[float]]:
    """The bundled rows of hole depth, ROP, WOB, hookload, surface RPM and flow."""
    text = EXAMPLE_ROWS.read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(text))
    next(reader, None)
    rows = []
    for line in reader:
        if len(line) >= 6:
            try:
                rows.append([float(v) if v.strip() else float("nan") for v in line[:6]])
            except ValueError:
                continue
    return rows


# --------------------------------------------------------------------- sidebar
with pl.sidebar:
    pl.header("Operation")
    example = pl.selectbox("Bundled operation", list(EXAMPLES), key="example", help="Normal surface-to-surface operations of the original.")
    pl.caption(EXAMPLES[example])
    own = pl.checkbox("Use my own scenario JSON", False, key="own")
    scenario_json = ""
    if own:
        scenario_json = pl.text_area(
            "Scenario JSON",
            "",
            key="scenario_json",
            height=200,
            monospace=True,
            help="A scenario in the format of SCENARIO_FORMAT.md. Copy a bundled example and change it. Empty runs the bundled operation.",
        )
    seed = pl.number_input("Seed", 0, 2147483647, 0, 1, key="seed", help="0 keeps the seed of the scenario. Seeds change the pipe tally and the machinery noise.")
    every = pl.number_input("Sample every (s of rig time)", 5, 600, 30, 5, key="every")
    pl.header("FORGE reference")
    reference = pl.selectbox("Reference case", list(REFERENCES), key="reference")
    pl.caption(REFERENCES[reference])
    pl.caption("The simulator holds no drilling controller. It is a test bed that generates synthetic telemetry.")

# ------------------------------------------------------------------------ page
pl.title("Drilling telemetry test bed")
pl.markdown(
    "Synthetic surface-to-surface rig operations from the deterministic, physics-based **Drilling Telemetry Simulator** of SyntheticFunk. "
    "The rig picks up the BHA, trips in, drills with connections and surveys, trips out and lays the BHA down, and the telemetry derives from that physical state. "
    "The data serve as a test bed for rig state classifiers, anomaly detectors and other drilling automation. **The simulator holds no controller, and it is not a digital twin or a safety tool.**"
)

run_tab, ref_tab, compare_tab, step_tab = pl.tabs(["Simulate", "FORGE check", "Compare my data", "Lock step"], key="tabs")

with run_tab:
    sim = pl.button(
        "Simulate the operation",
        callable=simulate,
        kwargs={"example": example, "scenario_json": scenario_json, "seed": int(seed), "sample_every_s": float(every)},
        key="simulate",
    )
    run_line(sim, "The bundled operations take 2 to 20 seconds. The label of the operation states its time.")
    a, b, c, d = pl.columns(4)
    a.metric("Hole depth (m)", sim, field=3, fmt=".1f", where=(0, "sample"))
    b.metric("ROP (m/h)", sim, field=5, fmt=".1f", where=(0, "sample"))
    c.metric("WOB (kN)", sim, field=6, fmt=".1f", where=(0, "sample"))
    d.metric("Hookload (kN)", sim, field=7, fmt=".0f", where=(0, "sample"))
    pl.progress(sim, field=3, total=END_DEPTHS[example], text="Hole depth over the planned end depth", where=(0, "sample"), key="sim_progress")
    pl.line_chart(sim, x=1, y=[3, 4], where=(0, "sample"), labels=["Rig time (s)", "Depth (m)"], legend=["Hole depth", "Bit depth"], key="depth")
    left, right = pl.columns(2)
    with left:
        pl.line_chart(sim, x=1, y=[6, 7], where=(0, "sample"), labels=["Rig time (s)", "Load (kN)"], legend=["WOB", "Hookload"], height=220, key="loads")
    with right:
        pl.line_chart(sim, x=1, y=[11, 12], where=(0, "sample"), labels=["Rig time (s)", "Pressure (kPa)"], legend=["SPP", "DIFP"], height=220, key="pressure")
    pl.feed(sim, fields=list(range(1, 13)), labels=SAMPLE_LABELS, where=(0, "sample"), newest_first=True, height=260, key="samples", empty="Samples appear while the rig works.")
    pl.feed(sim, fields=[2], labels=["Run summary"], where=(0, "summary"), height=90, key="summary")
    pl.subheader("Export files")
    parquet = pl.checkbox("Add Parquet", False, key="parquet")
    witsml = pl.checkbox("Add static WITSML 1.4.1.1", False, key="witsml")
    archive = pl.button(
        "Build the ZIP archive",
        callable=generate_dataset,
        kwargs={"example": example, "scenario_json": scenario_json, "seed": int(seed), "parquet": parquet, "witsml": witsml},
        key="archive",
    )
    run_line(archive, "The archive runs the operation again, so it takes as long as the simulation.")
    data = archive.last[0] if isinstance(archive.last, (tuple, list)) else archive.last
    if archive.state == "done" and isinstance(data, (bytes, bytearray)):
        pl.download("Download the export files", bytes(data), filename="rig_telemetry_run.zip", mime="application/zip", key="zip")

with ref_tab:
    check = pl.button("Run the FORGE check", callable=check_reference, kwargs={"reference": reference, "seed": int(seed)}, key="check")
    run_line(check, "FORGE 78B-32 takes about 4 s, 58-32 about 15 s, 56-32 about a minute and 16B about 75 s.")
    pl.markdown(
        "The table sets the simulated median beside the field median of the compact Utah FORGE target and beside a **benchmark**, the mean of the field medians of the same channel in the other FORGE wells. "
        "**These comparisons are in-sample calibration closure.** The same field targets chose the effective parameters of the case, so a close median shows a consistent calibration, not a validated prediction. "
        "The spread ratio compares the width of the simulated p05 to p95 range with that of the field. It was not fitted, and values far below 1 show that the simulator is much steadier than a real rig."
    )
    pl.feed(
        check,
        fields=[1, 2, 3, 4, 5, 6, 9],
        labels=["Channel", "Field median", "Simulated median", "Benchmark", "Simulator error (%)", "Benchmark error (%)", "Spread ratio"],
        where=(0, "channel"),
        height=330,
        key="channels",
        empty="The channel table appears after the run.",
    )
    pl.feed(
        check,
        fields=[1, 2, 3, 4],
        labels=["Trajectory quantity", "Median absolute error", "MD-weighted RMSE", "Maximum absolute error"],
        where=(0, "trajectory"),
        height=200,
        key="trajectory",
        empty="The survey comparison appears for the directional case.",
    )
    pl.line_chart(check, x=2, y=3, where=(0, "progress"), labels=["Rig time (s)", "Hole depth (m)"], height=200, key="ref_depth")
    pl.feed(check, fields=[1], labels=["Case"], where=(0, "info"), height=110, key="info")
    pl.caption(
        "Reproduced results. FORGE 56-32 runs 82,672 physics steps as published, with hookload 744.6 kN against 744.2 kN in the field, WOB 203.3 kN against 203.7 kN and ROP 7.52 m/h against 7.55 m/h. FORGE 78B-32 runs 6,561 steps with ROP 18.40 m/h against 18.41 m/h."
    )

with compare_tab:
    pl.markdown(
        "Choose a list of records with the fields hole_depth_m (m), rop_m_per_hr (m/h), wob_n (N), hookload_n (N), surface_rpm and flow_m3_per_min (m3/min). "
        "Rows inside the selected depth interval of the chosen FORGE target, with positive ROP and WOB, are compared with the field distribution. "
        "Without a file, the page sends a bundled sample of simulated 78B-32 rows."
    )
    telemetry = pl.get_data("Telemetry", type="json", fields=TELEMETRY, key="telemetry", help="Tools/to_json.py in the workflow's repository makes one from a CSV file.")
    problem = None
    if telemetry is None:
        rows = example_rows()
        pl.caption(f"{len(rows)} bundled rows are ready to send.")
    else:
        # The operation reads the records itself, as the items of its input stream.
        rows = telemetry
        missing = [name for name in TELEMETRY if name not in telemetry.columns]
        if missing:
            problem = f"{telemetry.name} has no field {', '.join(missing)}."
            pl.markdown(f"**The file cannot be used.** {problem}")
        else:
            pl.caption(f"{len(telemetry):,} records of {telemetry.name} are ready to send.")
    compared = pl.button("Compare with the FORGE target", callable=compare_telemetry, args=[rows], kwargs={"reference": reference}, key="compare", disabled=problem is not None)
    run_line(compared, "The comparison takes under a second.")
    pl.feed(compared, fields=[0], labels=["Comparison (JSON)"], height=320, key="compare_out", empty="The comparison appears after the run.")

with step_tab:
    pl.markdown(
        "A lock-step run advances the chosen operation by a fixed number of seconds per request and answers with the latest telemetry, as an algorithm under test would read it. "
        "The rig follows its own procedure, so the algorithm reads the data but does not steer the rig."
    )
    a, b = pl.columns(2)
    seconds = a.number_input("Seconds per request", 1, 3600, 120, 10, key="step_seconds")
    count = b.number_input("Requests", 1, 500, 60, 1, key="step_count")
    stepped = pl.button(
        "Run in lock step",
        callable=step_rig,
        args=[[int(seconds)] * int(count)],
        kwargs={"example": example, "scenario_json": scenario_json, "seed": int(seed)},
        key="step",
    )
    run_line(stepped, "Sixty requests of two minutes take a few seconds on the vertical example.")
    pl.line_chart(stepped, x=0, y=[2, 3], labels=["Rig time (s)", "Depth (m)"], legend=["Hole depth", "Bit depth"], key="step_depth")
    pl.feed(stepped, fields=list(range(0, 12)) + [12], labels=SAMPLE_LABELS + ["Terminal"], newest_first=True, height=260, key="step_feed")
