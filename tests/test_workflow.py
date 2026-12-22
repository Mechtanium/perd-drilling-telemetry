"""Tests of the PERD operations in workflow.py."""

import asyncio
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import workflow as w


def collect(agen):
    async def go():
        return [row async for row in agen]

    return asyncio.run(go())


async def stream(items):
    for item in items:
        yield item


def test_importing_the_workflow_loads_no_simulator():
    root = Path(__file__).resolve().parents[1]
    code = "import sys, workflow; print(any(m.startswith(('rig_telemetry_sim', 'drilling_testbed', 'pandas')) for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_all_four_modes_are_registered():
    modes = {op.function_name: op.mode for op in w.workflow.ops.values()}
    assert set(modes.values()) == {"unary", "input_stream", "output_stream", "bi_di"}
    assert modes["simulate"] == "output_stream"
    assert modes["compare_telemetry"] == "input_stream"
    assert modes["step_rig"] == "bi_di"


def test_list_examples_and_example_scenario():
    rows = json.loads(w.list_examples())
    assert any(r["name"] == w.DEFAULT_EXAMPLE for r in rows)
    scenario = json.loads(w.example_scenario(w.DEFAULT_EXAMPLE))
    assert scenario["schema_version"] == 2


def test_simulate_streams_samples_and_a_summary():
    rows = collect(w.simulate(sample_every_s=120.0))
    samples = [r for r in rows if r[0] == "sample"]
    assert len(samples) > 20
    assert all(len(r) == 13 for r in rows)
    summary = json.loads(rows[-1][2])
    assert rows[-1][0] == "summary"
    assert summary["final_hole_depth_m"] == pytest.approx(360.0)
    assert max(r[3] for r in samples) == pytest.approx(360.0)


def test_simulate_accepts_own_scenario_json_and_seed():
    text = w.example_scenario("calibration_strip_full_operation.json")
    rows = collect(w.simulate(scenario_json=text, seed=1, sample_every_s=600.0))
    assert json.loads(rows[-1][2])["final_hole_depth_m"] == pytest.approx(90.0)


def test_simulate_rejects_bad_arguments():
    with pytest.raises(ValueError, match="example must be one of"):
        collect(w.simulate(example="nothing.json"))
    with pytest.raises(ValueError, match="sample_every_s"):
        collect(w.simulate(sample_every_s=0.0))


def test_a_seed_that_breaks_the_original_gives_advice():
    # The calibration strip of the original fails an internal check under seed 2.
    with pytest.raises(ValueError, match="Choose another seed"):
        collect(w.simulate(example="calibration_strip_full_operation.json", seed=2, sample_every_s=600.0))


def test_generate_dataset_returns_a_zip():
    data = asyncio.run(w.generate_dataset(example="calibration_strip_full_operation.json"))
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "surface_telemetry.csv" in names and "run_metadata.json" in names


def test_surface_telemetry_csv():
    text = asyncio.run(w.surface_telemetry_csv(example="calibration_strip_full_operation.json"))
    assert text.startswith("timestamp,activity,")


def test_check_reference_reports_channels_and_benchmark():
    rows = collect(w.check_reference())
    info = json.loads(next(r for r in rows if r[0] == "info")[1])
    assert info["physics_steps"] == 6561
    assert info["evaluation"] == "in_sample_calibration_closure"
    channels = {r[1]: r for r in rows if r[0] == "channel"}
    rop = channels["rop_m_per_hr"]
    assert rop[3] == pytest.approx(rop[2], abs=0.25)
    assert abs(rop[5]) < abs(rop[6])
    assert all(len(r) == 10 for r in rows)


def test_check_reference_rejects_unknown_case():
    with pytest.raises(ValueError, match="reference must be one of"):
        collect(w.check_reference(reference="forge_16a_build_hold"))


def test_compare_telemetry_reads_the_bundled_example_rows():
    import csv
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "example_telemetry_78b.csv"
    lines = list(csv.reader(path.read_text().splitlines()))[1:]
    rows = [tuple(float(v) for v in line) for line in lines]
    answer = json.loads(asyncio.run(w.compare_telemetry(stream(rows))))
    assert answer["rows"] == len(rows)
    rop = next(c for c in answer["channels"] if c["channel"] == "rop_m_per_hr")
    assert rop["median"] == pytest.approx(18.4, abs=0.25)


def test_step_rig_answers_each_request_and_ends_at_the_terminal_state():
    rows = collect(w.step_rig(stream([(600,)] * 50), example="calibration_strip_full_operation.json"))
    assert rows[0][0] == 600.0
    assert rows[-1][-1] is True
    assert len(rows) < 50
    assert all(len(r) == 13 for r in rows)
