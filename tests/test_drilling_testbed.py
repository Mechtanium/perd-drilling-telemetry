"""Tests of the method module of the PERD workflow, with the evidence of the rework."""

import io
import json
import math
import zipfile

import pytest

import drilling_testbed as t


@pytest.fixture(scope="module")
def forge78():
    """The FORGE 78B-32 reference case under its own seed, with its comparison."""
    scenario = t.reference_scenario("forge_78b_32_motor_vertical")
    result = t.run(scenario)
    return result, t.compare_reference("forge_78b_32_motor_vertical", result)


@pytest.fixture(scope="module")
def vertical():
    """The bundled vertical rotary operation, the default of the workflow."""
    return t.run(t.build_scenario(t.scenario_mapping()))


def channel(report, name):
    return next(c for c in report["channels"] if c["channel"] == name)


def test_forge78_reproduces_the_published_step_count_and_closure(forge78):
    result, report = forge78
    # benchmarks/README.md of the original lists 6,561 physics steps for the FORGE 78B motor full operation.
    assert report["physics_steps"] == 6561
    assert report["mode"] == "full_operation"
    assert report["evaluation"] == "in_sample_calibration_closure"
    rop = channel(report, "rop_m_per_hr")
    assert rop["simulated_median"] == pytest.approx(rop["field_median"], abs=0.25)
    assert channel(report, "wob_n")["simulated_median"] == pytest.approx(60495.8, abs=5000.0)
    assert channel(report, "motor_torque_nm")["simulated_median"] == pytest.approx(440.25, abs=5.0)
    assert channel(report, "differential_pressure_kpa")["simulated_median"] == pytest.approx(1184.6, abs=30.0)


def test_forge78_beats_the_cross_well_benchmark_on_the_calibrated_channels(forge78):
    _, report = forge78
    for name in ("rop_m_per_hr", "wob_n", "hookload_n", "surface_rpm", "flow_m3_per_min"):
        c = channel(report, name)
        assert c["benchmark"] is not None
        assert abs(c["simulator_error_percent"]) < abs(c["benchmark_error_percent"]), name


def test_forge78_is_far_steadier_than_the_field(forge78):
    # The spread was not fitted. The simulator holds ROP and WOB almost constant, unlike the rig.
    _, report = forge78
    assert channel(report, "rop_m_per_hr")["spread_ratio"] < 0.05
    assert channel(report, "wob_n")["spread_ratio"] < 0.05


def test_cross_well_benchmark_leaves_the_own_well_out():
    medians = t.field_medians()
    others = [m["rop_m_per_hr"] for w, m in medians.items() if w != "forge_78b_32_motor_vertical" and "rop_m_per_hr" in m]
    assert t.cross_well_benchmark("forge_78b_32_motor_vertical", "rop_m_per_hr") == pytest.approx(sum(others) / len(others))
    assert t.cross_well_benchmark("forge_78b_32_motor_vertical", "motor_torque_nm") is None


def test_three_seeds_change_the_medians_only_a_little():
    study = t.seed_study("forge_78b_32_motor_vertical", (1, 2, 3))
    rop = study["ranges"]["rop_m_per_hr"]
    assert rop["maximum"] - rop["minimum"] < 0.05
    hookload = study["ranges"]["hookload_n"]
    assert hookload["maximum"] - hookload["minimum"] < 500.0


def test_the_vertical_example_runs_surface_to_surface(vertical):
    summary = t.run_summary(vertical, 1.0)
    assert summary["completion_status"] == "complete"
    assert summary["final_hole_depth_m"] == pytest.approx(360.0)
    assert vertical.physical_state.bit_depth_m == 0.0
    assert vertical.ground_truth_events[0].activity == "pickup_bha"
    assert vertical.ground_truth_events[-1].activity == "laydown_bha"


def test_runs_repeat_exactly_under_one_seed(vertical):
    again = t.run(t.build_scenario(t.scenario_mapping()))
    assert t.surface_csv(again) == t.surface_csv(vertical)


def test_a_new_seed_changes_the_pipe_tally():
    a = t.build_scenario(t.scenario_mapping(seed=11))
    b = t.build_scenario(t.scenario_mapping(seed=12))
    assert a.pipe_joints != b.pipe_joints


def test_iter_simulation_streams_samples_then_the_result():
    items = list(t.iter_simulation(t.build_scenario(t.scenario_mapping("calibration_strip_full_operation.json")), 120.0))
    kinds = [k for k, _ in items]
    assert kinds[-1] == "result" and kinds.count("result") == 1
    samples = [v for k, v in items if k == "sample"]
    assert len(samples) > 10
    assert all(len(s) == len(t.SAMPLE_FIELDS) for s in samples)
    assert max(s[2] for s in samples) == pytest.approx(90.0)
    assert samples[-1][1] == "terminal"


def test_surface_csv_has_the_public_columns(vertical):
    text = t.surface_csv(vertical)
    header = text.splitlines()[0].split(",")
    assert header[:2] == ["timestamp", "activity"]
    assert "hookload_n" in header and "difp_kpa" in header
    assert len(text.splitlines()) == len(vertical.ideal_observations) + 1


def test_export_zip_holds_the_files_of_the_original(vertical):
    data = t.export_zip(vertical, witsml=True)
    names = set(zipfile.ZipFile(io.BytesIO(data)).namelist())
    for name in ("surface_telemetry.csv", "surveys.csv", "events.json", "pipe_tally.csv", "ground_truth.json", "run_metadata.json"):
        assert name in names
    assert any(n.startswith("witsml_1411/") for n in names)
    assert "surface_telemetry.parquet" not in names


def test_compare_rows_matches_the_reference_comparison(forge78):
    result, report = forge78
    compared = t.compare_rows(t.rows_from_result(result), "forge_78b_32_motor_vertical")
    assert compared["rows_used"] > 500
    rop = next(c for c in compared["channels"] if c["channel"] == "rop_m_per_hr")
    assert rop["median"] == pytest.approx(channel(report, "rop_m_per_hr")["simulated_median"], rel=1e-3)
    assert rop["field_median"] == pytest.approx(18.406872)


def test_compare_rows_skips_rows_outside_the_interval_and_missing_values():
    rows = [(50.0, 10.0, 5e4, 4e5, 90.0, 3.0), (110.0, 20.0, 6e4, math.nan, 92.0, 3.0), (115.0, 0.0, 6e4, 4e5, 92.0, 3.0)]
    compared = t.compare_rows(rows, "forge_78b_32_motor_vertical")
    assert compared["rows"] == 3 and compared["rows_used"] == 1
    names = {c["channel"] for c in compared["channels"]}
    assert "hookload_n" not in names and "rop_m_per_hr" in names


def test_bad_arguments_name_the_problem():
    with pytest.raises(ValueError, match="example must be one of"):
        t.scenario_mapping("missing.json")
    with pytest.raises(ValueError, match="not valid JSON"):
        t.scenario_mapping(scenario_json="{")
    with pytest.raises(ValueError, match="seed must be"):
        t.scenario_mapping(seed=-1)
    with pytest.raises(ValueError, match="reference must be one of"):
        t.reference_scenario("forge_16a_build_hold")
    with pytest.raises(ValueError, match="Rows need 6 values"):
        t.compare_rows([(1.0, 2.0)])
    with pytest.raises(ValueError, match="No rows arrived"):
        t.compare_rows([])


def test_developer_fixtures_are_refused():
    mapping = json.loads(t.bundled_data_path("examples/vertical_reference.json").read_text())
    with pytest.raises(ValueError, match="developer fixture"):
        t.build_scenario(mapping)


def test_an_invalid_scenario_is_refused_with_the_reason():
    mapping = t.scenario_mapping()
    mapping["unknown_block"] = 1
    with pytest.raises(ValueError, match="The scenario is not valid"):
        t.build_scenario(mapping)


def test_stepper_advances_in_lock_step_to_the_terminal_state():
    stepper = t.Stepper(t.build_scenario(t.scenario_mapping("calibration_strip_full_operation.json")))
    first = stepper.advance(60)
    assert first[0] == 60.0 and first[-1] is False
    rows = [first]
    while not stepper.terminal:
        rows.append(stepper.advance(600))
    assert rows[-1][-1] is True and rows[-1][1] == "terminal"
    assert max(r[2] for r in rows) == pytest.approx(90.0)
    with pytest.raises(ValueError, match="seconds must be"):
        stepper.advance(0)


def test_list_examples_names_normal_operations_only():
    rows = t.list_examples()
    assert {r["name"] for r in rows} == set(t.EXAMPLES)
    for name in t.EXAMPLES:
        assert not t.build_scenario(t.scenario_mapping(name)).is_prepositioned_fixture
