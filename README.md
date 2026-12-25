# Drilling telemetry test bed

Synthetic surface-to-surface drilling telemetry from the deterministic, physics-based [Drilling Telemetry Simulator](https://github.com/SyntheticFunk/drilling-telemetry-simulator) of SyntheticFunk, served as a PERD workflow. The rig picks up the bottomhole assembly (BHA), trips in, drills with connections, work pipe and surveys, trips out and lays the BHA down. The surface telemetry derives from that physical state, in the rule of the original, "simulate the rig first, derive telemetry from physical state".

The workflow is a **test bed** for drilling automation. It generates labelled synthetic data for rig state classifiers, anomaly detectors, dashboards and other algorithms. **The simulator holds no drilling controller.** It is not a digital twin, a reconstruction of a historical well, a well planning tool or a safety-critical engineering tool.

## Operations

| Operation | Mode | Content |
| --- | --- | --- |
| `list_examples` | unary | The six bundled surface-to-surface operations as JSON text, with the measured run time |
| `example_scenario` | unary | The JSON text of one bundled operation, a starting point for a scenario of one's own |
| `simulate` | output stream | Runs one operation and streams samples of depth, ROP, WOB, hookload, RPM, torque, flow, SPP and DIFP, then a run summary |
| `generate_dataset` | unary | Runs one operation and returns the export files of the original as a ZIP archive, optionally with Parquet and static WITSML 1.4.1.1 |
| `surface_telemetry_csv` | unary | Runs one operation and returns the public surface telemetry as CSV text |
| `check_reference` | output stream | Runs a Utah FORGE reference case and compares the simulated channels with the field target and with a cross-well benchmark |
| `compare_telemetry` | input stream | Compares rows of telemetry from any source with the field target of a FORGE reference |
| `step_rig` | bidirectional | Advances one operation by the requested seconds per input item and answers with the latest sample, for algorithms that read telemetry in lock step |

A first run needs no file. The default operation is a 60 m vertical rotary interval that runs surface to surface in about 2 s. A scenario of one's own is JSON text in the format of [SCENARIO_FORMAT.md](SCENARIO_FORMAT.md). A positive seed replaces the seed of a scenario and changes the sampled pipe tally and the machinery noise.

The method lives in `drilling_testbed.py`, which imports without PERD and puts the unchanged simulator package of `src/rig_telemetry_sim` on the import path.

## A file of your own

`compare_telemetry` compares telemetry of your own with a FORGE target. On its tab, press **Telemetry**. The button offers the JSON files of PERD's file manager, and the operation reads the chosen one as its input stream. A file is a list of records with the fields `hole_depth_m`, `rop_m_per_hr`, `wob_n`, `hookload_n`, `surface_rpm` and `flow_m3_per_min`. `python tools/to_json.py telemetry.csv` turns a CSV file into one.

## Evidence

### Reproduction

The original publishes in-sample calibration closure bands for its Utah FORGE reference cases and the number of physics steps of each full operation. The rework reproduces them.

| Case | Quantity | Published | Reproduced |
| --- | --- | --- | --- |
| FORGE 56-32, full operation | Physics steps | 82,672 | 82,672 |
| FORGE 56-32 | Hookload median, field 744.2 kN | within 10 kN | 744.6 kN |
| FORGE 56-32 | WOB median, field 203.7 kN | within 5 kN | 203.3 kN |
| FORGE 56-32 | ROP median, field 7.55 m/h | within 0.25 m/h | 7.52 m/h |
| FORGE 78B-32, full operation | Physics steps | 6,561 | 6,561 |
| FORGE 78B-32 | Peak motor differential pressure | 1,178 kPa within 20 kPa | passes |
| FORGE 78B-32 | Peak motor torque | 440.25 N m within 5 N m | passes |
| Substantial 100 m operation | Physics steps | 10,748 | 10,748 |

All 317 tests of the original pass, the default tier and the release tier.

### Held-out data

**No held-out evaluation exists.** The compact FORGE targets chose the effective parameters of each case, such as the pump displacement, the bit torque factor, an effective rock strength and a suspended rig load, and the same targets serve as the comparison. The original states this openly and labels all comparisons "in-sample calibration closure". The raw field records are not part of the repository, so the rework cannot hold out data either. A close median therefore shows a consistent calibration, not a validated prediction.

The only comparison that the calibration did not fit is the spread of the channels. The spread ratio divides the width of the simulated range from the 5th to the 95th percentile by that of the field. On FORGE 78B-32 it is 0.006 for ROP, 0.04 for hookload and 0 for WOB, and on FORGE 56-32 it is 0.001 for ROP. **The simulated rig is far steadier than a real rig**, so detectors trained on its telemetry see much less variability than field data hold.

### Benchmark

The benchmark is the simplest estimate without calibration to the well, the mean of the field medians of the same channel in the other FORGE wells. The table shows the error of the median against the field median.

| Case and channel | Field | Simulator | Benchmark |
| --- | --- | --- | --- |
| 78B-32 ROP (m/h) | 18.41 | 18.40 (0.0 %) | 9.37 (−49 %) |
| 78B-32 WOB (kN) | 60.5 | 59.7 (−1.4 %) | 191.5 (+217 %) |
| 78B-32 hookload (kN) | 417.5 | 392.2 (−6.1 %) | 681.6 (+63 %) |
| 56-32 ROP (m/h) | 7.55 | 7.52 (−0.4 %) | 12.99 (+72 %) |
| 56-32 hookload (kN) | 744.2 | 744.6 (+0.1 %) | 572.7 (−23 %) |
| 58-32 SPP (kPa) | 9,276 | 9,277 (0.0 %) | 24,706 (+166 %) |
| 58-32 ROP (m/h) | 4.52 | 7.36 (+63 %) | 14.0 (+209 %) |
| 58-32 hookload (kN) | 484.0 | 573.7 (+19 %) | 659.5 (+36 %) |

The simulator beats the benchmark on all channels, as it must on calibrated channels in sample. On FORGE 58-32 the target has no WOB, so ROP and hookload were not calibrated there, and the simulator misses the field ROP by 63 % and the hookload by 19 %. On the directional FORGE 16B case the simulated trajectory differs from the survey by a median of 1.6° in inclination, 2.0° in azimuth and 19.6 m in true vertical depth.

### Seeds

Seeds change the pipe tally and the machinery noise. Over the seeds 1, 2 and 3 on FORGE 78B-32 the ROP median stays between 18.399 and 18.403 m/h, the hookload median within 0.1 kN and the DIFP median between 1,188 and 1,192 kPa.

Some seeds stop the original simulator on an internal consistency check of the pipe and block geometry. Over seeds 1 to 20 this happened 11 times on the calibration strip operation and once on the FORGE 78B-32 operation, and never on the vertical, deep trip, 100 m and build and hold operations (seeds 1 to 10 on the last two). The workflow then raises an error that asks for another seed.

## Limitations

- The FORGE comparisons are in-sample calibration closure, not held-out validation.
- The simulated channels vary much less than field data, as the spread ratios show.
- The simulator holds no controller, and `step_rig` lets an algorithm read the telemetry but not steer the rig.
- The FORGE 58-32 full operation stops on an inventory check in the original code, so the workflow runs that case as the prepositioned fixture of the original. The FORGE 16A case is left out, because its run takes more than seven minutes.
- The models of hydraulics, the motor, bit-rock interaction, torque and drag and steering are reduced order, as the original states in its [limitations](docs/UPSTREAM_README.md#limitations).
- Generated operations are synthetic, even where they surround a measured FORGE interval.

## Data

The scenarios and operations are synthetic material written by the authors of the original. The five compact FORGE targets in `src/rig_telemetry_sim/data/reference_data` are summaries adapted from public Utah FORGE records of the U.S. Department of Energy in the Geothermal Data Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They hold no raw field rows. Attribution, the adaptation statements and the notice of no endorsement are in [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md), which is kept unchanged. The sample file `data/example_telemetry_78b.csv` holds simulated rows of the FORGE 78B-32 operation, generated by this workflow.

## Credits and licence

The simulator is the work of SyntheticFunk, at [github.com/SyntheticFunk/drilling-telemetry-simulator](https://github.com/SyntheticFunk/drilling-telemetry-simulator), with an engineering case study at [vyreonlabs.net](https://vyreonlabs.net/research/drilling-telemetry-simulator/). The code is licensed under the Apache License 2.0 in [LICENSE](LICENSE), and the adapted FORGE data stay under CC BY 4.0. The documentation of the original is in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md), with its changelog in [docs/UPSTREAM_CHANGELOG.md](docs/UPSTREAM_CHANGELOG.md) and its technical guides at the root, among them [ARCHITECTURE.md](ARCHITECTURE.md), [RIG_PROCEDURE_MODELS.md](RIG_PROCEDURE_MODELS.md) and [REFERENCES.md](REFERENCES.md).

## Tests

```bash
python -m pytest -q tests
```

The command runs the tests of the original, the PERD checks and the tests of the workflow. The release tier of the original, `python -m pytest -q -m release`, takes about two and a half minutes on one core.
