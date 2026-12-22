# Changelog

## 0.1.0

- First release of the drilling telemetry test bed as a PERD workflow, built on the Drilling Telemetry Simulator 0.1.0a1 of SyntheticFunk at commit 1f28fec, with the simulator package unchanged.
- Operations `list_examples`, `example_scenario`, `simulate`, `generate_dataset`, `surface_telemetry_csv`, `check_reference`, `compare_telemetry` and `step_rig`.
- A FORGE reference check with a cross-well benchmark and the spread ratio of the channels, labelled as in-sample calibration closure.
- An error with advice for the seeds that stop the original simulator on an internal geometry check.
- The README and changelog of the original moved to `docs/`, with their links adjusted, and the documentation test of the original reads them there.
