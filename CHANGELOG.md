# Changelog

## 0.2.0

- The page takes the user's data from PERD's file manager with **Telemetry**, as JSON lists of records, in place of a CSV upload. `tools/to_json.py` makes such a file from CSV.
- `compare_telemetry` reads the records of the file as its input stream. Its parameters and answers are unchanged.
- The workflow is built with perd-worker 0.10, so its worker and its page have read-only files, `/tmp` in memory and 50 MiB of scratch disk each.

## 0.1.0

- First release of the drilling telemetry test bed as a PERD workflow, built on the Drilling Telemetry Simulator 0.1.0a1 of SyntheticFunk at commit 1f28fec, with the simulator package unchanged.
- Operations `list_examples`, `example_scenario`, `simulate`, `generate_dataset`, `surface_telemetry_csv`, `check_reference`, `compare_telemetry` and `step_rig`.
- A FORGE reference check with a cross-well benchmark and the spread ratio of the channels, labelled as in-sample calibration closure.
- An error with advice for the seeds that stop the original simulator on an internal geometry check.
- The README and changelog of the original moved to `docs/`, with their links adjusted, and the documentation test of the original reads them there.
