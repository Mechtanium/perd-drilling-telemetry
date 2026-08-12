# Contributing

Drilling Telemetry Simulator treats deterministic physical behavior as a
compatibility contract. Prefer small changes with an explicit ownership
invariant and focused regression over broad refactors or output snapshots.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Test tiers

Run the default tier during ordinary development:

```bash
python -m pytest -q -m "not release"
```

Run the release tier before changes that affect physics, lifecycle, reference
cases, packaging, or public output:

```bash
python -m pytest -q -m release
```

Both tiers are required by CI. Also run:

```bash
python -m compileall -q src tests
git diff --check
```

## Build and installed-artifact check

```bash
python -m pip install build
python -m build --outdir dist
python tools/validate_distribution_artifacts.py dist/*.whl dist/*.tar.gz
```

The validator enforces exact reviewed archive membership, metadata/build
contracts, wheel RECORD integrity, wheel/sdist source coherence, public links,
and absence of unreviewed material. The release suite performs outside-checkout
installed smoke tests.

## Physical-change expectations

Preserve the one-second normal physics cadence and compare same-seed behavior.
Changes to path geometry, rig procedure, hydraulics, rotary/axial mechanics,
directional response, MWD, observation, or export should check:

- exact sampled physical tally and stand grouping;
- bit/hole and inventory conservation;
- event sequence/timestamps, surveys, and trajectory;
- T&D loads, WOB, torque, ROP, and capacity/energy envelopes;
- public EDR semantics and terminal state;
- reference/calibration summaries and deterministic replay.

Cache immutable geometry, not dynamic force results. Do not recover benchmark
numbers by coarsening cadence/resolution, prepositioning normal runs, shaping
output, or retuning reference targets.

## Documentation

Update the smallest authoritative document:

- [README.md](README.md) for public workflow and output;
- [SCENARIO_FORMAT.md](SCENARIO_FORMAT.md) for JSON fields;
- [ARCHITECTURE.md](ARCHITECTURE.md) for ownership/state boundaries;
- [DIRECTIONAL_MWD_MODELS.md](DIRECTIONAL_MWD_MODELS.md) for trajectory/T&D/MWD;
- [RIG_PROCEDURE_MODELS.md](RIG_PROCEDURE_MODELS.md) for operation sequence;
- [REFERENCES.md](REFERENCES.md) and [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md)
  for provenance and licensing.

Runnable JSON blocks and relative links are tested. Do not add local paths,
private source material, raw third-party data, generated telemetry, or internal
review reports to public documentation or distribution artifacts.

## Benchmarks

See [benchmarks/README.md](benchmarks/README.md). Report the command, host,
interpreter, scenario, step count, cadence, and whether profiling/export were
enabled. Do not report a censored run as terminal performance.

