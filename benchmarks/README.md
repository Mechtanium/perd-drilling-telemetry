# Benchmarks

These scripts characterize one machine and revision. They are development
tools, not operational forecasts, physics qualification, or substitutes for
the release tests.

Run from a source checkout root:

```bash
python benchmarks/benchmark_physics.py --case short
python benchmarks/benchmark_physics.py --case daily --profile
python benchmarks/benchmark_physics.py --case short --duration-s 60 --operational
python benchmarks/benchmark_physics.py --case short --formation-intervals 1000
python benchmarks/benchmark_physics.py --case short --string-components 1000
python benchmarks/benchmark_physics.py --case short --trace-allocations
python benchmarks/benchmark_directional_mwd.py
python tools/benchmark_field_references.py --output benchmark-results.json
```

Use `python benchmarks/benchmark_physics.py --help` for the current case list
and options.

## Fixed-depth physics harness

`benchmark_physics.py` emits JSON records. Its main workload is a steady,
on-bottom `MOTOR_ROTATE` plant step with the pump, axial solve, surface rotary
drive, PDM, bit-rock response, formation lookup, and optional observation. The
target depth equals current hole depth so long kernel measurements do not
accumulate fictitious pipe, events, or unbounded telemetry histories.

`--profile` adds `cProfile`; `--trace-allocations` adds `tracemalloc`. Both
instrument and slow the run and must be compared only with like-for-like
measurements. RSS fields are host/process measurements. `--duration-s` provides
a bounded chunk of the chosen steady workload.

`--operational` adds a small procedure-to-terminal case with pickup/trip,
drilling, connection/survey, machinery transitions, trip-out, event history,
and observations. It is not a complete field-reference benchmark.

## Directional/MWD microbenchmark

`benchmark_directional_mwd.py` measures four separable operations:

- minimum-curvature trajectory construction;
- segmented soft-string torque-and-drag calculation;
- EM framing/waveform/decode;
- mud-pulse QPSK framing/waveform/decode.

It executes immediately and prints one JSON record; it has no command-line
options. It does not simulate a full rig lifecycle.

## Field-reference throughput

`tools/benchmark_field_references.py` runs installed generative reference
scenarios and writes deterministic throughput records. It does not open raw
field downloads. Use `--reference ID` repeatedly to select cases.

## Current representative measurements

On one WSL2 development host with Python 3.12 and the current one-second
physics cadence, single uninstrumented runs after the T&D geometry-cache work
measured:

| Workload | Physics steps | Approx. steps/s |
| --- | ---: | ---: |
| Substantial 100 m rotary full operation | 10,748 | 1,821 |
| FORGE 56 full operation | 82,672 | 2,202 |
| FORGE 78B motor full operation | 6,561 | 2,177 |
| Compact 65° / 600 m full operation | 5,277 | 2,074 |
| FORGE 16A prepositioned bounded prefix | 5,000 | 899 |
| FORGE 16A normal bounded prefix | 30,000 | 1,486 |

These are representative single measurements, not service-level guarantees.
CPU, interpreter, scenario geometry, history retention, export, profiling, and
background load all matter. The complete normal FORGE 16A operation was not run
to terminal for a reportable benchmark; no terminal throughput is inferred.

The geometry optimization caches immutable/revision-owned path geometry only.
It does not reduce trajectory/path resolution or skip force integration. A
5,000-step deep profile reduced trajectory interpolation calls from about
632,000 to 30,000 while retaining the same 15,028 force integrations and exact
semantic results.

## Comparison discipline

For before/after work, hold scenario, seed, one-second cadence, telemetry
cadence, interpreter, and profiling mode constant. Compare semantic outputs as
well as wall time: pipe tally, events/timestamps, surveys, trajectory, T&D
loads, public EDR, terminal state, and reference summaries. A faster result with
different physical output is not an accepted optimization.
