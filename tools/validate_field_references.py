"""Run the installed compact generative reference suite from a checkout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rig_telemetry_sim.reference_runner import run_reference_suite


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="append", dest="reference_ids")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--quick-steps", type=int, default=1_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/rig-telemetry-reference-reports/reference_suite.json"),
    )
    args = parser.parse_args()
    if args.quick_steps <= 0:
        raise ValueError("--quick-steps must be positive")
    payload = run_reference_suite(
        reference_ids=args.reference_ids or (),
        quick_steps=args.quick_steps if args.quick else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
