"""Command-line boundary for generation and installed reference artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .export import export_run_result
from .reference_runner import (
    bundled_example_names,
    bundled_reference_entries,
    run_reference_suite,
)
from .resources import bundled_data_path
from .scenario import load_scenario, run_scenario


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rig-telemetry-sim")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser(
        "generate",
        help="run an external JSON scenario and export field-facing data",
    )
    generate.add_argument("scenario", type=Path, help="JSON scenario file")
    _add_output_arguments(generate)

    examples = commands.add_parser("examples", help="discover and run bundled examples")
    example_commands = examples.add_subparsers(dest="examples_command", required=True)
    example_commands.add_parser("list", help="list bundled JSON examples")
    example_run = example_commands.add_parser("run", help="run one bundled example")
    example_run.add_argument("name", help="example filename shown by examples list")
    _add_output_arguments(example_run)

    references = commands.add_parser(
        "references",
        help="inspect or run installed compact field-reference cases",
    )
    reference_commands = references.add_subparsers(dest="references_command", required=True)
    reference_commands.add_parser("list", help="list bundled reference cases")
    validate = reference_commands.add_parser(
        "validate",
        help=(
            "run reference conformance/calibration closure and write a comparison "
            "report (not independent held-out validation)"
        ),
    )
    validate.add_argument("--reference", action="append", dest="reference_ids")
    validate.add_argument(
        "--quick",
        action="store_true",
        help="run only a bounded smoke prefix and label results incomplete",
    )
    validate.add_argument(
        "--quick-steps",
        type=int,
        default=None,
        help="physics steps per case for --quick (default: 1000)",
    )
    validate.add_argument(
        "--full-operation",
        action="store_true",
        help="deprecated compatibility flag; full surface-to-surface operation is the default",
    )
    validate.add_argument(
        "--fast-prepositioned-fixture",
        action="store_true",
        help="developer-only: run explicitly prepositioned fast calibration/physics fixtures",
    )
    validate.add_argument(
        "--output",
        type=Path,
        default=Path("reference_suite.json"),
        help="derived report path; existing files are replaced deliberately",
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            return _generate(args.scenario, args)
        if args.command == "examples":
            if args.examples_command == "list":
                normal_examples: list[str] = []
                developer_fixtures: list[str] = []
                for name in bundled_example_names():
                    scenario = load_scenario(bundled_data_path(f"examples/{name}"))
                    if scenario.is_prepositioned_fixture:
                        developer_fixtures.append(name)
                    else:
                        normal_examples.append(name)
                print(
                    json.dumps(
                        {
                            "surface_to_surface_operations": normal_examples,
                            "developer_prepositioned_fixtures": developer_fixtures,
                        },
                        indent=2,
                    )
                )
                return 0
            if args.examples_command == "run":
                names = set(bundled_example_names())
                if args.name not in names:
                    raise ValueError(f"Unknown bundled example: {args.name}")
                return _generate(bundled_data_path(f"examples/{args.name}"), args)
        if args.command == "references":
            if args.references_command == "list":
                print(
                    json.dumps(
                        {
                            "references": [
                                {
                                    "reference_id": entry.reference_id,
                                    "well": entry.well,
                                    "archetype": entry.archetype,
                                    "role": entry.role,
                                    "status": entry.status,
                                }
                                for entry in bundled_reference_entries()
                            ]
                        },
                        indent=2,
                    )
                )
                return 0
            if args.references_command == "validate":
                if args.quick_steps is not None and args.quick_steps <= 0:
                    raise ValueError("--quick-steps must be positive")
                if args.quick_steps is not None and not args.quick:
                    raise ValueError("--quick-steps requires --quick")
                if args.full_operation and args.fast_prepositioned_fixture:
                    raise ValueError(
                        "--full-operation and --fast-prepositioned-fixture are mutually exclusive"
                    )
                payload = run_reference_suite(
                    reference_ids=args.reference_ids or (),
                    quick_steps=(args.quick_steps or 1_000) if args.quick else None,
                    execution_mode=(
                        "fast_physics"
                        if args.fast_prepositioned_fixture
                        else "full_operation"
                    ),
                )
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                print(args.output)
                return 0
    except (OSError, ValueError, RuntimeError) as error:
        # Scenario validation, declared optional-dependency failures, and
        # explicit model-limit/safety failures are user-actionable outcomes.
        parser.error(str(error))
    raise AssertionError("argparse returned an unsupported command")


def _add_output_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("rig-telemetry-output"),
        help="new output directory; the command will not mix files into an existing one",
    )
    parser.add_argument("--no-parquet", action="store_true", help="write CSV/JSON only")
    parser.add_argument(
        "--witsml-1411",
        action="store_true",
        help="also write an opt-in static WITSML 1.4.1.1 interchange package",
    )
    parser.add_argument(
        "--allow-prepositioned-fixture",
        action="store_true",
        help=(
            "developer-only: permit a focused downhole calibration/physics fixture; "
            "ordinary generated operations must start at surface"
        ),
    )


def _generate(scenario_path: object, args: argparse.Namespace) -> int:
    scenario = load_scenario(scenario_path)
    result = run_scenario(
        scenario,
        allow_prepositioned_fixture=args.allow_prepositioned_fixture,
    ).run_until_terminal()
    outputs = export_run_result(
        result,
        args.output,
        include_parquet=not args.no_parquet,
        include_witsml1411=args.witsml_1411,
    )
    print(json.dumps({key: str(value) for key, value in outputs.items()}, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
