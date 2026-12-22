"""Lightweight drift gates for public documentation."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rig_telemetry_sim import (  # noqa: E402
    OUTPUT_SCHEMA_VERSION,
    SCENARIO_SCHEMA_VERSION,
    bundled_example_names,
    run_scenario,
    scenario_from_mapping,
)
from rig_telemetry_sim.export import _FIELD_SURVEY_COLUMNS  # noqa: E402
from rig_telemetry_sim.resources import bundled_data_path  # noqa: E402
from rig_telemetry_sim.scenario import load_scenario  # noqa: E402


# The PERD rework moved the README and the changelog of the original to docs/
# and put the README and the changelog of the workflow at the root.
UPSTREAM_README = "docs/UPSTREAM_README.md"
PUBLIC_DOCUMENTS = (
    "README.md",
    UPSTREAM_README,
    "docs/UPSTREAM_CHANGELOG.md",
    "ARCHITECTURE.md",
    "SCENARIO_FORMAT.md",
    "DIRECTIONAL_MWD_MODELS.md",
    "RIG_PROCEDURE_MODELS.md",
    "REFERENCES.md",
    "THIRD_PARTY_DATA.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "benchmarks/README.md",
)
FORBIDDEN_PUBLIC_TEXT = (
    "/home/",
    "diggz",
    "human_review",
    "human_inspection",
    "atomic loop",
    "operationalscheduler",
    "scheduler.py",
    "capture_notebook_reference",
)
LINK = re.compile(r"\[[^]]+\]\(([^)]+)\)")


def _slug(heading: str) -> str:
    value = heading.strip().lower()
    value = re.sub(r"[^a-z0-9 _-]", "", value)
    return re.sub(r"[ _]+", "-", value)


def _complete_example(document: str, heading: str) -> dict[str, object]:
    pattern = re.compile(
        rf"^## {re.escape(heading)}\s.*?^```json\s*\n(.*?)^```",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(document)
    if match is None:
        raise AssertionError(f"missing complete documented example: {heading}")
    return json.loads(match.group(1))


class PublicDocumentationTests(unittest.TestCase):
    def test_public_relative_markdown_links_resolve_with_anchors(self) -> None:
        for relative in PUBLIC_DOCUMENTS:
            source = ROOT / relative
            text = source.read_text(encoding="utf-8")
            for target in LINK.findall(text):
                if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target):
                    continue
                file_part, _, anchor = target.partition("#")
                destination = (
                    source.resolve()
                    if not file_part
                    else (source.parent / file_part).resolve()
                )
                with self.subTest(source=relative, target=target):
                    self.assertTrue(destination.is_relative_to(ROOT.resolve()))
                    self.assertTrue(destination.is_file())
                    if anchor:
                        headings = {
                            _slug(match.group(1))
                            for match in re.finditer(
                                r"^#{1,6}\s+(.+?)\s*$",
                                destination.read_text(encoding="utf-8"),
                                re.MULTILINE,
                            )
                        }
                        self.assertIn(anchor, headings)

    def test_public_documents_have_no_private_or_local_custody_terms(self) -> None:
        for relative in PUBLIC_DOCUMENTS:
            text = (ROOT / relative).read_text(encoding="utf-8").casefold()
            for forbidden in FORBIDDEN_PUBLIC_TEXT:
                with self.subTest(document=relative, forbidden=forbidden):
                    self.assertNotIn(forbidden.casefold(), text)

    def test_documented_schema_and_output_versions_match_code(self) -> None:
        scenario_doc = (ROOT / "SCENARIO_FORMAT.md").read_text(encoding="utf-8")
        readme = (ROOT / UPSTREAM_README).read_text(encoding="utf-8")
        self.assertEqual(SCENARIO_SCHEMA_VERSION, 2)
        self.assertEqual(OUTPUT_SCHEMA_VERSION, 5)
        self.assertIn('schema version 2', scenario_doc)
        self.assertIn('`"schema_version": 2`', readme)
        self.assertIn('requires `physics_dt_ms: 1000`', scenario_doc)

    def test_complete_documented_scenarios_run_to_terminal(self) -> None:
        document = (ROOT / "SCENARIO_FORMAT.md").read_text(encoding="utf-8")
        for heading, expected_td in (
            ("Complete example A: minimal vertical rotary operation", 35.0),
            ("Complete example B: compact PDM directional operation", 105.0),
        ):
            with self.subTest(heading=heading):
                mapping = _complete_example(document, heading)
                scenario = scenario_from_mapping(mapping)
                result = run_scenario(scenario).run_until_terminal()
                self.assertTrue(result.physical_state.terminal)
                self.assertEqual(result.physical_state.completion_status, "complete")
                self.assertAlmostEqual(result.physical_state.hole_depth_m, expected_td)
                self.assertIsNotNone(result.rig_state)
                self.assertTrue(result.rig_state.terminal)

    def test_readme_quick_start_names_a_bundled_normal_example(self) -> None:
        readme = (ROOT / UPSTREAM_README).read_text(encoding="utf-8")
        name = "precision_st1200_rig_first_example.json"
        self.assertIn(name, bundled_example_names())
        self.assertIn(f"examples run {name}", readme)
        self.assertIn('python -m pytest -q -m "not release"', readme)
        self.assertIn("python -m pytest -q -m release", readme)

    def test_canonical_directional_example_is_public_and_documented(self) -> None:
        name = "build_and_hold_motor_full_operation.json"
        self.assertIn(name, bundled_example_names())
        scenario = load_scenario(bundled_data_path(f"examples/{name}"))
        self.assertFalse(scenario.is_prepositioned_fixture)
        self.assertTrue(scenario.directional_enabled)
        self.assertEqual(scenario.directional_drive, "pdm")
        self.assertTrue(scenario.pdm_enabled)
        for relative in (
            UPSTREAM_README,
            "SCENARIO_FORMAT.md",
            "DIRECTIONAL_MWD_MODELS.md",
            "RIG_PROCEDURE_MODELS.md",
        ):
            with self.subTest(document=relative):
                self.assertIn(name, (ROOT / relative).read_text(encoding="utf-8"))

    def test_documented_survey_schema_tracks_the_exporter(self) -> None:
        scenario_doc = (ROOT / "SCENARIO_FORMAT.md").read_text(encoding="utf-8")
        readme = (ROOT / UPSTREAM_README).read_text(encoding="utf-8")
        for column in _FIELD_SURVEY_COLUMNS:
            with self.subTest(column=column):
                self.assertIn(column, scenario_doc)
        self.assertIn("header and has zero data rows", readme)
        self.assertIn("no sentinel survey is fabricated", scenario_doc)


if __name__ == "__main__":
    unittest.main()
