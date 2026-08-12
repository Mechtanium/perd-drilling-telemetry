#!/usr/bin/env python3
"""Fail closed when wheel/sdist members exceed the reviewed public contract."""

from __future__ import annotations

import argparse
import base64
import csv
from email.parser import Parser
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
import zipfile


ROOT_FILES = {
    "ARCHITECTURE.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "DIRECTIONAL_MWD_MODELS.md",
    "LICENSE",
    "MANIFEST.in",
    "PKG-INFO",
    "README.md",
    "REFERENCES.md",
    "RIG_PROCEDURE_MODELS.md",
    "SCENARIO_FORMAT.md",
    "THIRD_PARTY_DATA.md",
    "pyproject.toml",
    "setup.cfg",
}
PACKAGE_MODULES = {
    "__init__.py",
    "_validation.py",
    "calibration.py",
    "cli.py",
    "config.py",
    "dynamics.py",
    "export.py",
    "field_reference.py",
    "models.py",
    "mwd.py",
    "planning.py",
    "plant.py",
    "reference_configs.py",
    "reference_runner.py",
    "reference_strip.py",
    "resources.py",
    "rig.py",
    "scenario.py",
    "sensors.py",
    "simulation.py",
    "telemetry.py",
    "telemetry_transport.py",
    "trajectory.py",
    "units.py",
    "witsml1411.py",
}
PHYSICS_MODULES = {
    "__init__.py",
    "drilling.py",
    "drivetrain.py",
    "hoisting.py",
    "hydraulics.py",
    "pdm.py",
    "rotary.py",
    "steering.py",
    "torque_drag.py",
}
CALIBRATION_JSON = {
    "forge_16a_build_hold_v1.json",
    "forge_16b_directional_v2.json",
    "forge_56_32_vertical_v1.json",
    "forge_58_32_vertical_v1.json",
    "forge_78b_32_motor_vertical_v1.json",
}
EXAMPLE_JSON = {
    "build_and_hold_motor_full_operation.json",
    "build_and_hold_reference.json",
    "calibration_strip_fast_reference.json",
    "calibration_strip_full_operation.json",
    "forge_16a_build_hold_reference.json",
    "forge_16b_directional_reference.json",
    "forge_56_32_full_operation_reference.json",
    "forge_56_32_vertical_reference.json",
    "forge_58_32_vertical_reference.json",
    "forge_78b_32_full_operation_reference.json",
    "forge_78b_32_motor_vertical_reference.json",
    "horizontal_lateral_reference.json",
    "mud_pulse_qpsk_reference.json",
    "precision_st1200_rig_first_example.json",
    "sliding_motor_directional_reference.json",
    "substantial_trip_100m_drilling_example.json",
    "substantial_trip_rig_first_example.json",
    "vertical_reference.json",
}
REFERENCE_JSON = {
    "reference_manifest.json",
    "forge_16a_build_hold_targets.json",
    "forge_16b_directional_targets.json",
    "forge_56_32_vertical_targets.json",
    "forge_58_32_vertical_targets.json",
    "forge_78b_32_motor_vertical_targets.json",
}
TEST_FILES = {
    "test_benchmark_smoke.py",
    "test_cadence_resolution.py",
    "test_cli.py",
    "test_clock.py",
    "test_differential_reference.py",
    "test_documentation.py",
    "test_directional_integration.py",
    "test_distribution_artifacts.py",
    "test_drilling.py",
    "test_drivetrain.py",
    "test_field_reference.py",
    "test_hoisting.py",
    "test_hostile_input_guards.py",
    "test_hostile_remediation_contracts.py",
    "test_hostile_remediation_physics.py",
    "test_hydraulics.py",
    "test_machinery_dynamics.py",
    "test_mwd_transport.py",
    "test_pdm.py",
    "test_plant_foundation.py",
    "test_public_api.py",
    "test_reference_strip.py",
    "test_rig_first.py",
    "test_rotary.py",
    "test_scenario_export.py",
    "test_sensors.py",
    "test_simulation_foundation.py",
    "test_steering.py",
    "test_torque_drag.py",
    "test_trajectory.py",
    "test_units.py",
}
BENCHMARK_FILES = {
    "README.md",
    "benchmark_directional_mwd.py",
    "benchmark_physics.py",
}
TOOL_FILES = {
    "benchmark_field_references.py",
    "build_forge_reference_targets.py",
    "calibrate_from_strip_example.py",
    "forge_16a_reference_report.py",
    "smoke_installed_artifact.py",
    "validate_distribution_artifacts.py",
    "validate_field_references.py",
}
EGG_INFO_FILES = {
    "PKG-INFO",
    "SOURCES.txt",
    "dependency_links.txt",
    "entry_points.txt",
    "requires.txt",
    "top_level.txt",
}
DIST_INFO_FILES = {
    "METADATA",
    "RECORD",
    "WHEEL",
    "entry_points.txt",
    "licenses/LICENSE",
    "licenses/THIRD_PARTY_DATA.md",
    "top_level.txt",
}
SDIST_ROOT_PATTERN = re.compile(
    r"rig_telemetry_sim-(?P<version>[0-9][A-Za-z0-9.+-]*)\Z"
)
DIST_INFO_PATTERN = re.compile(
    r"rig_telemetry_sim-(?P<version>[0-9][A-Za-z0-9.+-]*)\.dist-info\Z"
)
WHEEL_FILENAME_PATTERN = re.compile(
    r"rig_telemetry_sim-(?P<version>[0-9][A-Za-z0-9.+-]*)-py3-none-any\.whl\Z"
)
SDIST_FILENAME_PATTERN = re.compile(
    r"rig_telemetry_sim-(?P<version>[0-9][A-Za-z0-9.+-]*)\.tar\.gz\Z"
)
MARKDOWN_LINK_PATTERN = re.compile(r"\]\(([^)#?]+\.md)(?:#[^)]*)?\)")
MARKDOWN_REFERENCE_PATTERN = re.compile(
    r"^\s*\[[^]]+\]:\s*<?([^\s>]+\.md(?:#[^\s>]*)?)>?",
    re.MULTILINE | re.IGNORECASE,
)
MARKDOWN_HTML_PATTERN = re.compile(
    r"<a\s+[^>]*href=[\"']([^\"']+\.md(?:#[^\"']*)?)[\"']",
    re.IGNORECASE,
)
FORBIDDEN_PUBLIC_TEXT = {
    "atomic loop",
    "operationalscheduler",
    "human_review/",
    "scheduler.py",
    "capture_notebook_reference",
    "verified notebook reference",
}
EXPECTED_PROJECT_NAME = "rig-telemetry-sim"
EXPECTED_VERSION = "0.1.0a1"
EXPECTED_SUMMARY = "Deterministic, physics-based drilling telemetry simulator"
EXPECTED_REQUIRES_PYTHON = ">=3.10"
EXPECTED_DEPENDENCIES = (
    "numpy>=2.1,<2.2",
    "pandas>=2.2,<2.3",
    "pyarrow>=17,<20",
)
EXPECTED_METADATA_REQUIRES_DIST = (
    "numpy<2.2,>=2.1",
    "pandas<2.3,>=2.2",
    "pyarrow<20,>=17",
    'pytest<10,>=8; extra == "test"',
    'tomli<3,>=2; python_version < "3.11" and extra == "test"',
)
EXPECTED_ENTRY_POINTS = b"[console_scripts]\nrig-telemetry-sim = rig_telemetry_sim.cli:main\n"
EXPECTED_TOP_LEVEL = b"rig_telemetry_sim\n"
EXPECTED_SETUP_CFG = b"[egg_info]\ntag_build = \ntag_date = 0\n\n"
EXPECTED_PACKAGE_DATA = (
    "data/calibration/*.json",
    "data/examples/*.json",
    "data/reference_data/reference_manifest.json",
    "data/reference_data/forge_16a_build_hold_targets.json",
    "data/reference_data/forge_16b_directional_targets.json",
    "data/reference_data/forge_56_32_vertical_targets.json",
    "data/reference_data/forge_58_32_vertical_targets.json",
    "data/reference_data/forge_78b_32_motor_vertical_targets.json",
)


def _package_files(prefix: str = "rig_telemetry_sim") -> set[str]:
    files = {f"{prefix}/{name}" for name in PACKAGE_MODULES}
    files.update(f"{prefix}/physics/{name}" for name in PHYSICS_MODULES)
    files.update(f"{prefix}/data/calibration/{name}" for name in CALIBRATION_JSON)
    files.update(f"{prefix}/data/examples/{name}" for name in EXAMPLE_JSON)
    files.update(f"{prefix}/data/reference_data/{name}" for name in REFERENCE_JSON)
    return files


def _sdist_files() -> set[str]:
    files = set(ROOT_FILES)
    files.update(_package_files("src/rig_telemetry_sim"))
    files.update(f"tests/{name}" for name in TEST_FILES)
    files.update(f"benchmarks/{name}" for name in BENCHMARK_FILES)
    files.update(f"tools/{name}" for name in TOOL_FILES)
    files.update(f"src/rig_telemetry_sim.egg-info/{name}" for name in EGG_INFO_FILES)
    return files


def _canonical_member_name(name: str, *, directory: bool) -> PurePosixPath:
    candidate = name[:-1] if directory and name.endswith("/") else name
    if not candidate or "\\" in candidate or candidate.startswith("/") or "//" in candidate:
        raise AssertionError(f"noncanonical archive member path: {name!r}")
    path = PurePosixPath(candidate)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise AssertionError(f"unsafe archive member path: {name!r}")
    if str(path) != candidate:
        raise AssertionError(f"noncanonical archive member path: {name!r}")
    return path


def _reject_duplicate_names(names: list[str]) -> None:
    if len(names) != len(set(names)):
        raise AssertionError("archive contains duplicate member names")
    folded = [name.casefold() for name in names]
    if len(folded) != len(set(folded)):
        raise AssertionError("archive contains case-colliding member names")


def _expected_directories(files: set[str]) -> set[str]:
    directories: set[str] = set()
    for name in files:
        path = PurePosixPath(name)
        for parent in path.parents:
            if str(parent) != ".":
                directories.add(str(parent))
    return directories


def _validate_public_documents(documents: dict[str, str], available: set[str]) -> None:
    for name, text in documents.items():
        lowered = text.casefold()
        leaked = sorted(term for term in FORBIDDEN_PUBLIC_TEXT if term in lowered)
        if leaked:
            raise AssertionError(f"retired/private text in public document {name}: {leaked}")
        targets = (
            MARKDOWN_LINK_PATTERN.findall(text)
            + MARKDOWN_REFERENCE_PATTERN.findall(text)
            + MARKDOWN_HTML_PATTERN.findall(text)
        )
        for target in targets:
            target = target.split("#", 1)[0]
            if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target):
                continue
            source = PurePosixPath(name)
            path = _canonical_member_name(
                str(source.parent / target)
                if str(source.parent) != "."
                else target,
                directory=False,
            )
            if str(path) not in available:
                raise AssertionError(
                    f"{name} links to absent/unreviewed document: {target}"
                )


def _metadata_identity(text: str, *, source: str) -> tuple[str, str]:
    metadata = Parser().parsestr(text)
    name = metadata.get("Name")
    version = metadata.get("Version")
    if name != EXPECTED_PROJECT_NAME or not version:
        raise AssertionError(f"invalid distribution identity in {source}: {(name, version)}")
    return name, version


def _validate_metadata_contract(text: str, *, source: str) -> None:
    metadata = Parser().parsestr(text)
    expected_single = {
        "Name": EXPECTED_PROJECT_NAME,
        "Version": EXPECTED_VERSION,
        "Summary": EXPECTED_SUMMARY,
        "License-Expression": "Apache-2.0",
        "Requires-Python": EXPECTED_REQUIRES_PYTHON,
        "Description-Content-Type": "text/markdown",
    }
    for key, expected in expected_single.items():
        if metadata.get(key) != expected:
            raise AssertionError(
                f"unexpected {key} in {source}: {metadata.get(key)!r} != {expected!r}"
            )
    if tuple(metadata.get_all("License-File", ())) != ("LICENSE", "THIRD_PARTY_DATA.md"):
        raise AssertionError(f"unexpected license-file metadata in {source}")
    if tuple(metadata.get_all("Requires-Dist", ())) != EXPECTED_METADATA_REQUIRES_DIST:
        raise AssertionError(f"unexpected dependency metadata in {source}")
    if tuple(metadata.get_all("Provides-Extra", ())) != ("test",):
        raise AssertionError(f"unexpected optional dependency metadata in {source}")


def _validate_pyproject_contract(data: bytes) -> None:
    document = tomllib.loads(data.decode("utf-8"))
    if document.get("build-system") != {
        "requires": ["setuptools>=77"],
        "build-backend": "setuptools.build_meta",
    }:
        raise AssertionError("unexpected build-system contract")
    project = document["project"]
    expected_single = {
        "name": EXPECTED_PROJECT_NAME,
        "version": EXPECTED_VERSION,
        "description": EXPECTED_SUMMARY,
        "readme": "README.md",
        "license": "Apache-2.0",
        "requires-python": EXPECTED_REQUIRES_PYTHON,
    }
    for key, expected in expected_single.items():
        if project.get(key) != expected:
            raise AssertionError(
                f"unexpected project.{key}: {project.get(key)!r} != {expected!r}"
            )
    if tuple(project.get("license-files", ())) != ("LICENSE", "THIRD_PARTY_DATA.md"):
        raise AssertionError("unexpected project license-files")
    if tuple(project.get("dependencies", ())) != EXPECTED_DEPENDENCIES:
        raise AssertionError("unexpected project dependencies")
    if project.get("optional-dependencies") != {
        "test": [
            "pytest>=8,<10",
            "tomli>=2,<3; python_version < '3.11'",
        ]
    }:
        raise AssertionError("unexpected project optional dependencies")
    if project.get("scripts") != {
        "rig-telemetry-sim": "rig_telemetry_sim.cli:main"
    }:
        raise AssertionError("unexpected project scripts")
    setuptools = document.get("tool", {}).get("setuptools", {})
    if setuptools.get("packages", {}).get("find") != {"where": ["src"]}:
        raise AssertionError("unexpected setuptools package discovery")
    if setuptools.get("package-data") != {
        "rig_telemetry_sim": list(EXPECTED_PACKAGE_DATA)
    }:
        raise AssertionError("unexpected setuptools package-data contract")


def _validate_wheel_contract(data: bytes) -> None:
    wheel = Parser().parsestr(data.decode("utf-8"))
    if wheel.get("Wheel-Version") != "1.0":
        raise AssertionError("unexpected wheel metadata version")
    if wheel.get("Root-Is-Purelib") != "true":
        raise AssertionError("wheel must be purelib")
    if tuple(wheel.get_all("Tag", ())) != ("py3-none-any",):
        raise AssertionError("unexpected wheel compatibility tag")
    if not wheel.get("Generator"):
        raise AssertionError("wheel generator is missing")


def _verify_wheel_record(contents: dict[str, bytes], record_name: str) -> None:
    try:
        rows = tuple(csv.reader(io.StringIO(contents[record_name].decode("utf-8"))))
    except (KeyError, UnicodeDecodeError, csv.Error) as exc:
        raise AssertionError("wheel RECORD is missing or malformed") from exc
    if any(len(row) != 3 for row in rows):
        raise AssertionError("wheel RECORD row does not have three fields")
    paths = [row[0] for row in rows]
    _reject_duplicate_names(paths)
    if set(paths) != set(contents):
        raise AssertionError(
            "wheel RECORD membership mismatch; "
            f"missing={sorted(set(contents) - set(paths))}, "
            f"unexpected={sorted(set(paths) - set(contents))}"
        )
    for path, declared_hash, declared_size in rows:
        data = contents[path]
        if path == record_name:
            if declared_hash or declared_size:
                raise AssertionError("wheel RECORD must leave its own hash and size empty")
            continue
        expected_hash = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        if declared_hash != f"sha256={expected_hash}" or declared_size != str(len(data)):
            raise AssertionError(f"wheel RECORD integrity mismatch: {path}")


def _validate_wheel(wheel: Path) -> tuple[str, dict[str, bytes], str]:
    with zipfile.ZipFile(wheel) as archive:
        infos = archive.infolist()
        names = [info.filename.rstrip("/") for info in infos]
        _reject_duplicate_names(names)
        dist_roots = {
            _canonical_member_name(info.filename, directory=info.is_dir()).parts[0]
            for info in infos
            if _canonical_member_name(info.filename, directory=info.is_dir()).parts[0]
            != "rig_telemetry_sim"
        }
        if len(dist_roots) != 1 or not DIST_INFO_PATTERN.fullmatch(next(iter(dist_roots), "")):
            raise AssertionError(f"wheel has unexpected distribution roots: {sorted(dist_roots)}")
        dist_root = next(iter(dist_roots))
        expected_files = _package_files() | {f"{dist_root}/{name}" for name in DIST_INFO_FILES}
        expected_directories = _expected_directories(expected_files)
        observed_files: set[str] = set()
        observed_directories: set[str] = set()
        for info in infos:
            path = _canonical_member_name(info.filename, directory=info.is_dir())
            name = str(path)
            unix_mode = info.external_attr >> 16
            file_type = stat.S_IFMT(unix_mode)
            if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
                raise AssertionError(f"wheel has unsupported member type: {info.filename}")
            if info.is_dir():
                observed_directories.add(name)
            else:
                observed_files.add(name)
        if observed_files != expected_files:
            raise AssertionError(
                "wheel member contract mismatch; "
                f"missing={sorted(expected_files - observed_files)}, "
                f"unexpected={sorted(observed_files - expected_files)}"
            )
        if not observed_directories.issubset(expected_directories):
            raise AssertionError(
                f"wheel has unexpected directories: {sorted(observed_directories - expected_directories)}"
            )
        metadata = archive.read(f"{dist_root}/METADATA").decode("utf-8")
        # Project metadata embeds README links. Their reviewed destinations are
        # public source-distribution documents, even when the wheel itself
        # retains only metadata and licence files outside the runtime package.
        _validate_public_documents({"METADATA": metadata}, _sdist_files())
        _, metadata_version = _metadata_identity(metadata, source="wheel METADATA")
        _validate_metadata_contract(metadata, source="wheel METADATA")
        contents = {name: archive.read(name) for name in observed_files}
        _verify_wheel_record(contents, f"{dist_root}/RECORD")
        _validate_wheel_contract(contents[f"{dist_root}/WHEEL"])
        if contents[f"{dist_root}/entry_points.txt"] != EXPECTED_ENTRY_POINTS:
            raise AssertionError("unexpected wheel console entry points")
        if contents[f"{dist_root}/top_level.txt"] != EXPECTED_TOP_LEVEL:
            raise AssertionError("unexpected wheel top-level package")
        root_match = DIST_INFO_PATTERN.fullmatch(dist_root)
        assert root_match is not None
        if root_match.group("version") != metadata_version:
            raise AssertionError("wheel dist-info root and METADATA versions differ")
        return metadata_version, contents, dist_root


def _validate_sdist(sdist: Path) -> tuple[str, dict[str, bytes], str]:
    expected_relative_files = _sdist_files()
    expected_relative_directories = _expected_directories(expected_relative_files)
    with tarfile.open(sdist, "r:gz") as archive:
        members = archive.getmembers()
        names = [member.name.rstrip("/") for member in members]
        _reject_duplicate_names(names)
        roots = {
            _canonical_member_name(member.name, directory=member.isdir()).parts[0]
            for member in members
        }
        if len(roots) != 1 or not SDIST_ROOT_PATTERN.fullmatch(next(iter(roots), "")):
            raise AssertionError(f"sdist has unexpected distribution root: {sorted(roots)}")
        root = next(iter(roots))
        observed_files: set[str] = set()
        observed_directories: set[str] = set()
        for member in members:
            path = _canonical_member_name(member.name, directory=member.isdir())
            relative_parts = path.parts[1:]
            relative = PurePosixPath(*relative_parts) if relative_parts else None
            if member.isdir():
                if relative is not None:
                    observed_directories.add(str(relative))
                continue
            if not member.isfile():
                raise AssertionError(f"sdist has unsupported member type: {member.name}")
            if relative is None:
                raise AssertionError("sdist root must be a directory")
            observed_files.add(str(relative))
        if observed_files != expected_relative_files:
            raise AssertionError(
                "sdist member contract mismatch; "
                f"missing={sorted(expected_relative_files - observed_files)}, "
                f"unexpected={sorted(observed_files - expected_relative_files)}"
            )
        if not observed_directories.issubset(expected_relative_directories):
            raise AssertionError(
                "sdist has unexpected directories: "
                f"{sorted(observed_directories - expected_relative_directories)}"
            )
        documents: dict[str, str] = {}
        for name in sorted(
            value for value in observed_files if value.casefold().endswith(".md")
        ):
            member = archive.getmember(f"{root}/{name}")
            extracted = archive.extractfile(member)
            assert extracted is not None
            documents[name] = extracted.read().decode("utf-8")
        _validate_public_documents(documents, observed_files)
        contents: dict[str, bytes] = {}
        for member in members:
            if not member.isfile():
                continue
            extracted = archive.extractfile(member)
            assert extracted is not None
            contents[str(PurePosixPath(*PurePosixPath(member.name).parts[1:]))] = extracted.read()
        _, pkg_info_version = _metadata_identity(
            contents["PKG-INFO"].decode("utf-8"),
            source="sdist PKG-INFO",
        )
        _, egg_info_version = _metadata_identity(
            contents["src/rig_telemetry_sim.egg-info/PKG-INFO"].decode("utf-8"),
            source="sdist egg-info PKG-INFO",
        )
        _validate_metadata_contract(
            contents["PKG-INFO"].decode("utf-8"),
            source="sdist PKG-INFO",
        )
        _validate_metadata_contract(
            contents["src/rig_telemetry_sim.egg-info/PKG-INFO"].decode("utf-8"),
            source="sdist egg-info PKG-INFO",
        )
        _validate_pyproject_contract(contents["pyproject.toml"])
        if contents["setup.cfg"] != EXPECTED_SETUP_CFG:
            raise AssertionError("unexpected generated setup.cfg contract")
        project_version = EXPECTED_VERSION
        if contents["src/rig_telemetry_sim.egg-info/entry_points.txt"] != EXPECTED_ENTRY_POINTS:
            raise AssertionError("unexpected sdist console entry points")
        if contents["src/rig_telemetry_sim.egg-info/top_level.txt"] != EXPECTED_TOP_LEVEL:
            raise AssertionError("unexpected sdist top-level package")
        root_match = SDIST_ROOT_PATTERN.fullmatch(root)
        assert root_match is not None
        versions = {
            root_match.group("version"),
            pkg_info_version,
            egg_info_version,
            project_version,
        }
        if len(versions) != 1:
            raise AssertionError(f"sdist version identities differ: {sorted(versions)}")
        return project_version, contents, root


def validate(wheel: Path, sdist: Path) -> None:
    wheel_filename = WHEEL_FILENAME_PATTERN.fullmatch(wheel.name)
    sdist_filename = SDIST_FILENAME_PATTERN.fullmatch(sdist.name)
    if wheel_filename is None:
        raise AssertionError(f"noncanonical wheel filename: {wheel.name}")
    if sdist_filename is None:
        raise AssertionError(f"noncanonical sdist filename: {sdist.name}")
    wheel_version, wheel_contents, wheel_dist_root = _validate_wheel(wheel)
    sdist_version, sdist_contents, _ = _validate_sdist(sdist)
    versions = {
        wheel_filename.group("version"),
        sdist_filename.group("version"),
        wheel_version,
        sdist_version,
    }
    if len(versions) != 1:
        raise AssertionError(f"wheel/sdist version identities differ: {sorted(versions)}")
    for wheel_name in _package_files():
        sdist_name = f"src/{wheel_name}"
        if wheel_contents[wheel_name] != sdist_contents[sdist_name]:
            raise AssertionError(f"wheel/sdist package content differs: {wheel_name}")
    for notice in ("LICENSE", "THIRD_PARTY_DATA.md"):
        wheel_name = f"{wheel_dist_root}/licenses/{notice}"
        if wheel_contents[wheel_name] != sdist_contents[notice]:
            raise AssertionError(f"wheel/sdist license content differs: {notice}")
    metadata_name = f"{wheel_dist_root}/METADATA"
    if wheel_contents[metadata_name] != sdist_contents["PKG-INFO"]:
        raise AssertionError("wheel METADATA and sdist PKG-INFO differ")
    if sdist_contents["PKG-INFO"] != sdist_contents[
        "src/rig_telemetry_sim.egg-info/PKG-INFO"
    ]:
        raise AssertionError("sdist PKG-INFO copies differ")
    if wheel_contents[f"{wheel_dist_root}/entry_points.txt"] != sdist_contents[
        "src/rig_telemetry_sim.egg-info/entry_points.txt"
    ]:
        raise AssertionError("wheel/sdist entry points differ")
    if wheel_contents[f"{wheel_dist_root}/top_level.txt"] != sdist_contents[
        "src/rig_telemetry_sim.egg-info/top_level.txt"
    ]:
        raise AssertionError("wheel/sdist top-level package differs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    parser.add_argument("sdist", type=Path)
    args = parser.parse_args()
    validate(args.wheel, args.sdist)
    print("distribution artifact contract: PASS")


if __name__ == "__main__":
    main()
