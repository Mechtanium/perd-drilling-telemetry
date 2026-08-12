from __future__ import annotations

import importlib.util
import base64
import csv
import hashlib
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import types
import unittest
from unittest import mock
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "distribution_validator",
    ROOT / "tools" / "validate_distribution_artifacts.py",
)
assert SPEC is not None and SPEC.loader is not None
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)


class DistributionArtifactContractTests(unittest.TestCase):
    def _metadata(self, version: str = "0.1.0a1") -> bytes:
        return (
            "Metadata-Version: 2.4\n"
            "Name: rig-telemetry-sim\n"
            f"Version: {version}\n"
            "Summary: Deterministic, physics-based drilling telemetry simulator\n"
            "License-Expression: Apache-2.0\n"
            "Requires-Python: >=3.10\n"
            "Description-Content-Type: text/markdown\n"
            "License-File: LICENSE\n"
            "License-File: THIRD_PARTY_DATA.md\n"
            "Requires-Dist: numpy<2.2,>=2.1\n"
            "Requires-Dist: pandas<2.3,>=2.2\n"
            "Requires-Dist: pyarrow<20,>=17\n"
            "Provides-Extra: test\n"
            'Requires-Dist: pytest<10,>=8; extra == "test"\n'
            'Requires-Dist: tomli<3,>=2; python_version < "3.11" and extra == "test"\n\n'
        ).encode()

    def _wheel(
        self,
        path: Path,
        extras: tuple[str, ...] = (),
        *,
        root_version: str = "0.1.0a1",
        metadata_version: str = "0.1.0a1",
        stale_member: str | None = None,
        package_override: tuple[str, bytes] | None = None,
    ) -> None:
        dist_root = f"rig_telemetry_sim-{root_version}.dist-info"
        names = VALIDATOR._package_files() | {
            f"{dist_root}/{name}" for name in VALIDATOR.DIST_INFO_FILES
        }
        record_name = f"{dist_root}/RECORD"
        contents = {name: b"" for name in names | set(extras)}
        contents[f"{dist_root}/METADATA"] = self._metadata(metadata_version)
        contents[f"{dist_root}/entry_points.txt"] = VALIDATOR.EXPECTED_ENTRY_POINTS
        contents[f"{dist_root}/top_level.txt"] = VALIDATOR.EXPECTED_TOP_LEVEL
        contents[f"{dist_root}/WHEEL"] = (
            "Wheel-Version: 1.0\n"
            "Generator: test fixture\n"
            "Root-Is-Purelib: true\n"
            "Tag: py3-none-any\n\n"
        ).encode()
        if package_override is not None:
            contents[package_override[0]] = package_override[1]
        rows: list[tuple[str, str, str]] = []
        for name, data in sorted(contents.items()):
            if name == record_name:
                continue
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            rows.append((name, f"sha256={digest}", str(len(data))))
        rows.append((record_name, "", ""))
        record = io.StringIO()
        csv.writer(record, lineterminator="\n").writerows(rows)
        contents[record_name] = record.getvalue().encode()
        if stale_member is not None:
            contents[stale_member] = b"tampered after RECORD creation"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in sorted(contents.items()):
                archive.writestr(name, data)

    def _sdist(
        self,
        path: Path,
        *,
        extras: tuple[str, ...] = (),
        symlink: str | None = None,
        root_version: str = "0.1.0a1",
        metadata_version: str = "0.1.0a1",
        readme: str = "",
    ) -> None:
        root = f"rig_telemetry_sim-{root_version}"
        with tarfile.open(path, "w:gz") as archive:
            for relative in sorted(VALIDATOR._sdist_files() | set(extras)):
                data = b""
                if relative in {"PKG-INFO", "src/rig_telemetry_sim.egg-info/PKG-INFO"}:
                    data = self._metadata(metadata_version)
                elif relative == "pyproject.toml":
                    data = (
                        "[build-system]\n"
                        'requires = ["setuptools>=77"]\n'
                        'build-backend = "setuptools.build_meta"\n\n'
                        "[project]\n"
                        'name = "rig-telemetry-sim"\n'
                        f'version = "{metadata_version}"\n'
                        'description = "Deterministic, physics-based drilling telemetry simulator"\n'
                        'readme = "README.md"\n'
                        'license = "Apache-2.0"\n'
                        'license-files = ["LICENSE", "THIRD_PARTY_DATA.md"]\n'
                        'requires-python = ">=3.10"\n'
                        'dependencies = ["numpy>=2.1,<2.2", "pandas>=2.2,<2.3", "pyarrow>=17,<20"]\n\n'
                        "[project.optional-dependencies]\n"
                        'test = ["pytest>=8,<10", '
                        '"tomli>=2,<3; python_version < \'3.11\'"]\n\n'
                        "[project.scripts]\n"
                        'rig-telemetry-sim = "rig_telemetry_sim.cli:main"\n\n'
                        "[tool.setuptools.packages.find]\n"
                        'where = ["src"]\n\n'
                        "[tool.setuptools.package-data]\n"
                        'rig_telemetry_sim = ["data/calibration/*.json", "data/examples/*.json", '
                        '"data/reference_data/reference_manifest.json", '
                        '"data/reference_data/forge_16a_build_hold_targets.json", '
                        '"data/reference_data/forge_16b_directional_targets.json", '
                        '"data/reference_data/forge_56_32_vertical_targets.json", '
                        '"data/reference_data/forge_58_32_vertical_targets.json", '
                        '"data/reference_data/forge_78b_32_motor_vertical_targets.json"]\n'
                    ).encode()
                elif relative == "README.md":
                    data = readme.encode()
                elif relative == "src/rig_telemetry_sim.egg-info/entry_points.txt":
                    data = VALIDATOR.EXPECTED_ENTRY_POINTS
                elif relative == "src/rig_telemetry_sim.egg-info/top_level.txt":
                    data = VALIDATOR.EXPECTED_TOP_LEVEL
                elif relative == "setup.cfg":
                    data = VALIDATOR.EXPECTED_SETUP_CFG
                info = tarfile.TarInfo(f"{root}/{relative}")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            if symlink is not None:
                info = tarfile.TarInfo(f"{root}/{symlink}")
                info.type = tarfile.SYMTYPE
                info.linkname = "../../outside"
                archive.addfile(info)

    def test_exact_reviewed_member_contract_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel)
            self._sdist(sdist)
            VALIDATOR.validate(wheel, sdist)

    def test_validator_supports_python_310_tomli_fallback(self) -> None:
        """Import and execute the validator with the Python 3.10 TOML layout."""

        fallback = types.ModuleType("tomli")
        fallback.loads = VALIDATOR.tomllib.loads
        spec = importlib.util.spec_from_file_location(
            "python310_distribution_validator_probe",
            ROOT / "tools" / "validate_distribution_artifacts.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(
            sys.modules,
            {"tomllib": None, "tomli": fallback},
        ):
            spec.loader.exec_module(module)

        self.assertIs(module.tomllib, fallback)
        module._validate_pyproject_contract((ROOT / "pyproject.toml").read_bytes())

    def test_unreviewed_wheel_payload_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel, ("rig_telemetry_sim/unreviewed_release_payload.txt",))
            self._sdist(sdist)
            with self.assertRaisesRegex(AssertionError, "wheel member contract mismatch"):
                VALIDATOR.validate(wheel, sdist)

    def test_unreviewed_sdist_tool_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel)
            self._sdist(sdist, extras=("tools/unreviewed_release_payload.txt",))
            with self.assertRaisesRegex(AssertionError, "sdist member contract mismatch"):
                VALIDATOR.validate(wheel, sdist)

    def test_wheel_traversal_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel, ("rig_telemetry_sim/../outside_package.txt",))
            self._sdist(sdist)
            with self.assertRaisesRegex(AssertionError, "unsafe archive member path"):
                VALIDATOR.validate(wheel, sdist)

    def test_sdist_symlink_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel)
            self._sdist(sdist, symlink="tools/unchecked_link")
            with self.assertRaisesRegex(AssertionError, "unsupported member type"):
                VALIDATOR.validate(wheel, sdist)

    def test_case_colliding_members_reject(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel, ("rig_telemetry_sim/UNITS.py",))
            self._sdist(sdist)
            with self.assertRaisesRegex(AssertionError, "case-colliding"):
                VALIDATOR.validate(wheel, sdist)

    def test_distribution_root_version_mismatch_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel, root_version="9.9.9")
            self._sdist(sdist)
            with self.assertRaisesRegex(AssertionError, "versions differ"):
                VALIDATOR.validate(wheel, sdist)

    def test_stale_wheel_record_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel, stale_member="rig_telemetry_sim/units.py")
            self._sdist(sdist)
            with self.assertRaisesRegex(AssertionError, "RECORD integrity mismatch"):
                VALIDATOR.validate(wheel, sdist)

    def test_wheel_sdist_content_divergence_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(
                wheel,
                package_override=("rig_telemetry_sim/units.py", b"different but recorded"),
            )
            self._sdist(sdist)
            with self.assertRaisesRegex(AssertionError, "package content differs"):
                VALIDATOR.validate(wheel, sdist)

    def test_missing_reference_style_readme_link_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel)
            self._sdist(sdist, readme="[missing-policy]: MISSING_POLICY.md\n")
            with self.assertRaisesRegex(AssertionError, "absent/unreviewed document"):
                VALIDATOR.validate(wheel, sdist)

    def test_wheel_dependency_metadata_divergence_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel)
            self._sdist(sdist)
            with zipfile.ZipFile(wheel) as source:
                contents = {info.filename: source.read(info.filename) for info in source.infolist()}
            metadata_name = "rig_telemetry_sim-0.1.0a1.dist-info/METADATA"
            contents[metadata_name] = contents[metadata_name].replace(
                b"numpy<2.2,>=2.1",
                b"numpy<9,>=1",
            )
            record_name = "rig_telemetry_sim-0.1.0a1.dist-info/RECORD"
            rows: list[tuple[str, str, str]] = []
            for name, data in sorted(contents.items()):
                if name == record_name:
                    continue
                digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                rows.append((name, f"sha256={digest}", str(len(data))))
            rows.append((record_name, "", ""))
            record = io.StringIO()
            csv.writer(record, lineterminator="\n").writerows(rows)
            contents[record_name] = record.getvalue().encode()
            with zipfile.ZipFile(wheel, "w") as target:
                for name, data in sorted(contents.items()):
                    target.writestr(name, data)
            with self.assertRaisesRegex(AssertionError, "dependency metadata"):
                VALIDATOR.validate(wheel, sdist)

    def test_wheel_entry_point_divergence_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(
                wheel,
                package_override=None,
            )
            self._sdist(sdist)
            with zipfile.ZipFile(wheel) as source:
                contents = {info.filename: source.read(info.filename) for info in source.infolist()}
            entry_name = "rig_telemetry_sim-0.1.0a1.dist-info/entry_points.txt"
            contents[entry_name] = b"[console_scripts]\nwrong = rig_telemetry_sim.cli:main\n"
            record_name = "rig_telemetry_sim-0.1.0a1.dist-info/RECORD"
            rows: list[tuple[str, str, str]] = []
            for name, data in sorted(contents.items()):
                if name == record_name:
                    continue
                digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                rows.append((name, f"sha256={digest}", str(len(data))))
            rows.append((record_name, "", ""))
            record = io.StringIO()
            csv.writer(record, lineterminator="\n").writerows(rows)
            contents[record_name] = record.getvalue().encode()
            with zipfile.ZipFile(wheel, "w") as target:
                for name, data in sorted(contents.items()):
                    target.writestr(name, data)
            with self.assertRaisesRegex(AssertionError, "console entry points"):
                VALIDATOR.validate(wheel, sdist)

    def test_unreviewed_sdist_build_backend_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel)
            self._sdist(sdist)
            self._rewrite_sdist(
                sdist,
                "pyproject.toml",
                lambda data: data.replace(
                    b'setuptools.build_meta',
                    b'unreviewed_backend.build',
                ),
            )
            with self.assertRaisesRegex(AssertionError, "build-system contract"):
                VALIDATOR.validate(wheel, sdist)

    def test_unreviewed_sdist_build_requirement_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel)
            self._sdist(sdist)
            self._rewrite_sdist(
                sdist,
                "pyproject.toml",
                lambda data: data.replace(
                    b'["setuptools>=77"]',
                    b'["setuptools>=77", "unreviewed-build-hook"]',
                ),
            )
            with self.assertRaisesRegex(AssertionError, "build-system contract"):
                VALIDATOR.validate(wheel, sdist)

    def test_unreviewed_package_data_contract_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "rig_telemetry_sim-0.1.0a1-py3-none-any.whl"
            sdist = Path(directory) / "rig_telemetry_sim-0.1.0a1.tar.gz"
            self._wheel(wheel)
            self._sdist(sdist)
            self._rewrite_sdist(
                sdist,
                "pyproject.toml",
                lambda data: data.replace(
                    b'"data/examples/*.json"',
                    b'"data/examples/ONLY_ONE.json"',
                ),
            )
            with self.assertRaisesRegex(AssertionError, "package-data contract"):
                VALIDATOR.validate(wheel, sdist)

    def _rewrite_sdist(self, path: Path, relative: str, rewrite) -> None:
        root = "rig_telemetry_sim-0.1.0a1"
        with tarfile.open(path) as source:
            members = source.getmembers()
            contents = {
                member.name: source.extractfile(member).read()
                for member in members
                if member.isfile()
            }
        target_name = f"{root}/{relative}"
        contents[target_name] = rewrite(contents[target_name])
        with tarfile.open(path, "w:gz") as target:
            for name, data in sorted(contents.items()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                target.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    unittest.main()
