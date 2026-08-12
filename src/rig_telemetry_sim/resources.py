"""Access to JSON artifacts shipped with the installed simulator package."""

from __future__ import annotations

from importlib import resources
try:
    from importlib.resources.abc import Traversable
except ImportError:  # Python 3.10 compatibility location.
    from importlib.abc import Traversable
from pathlib import PurePosixPath


def bundled_data_path(relative_path: str) -> Traversable:
    """Return one validated package-data resource without using checkout paths.

    The returned ``Traversable`` works for normal wheel installs and other
    importlib resource loaders.  Callers should consume it through
    ``read_text`` rather than assuming a repository filesystem location.
    """

    candidate_path = PurePosixPath(relative_path)
    if candidate_path.is_absolute() or ".." in candidate_path.parts:
        raise ValueError("Bundled data path must be a relative child path")
    candidate = resources.files("rig_telemetry_sim").joinpath("data")
    for part in candidate_path.parts:
        candidate = candidate.joinpath(part)
    if not candidate.is_file():
        raise FileNotFoundError(f"Bundled data resource not found: {relative_path}")
    return candidate


def bundled_data_directory(relative_path: str) -> Traversable:
    """Return a validated package-data directory for discovery commands."""

    candidate_path = PurePosixPath(relative_path)
    if candidate_path.is_absolute() or ".." in candidate_path.parts:
        raise ValueError("Bundled data path must be a relative child path")
    candidate = resources.files("rig_telemetry_sim").joinpath("data")
    for part in candidate_path.parts:
        candidate = candidate.joinpath(part)
    if not candidate.is_dir():
        raise FileNotFoundError(f"Bundled data directory not found: {relative_path}")
    return candidate
