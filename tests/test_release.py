"""Release consistency: the two packages must never disagree about what they are.

This library ships the same contract twice, to two registries. The failure mode
is obvious once stated and very easy to hit: publish ``0.2.0`` to PyPI, forget
``package.json``, and npm serves ``0.1.0`` under the same name and docs. Users
then pin two "matching" versions that implement different behaviour — which is
precisely the drift this library exists to prevent, committed by the library.

So the version is treated as part of the contract and asserted, not trusted.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 only
    tomllib = pytest.importorskip("tomli", reason="tomli needed on Python 3.10")

import holdout_contract

REPO = Path(__file__).resolve().parent.parent
PYPROJECT = REPO / "pyproject.toml"
PACKAGE_JSON = REPO / "package.json"


def _pyproject() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def _package_json() -> dict:
    return json.loads(PACKAGE_JSON.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Versions
# --------------------------------------------------------------------------

def test_all_three_versions_agree() -> None:
    """pyproject.toml, package.json and __version__ must be identical."""
    py = _pyproject()["project"]["version"]
    js = _package_json()["version"]
    runtime = holdout_contract.__version__

    assert py == js == runtime, (
        f"version drift: pyproject={py}, package.json={js}, "
        f"__version__={runtime}. Bump all three together."
    )


def test_version_is_valid_semver() -> None:
    """Both registries need to parse it, so keep to plain semver."""
    version = holdout_contract.__version__
    assert re.fullmatch(r"\d+\.\d+\.\d+([.-][0-9A-Za-z.]+)?", version), version


def test_package_names_agree() -> None:
    assert _pyproject()["project"]["name"] == _package_json()["name"]


# --------------------------------------------------------------------------
# What actually ships
# --------------------------------------------------------------------------

def test_npm_tarball_contains_the_implementation_and_nothing_private() -> None:
    """`npm pack --dry-run --json` tells us exactly what would be published."""
    npm = pytest.importorskip("shutil").which("npm")
    if npm is None:
        pytest.skip("npm not installed")

    completed = subprocess.run(
        [npm, "pack", "--dry-run", "--json"],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    files = {entry["path"] for entry in json.loads(completed.stdout)[0]["files"]}

    assert "js/holdout.js" in files, "the implementation must ship"
    assert "LICENSE" in files
    assert "README.md" in files

    # Nothing that would embarrass us or bloat the tarball.
    leaked = {f for f in files if f.endswith((".py", ".pyc")) or "__pycache__" in f}
    assert not leaked, f"Python artifacts leaked into the npm package: {leaked}"


def test_python_wheel_excludes_tests_and_demos() -> None:
    """Hatchling is configured for src-layout; confirm it behaves."""
    packages = _pyproject()["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert packages == ["src/holdout_contract"], packages


def test_license_is_declared_consistently() -> None:
    py_license = _pyproject()["project"]["license"]
    declared = py_license if isinstance(py_license, str) else py_license.get("text")
    assert declared == _package_json()["license"] == "MIT"


def test_js_entry_point_exists() -> None:
    main = _package_json()["main"]
    assert (REPO / main).is_file(), f"package.json main points at missing {main}"


def test_npm_test_script_points_at_real_tests() -> None:
    """Guards against the script silently pointing at an empty directory.

    An `npm test` that runs zero tests and exits 0 is indistinguishable from a
    passing suite in CI.
    """
    script = _package_json()["scripts"]["test"]
    pattern = script.split()[-1].strip("\"'")
    matches = list(REPO.glob(pattern))
    assert matches, f"npm test pattern {pattern!r} matches no files"
    assert all(m.name.endswith(".test.js") for m in matches), matches


def test_npm_test_actually_runs_and_passes() -> None:
    """Run it for real. A declared test script nobody executes is decoration."""
    shutil = pytest.importorskip("shutil")
    if shutil.which("npm") is None:
        pytest.skip("npm not installed")

    completed = subprocess.run(
        ["npm", "test"], cwd=REPO, capture_output=True, text=True, timeout=300
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    # Guard against a pattern that matches nothing and exits 0 anyway.
    assert re.search(r"^# pass (\d+)$", completed.stdout, re.M), completed.stdout
    passed = int(re.search(r"^# pass (\d+)$", completed.stdout, re.M).group(1))
    assert passed > 0, f"npm test reported {passed} passing tests"
