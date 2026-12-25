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
    js_tests = list((REPO / "tests").rglob("*.test.js"))
    assert js_tests, "no JavaScript test files exist"


def test_npm_test_actually_runs_and_passes() -> None:
    """Run it for real, and check it ran *everything*.

    Two things can go wrong independently. The script can fail, which is loud.
    Or it can pass having discovered nothing, which is silent and looks exactly
    like a green suite — the same false-green shape the CI skip-guard exists to
    prevent. So assert the count, not just the exit code.

    (This caught a real bug: the script used to pass a glob, which the local
    Node expanded and CI's older Node did not, so CI ran zero JS tests.)
    """
    shutil = pytest.importorskip("shutil")
    if shutil.which("npm") is None:
        pytest.skip("npm not installed")

    completed = subprocess.run(
        ["npm", "test"], cwd=REPO, capture_output=True, text=True, timeout=300
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    match = re.search(r"^# pass (\d+)$", completed.stdout, re.M)
    assert match, f"could not parse a pass count from:\n{completed.stdout}"
    passed = int(match.group(1))

    n_files = len(list((REPO / "tests").rglob("*.test.js")))
    assert passed >= n_files, (
        f"npm test reported {passed} passing tests across {n_files} test "
        "file(s) — discovery is probably missing files"
    )


def test_pypi_metadata_links_back_to_the_repository() -> None:
    """A package page with no link to its source is a dead end.

    Pinned against package.json's `repository.url` so the two registries
    cannot drift to different homes for the same project.
    """
    tomllib = pytest.importorskip("tomllib" if sys.version_info >= (3, 11) else "tomli")
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))

    urls = config["project"].get("urls", {})
    assert urls, "pyproject declares no [project.urls]; the PyPI page would have no links"

    repo_url = urls.get("Repository") or urls.get("Homepage")
    assert repo_url, f"no Repository or Homepage URL among {sorted(urls)}"

    npm_repo = _package_json()["repository"]["url"]
    # npm spells it `git+https://...git`; strip to compare the same thing.
    normalised = npm_repo.removeprefix("git+").removesuffix(".git")
    assert repo_url.rstrip("/") == normalised, (
        f"pyproject points at {repo_url} but package.json points at {normalised}"
    )
