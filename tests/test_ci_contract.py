"""The README makes claims about CI. CI is a file, so check them.

Two claims in particular are load-bearing and would rot silently:

    "CI runs both runtimes in the same job"
    "...and fails if any parity test skips"

The parity suite compares Python against a `node` subprocess. Split those two
runtimes into separate jobs and every parity test skips for want of `node` --
and the suite reports green, having verified nothing. That is the exact
false-green this repository argues against, so the structure that prevents it
is asserted rather than trusted.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

try:
    import yaml
except ImportError:  # pragma: no cover - exercised only without the dev extra
    yaml = None

# A module-level importorskip would stop these tests being COLLECTED, which
# makes the repo's own test count depend on whether an optional dependency is
# installed -- and the README states that count. Skip at the test level so the
# collected total is the same everywhere.
pytestmark = pytest.mark.skipif(yaml is None, reason="pyyaml not installed (pip install -e '.[dev]')")

REPO = Path(__file__).resolve().parent.parent
CI = REPO / ".github" / "workflows" / "ci.yml"
README = REPO / "README.md"


def _workflow() -> dict:
    # `on:` parses as the boolean True in YAML 1.1, which is why the key is
    # read by value elsewhere. Irrelevant here: only `jobs` is needed.
    return yaml.safe_load(CI.read_text(encoding="utf-8"))


def _steps(job: dict) -> list[dict]:
    return [s for s in job.get("steps", []) if isinstance(s, dict)]


def _run_text(job: dict) -> str:
    return "\n".join(str(s.get("run", "")) for s in _steps(job))


def _matrix_node_versions() -> set[str]:
    """Every Node version the CI matrix actually runs.

    Read from the parsed matrix, not by regex over the raw file. A regex for
    `node-version: "18"` silently misses the list form `node-version: ["22"]`,
    which is how the primary axis is written -- so the first version of this
    test reported a strictly incomplete set and would have passed while
    checking the wrong thing.
    """
    found: set[str] = set()
    for job in _workflow()["jobs"].values():
        matrix = (job.get("strategy") or {}).get("matrix") or {}
        axis = matrix.get("node-version")
        if isinstance(axis, list):
            found.update(str(v) for v in axis)
        elif axis is not None:
            found.add(str(axis))
        for entry in matrix.get("include") or []:
            if isinstance(entry, dict) and "node-version" in entry:
                found.add(str(entry["node-version"]))
    return found


def test_ci_workflow_exists_and_parses() -> None:
    assert CI.exists(), f"{CI} is missing"
    assert _workflow().get("jobs"), "ci.yml declares no jobs"


def test_both_runtimes_run_in_the_same_job() -> None:
    """The README's central CI claim. Without this the parity suite is theatre."""
    jobs = _workflow()["jobs"]

    both = [
        name
        for name, job in jobs.items()
        if re.search(r"\bpytest\b", _run_text(job)) and re.search(r"\bnpm test\b", _run_text(job))
    ]
    assert both, (
        "no single CI job runs both `pytest` and `npm test`. The parity suite "
        "compares Python against a node subprocess; in a job without node, every "
        "parity test skips and the suite passes having checked nothing."
    )


def test_ci_sets_up_both_runtimes_in_that_job() -> None:
    jobs = _workflow()["jobs"]
    for name, job in jobs.items():
        text = _run_text(job)
        if not (re.search(r"\bpytest\b", text) and re.search(r"\bnpm test\b", text)):
            continue
        uses = " ".join(str(s.get("uses", "")) for s in _steps(job))
        assert "setup-python" in uses, f"job {name!r} runs pytest without setup-python"
        assert "setup-node" in uses, f"job {name!r} runs npm test without setup-node"


def test_ci_fails_when_a_parity_test_skips() -> None:
    """The guard that turns a skipped parity test from green into red."""
    jobs = _workflow()["jobs"]
    guarded = [name for name, job in jobs.items() if "skipped" in _run_text(job)]
    assert guarded, (
        "no CI job checks for skipped parity tests. A parity suite that skips "
        "is indistinguishable from one that passes."
    )

    for name in guarded:
        text = _run_text(jobs[name])
        assert "exit 1" in text, f"job {name!r} detects skips but does not fail the build"


def test_ci_runs_the_demos_the_readme_quotes() -> None:
    """The README quotes demo output, so CI has to actually run the demos."""
    jobs = _workflow()["jobs"]
    all_runs = "\n".join(_run_text(job) for job in jobs.values())
    cited = set(re.findall(r"demo/\d+_[a-z_]+\.py", README.read_text(encoding="utf-8")))
    assert cited, "README cites no demos"
    missing = sorted(d for d in cited if d not in all_runs)
    assert not missing, f"README quotes {missing} but CI never runs them"


def test_ci_tests_the_declared_node_floor() -> None:
    """package.json claims a minimum Node version; CI should exercise it."""
    import json

    engines = json.loads((REPO / "package.json").read_text(encoding="utf-8")).get("engines", {})
    declared = engines.get("node")
    if not declared:
        pytest.skip("package.json declares no node engine floor")

    floor = re.search(r"(\d+)", declared)
    assert floor, f"could not parse a version from engines.node = {declared!r}"

    versions = _matrix_node_versions()
    assert versions, "could not find any node-version in the CI matrix"
    assert str(floor.group(1)) in versions, (
        f"package.json claims node >={floor.group(1)} but CI tests {sorted(versions)}. "
        "An untested floor is a guess."
    )


def test_ci_requires_the_extras_its_demos_need() -> None:
    """A demo CI cannot run is a demo nobody runs.

    demo/03 needs RDKit and exits 77 without it, which the README test treats
    as a skip. That is only acceptable because CI genuinely installs RDKit --
    so assert the dev extra carries it, or the README would be quoting output
    that nothing ever reproduces.
    """
    import sys as _sys

    tomllib = pytest.importorskip("tomllib" if _sys.version_info >= (3, 11) else "tomli")
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    dev = config["project"]["optional-dependencies"]["dev"]

    install_steps = "\n".join(
        str(step.get("run", ""))
        for job in _workflow()["jobs"].values()
        for step in _steps(job)
    )
    assert "[dev]" in install_steps, "CI does not install the dev extra"

    assert any("rdkit" in d for d in dev), (
        "the dev extra has no rdkit, so CI skips demo/03 while the README "
        f"quotes its output. dev = {dev}"
    )
