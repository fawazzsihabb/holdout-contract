"""The README quotes demo output. This checks it still does.

CI already runs the demos, so a demo that *breaks* fails the build. But a demo
whose numbers *change* keeps exiting 0, and the README silently becomes false —
which is worse than a broken demo, because a reader has no way to tell.

So: extract every output block the README attributes to a demo, run that demo,
and assert the quoted lines are really in its output. Any prose claim built on
those numbers is still a human's job, but the numbers themselves are now pinned.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"

# A mention of a demo anywhere in the prose -- `demo/01_x.py` or
# `python demo/01_x.py` -- followed closely by a fenced block with NO language
# tag. Language-tagged blocks (```python) are illustrations, not captured
# output, so they are skipped.
_MENTION = re.compile(r"demo/\d+_[a-z_]+\.py")

# How far after a mention a block may start and still count as attributed to it.
# Without a bound, a demo named in a late section would wrongly claim some
# unrelated fence much further down the file.
_PROXIMITY = 600


def _quoted_blocks() -> list[tuple[str, str]]:
    """Return (demo path, quoted output block) for each attribution in order."""
    text = README.read_text(encoding="utf-8")
    blocks: list[tuple[str, str]] = []

    for mention in _MENTION.finditer(text):
        window = text[mention.end() : mention.end() + _PROXIMITY]
        fence = re.search(r"^```(\w*)\n(.*?)^```", window, re.S | re.M)
        if fence is None or fence.group(1):
            continue
        blocks.append((mention.group(0), fence.group(2)))

    return blocks


def test_readme_quotes_at_least_one_demo() -> None:
    """Guard the guard.

    If the extraction regex ever stops matching -- a heading is reworded, a
    fence gains a language tag -- the parametrised test below would silently
    run zero cases and still report green. That is the same false-green shape
    as a parity suite that skips, so assert the corpus is non-empty.
    """
    blocks = _quoted_blocks()
    assert blocks, "found no demo output blocks in README.md -- has the format changed?"
    assert len({demo for demo, _ in blocks}) >= 2, (
        f"only found quoted output for {sorted({d for d, _ in blocks})}"
    )


@pytest.mark.parametrize("demo,block", _quoted_blocks(), ids=lambda v: v if isinstance(v, str) and v.startswith("demo/") else "")
def test_readme_output_matches_the_demo(demo: str, block: str) -> None:
    script = REPO / demo
    assert script.exists(), f"README cites {demo}, which does not exist"

    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if completed.returncode == 77:
        # The demo declined for want of an optional dependency. CI installs
        # every extra, and test_ci_requires_the_extras_its_demos_need asserts
        # that, so this path is for local runs only.
        pytest.skip(f"{demo} needs an optional dependency: {completed.stdout.strip()}")
    assert completed.returncode == 0, completed.stdout + completed.stderr

    produced = {line.strip() for line in completed.stdout.splitlines() if line.strip()}
    quoted = [line.strip() for line in block.splitlines() if line.strip()]
    assert quoted, f"README block for {demo} is empty"

    missing = [line for line in quoted if line not in produced]
    assert not missing, (
        f"README quotes {len(missing)} line(s) that {demo} no longer prints:\n  "
        + "\n  ".join(missing)
        + "\n\nEither the demo changed and the README is now wrong, or the quote "
        "was never accurate. Re-run the demo and paste its real output."
    )


def test_readme_test_counts_are_accurate() -> None:
    """The README states how many tests exist. That number drifts.

    It drifted once already: a scripted edit wrote an empty count into the
    sentence and the claim shipped reading "** Python tests**". Counting is
    cheap and the claim is load-bearing -- it is the evidence a reader has
    that the suite is substantial -- so pin it.
    """
    text = README.read_text(encoding="utf-8")

    claimed = re.findall(r"(\d+) Python tests", text)
    assert claimed, "README no longer states a Python test count"
    assert len(set(claimed)) == 1, f"README states conflicting counts: {sorted(set(claimed))}"

    collected = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--no-header"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert collected.returncode == 0, collected.stdout + collected.stderr

    # `--collect-only -q` prints one "path/to/file.py: N" line per module. Sum
    # them rather than matching a summary sentence, whose wording is pytest's
    # to change. If the format shifts, per_file comes back empty and the
    # assertion below says so -- it does not quietly compare against zero.
    per_file = re.findall(r"^(\S+\.py): (\d+)$", collected.stdout, re.M)
    assert per_file, f"could not parse collection counts from:\n{collected.stdout[-2000:]}"
    total = sum(int(n) for _, n in per_file)

    assert int(claimed[0]) == total, (
        f"README claims {claimed[0]} Python tests; pytest collects {total} "
        f"across {len(per_file)} files"
    )


def test_readme_js_test_count_is_accurate() -> None:
    """Same for the JavaScript side, which `npm test` reports directly."""
    shutil = pytest.importorskip("shutil")
    if shutil.which("npm") is None:
        pytest.skip("npm not installed")

    text = README.read_text(encoding="utf-8")
    claimed = re.findall(r"(\d+) JavaScript tests", text)
    assert claimed, "README no longer states a JavaScript test count"
    assert len(set(claimed)) == 1, f"README states conflicting counts: {sorted(set(claimed))}"

    completed = subprocess.run(
        ["npm", "test"], cwd=REPO, capture_output=True, text=True, timeout=600
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    match = re.search(r"^# tests (\d+)$", completed.stdout, re.M)
    assert match, f"could not parse a test count from:\n{completed.stdout}"

    assert int(claimed[0]) == int(match.group(1)), (
        f"README claims {claimed[0]} JavaScript tests; node --test ran {match.group(1)}"
    )
