"""The cross-language parity test.

Two implementations of the same predicate will drift. The only question is
whether you find out from a test or from a quietly contaminated model six
months later.

This file settles it two ways:

1. **Fixed vectors.** Both suites assert against ``tests/vectors.json``, which
   is the contract written down as data.
2. **Differential fuzzing.** Several thousand generated keys are pushed through
   the Python implementation and through ``node``, and every answer is compared.
   Fixed vectors catch regressions on inputs someone thought of; fuzzing catches
   the ones nobody did.

If ``node`` is unavailable the fuzz test skips rather than fails, but CI
installs Node precisely so that it does not skip there. A parity test that only
ever skips is not a parity test.
"""

from __future__ import annotations

import json
import random
import shutil
import string
import subprocess
from pathlib import Path

import pytest

from holdout_contract.contract import HoldoutContract, _bucket, normalize_key

HERE = Path(__file__).parent
REPO = HERE.parent
JS_MODULE = REPO / "js" / "holdout.js"
VECTORS = json.loads((HERE / "vectors.json").read_text(encoding="utf-8"))

node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


# --------------------------------------------------------------------------
# 1. Fixed vectors — the Python side
# --------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", VECTORS["normalize"])
def test_normalize_matches_contract(raw: str, expected: str) -> None:
    assert normalize_key(raw) == expected


@pytest.mark.parametrize("key,expected", VECTORS["bucket"])
def test_bucket_matches_contract(key: str, expected: int) -> None:
    assert _bucket(key) == expected


@pytest.mark.parametrize("key,pct,expected", VECTORS["is_holdout"])
def test_is_holdout_matches_contract(key: str, pct: int, expected: bool) -> None:
    assert HoldoutContract(pct=pct).is_holdout(key) is expected


# --------------------------------------------------------------------------
# 2. Differential fuzzing against the JavaScript implementation
# --------------------------------------------------------------------------

def _run_node(keys: list[str], pcts: list[int]) -> list[dict]:
    """Evaluate the JS implementation over a key/pct grid, via one subprocess."""
    script = f"""
      const h = require({str(JS_MODULE)!r});
      const keys = JSON.parse(process.argv[1]);
      const pcts = JSON.parse(process.argv[2]);
      const out = [];
      for (const key of keys) {{
        for (const pct of pcts) {{
          out.push({{ key, pct, norm: h.normalizeKey(key),
                      bucket: h.bucketOf(key), holdout: h.isHoldout(key, pct) }});
        }}
      }}
      process.stdout.write(JSON.stringify(out));
    """
    completed = subprocess.run(
        ["node", "-e", script, json.dumps(keys), json.dumps(pcts)],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return json.loads(completed.stdout)


@node
def test_fixed_vectors_agree_across_languages() -> None:
    """The JS side must reproduce the same contract file, not its own version."""
    keys = [k for k, _ in VECTORS["bucket"]]
    results = {(r["key"], r["pct"]): r for r in _run_node(keys, [20])}

    for key, expected_bucket in VECTORS["bucket"]:
        assert results[(key, 20)]["bucket"] == expected_bucket, key

    for raw, expected_norm in VECTORS["normalize"]:
        js = _run_node([raw], [20])[0]
        assert js["norm"] == expected_norm, raw


@node
def test_fuzzed_keys_agree_across_languages() -> None:
    """2000 generated keys x 4 percentages, compared answer for answer.

    The alphabet deliberately includes the things that break naive
    normalisation: leading and trailing whitespace, internal runs of spaces and
    tabs, mixed case, and separators.
    """
    rng = random.Random(20260101)
    alphabet = string.ascii_letters + string.digits + "-_/. "

    keys: list[str] = []
    for _ in range(2000):
        body = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 24)))
        pad_left = " " * rng.randint(0, 3) + "\t" * rng.randint(0, 1)
        pad_right = " " * rng.randint(0, 3) + "\n" * rng.randint(0, 1)
        keys.append(pad_left + body + pad_right)

    pcts = [5, 20, 33, 50]
    mismatches: list[str] = []

    for row in _run_node(keys, pcts):
        key, pct = row["key"], row["pct"]
        if row["norm"] != normalize_key(key):
            mismatches.append(f"normalize({key!r}): js={row['norm']!r} py={normalize_key(key)!r}")
        if row["bucket"] != _bucket(key):
            mismatches.append(f"bucket({key!r}): js={row['bucket']} py={_bucket(key)}")
        py_holdout = HoldoutContract(pct=pct).is_holdout(key)
        if row["holdout"] is not py_holdout:
            mismatches.append(f"is_holdout({key!r}, {pct}): js={row['holdout']} py={py_holdout}")

    assert not mismatches, (
        f"{len(mismatches)} cross-language mismatches, first 5:\n"
        + "\n".join(mismatches[:5])
    )


@node
def test_split_partitions_agree_across_languages() -> None:
    """Whole-collection agreement, not just per-key agreement."""
    keys = [f"entity-{i:05d}" for i in range(500)]
    script = f"""
      const h = require({str(JS_MODULE)!r});
      process.stdout.write(JSON.stringify(h.split(JSON.parse(process.argv[1]), 20)));
    """
    completed = subprocess.run(
        ["node", "-e", script, json.dumps(keys)],
        capture_output=True, text=True, timeout=60, check=True,
    )
    js = json.loads(completed.stdout)
    py_train, py_holdout = HoldoutContract(pct=20).split(keys)

    assert js["train"] == py_train
    assert js["holdout"] == py_holdout
    # Sanity: the split is non-trivial, so agreement means something.
    assert 50 < len(py_holdout) < 150, len(py_holdout)
