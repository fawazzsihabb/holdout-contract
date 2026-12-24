"""Tests for molecular grouping keys.

The central claim is narrow and easy to get wrong: a key derived from a
molecule must survive `normalize_key`, which casefolds. SMILES does not -- it
encodes aromaticity in letter case -- so the tests below pin the collision that
a bare-SMILES key would cause, and pin that the real key does not have it.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from holdout_contract import HoldoutContract, normalize_key

try:
    import rdkit
except ImportError:  # pragma: no cover - exercised without the chem extra
    rdkit = None

# Not pytest.importorskip at module scope: that prevents COLLECTION, which
# makes the repo's test count depend on whether an optional dependency is
# installed -- and the README states that count. Same trap as pyyaml in
# tests/test_ci_contract.py. Skip at test level so the total is stable.
pytestmark = pytest.mark.skipif(
    rdkit is None, reason="RDKit not installed (pip install 'holdout-contract[chem]')"
)

# chem imports RDKit inside the call, so these names import fine without it.
from holdout_contract.chem import (  # noqa: E402
    ACYCLIC_KEY,
    KEY_VERSION,
    scaffold_key,
    scaffold_keys,
)

REPO = Path(__file__).resolve().parent.parent

# Aromatic / saturated pairs. These are chemically different molecules whose
# SMILES differ ONLY in letter case, so casefold() merges them.
CASE_PAIRS = [
    ("c1ccccc1", "C1CCCCC1", "benzene", "cyclohexane"),
    ("c1ccc2ccccc2c1", "C1CCC2CCCCC2C1", "naphthalene", "decalin"),
    ("c1ccncc1", "C1CCNCC1", "pyridine", "piperidine"),
    ("c1ccoc1", "C1CCOC1", "furan", "tetrahydrofuran"),
]


# ---------------------------------------------------------------------------
# The reason this module exists
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("aromatic,saturated,name_a,name_b", CASE_PAIRS)
def test_a_bare_smiles_key_would_collide(aromatic, saturated, name_a, name_b) -> None:
    """Demonstrate the bug this module avoids, so the design has a witness.

    If this ever stops failing to distinguish them -- i.e. if normalize_key
    stops casefolding -- the hex encoding becomes unnecessary and this test
    will say so loudly rather than leaving the indirection unexplained.
    """
    assert normalize_key(aromatic) == normalize_key(saturated), (
        f"{name_a} and {name_b} no longer collide under normalize_key; "
        "the hex key encoding may no longer be needed"
    )
    contract = HoldoutContract(pct=20)
    assert contract.is_holdout(aromatic) == contract.is_holdout(saturated)


@pytest.mark.parametrize("aromatic,saturated,name_a,name_b", CASE_PAIRS)
def test_scaffold_key_does_not_collide(aromatic, saturated, name_a, name_b) -> None:
    assert scaffold_key(aromatic) != scaffold_key(saturated), (
        f"{name_a} and {name_b} share a scaffold key"
    )


@pytest.mark.parametrize("smiles", [p[0] for p in CASE_PAIRS] + [p[1] for p in CASE_PAIRS])
def test_keys_survive_normalisation_unchanged(smiles: str) -> None:
    """Hex behind a prefix is already lowercase ASCII, so casefold is a no-op."""
    key = scaffold_key(smiles)
    assert normalize_key(key) == key, f"{key!r} is altered by normalize_key"


def test_keys_are_namespaced_and_versioned() -> None:
    key = scaffold_key("c1ccccc1")
    assert key.startswith(f"{KEY_VERSION}:")
    body = key.split(":", 1)[1]
    assert len(body) == 16 and all(c in "0123456789abcdef" for c in body), key


# ---------------------------------------------------------------------------
# Grouping behaviour
# ---------------------------------------------------------------------------


def test_analogues_of_one_scaffold_share_a_key() -> None:
    """The actual point: substituted variants of a core group together."""
    analogues = [
        "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
        "Cc1ccccc1",              # toluene
        "Clc1ccccc1",             # chlorobenzene
        "OCc1ccccc1",             # benzyl alcohol
    ]
    keys = scaffold_keys(analogues)
    assert len(set(keys)) == 1, dict(zip(analogues, keys))
    assert keys[0] == scaffold_key("c1ccccc1")


def test_different_cores_get_different_keys() -> None:
    cores = ["c1ccccc1", "c1ccncc1", "c1ccc2ccccc2c1", "C1CCCCC1"]
    assert len(set(scaffold_keys(cores))) == len(cores)


def test_key_is_order_and_call_independent() -> None:
    mols = ["c1ccccc1", "Cc1ccccc1", "c1ccncc1"]
    assert scaffold_keys(mols) == [scaffold_key(m) for m in mols]
    assert scaffold_keys(mols) == list(reversed(scaffold_keys(list(reversed(mols)))))


# ---------------------------------------------------------------------------
# Acyclic molecules: 23% of RDKit's NCI set, and a mega-bucket if ignored
# ---------------------------------------------------------------------------


def test_acyclic_raises_by_default() -> None:
    with pytest.raises(ValueError, match="no ring system"):
        scaffold_key("CCCC")


def test_acyclic_group_policy_returns_the_sentinel() -> None:
    assert scaffold_key("CCCC", acyclic="group") == ACYCLIC_KEY
    assert scaffold_key("CCCCC", acyclic="group") == ACYCLIC_KEY


def test_acyclic_individual_policy_separates_them() -> None:
    a = scaffold_key("CCCC", acyclic="individual")
    b = scaffold_key("CCCCC", acyclic="individual")
    assert a != b
    assert a.startswith(f"{KEY_VERSION}:acyclic:")


def test_acyclic_policy_is_validated() -> None:
    with pytest.raises(ValueError, match="acyclic must be"):
        scaffold_key("CCCC", acyclic="nonsense")


# ---------------------------------------------------------------------------
# Unparsable input: RDKit returns None rather than raising
# ---------------------------------------------------------------------------


def test_unparsable_raises_when_strict() -> None:
    with pytest.raises(ValueError, match="unparsable SMILES"):
        scaffold_key("not-a-smiles")


def test_unparsable_is_grouped_when_lenient() -> None:
    key = scaffold_key("not-a-smiles", strict=False)
    assert key == f"{KEY_VERSION}:unparsable"
    assert normalize_key(key) == key


# ---------------------------------------------------------------------------
# Stereochemistry, which behaves unlike the obvious guess
# ---------------------------------------------------------------------------


def test_enantiomers_share_a_key() -> None:
    """Conservative for leakage, and the reason includeChirality stays False.

    With includeChirality=True a stereocentre retained inside the scaffold is
    preserved, so enantiomers could get different keys and land on opposite
    sides of the split -- leakage in the opposite direction.
    """
    assert scaffold_key("C[C@H](N)c1ccccc1") == scaffold_key("C[C@@H](N)c1ccccc1")


# ---------------------------------------------------------------------------
# Cross-language contract: the key is a string, so JS must bucket it identically
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_hex_keys_bucket_identically_in_javascript() -> None:
    """Key derivation is Python-only; the CONTRACT must still agree."""
    smiles = [p[0] for p in CASE_PAIRS] + [p[1] for p in CASE_PAIRS] + [
        "CC(=O)Oc1ccccc1C(=O)O",
        "C[C@H](N)c1ccccc1",
    ]
    keys = scaffold_keys(smiles) + [ACYCLIC_KEY, f"{KEY_VERSION}:unparsable"]

    script = """
      const h = require('./js/holdout.js');
      const keys = JSON.parse(process.argv[1]);
      console.log(JSON.stringify(keys.map(k => [h.bucketOf(k), h.isHoldout(k, 20)])));
    """
    completed = subprocess.run(
        ["node", "-e", script, json.dumps(keys)],
        capture_output=True, text=True, cwd=REPO, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr

    from holdout_contract.contract import _bucket

    js = json.loads(completed.stdout)
    contract = HoldoutContract(pct=20)
    mismatches = [
        (key, (_bucket(key), contract.is_holdout(key)), tuple(got))
        for key, got in zip(keys, js)
        if [_bucket(key), contract.is_holdout(key)] != got
    ]
    assert not mismatches, mismatches


# ---------------------------------------------------------------------------
# Drift across RDKit versions
# ---------------------------------------------------------------------------

# SHA-256 over the sorted key list for RDKit's bundled ChEMBL set. Measured
# identical under RDKit 2026.9.2 and 2026.9.3 -- which matters because RDKit
# ships no cp310 wheel for 2026.9.3, so CI's Python 3.10 job runs 2026.9.2.
# If a future RDKit changes Murcko perception, this fails instead of silently
# re-partitioning a test set that numbers have already been reported against.
BUNDLED_KEY_DIGEST = "80c83ff97a853f24663e4bf6640746bee9252569bd715dd9d71b2ae56a69e9c1"


def _bundled_smiles() -> list[str]:
    from rdkit import RDConfig

    path = os.path.join(RDConfig.RDContribDir, "FreeWilson", "data", "CHEMBL2321810.smi")
    if not os.path.exists(path):
        pytest.skip(f"RDKit Contrib data not present at {path}")
    with open(path) as handle:
        return [line.split()[0] for line in handle if line.split()]


def test_bundled_dataset_parses_completely() -> None:
    smiles = _bundled_smiles()
    assert len(smiles) == 1017, f"expected 1017 bundled compounds, got {len(smiles)}"
    keys = scaffold_keys(smiles)
    assert len(set(keys)) == 278, f"expected 278 scaffolds, got {len(set(keys))}"
    assert ACYCLIC_KEY not in keys, "bundled set should contain no acyclic molecules"


def test_scaffold_keys_have_not_drifted() -> None:
    """Order-independent digest, so it pins chemistry rather than file order."""
    keys = sorted(scaffold_keys(_bundled_smiles()))
    digest = hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()
    assert digest == BUNDLED_KEY_DIGEST, (
        f"scaffold keys changed under RDKit {rdkit.__version__ if rdkit else '?'}.\n"
        f"  expected {BUNDLED_KEY_DIGEST}\n  got      {digest}\n"
        "Murcko perception or canonical SMILES has changed. Bump KEY_VERSION "
        "in chem.py -- a silent re-partition invalidates every number already "
        "reported against the old split."
    )
