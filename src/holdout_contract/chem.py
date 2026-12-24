"""Grouping keys for molecules, for feeding to the holdout contract.

Why this module exists in this shape
------------------------------------

The obvious thing -- ``is_holdout(murcko_scaffold_smiles)`` -- is silently
wrong, and the reason is worth stating plainly because it is not obvious:

``normalize_key`` casefolds, and SMILES encodes aromaticity in letter case.

So ``c1ccccc1`` (benzene) and ``C1CCCCC1`` (cyclohexane) are the same entity to
the contract. Verified, in both languages::

    normalize_key("c1ccccc1") == normalize_key("C1CCCCC1")   # True, bucket 77

Across RDKit's bundled NCI 5K set that merges 1069 distinct scaffolds into
1047 keys -- 22 collisions, all aromatic-versus-saturated pairs
(naphthalene/decalin, pyridine/piperidine, furan/tetrahydrofuran). The
direction is conservative for leakage, since over-grouping cannot make an
entity straddle the split, which is exactly why it is dangerous: nothing
throws, and every group count and realised percentage you report is computed
on a key the contract then quietly mangles.

Casefolding is right for the human-entered entity IDs the contract was built
for, so the fix belongs here, not there. Every key this module returns is
**lowercase hex behind a versioned prefix**, which survives ``casefold``
unchanged. The contract is untouched: it still hashes a string, it just never
has to derive one.

The ``murcko-v1:`` prefix does two jobs. It namespaces molecular keys against
entity IDs from any other source, and it versions the derivation -- so if a
future RDKit changes Murcko perception, that is a visible migration rather than
a silent re-split of a test set you have already reported numbers against.

Verified across RDKit versions
------------------------------

RDKit 2026.9.2 and 2026.9.3 produce byte-identical keys over all 1017
molecules of the bundled ChEMBL set (SHA-256 of the joined key list:
``539b81e8...``). That is asserted in ``tests/test_chem.py`` so a future
version bump that moves the keys fails the build instead of silently
re-partitioning. It also matters practically: RDKit ships no cp310 wheel for
2026.9.3, so CI's Python 3.10 job runs 2026.9.2 -- and because the keys agree,
that costs nothing.

RDKit is an optional dependency: ``pip install 'holdout-contract[chem]'``.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Literal

__all__ = ["scaffold_key", "scaffold_keys", "KEY_VERSION", "ACYCLIC_KEY"]

KEY_VERSION = "murcko-v1"
ACYCLIC_KEY = f"{KEY_VERSION}:acyclic"
UNPARSABLE_KEY = f"{KEY_VERSION}:unparsable"

AcyclicPolicy = Literal["raise", "group", "individual"]


def _rdkit():
    """Import RDKit on demand, with an error that says what to install.

    Imported inside the call rather than at module scope, so that importing
    ``holdout_contract.chem`` -- or referencing ``scaffold_key`` in a type hint
    or a docs build -- costs nothing and needs nothing. The ImportError
    therefore surfaces when a key is actually derived.

    Note this deliberately does NOT call ``RDLogger.DisableLog``. RDKit prints
    parse failures to stderr with a wall-clock timestamp, which makes any
    captured output unreproducible, but silencing a caller's logger as a side
    effect of deriving a key is not this function's business. With the default
    ``strict=True`` nothing is printed because an unparsable SMILES raises;
    callers who want ``strict=False`` and stable stderr should disable the log
    themselves, as ``demo/03_scaffold_leakage.py`` does.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise ImportError(
            "holdout_contract.chem requires RDKit, which is not installed. "
            "Install it with:  pip install 'holdout-contract[chem]'"
        ) from exc

    return Chem, MurckoScaffoldSmiles


def scaffold_key(
    smiles: str,
    *,
    acyclic: AcyclicPolicy = "raise",
    strict: bool = True,
) -> str:
    """Return a grouping key for ``smiles``, safe to pass to ``is_holdout``.

    The key is the Bemis-Murcko scaffold, hashed to hex. Molecules sharing a
    scaffold share a key and therefore land on the same side of the split.

    Args:
        smiles: A SMILES string.
        acyclic: What to do with a molecule that has no ring system, for which
            a Murcko scaffold is undefined and RDKit returns ``""``.

            * ``"raise"`` (default) -- refuse. Fail closed, as the verifier
              does: 23% of RDKit's NCI set is acyclic, and letting those
              through silently puts all of them in **one** group, so at
              ``pct=20`` either none or a quarter of the corpus is held out,
              flipping together as ``pct`` widens. That is a decision the
              caller should make knowingly.
            * ``"group"`` -- return ``ACYCLIC_KEY``, accepting one shared
              group. Note this namespaces the key; it does **not** fix the
              grouping hazard above.
            * ``"individual"`` -- key each acyclic molecule by its own
              canonical SMILES, so they do not share a group. No mega-bucket,
              but no grouping either: near-duplicate acyclic molecules can
              then straddle the split.
        strict: If True, raise on unparsable SMILES. If False, return
            ``UNPARSABLE_KEY``, which groups every unparsable record together.

    Raises:
        ImportError: RDKit is not installed.
        ValueError: ``smiles`` is unparsable and ``strict``; or the molecule is
            acyclic and ``acyclic="raise"``.

    Note:
        ``includeChirality`` is deliberately left at RDKit's default of False.
        With it True, a stereocentre *inside* the scaffold is preserved, so
        enantiomers get different keys and can land on opposite sides of the
        split -- a leakage hazard in the opposite direction. Enantiomers
        sharing a group is the conservative choice.
    """
    if acyclic not in ("raise", "group", "individual"):
        raise ValueError(
            f"acyclic must be 'raise', 'group' or 'individual', got {acyclic!r}"
        )

    Chem, MurckoScaffoldSmiles = _rdkit()

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # RDKit returns None rather than raising, so an unchecked caller gets
        # an opaque AttributeError deep inside the library instead of this.
        if strict:
            raise ValueError(f"unparsable SMILES: {smiles!r}")
        return UNPARSABLE_KEY

    core = MurckoScaffoldSmiles(mol=mol)

    if core == "":
        if acyclic == "raise":
            raise ValueError(
                f"{smiles!r} has no ring system, so its Murcko scaffold is "
                "undefined and RDKit returns ''. Passing that to is_holdout() "
                "puts every acyclic molecule in one group. Choose explicitly: "
                "acyclic='group' to accept one shared group, or "
                "acyclic='individual' to key each by canonical SMILES."
            )
        if acyclic == "group":
            return ACYCLIC_KEY
        core = Chem.MolToSmiles(mol)
        return f"{KEY_VERSION}:acyclic:" + hashlib.sha1(core.encode("utf-8")).hexdigest()[:16]

    return f"{KEY_VERSION}:" + hashlib.sha1(core.encode("utf-8")).hexdigest()[:16]


def scaffold_keys(
    smiles: Iterable[str],
    *,
    acyclic: AcyclicPolicy = "raise",
    strict: bool = True,
) -> list[str]:
    """``scaffold_key`` over an iterable, importing RDKit once."""
    return [scaffold_key(s, acyclic=acyclic, strict=strict) for s in smiles]
