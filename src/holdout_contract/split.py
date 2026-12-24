"""Grouped train/validation splitting that is provably independent of the holdout.

The holdout contract answers "is this entity part of the permanent test set?".
Inside the remaining data you still need a validation split for model selection,
and that split must satisfy two things at once:

* It must be **grouped** by entity, for the same leakage reason as the holdout.
* It must be **independent** of the holdout assignment. If both used the same
  hash, the validation set would be a deterministic function of the holdout
  bucket and the two would correlate — your validation score would be measuring
  a biased slice of the data.

Independence comes from salting: the holdout hashes ``key`` while the validation
split hashes ``"val|<seed>|<key>"`` and the CV folds hash ``"fold|<seed>|<key>"``.
Different preimages, uncorrelated outputs. ``tests/test_properties.py`` asserts
this empirically over 20,000 keys.

Every function here normalises the key exactly as the holdout contract does,
*before* salting. That is not cosmetic. If the holdout treats ``"patient-1"``
and ``"  PATIENT-1  "`` as one entity but the validation split treats them as
two, one spelling can be trained on while the other is validated on — the same
near-duplicate leakage the contract exists to prevent, reintroduced one layer
down. ``tests/test_properties.py`` pins all three to the same normalisation.
"""

from __future__ import annotations

import hashlib
from typing import Hashable, Iterable, Sequence

from .contract import normalize_key

__all__ = ["validation_mask", "group_split", "group_folds"]

_VAL_SALT = "val"
_FOLD_SALT = "fold"


def _digest(salt: str, key: object, seed: int) -> int:
    """The first 32 bits of ``sha1(salt|seed|normalized_key)``."""
    payload = f"{salt}|{seed}|{normalize_key(key)}".encode("utf-8")
    return int(hashlib.sha1(payload).hexdigest()[:8], 16)


def _unit_interval(key: object, seed: int) -> float:
    """Map ``key`` to a stable float in ``[0, 1)`` under an independent salt."""
    return _digest(_VAL_SALT, key, seed) / 2**32


def validation_mask(
    groups: Iterable[object],
    *,
    frac: float = 0.2,
    seed: int = 0,
) -> list[bool]:
    """Boolean mask selecting the validation rows, grouped by entity.

    Every row of a given entity gets the same answer. Like the holdout
    contract this is stateless and order-independent: adding new entities
    never moves existing ones.

    Args:
        groups: Entity key per row.
        frac: Target fraction of *entities* in validation.
        seed: Changes the split without changing the holdout.
    """
    if not 0.0 < frac < 1.0:
        raise ValueError(f"frac must be in (0, 1), got {frac}")
    return [_unit_interval(g, seed) < frac for g in groups]


def group_split(
    groups: Sequence[Hashable],
    *,
    frac: float = 0.2,
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    """Return ``(train_idx, val_idx)`` as row indices, grouped by entity.

    Raises if either side comes out empty — a silently empty validation set
    turns model selection into a no-op that is very hard to notice downstream.
    """
    mask = validation_mask(groups, frac=frac, seed=seed)
    train_idx = [i for i, v in enumerate(mask) if not v]
    val_idx = [i for i, v in enumerate(mask) if v]
    if not train_idx or not val_idx:
        n_groups = len({*groups})
        raise ValueError(
            f"group_split produced an empty side (train={len(train_idx)}, "
            f"val={len(val_idx)}) from {n_groups} distinct entities. With this "
            "few entities a grouped split is not meaningful; use "
            "cross-validation instead."
        )
    return train_idx, val_idx


def group_folds(
    groups: Iterable[object],
    *,
    n_folds: int = 5,
    seed: int = 0,
) -> list[int]:
    """Assign each row to one of ``n_folds`` CV folds, grouped by entity.

    A stateless replacement for ``GroupKFold`` when you need the fold
    assignment itself to be reproducible. ``GroupKFold`` guarantees that no
    entity straddles a fold, which is the part that matters for leakage, but it
    does not promise *which* fold an entity lands in, and that assignment has
    changed between scikit-learn releases. If you quote a cross-validated
    number in a paper or a README, an unpinned dependency can move it.

    This assigns folds from the key alone, so the same entity gets the same
    fold on any machine, in any library version, forever. Salted with ``fold``
    so it is independent of both the holdout and the validation split.

    Note this is deliberately *not* mirrored in the JavaScript implementation.
    Holdout membership has to be answerable by a serving system, so it is part
    of the cross-language contract; choosing cross-validation folds is a
    training-time concern and stays in Python.

    Args:
        groups: Entity key per row.
        n_folds: Number of folds. Must be at least 2.
        seed: Changes the assignment without touching holdout or validation.

    Returns:
        A fold index in ``range(n_folds)`` for each row, in input order.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be at least 2, got {n_folds}")
    return [_digest(_FOLD_SALT, g, seed) % n_folds for g in groups]
