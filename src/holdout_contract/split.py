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
split hashes ``"val|<seed>|<key>"``. Different preimages, uncorrelated outputs.
``tests/test_independence.py`` asserts this empirically over 20,000 keys.
"""

from __future__ import annotations

import hashlib
from typing import Hashable, Iterable, Sequence

__all__ = ["validation_mask", "group_split"]

_SALT = "val"


def _unit_interval(key: object, seed: int) -> float:
    """Map ``key`` to a stable float in ``[0, 1)`` under an independent salt."""
    payload = f"{_SALT}|{seed}|{key}".encode("utf-8")
    digest = hashlib.sha1(payload).hexdigest()
    return int(digest[:8], 16) / 2**32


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
