"""The holdout contract: a test set defined by a pure function, not a stored file.

The central idea is that holdout membership should be a *property of the entity*,
derivable from its identifier alone, rather than a list that has to be passed
between a training pipeline and a serving system and kept in sync.

    is_holdout(key) = int(sha1(normalize(key))[:8], 16) % 100 < pct

This buys four properties that a stored split does not have:

1. **Stateless.** Any process in any language can answer "is this held out?"
   with no shared file, database, or random seed.
2. **Order-independent.** Adding new entities never moves existing ones across
   the boundary, so a model trained last month is still evaluable today.
3. **Monotone.** Raising ``pct`` only ever *adds* entities to the holdout set.
   An entity that was held out at 20% is still held out at 30%. This is what
   makes it safe to tighten the split later without silently contaminating
   models trained under the looser one.
4. **Groupable.** Keying on the entity rather than the row means every
   observation of one entity lands on the same side. This is the actual
   defence against the leakage that near-duplicate observations cause.

See ``demo/01_group_leakage.py`` for what property 4 is worth in practice.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Hashable, Iterable, Sequence

__all__ = [
    "PCT_DEFAULT",
    "PCT_MIN",
    "PCT_MAX",
    "HoldoutContract",
    "normalize_key",
    "assert_disjoint",
]

PCT_DEFAULT = 20
PCT_MIN = 5
PCT_MAX = 50

_WHITESPACE = re.compile(r"\s+")


def normalize_key(key: object) -> str:
    """Canonicalise an entity identifier before hashing.

    Identifiers arrive from spreadsheets, form fields and filenames, so the
    same entity routinely appears as ``"AB-1201"``, ``" ab-1201 "`` and
    ``"AB  1201"``. Those must hash identically or the same entity can land on
    both sides of the split.

    The normalisation is deliberately minimal and lossless-ish: strip, casefold,
    collapse internal whitespace runs to a single space. It does *not* strip
    punctuation, because ``AB-1201`` and ``AB1201`` may be genuinely different
    entities in some schemes and guessing is worse than being strict.

    >>> normalize_key("  AB-1201  ")
    'ab-1201'
    >>> normalize_key("AB   1201") == normalize_key("ab 1201")
    True
    """
    text = "" if key is None else str(key)
    return _WHITESPACE.sub(" ", text.strip()).casefold()


def _bucket(key: object) -> int:
    """Map a key to a stable bucket in ``[0, 100)``.

    SHA-1 is used as a *fixed, portable* hash, not for security: Python's
    built-in ``hash()`` is salted per process and would give a different split
    on every run, and language-native hashes differ across runtimes, which
    would break the cross-language contract this module exists to provide.
    """
    digest = hashlib.sha1(normalize_key(key).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def _validate_pct(pct: int) -> int:
    if isinstance(pct, bool) or not isinstance(pct, int):
        raise TypeError(f"pct must be an int, got {type(pct).__name__}")
    if not (PCT_MIN <= pct <= PCT_MAX):
        raise ValueError(
            f"pct must be between {PCT_MIN} and {PCT_MAX} (got {pct}). "
            "Below the floor the holdout is too small to say anything; above "
            "the ceiling you are no longer training on most of your data."
        )
    return pct


@dataclass(frozen=True)
class HoldoutContract:
    """A deterministic, stateless assignment of entities to train or holdout.

    Args:
        pct: Target percentage of *entities* (not rows) held out. Clamped to
            ``[PCT_MIN, PCT_MAX]`` by validation rather than silently, because
            a silently-corrected percentage quietly shrinks the test set.

    The realised percentage will not be exactly ``pct`` on a small population —
    it converges as the entity count grows. ``realised_pct`` reports the truth
    rather than the target, which is the number you should state in a report.

    >>> hc = HoldoutContract(pct=20)
    >>> hc.is_holdout("patient-0001")
    False
    >>> hc.is_holdout("patient-0003")
    True

    Monotonicity: widening the holdout never releases an entity.

    >>> held_at_20 = {k for k in map(str, range(500)) if HoldoutContract(20).is_holdout(k)}
    >>> held_at_35 = {k for k in map(str, range(500)) if HoldoutContract(35).is_holdout(k)}
    >>> held_at_20 <= held_at_35
    True
    """

    pct: int = PCT_DEFAULT

    def __post_init__(self) -> None:
        _validate_pct(self.pct)

    def is_holdout(self, key: object) -> bool:
        """True if this entity belongs to the permanent holdout set."""
        return _bucket(key) < self.pct

    def mask(self, keys: Iterable[object]) -> list[bool]:
        """Vectorised :meth:`is_holdout` over a column of entity keys."""
        return [self.is_holdout(k) for k in keys]

    def split(self, keys: Iterable[object]) -> tuple[list[str], list[str]]:
        """Partition an iterable of keys into ``(train, holdout)``.

        Keys are normalised and de-duplicated; both lists are sorted so the
        output is reproducible regardless of input order.
        """
        train: set[str] = set()
        holdout: set[str] = set()
        for key in keys:
            normalised = normalize_key(key)
            (holdout if self.is_holdout(key) else train).add(normalised)
        return sorted(train), sorted(holdout)

    def realised_pct(self, keys: Iterable[object]) -> float:
        """The percentage of *distinct* entities actually held out.

        Report this, not ``pct``. On a few hundred entities the two can differ
        by several points and the difference is not noise you should hide.
        """
        distinct = {normalize_key(k) for k in keys}
        if not distinct:
            return 0.0
        held = sum(1 for k in distinct if self.is_holdout(k))
        return 100.0 * held / len(distinct)

    def widened_to(self, pct: int) -> "HoldoutContract":
        """Return a contract with a larger holdout, refusing to shrink it.

        Shrinking is the dangerous direction: an entity that was held out at
        30% and is released at 20% may already have been used to *evaluate* a
        model, and will now be used to *train* one. That is contamination with
        no trace left behind, so it is refused rather than warned about.
        """
        _validate_pct(pct)
        if pct < self.pct:
            raise ValueError(
                f"refusing to shrink the holdout from {self.pct}% to {pct}%: "
                "entities released back into training may already have been "
                "used for evaluation. Start a new contract explicitly if you "
                "really mean to discard that history."
            )
        return HoldoutContract(pct=pct)


def assert_disjoint(
    train_groups: Sequence[Hashable],
    eval_groups: Sequence[Hashable],
    *,
    label: str = "split",
) -> None:
    """Raise if any entity appears on both sides of a split.

    Cheap enough to call unconditionally before every ``fit``. The failure it
    catches is silent, flattering, and extremely common.
    """
    overlap = set(train_groups) & set(eval_groups)
    if overlap:
        sample = sorted(map(str, overlap))[:5]
        raise AssertionError(
            f"{label}: {len(overlap)} entity/entities appear in both train and "
            f"eval, e.g. {sample}. Every metric computed from this split is "
            "optimistic by an unknown amount."
        )
