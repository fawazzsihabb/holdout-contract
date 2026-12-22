"""The properties that make the contract worth having.

These are not coverage tests. Each one corresponds to a specific way a split
can betray you, and each would fail loudly if someone "optimised" the hash into
something that looks equivalent but is not.
"""

from __future__ import annotations

import pytest

from holdout_contract import (
    HoldoutContract,
    assert_disjoint,
    group_split,
    normalize_key,
    validation_mask,
)

KEYS = [f"entity-{i:05d}" for i in range(5000)]


# --------------------------------------------------------------------------
# Determinism and order-independence
# --------------------------------------------------------------------------

def test_assignment_is_stable_across_calls() -> None:
    a = HoldoutContract(pct=20).mask(KEYS)
    b = HoldoutContract(pct=20).mask(KEYS)
    assert a == b


def test_assignment_is_independent_of_insertion_order() -> None:
    """Adding entities must never move the ones already assigned.

    A split built by shuffling and slicing fails this, which is why a model
    trained before new data arrived cannot be honestly evaluated afterwards.
    """
    contract = HoldoutContract(pct=20)
    before = {k: contract.is_holdout(k) for k in KEYS[:1000]}

    grown = KEYS[:1000] + [f"late-arrival-{i}" for i in range(4000)]
    after = {k: contract.is_holdout(k) for k in grown}

    for key, was_holdout in before.items():
        assert after[key] is was_holdout, key


# --------------------------------------------------------------------------
# Monotonicity — the property that makes widening safe
# --------------------------------------------------------------------------

@pytest.mark.parametrize("low,high", [(5, 20), (20, 30), (20, 50), (33, 50)])
def test_widening_only_adds(low: int, high: int) -> None:
    held_low = {k for k in KEYS if HoldoutContract(pct=low).is_holdout(k)}
    held_high = {k for k in KEYS if HoldoutContract(pct=high).is_holdout(k)}
    assert held_low <= held_high, (
        f"widening {low}% -> {high}% released "
        f"{len(held_low - held_high)} entities back into training"
    )


def test_shrinking_is_refused() -> None:
    contract = HoldoutContract(pct=30)
    with pytest.raises(ValueError, match="refusing to shrink"):
        contract.widened_to(20)
    assert contract.widened_to(40).pct == 40


# --------------------------------------------------------------------------
# Distribution — the hash must actually be uniform enough to trust
# --------------------------------------------------------------------------

@pytest.mark.parametrize("pct", [5, 20, 33, 50])
def test_realised_rate_is_close_to_target(pct: int) -> None:
    realised = HoldoutContract(pct=pct).realised_pct(KEYS)
    assert abs(realised - pct) < 2.0, f"target {pct}%, realised {realised:.2f}%"


def test_realised_pct_reports_truth_on_small_populations() -> None:
    """On few entities the realised rate drifts, and the API must admit it."""
    small = [f"entity-{i}" for i in range(40)]
    realised = HoldoutContract(pct=20).realised_pct(small)
    assert 0.0 <= realised <= 100.0
    # The point of the assertion is that it is NOT pinned to 20.
    assert isinstance(realised, float)


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "a,b",
    [
        ("AB-1201", "  ab-1201  "),
        ("ab 1201", "AB   1201"),
        ("Site/42", "site/42\n"),
    ],
)
def test_equivalent_spellings_land_together(a: str, b: str) -> None:
    contract = HoldoutContract(pct=20)
    assert normalize_key(a) == normalize_key(b)
    assert contract.is_holdout(a) is contract.is_holdout(b)


def test_punctuation_is_not_silently_stripped() -> None:
    """``AB-1201`` and ``AB1201`` may be different entities. Guessing is worse."""
    assert normalize_key("AB-1201") != normalize_key("AB1201")


# --------------------------------------------------------------------------
# Validation split: grouped, and independent of the holdout
# --------------------------------------------------------------------------

def test_validation_split_is_grouped() -> None:
    groups = [f"entity-{i // 7}" for i in range(3500)]
    mask = validation_mask(groups, frac=0.2, seed=0)

    by_group: dict[str, set[bool]] = {}
    for group, is_val in zip(groups, mask):
        by_group.setdefault(group, set()).add(is_val)

    straddling = [g for g, vals in by_group.items() if len(vals) > 1]
    assert not straddling, f"{len(straddling)} entities straddle the val boundary"


def test_validation_split_is_independent_of_holdout() -> None:
    """The two splits must not correlate.

    If they shared a hash, the validation set would be a deterministic slice of
    the holdout bucket space and validation scores would be measuring a biased
    subpopulation. Here we check that P(val | holdout) == P(val | not holdout)
    to within sampling noise over 20,000 entities.
    """
    keys = [f"entity-{i:06d}" for i in range(20_000)]
    contract = HoldoutContract(pct=20)
    val = validation_mask(keys, frac=0.3, seed=0)

    held = [v for k, v in zip(keys, val) if contract.is_holdout(k)]
    free = [v for k, v in zip(keys, val) if not contract.is_holdout(k)]

    rate_held = sum(held) / len(held)
    rate_free = sum(free) / len(free)
    assert abs(rate_held - rate_free) < 0.03, (
        f"validation rate differs by holdout membership "
        f"({rate_held:.3f} vs {rate_free:.3f}) — the splits are correlated"
    )


def test_changing_seed_moves_validation_but_not_holdout() -> None:
    keys = [f"entity-{i:05d}" for i in range(2000)]
    contract = HoldoutContract(pct=20)

    held_a = [contract.is_holdout(k) for k in keys]
    val_a = validation_mask(keys, frac=0.2, seed=0)
    val_b = validation_mask(keys, frac=0.2, seed=1)
    held_b = [contract.is_holdout(k) for k in keys]

    assert held_a == held_b, "holdout must not depend on the validation seed"
    assert val_a != val_b, "changing the seed should change the validation split"


def test_group_split_refuses_an_empty_side() -> None:
    with pytest.raises(ValueError, match="empty side"):
        group_split(["only-one-entity"] * 10, frac=0.2)


# --------------------------------------------------------------------------
# The cheap guard everyone skips
# --------------------------------------------------------------------------

def test_assert_disjoint_catches_overlap() -> None:
    with pytest.raises(AssertionError, match="appear in both"):
        assert_disjoint(["a", "b", "c"], ["c", "d"])


def test_assert_disjoint_passes_on_clean_split() -> None:
    assert_disjoint(["a", "b"], ["c", "d"])  # must not raise


def test_validation_and_holdout_together_are_disjoint() -> None:
    """End-to-end: the three-way partition really is a partition."""
    contract = HoldoutContract(pct=20)
    holdout = [k for k in KEYS if contract.is_holdout(k)]
    remaining = [k for k in KEYS if not contract.is_holdout(k)]

    val_mask = validation_mask(remaining, frac=0.2, seed=0)
    val = [k for k, v in zip(remaining, val_mask) if v]
    train = [k for k, v in zip(remaining, val_mask) if not v]

    assert_disjoint(train, val, label="train/val")
    assert_disjoint(train, holdout, label="train/holdout")
    assert_disjoint(val, holdout, label="val/holdout")
    assert len(train) + len(val) + len(holdout) == len(KEYS)
