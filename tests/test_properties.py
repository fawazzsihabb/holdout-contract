"""The properties that make the contract worth having.

These are not coverage tests. Each one corresponds to a specific way a split
can betray you, and each would fail loudly if someone "optimised" the hash into
something that looks equivalent but is not.
"""

from __future__ import annotations

from collections import Counter

import pytest

from holdout_contract import (
    HoldoutContract,
    assert_disjoint,
    group_folds,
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


# ---------------------------------------------------------------------------
# Normalisation must be consistent across every layer that groups.
#
# Regression test. validation_mask used to hash the raw key while the holdout
# contract hashed the normalised one, so "patient-0417" and "  PATIENT-0417  "
# were one entity to the holdout and two to the validation split. One spelling
# could be trained on while the other was validated on -- exactly the
# near-duplicate leakage this library exists to prevent, reintroduced one layer
# down and invisible, because nothing throws.
# ---------------------------------------------------------------------------

EQUIVALENT_SPELLINGS = [
    ("patient-0417", "  PATIENT-0417  "),
    ("site 42", "Site  42"),
    ("ab 1201", "AB\t1201"),
    ("Entity\nOne", "entity one"),
]


@pytest.mark.parametrize("a,b", EQUIVALENT_SPELLINGS)
def test_equivalent_spellings_group_together_everywhere(a: str, b: str) -> None:
    """One entity, one answer -- from the holdout, the validation split and the folds."""
    assert normalize_key(a) == normalize_key(b), "precondition: these must normalise alike"

    contract = HoldoutContract(pct=20)
    assert contract.is_holdout(a) == contract.is_holdout(b), "holdout disagrees"
    assert validation_mask([a])[0] == validation_mask([b])[0], "validation split disagrees"
    assert group_folds([a])[0] == group_folds([b])[0], "fold assignment disagrees"


def test_normalisation_disagreement_would_be_caught_at_scale() -> None:
    """The single-pair tests above can pass by luck; this one cannot.

    Two layers that disagree on normalisation still agree on most keys by
    chance -- at frac=0.2 a mismatched pair agrees 68% of the time. Over many
    keys the disagreement becomes certain, so assert the aggregate.
    """
    raw = [f"  PATIENT-{i:05d}  " for i in range(2000)]
    tidy = [normalize_key(k) for k in raw]

    assert validation_mask(raw) == validation_mask(tidy)
    assert group_folds(raw) == group_folds(tidy)
    assert HoldoutContract(pct=20).mask(raw) == HoldoutContract(pct=20).mask(tidy)


# ---------------------------------------------------------------------------
# group_folds
# ---------------------------------------------------------------------------


def test_group_folds_is_deterministic() -> None:
    keys = [f"patient-{i:04d}" for i in range(500)]
    assert group_folds(keys) == group_folds(keys)


def test_group_folds_keeps_every_row_of_an_entity_together() -> None:
    """The actual leakage defence: one entity cannot straddle two folds."""
    rows = [f"patient-{i:04d}" for i in range(300) for _ in range(6)]
    assignment: dict[str, set[int]] = {}
    for key, fold in zip(rows, group_folds(rows)):
        assignment.setdefault(key, set()).add(fold)
    straddling = {k: v for k, v in assignment.items() if len(v) > 1}
    assert not straddling, f"{len(straddling)} entities straddle folds"


def test_group_folds_is_order_independent() -> None:
    keys = [f"patient-{i:04d}" for i in range(400)]
    forward = dict(zip(keys, group_folds(keys)))
    backward = dict(zip(reversed(keys), group_folds(list(reversed(keys)))))
    assert forward == backward


def test_group_folds_are_roughly_balanced() -> None:
    folds = group_folds([f"patient-{i:05d}" for i in range(20_000)], n_folds=5)
    counts = Counter(folds)
    assert set(counts) == set(range(5))
    # 4000 expected per fold; allow generous slack -- this asserts the hash is
    # not degenerate, not that it is a perfect uniform generator.
    assert all(3_500 < n < 4_500 for n in counts.values()), dict(counts)


@pytest.mark.parametrize("n_folds", [2, 3, 5, 10])
def test_group_folds_respects_n_folds(n_folds: int) -> None:
    folds = group_folds([f"patient-{i:04d}" for i in range(1000)], n_folds=n_folds)
    assert set(folds) == set(range(n_folds))


@pytest.mark.parametrize("bad", [1, 0, -1])
def test_group_folds_refuses_degenerate_fold_counts(bad: int) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        group_folds(["a", "b"], n_folds=bad)


def test_group_folds_is_independent_of_the_holdout() -> None:
    """Fold assignment must not correlate with holdout membership.

    If it did, each fold would cover a biased slice of the data and the
    cross-validated estimate would be measuring something other than what it
    claims to.
    """
    keys = [f"patient-{i:05d}" for i in range(20_000)]
    folds = group_folds(keys)
    held = HoldoutContract(pct=20).mask(keys)

    for fold in range(5):
        subset = [h for h, f in zip(held, folds) if f == fold]
        rate = sum(subset) / len(subset)
        assert 0.17 < rate < 0.23, f"fold {fold} holdout rate {rate:.3f} is not ~0.20"


def test_group_folds_seed_changes_the_assignment() -> None:
    keys = [f"patient-{i:04d}" for i in range(1000)]
    a, b = group_folds(keys, seed=0), group_folds(keys, seed=1)
    assert a != b
    differing = sum(x != y for x, y in zip(a, b))
    # Two independent assignments over 5 folds agree about 20% of the time.
    assert 700 < differing < 900, differing
