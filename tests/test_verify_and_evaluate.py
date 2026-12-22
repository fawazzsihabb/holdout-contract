"""Fail-closed verification, and honest comparison."""

from __future__ import annotations

import numpy as np
import pytest

from holdout_contract import (
    HoldoutContract,
    Policy,
    Status,
    Verifier,
    paired_bootstrap,
    require_clean,
    select_on_train,
)

CONTRACT = HoldoutContract(pct=20)

# "patient-0003" hashes into the holdout at 20%; "patient-0001" does not.
HELD_ENTITY = "patient-0003"
FREE_ENTITY = "patient-0001"


# --------------------------------------------------------------------------
# Verifier
# --------------------------------------------------------------------------

def test_entity_key_routes_by_contract() -> None:
    report = Verifier(contract=CONTRACT).verify([
        {"id": "r1", "entity_key": FREE_ENTITY},
        {"id": "r2", "entity_key": HELD_ENTITY},
    ])
    assert report.train == ["r1"]
    assert report.holdout == ["r2"]
    assert report.clean is True


def test_unverifiable_records_are_dropped_by_default() -> None:
    report = Verifier(contract=CONTRACT).verify([
        {"id": "r1", "entity_key": FREE_ENTITY},
        {"id": "orphan"},  # no key, no manifest entry, no hash
    ])
    assert report.train == ["r1"]
    assert report.dropped == ["orphan"]
    assert report.clean is True, "dropping must keep the artifact clean"


def test_admitting_unverifiable_records_taints_the_artifact() -> None:
    report = Verifier(contract=CONTRACT, policy=Policy.USE_AND_TAINT).verify([
        {"id": "orphan"},
    ])
    assert report.train == ["orphan"]
    assert report.clean is False
    assert "tainted" in report.decisions[0].reason


def test_taint_blocks_promotion() -> None:
    report = Verifier(contract=CONTRACT, policy=Policy.USE_AND_TAINT).verify([{"id": "x"}])
    with pytest.raises(RuntimeError, match="refusing to promote"):
        require_clean(report, what="model-v3")


def test_content_hash_catches_a_renamed_copy() -> None:
    """The same bytes under a new name are still test data.

    This is the signal that catches the most realistic leak: a holdout record
    copied out, renamed by hand, and fed back in as "new" data.
    """
    verifier = Verifier(contract=CONTRACT, known_holdout_hashes={"ABC123"})
    report = verifier.verify([
        {"id": "totally-new-name", "entity_key": FREE_ENTITY, "content_hash": "abc123"},
    ])
    assert report.holdout == ["totally-new-name"]
    assert "content hash" in report.decisions[0].reason


def test_manifest_id_overrides_a_clean_looking_entity_key() -> None:
    verifier = Verifier(contract=CONTRACT, known_holdout_ids={"r9"})
    report = verifier.verify([{"id": "r9", "entity_key": FREE_ENTITY}])
    assert report.holdout == ["r9"]


def test_signals_are_checked_most_reliable_first() -> None:
    """Content hash beats manifest id beats entity key — and any wins."""
    verifier = Verifier(
        contract=CONTRACT,
        known_holdout_ids={"r1"},
        known_holdout_hashes={"deadbeef"},
    )
    report = verifier.verify([
        {"id": "r1", "entity_key": FREE_ENTITY, "content_hash": "deadbeef"},
    ])
    assert report.decisions[0].status is Status.HOLDOUT
    assert "content hash" in report.decisions[0].reason


def test_report_summary_is_informative() -> None:
    report = Verifier(contract=CONTRACT).verify([
        {"id": "a", "entity_key": FREE_ENTITY},
        {"id": "b", "entity_key": HELD_ENTITY},
        {"id": "c"},
    ])
    assert report.summary() == "1 train / 1 holdout / 1 dropped — clean"


# --------------------------------------------------------------------------
# paired_bootstrap
# --------------------------------------------------------------------------

def test_identical_models_show_no_difference() -> None:
    errors = list(np.random.default_rng(0).normal(5, 1, 200))
    result = paired_bootstrap(errors, errors, seed=0)
    assert result.mean_difference == pytest.approx(0.0)
    assert not result.significant


def test_constant_offset_is_detected() -> None:
    a = list(np.random.default_rng(0).normal(5, 1, 200))
    b = [x - 1.0 for x in a]
    result = paired_bootstrap(a, b, seed=0)
    assert result.mean_difference == pytest.approx(1.0)
    assert result.significant


def test_pairing_is_preserved() -> None:
    """A tiny consistent edge buried in huge between-unit variance.

    Unpaired resampling would drown this. Paired resampling finds it, which is
    the entire reason the function exists.
    """
    rng = np.random.default_rng(7)
    unit_difficulty = rng.normal(50, 20, 400)   # dominates the raw scores
    a = unit_difficulty + rng.normal(0, 0.5, 400)
    b = a - 0.4                                  # B is consistently a little better

    result = paired_bootstrap(a, b, seed=0)
    assert result.significant, "paired resampling should surface a consistent edge"
    assert result.mean_difference == pytest.approx(0.4, abs=0.05)


def test_noise_is_not_mistaken_for_signal() -> None:
    rng = np.random.default_rng(3)
    a = rng.normal(10, 5, 60)
    b = rng.normal(10, 5, 60)   # independent, same distribution
    result = paired_bootstrap(a, b, seed=0)
    assert not result.significant


def test_bootstrap_is_reproducible() -> None:
    a = list(np.random.default_rng(1).normal(0, 1, 100))
    b = list(np.random.default_rng(2).normal(0, 1, 100))
    assert paired_bootstrap(a, b, seed=42) == paired_bootstrap(a, b, seed=42)


def test_misaligned_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="aligned elementwise"):
        paired_bootstrap([1.0, 2.0, 3.0], [1.0, 2.0])


def test_too_few_units_rejected() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        paired_bootstrap([1.0], [2.0])


# --------------------------------------------------------------------------
# select_on_train
# --------------------------------------------------------------------------

def test_holdout_cannot_influence_the_choice() -> None:
    """Even a holdout scorer that adores a candidate must not sway selection."""
    calls: list[object] = []

    def holdout(candidate: float) -> float:
        calls.append(candidate)
        return 0.0 if candidate == 0.9 else 99.0   # 0.9 is irresistible

    result = select_on_train([0.1, 0.5, 0.9], train_score=lambda t: abs(t - 0.5),
                             holdout_score=holdout)

    assert result.chosen == 0.5, "selection must ignore holdout performance"
    assert 0.9 not in calls or calls == [0.5], "holdout scored only after the choice"


def test_ties_resolve_toward_the_incumbent() -> None:
    """A sweep that found nothing must not churn production."""
    result = select_on_train(
        ["old", "new"],
        train_score=lambda c: 1.0,        # exact tie
        holdout_score=lambda c: 1.0,
        incumbent="old",
    )
    assert result.chosen == "old"


def test_incumbent_is_scored_for_comparison_when_beaten() -> None:
    result = select_on_train(
        ["old", "new"],
        train_score=lambda c: 1.0 if c == "old" else 0.5,
        holdout_score=lambda c: 2.0 if c == "old" else 1.5,
        incumbent="old",
    )
    assert result.chosen == "new"
    assert result.incumbent == "old"
    assert result.incumbent_holdout_score == 2.0


def test_optimism_is_positive_when_train_flattered_an_error_metric() -> None:
    """Lower-is-better: train error 0.1, holdout error 0.4 -> train flattered by 0.3."""
    result = select_on_train([1.0], train_score=lambda c: 0.1,
                             holdout_score=lambda c: 0.4)
    assert result.optimism == pytest.approx(0.3)
    assert "optimism" in str(result)


def test_optimism_is_positive_when_train_flattered_a_score_metric() -> None:
    """Higher-is-better: train AUC 0.99, holdout AUC 0.78 -> same sign, +0.21.

    The sign convention must not depend on which way the metric runs, or the
    number is unreadable at a glance — which is how it gets ignored.
    """
    result = select_on_train([1.0], train_score=lambda c: 0.99,
                             holdout_score=lambda c: 0.78, lower_is_better=False)
    assert result.optimism == pytest.approx(0.21)


def test_optimism_is_negative_when_holdout_came_out_better() -> None:
    """Possible, and worth seeing rather than hiding: small holdout, lucky draw."""
    result = select_on_train([1.0], train_score=lambda c: 0.4,
                             holdout_score=lambda c: 0.1)
    assert result.optimism == pytest.approx(-0.3)


def test_higher_is_better_mode() -> None:
    result = select_on_train([1, 2, 3], train_score=lambda c: float(c),
                             holdout_score=lambda c: 0.0, lower_is_better=False)
    assert result.chosen == 3


def test_empty_candidates_rejected() -> None:
    with pytest.raises(ValueError, match="no candidates"):
        select_on_train([], train_score=lambda c: 0.0, holdout_score=lambda c: 0.0)
