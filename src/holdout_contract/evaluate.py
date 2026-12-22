"""Honest comparison: tune on train, report on holdout, quantify the difference.

Two failure modes this module exists to prevent.

**Tuning on the test set.** Sweeping a decision threshold, picking the value
that scores best, and reporting that score is not an estimate of anything. The
sweep *is* fitting, and the number it produces is a training score wearing a
test score's clothes. :func:`select_on_train` keeps the two apart structurally,
so the honest number is the only one it can return.

**Reporting a difference with no uncertainty.** "Model B beats model A by 0.8
points" is not a finding until you know whether 0.8 is larger than the noise.
:func:`paired_bootstrap` resamples the *units* — not the predictions — so the
pairing between the two models is preserved, which is what makes the interval
tight enough to be useful.

Depends only on numpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Hashable, Mapping, Sequence, TypeVar

import numpy as np

__all__ = ["PairedResult", "paired_bootstrap", "SelectionResult", "select_on_train"]

Candidate = TypeVar("Candidate", bound=Hashable)


@dataclass(frozen=True)
class PairedResult:
    """A paired comparison of two models' per-unit errors."""

    mean_difference: float
    """Mean of ``errors_a - errors_b``. Positive means B has lower error."""

    low: float
    high: float
    confidence: float
    n_units: int

    @property
    def significant(self) -> bool:
        """True when the interval excludes zero."""
        return not (self.low <= 0.0 <= self.high)

    def __str__(self) -> str:
        verdict = "significant" if self.significant else "NOT significant"
        return (
            f"difference {self.mean_difference:+.4f} "
            f"[{self.low:+.4f}, {self.high:+.4f}] "
            f"({self.confidence:.0%} CI, n={self.n_units}) — {verdict}"
        )


def paired_bootstrap(
    errors_a: Sequence[float],
    errors_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedResult:
    """Bootstrap confidence interval for the difference in mean error.

    Resampling is **paired**: each draw picks a unit and takes that unit's
    error under *both* models. Resampling the two error vectors independently
    would discard the pairing and inflate the interval, often enough to hide a
    real difference.

    Args:
        errors_a: Per-unit error for model A.
        errors_b: Per-unit error for model B, aligned elementwise with ``a``.
        n_resamples: Bootstrap draws.
        confidence: Interval width, e.g. 0.95.
        seed: Fixed so a reported interval can be reproduced exactly.

    Returns:
        A :class:`PairedResult`. ``mean_difference`` is ``mean(a) - mean(b)``,
        so a positive value means B is better when the inputs are errors.

    >>> a = [1.0] * 50
    >>> b = [0.0] * 50
    >>> result = paired_bootstrap(a, b, n_resamples=200)
    >>> result.mean_difference
    1.0
    >>> result.significant
    True
    """
    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)

    if a.shape != b.shape:
        raise ValueError(
            f"errors_a and errors_b must be aligned elementwise, got shapes "
            f"{a.shape} and {b.shape}. If they are not measured on the same "
            "units in the same order, a paired test is the wrong tool."
        )
    if a.ndim != 1:
        raise ValueError(f"expected 1-D per-unit errors, got {a.ndim}-D")
    n = a.size
    if n < 2:
        raise ValueError(f"need at least 2 units to bootstrap, got {n}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    differences = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    draws = differences[idx].mean(axis=1)

    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])

    return PairedResult(
        mean_difference=float(differences.mean()),
        low=float(low),
        high=float(high),
        confidence=confidence,
        n_units=n,
    )


@dataclass(frozen=True)
class SelectionResult:
    """What a sweep chose, and how that choice actually performed."""

    chosen: object
    train_score: float
    holdout_score: float
    incumbent: object | None
    incumbent_holdout_score: float | None
    all_train_scores: Mapping[object, float]
    lower_is_better: bool = True

    @property
    def optimism(self) -> float:
        """How much better the training score looked than reality.

        Always signed so that **positive means train flattered the candidate**,
        whichever direction the metric runs. This gap is what people report by
        accident when they tune and evaluate on the same data, so it is printed
        rather than left to be inferred.
        """
        if self.lower_is_better:
            return self.holdout_score - self.train_score
        return self.train_score - self.holdout_score

    def __str__(self) -> str:
        line = (
            f"chose {self.chosen}: train {self.train_score:.4f}, "
            f"holdout {self.holdout_score:.4f} (optimism {self.optimism:+.4f})"
        )
        if self.incumbent is not None and self.incumbent_holdout_score is not None:
            delta = self.incumbent_holdout_score - self.holdout_score
            line += (
                f"\nincumbent {self.incumbent}: holdout "
                f"{self.incumbent_holdout_score:.4f} (change {-delta:+.4f})"
            )
        return line


def select_on_train(
    candidates: Sequence[Candidate],
    train_score: Callable[[Candidate], float],
    holdout_score: Callable[[Candidate], float],
    *,
    lower_is_better: bool = True,
    incumbent: Candidate | None = None,
) -> SelectionResult:
    """Choose a candidate using training data only, then score it on holdout.

    The holdout scorer is called for the winner (and the incumbent) *after* the
    choice is made. It cannot influence the choice, because by construction it
    is not consulted until there is nothing left to decide.

    Args:
        candidates: The settings to sweep — thresholds, aggregation rules,
            post-processing variants.
        train_score: Scores a candidate on training data. Called for all.
        holdout_score: Scores a candidate on holdout. Called at most twice.
        lower_is_better: True for error metrics, False for accuracy-like ones.
        incumbent: The setting currently in production. On an exact tie this
            wins, so a sweep that found nothing does not churn production for
            a difference of zero.

    >>> result = select_on_train(
    ...     [0.3, 0.5, 0.7],
    ...     train_score=lambda t: abs(t - 0.5),
    ...     holdout_score=lambda t: abs(t - 0.52),
    ... )
    >>> result.chosen
    0.5
    """
    if not candidates:
        raise ValueError("no candidates to select from")

    scores = {c: float(train_score(c)) for c in candidates}

    def rank(candidate: Candidate) -> tuple[float, int]:
        value = scores[candidate] if lower_is_better else -scores[candidate]
        # Ties resolve toward the incumbent: changing production needs evidence,
        # and "exactly as good" is not evidence.
        return (value, 0 if candidate == incumbent else 1)

    chosen = min(candidates, key=rank)

    incumbent_holdout = (
        float(holdout_score(incumbent))
        if incumbent is not None and incumbent != chosen
        else None
    )

    return SelectionResult(
        chosen=chosen,
        train_score=scores[chosen],
        holdout_score=float(holdout_score(chosen)),
        incumbent=incumbent if incumbent != chosen else None,
        incumbent_holdout_score=incumbent_holdout,
        all_train_scores=scores,
        lower_is_better=lower_is_better,
    )
