"""Tuning a decision rule without lying to yourself about the result.

A model emits scores; a *decision rule* turns those scores into an action. The
rule has knobs — a threshold, an aggregation, a minimum confidence — and sweeping
them is often the cheapest accuracy win available, because it needs no retraining.

It is also where honest evaluation most often dies. Sweep 24 variants, report the
best one's number, and you have reported the maximum of 24 noisy draws. That
number is biased upward by an amount nobody measured, and it will not survive
contact with production.

This demo does the same sweep twice:

    * once the tempting way, selecting on the holdout and reporting that score
    * once honestly, selecting on train and reporting the holdout score

and then asks whether the honest improvement is larger than the noise.

Run:  python demo/02_honest_tuning.py
"""

from __future__ import annotations

import numpy as np

from holdout_contract import HoldoutContract, paired_bootstrap, select_on_train

SEED = 0
N_PATIENTS, PER_PATIENT = 400, 4
INCUMBENT = 0.50
CANDIDATES = [round(0.20 + 0.05 * i, 2) for i in range(13)]  # 0.20 .. 0.80


def make_scored_data():
    """Model scores and true labels for repeated measurements per patient."""
    rng = np.random.default_rng(SEED)
    groups, scores, labels = [], [], []

    for patient in range(N_PATIENTS):
        key = f"patient-{patient:04d}"
        truth = rng.integers(0, 2)
        # The model is informative but miscalibrated: the optimal threshold is
        # nowhere near 0.5, which is exactly why anyone sweeps it.
        centre = 0.74 if truth else 0.56
        for _ in range(PER_PATIENT):
            groups.append(key)
            scores.append(float(np.clip(rng.normal(centre, 0.13), 0, 1)))
            labels.append(int(truth))

    return np.array(groups), np.array(scores), np.array(labels)


def error_per_patient(groups, scores, labels, threshold, keys):
    """Per-patient error, so the bootstrap resamples patients rather than rows."""
    errors = []
    for key in keys:
        rows = groups == key
        predicted = (scores[rows] >= threshold).astype(int)
        errors.append(float(np.mean(predicted != labels[rows])))
    return np.array(errors)


def main() -> None:
    groups, scores, labels = make_scored_data()
    contract = HoldoutContract(pct=20)

    all_keys = sorted(set(groups))
    train_keys = [k for k in all_keys if not contract.is_holdout(k)]
    holdout_keys = [k for k in all_keys if contract.is_holdout(k)]
    print(f"{len(train_keys)} patients to tune on, {len(holdout_keys)} held out\n")

    def train_error(t: float) -> float:
        return float(error_per_patient(groups, scores, labels, t, train_keys).mean())

    def holdout_error(t: float) -> float:
        return float(error_per_patient(groups, scores, labels, t, holdout_keys).mean())

    # --- The tempting way -------------------------------------------------
    cheat_threshold = min(CANDIDATES, key=holdout_error)
    cheat_score = holdout_error(cheat_threshold)
    print("  Selecting on the holdout (WRONG):")
    print(f"    threshold {cheat_threshold:.2f} -> holdout error {cheat_score:.4f}")
    print("    ...which is the minimum of 13 noisy draws, not an estimate of anything.\n")

    # --- The honest way ---------------------------------------------------
    result = select_on_train(
        CANDIDATES,
        train_score=train_error,
        holdout_score=holdout_error,
        incumbent=INCUMBENT,
    )
    print("  Selecting on train, reporting holdout (HONEST):")
    for line in str(result).splitlines():
        print(f"    {line}")

    print(f"\n    Selection bias avoided: {cheat_score - result.holdout_score:+.4f}")
    print("    (how much better the cheating number looked)\n")

    # --- Is the honest gain real? ----------------------------------------
    incumbent_errors = error_per_patient(groups, scores, labels, INCUMBENT, holdout_keys)
    chosen_errors = error_per_patient(groups, scores, labels, result.chosen, holdout_keys)
    comparison = paired_bootstrap(incumbent_errors, chosen_errors, n_resamples=2000, seed=SEED)

    print(f"  Incumbent {INCUMBENT:.2f} vs chosen {result.chosen:.2f}, on holdout patients:")
    print(f"    {comparison}")
    print()
    if comparison.significant:
        print("  -> Ship it. The interval excludes zero on data that never touched tuning.")
    else:
        print("  -> Do not ship. The sweep found a number, not an improvement;")
        print("     keep the incumbent until there is evidence that clears the noise.")


if __name__ == "__main__":
    main()
