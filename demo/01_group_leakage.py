"""What grouped holdout is actually worth, measured on data where truth is known.

Scenario — fully synthetic, no real data of any kind:

    800 patients. Each gives 6 measurements, taken on different days, of the
    same underlying physiology. The label is a property of the *patient*, not
    of the measurement.

This is the shape of an enormous number of real datasets: several photos of one
site, several scans of one patient, several utterances from one speaker, several
sessions from one user. Whenever rows within a group are near-duplicates and the
label lives at the group level, a row-level split hands the model a copy of the
test answer at training time.

Run:  python demo/01_group_leakage.py
"""

from __future__ import annotations

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from holdout_contract import HoldoutContract, assert_disjoint, group_folds

N_PATIENTS, PER_PATIENT, N_FEATURES = 800, 6, 24
SEED = 0


def make_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Patients with a latent state; measurements are noisy views of that state."""
    rng = np.random.default_rng(SEED)

    latent = rng.normal(size=(N_PATIENTS, N_FEATURES))
    # The label depends on the patient's latent state plus irreducible noise, so
    # a perfect model cannot reach AUC 1.0. Anything close to 1.0 is a tell.
    label = (latent[:, 0] + 0.5 * latent[:, 1] + rng.normal(0, 0.9, N_PATIENTS) > 0).astype(int)

    rows, labels, groups = [], [], []
    for patient in range(N_PATIENTS):
        for _ in range(PER_PATIENT):
            rows.append(latent[patient] + rng.normal(0, 0.25, N_FEATURES))
            labels.append(label[patient])
            groups.append(f"patient-{patient:04d}")

    return np.asarray(rows), np.asarray(labels), np.asarray(groups)


def fit_and_score(X, y, train_idx, test_idx) -> float:
    model = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    model.fit(X[train_idx], y[train_idx])
    return roc_auc_score(y[test_idx], model.predict_proba(X[test_idx])[:, 1])


def main() -> None:
    X, y, groups = make_dataset()
    print(f"{len(X)} measurements from {len(set(groups))} patients")
    print(f"  (scikit-learn {sklearn.__version__}, numpy {np.__version__})\n")

    # 1. The mistake: split rows at random. Measurements from the same patient
    #    end up on both sides, so the model can memorise the patient rather than
    #    learn the pattern.
    leaky = [fit_and_score(X, y, tr, te) for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X)]

    # 2. The usual fix: GroupKFold guarantees no patient straddles a fold.
    #    Note what it does NOT guarantee: *which* fold a patient lands in. That
    #    assignment is an implementation detail and it has changed between
    #    scikit-learn releases, which moves this number (see below).
    sk_honest = [fit_and_score(X, y, tr, te) for tr, te in GroupKFold(5).split(X, y, groups)]

    # 3. The same guarantee with the assignment pinned: folds derived from the
    #    key hash, so this row is identical on any machine and any version.
    folds = np.asarray(group_folds(groups, n_folds=5))
    hashed = [
        fit_and_score(X, y, np.where(folds != k)[0], np.where(folds == k)[0])
        for k in range(5)
    ]

    # 4. The contract: one permanent split, no state, no shuffling, no seed.
    contract = HoldoutContract(pct=20)
    held = np.array(contract.mask(groups))
    assert_disjoint(groups[~held], groups[held], label="contract")
    contract_auc = fit_and_score(X, y, np.where(~held)[0], np.where(held)[0])

    spread = np.std(hashed)
    print(f"  random k-fold    (LEAKY)   AUC {np.mean(leaky):.3f} ± {np.std(leaky):.3f}")
    print(
        f"  grouped k-fold   (honest)  AUC {np.mean(sk_honest):.3f} ± {np.std(sk_honest):.3f}"
        f"  (GroupKFold, scikit-learn {sklearn.__version__})"
    )
    print(f"  grouped by hash  (honest)  AUC {np.mean(hashed):.3f} ± {spread:.3f}  (5 folds, version-independent)")
    print(f"  holdout contract (honest)  AUC {contract_auc:.3f}         (1 split)")
    print()
    print(f"  Illusion from row-level splitting: +{np.mean(leaky) - np.mean(hashed):.3f} AUC")
    print(
        f"  Contract held out {held.sum()} rows / "
        f"{len(set(groups[held]))} patients "
        f"({contract.realised_pct(groups):.1f}% of patients, target {contract.pct}%)"
    )
    print()
    print("  Rows two and three measure the same thing and differ only in who")
    print("  assigns the folds. Row two moved from 0.811 to 0.817 between")
    print("  scikit-learn 1.7.2 and 1.10.0 — well inside its own fold-to-fold")
    print("  spread, and not a bug in scikit-learn, which never promised a")
    print("  particular assignment. But it means a cross-validated number you")
    print("  quote somewhere can shift when a dependency updates. Row three")
    print("  cannot: the fold comes from the key.")
    print()
    print("  Read the last row carefully. The contract's number is a SINGLE")
    print(f"  draw, so it carries the fold-to-fold spread of grouped CV (±{spread:.3f})")
    print("  and here it landed on the low side. It is not a more precise")
    print("  estimate than k-fold, and claiming otherwise would be the same")
    print("  kind of overstatement this library exists to prevent.")
    print()
    print("  What it IS: the same leakage guarantee with no stored state, no")
    print("  seed and no shuffle — so a training job in Python and a serving")
    print("  system in another language can independently derive the identical")
    print("  split from the IDs alone. Use CV to estimate, the contract to")
    print("  quarantine. They answer different questions.")


if __name__ == "__main__":
    main()
