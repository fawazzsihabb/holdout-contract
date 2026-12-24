"""The same leakage, on real molecules, with a real measured label.

Demo 01 proves the point on synthetic patients where ground truth is known by
construction. This one runs it on medicinal chemistry, because the group
structure that makes grouped splitting necessary is the normal state of a
drug-discovery dataset: compounds are made in *series* around a shared core,
and dozens of analogues of one scaffold differ only in a substituent.

Split those rows at random and the model is asked to predict a molecule whose
near-twins it has already been trained on. It does well, and the number means
nothing about the next series.

Data: RDKit's own bundled ChEMBL set (Contrib/FreeWilson/data/CHEMBL2321810),
1017 compounds with measured activities. Nothing is downloaded and nothing is
committed to this repository -- the file arrives with `pip install rdkit` and
is read from site-packages, the same way any dependency's package data is.

Run:  pip install 'holdout-contract[demo]' && python demo/03_scaffold_leakage.py
"""

from __future__ import annotations

import hashlib
import os
import sys

import numpy as np

try:
    from rdkit import Chem, RDConfig, RDLogger, rdBase
    from rdkit.Chem import rdFingerprintGenerator
except ImportError:
    # 77 is the long-standing "skip this test" convention. The README quotes
    # this demo's output, and tests/test_readme_is_true.py asserts those lines
    # really appear in its stdout -- so a plain exit(1) here would read as a
    # broken demo rather than an absent optional dependency. CI installs the
    # dev extra, which includes RDKit, so CI never takes this path; a test
    # asserts that, so the demo cannot quietly stop being exercised.
    print("This demo needs RDKit:  pip install 'holdout-contract[chem]'")
    sys.exit(77)

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

from holdout_contract import HoldoutContract, assert_disjoint, group_folds, scaffold_keys

RDLogger.DisableLog("rdApp.*")  # its parse warnings carry wall-clock timestamps

SEED, N_FOLDS, N_BITS = 0, 5, 1024
DATA = os.path.join(RDConfig.RDContribDir, "FreeWilson", "data")


def load() -> tuple[list[str], np.ndarray]:
    """Read the bundled SMILES and their measured activities."""
    smi_path = os.path.join(DATA, "CHEMBL2321810.smi")
    act_path = os.path.join(DATA, "CHEMBL2321810_act.csv")
    for path in (smi_path, act_path):
        if not os.path.exists(path):
            print(f"RDKit is installed but its Contrib data is missing:\n  {path}")
            sys.exit(77)

    activity: dict[str, float] = {}
    with open(act_path) as handle:
        header = handle.readline()
        for line in handle:
            parts = line.strip().split(",")
            if len(parts) >= 2:
                activity[parts[0]] = float(parts[1])

    smiles, values = [], []
    with open(smi_path) as handle:
        for line in handle:
            parts = line.split()
            if len(parts) >= 2 and parts[1] in activity:
                smiles.append(parts[0])
                values.append(activity[parts[1]])

    # Sort by SMILES so row order is fixed. Fold assignment here comes from the
    # key hash and so does not depend on order, but the featuriser and the
    # forest do, and a demo whose output is quoted must not move.
    order = sorted(range(len(smiles)), key=lambda i: smiles[i])
    return [smiles[i] for i in order], np.asarray([values[i] for i in order])


def featurise(smiles: list[str]) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
    rows = [gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles]
    return np.asarray(rows, dtype=np.uint8)


def cross_validate(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> list[float]:
    scores = []
    for fold in range(N_FOLDS):
        test = folds == fold
        model = RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)
        model.fit(X[~test], y[~test])
        scores.append(r2_score(y[test], model.predict(X[test])))
    return scores


def main() -> None:
    smiles, y = load()
    keys = scaffold_keys(smiles)
    X = featurise(smiles)

    digest = hashlib.sha256("\n".join(keys).encode()).hexdigest()
    print(f"{len(smiles)} compounds, {len(set(keys))} Bemis-Murcko scaffolds")
    print(f"  (RDKit {rdBase.rdkitVersion}, scaffold-key digest {digest[:16]})\n")

    sizes = sorted((keys.count(k) for k in set(keys)), reverse=True)
    in_series = sum(n for n in sizes if n > 1)
    print(f"  {in_series} of {len(smiles)} compounds ({100 * in_series / len(smiles):.1f}%) sit in a")
    print(f"  multi-member series. Largest series: {sizes[0]} compounds.\n")

    # Folds from the molecule itself: every compound is its own group, so
    # analogues of one scaffold are spread across folds exactly as a random
    # split would spread them.
    by_molecule = np.asarray(group_folds(smiles, n_folds=N_FOLDS))
    # Folds from the scaffold: a whole series moves together.
    by_scaffold = np.asarray(group_folds(keys, n_folds=N_FOLDS))

    leaky = cross_validate(X, y, by_molecule)
    honest = cross_validate(X, y, by_scaffold)

    # Two decimals, deliberately. The scaffold KEYS are byte-identical across
    # RDKit versions -- a test pins their digest -- but the forest's R² is not
    # identical across scikit-learn versions: 0.731/0.624 under 1.10.0 against
    # 0.732/0.624 under 1.7.2. Printing three decimals would state a precision
    # these numbers do not have, and CI would catch the README quoting it.
    # Report to the precision that reproduces.
    print(f"  split by molecule (LEAKY)   R² {np.mean(leaky):.2f} ± {np.std(leaky):.2f}")
    print(f"  split by scaffold (honest)  R² {np.mean(honest):.2f} ± {np.std(honest):.2f}")
    print()
    print(f"  Optimism from ignoring the series: +{np.mean(leaky) - np.mean(honest):.2f} R²")

    contract = HoldoutContract(pct=20)
    held = np.array(contract.mask(keys))
    assert_disjoint(np.asarray(keys)[~held], np.asarray(keys)[held], label="scaffold contract")
    print(
        f"  Contract held out {held.sum()} compounds / "
        f"{len(set(np.asarray(keys)[held]))} scaffolds "
        f"({contract.realised_pct(keys):.1f}% of scaffolds, target {contract.pct}%)"
    )
    print()
    print("  Note the two realised percentages differ: the contract targets a")
    print("  share of SCAFFOLDS, and scaffold series are very unevenly sized, so")
    print("  the share of COMPOUNDS held out is a different number. Report both,")
    print("  or report the one your metric is averaged over.")
    print()
    print("  Those R² values are printed to two decimals on purpose. The scaffold")
    print("  keys are byte-identical across RDKit versions and a test pins their")
    print("  digest, but the forest's R² moves in the third decimal between")
    print("  scikit-learn versions. Quoting three would claim a precision these")
    print("  numbers do not have. The split is reproducible; the score is an")
    print("  estimate, and saying so costs nothing.")
    print()
    print("  The key is hex, not SMILES, and that is not cosmetic. normalize_key()")
    print("  casefolds, and SMILES encodes aromaticity in case, so a bare scaffold")
    print("  SMILES would put benzene and cyclohexane in the same holdout group.")
    print("  See src/holdout_contract/chem.py for the measured collision count.")


if __name__ == "__main__":
    main()
