"""holdout-contract — a test set you can prove, in Python and in JavaScript.

Quick start::

    from holdout_contract import HoldoutContract

    contract = HoldoutContract(pct=20)
    contract.is_holdout("patient-0417")        # -> bool, same answer everywhere
    train, holdout = contract.split(entity_ids)

See the README for why a hash beats a stored split file, and ``demo/`` for a
runnable demonstration of what grouped holdout is worth (+0.21 AUC of pure
illusion, on synthetic data where ground truth is known).
"""

from .contract import (
    PCT_DEFAULT,
    PCT_MAX,
    PCT_MIN,
    HoldoutContract,
    assert_disjoint,
    normalize_key,
)
from .evaluate import PairedResult, SelectionResult, paired_bootstrap, select_on_train
from .split import group_folds, group_split, validation_mask
from .verify import Decision, Policy, Status, Verifier, VerificationReport, require_clean

__version__ = "0.1.0"

__all__ = [
    "HoldoutContract",
    "normalize_key",
    "assert_disjoint",
    "PCT_DEFAULT",
    "PCT_MIN",
    "PCT_MAX",
    "validation_mask",
    "group_split",
    "group_folds",
    "Verifier",
    "VerificationReport",
    "Decision",
    "Status",
    "Policy",
    "require_clean",
    "paired_bootstrap",
    "PairedResult",
    "select_on_train",
    "SelectionResult",
]
