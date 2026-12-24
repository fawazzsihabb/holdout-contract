"""holdout-contract — a test set you can prove, in Python and in JavaScript.

Quick start::

    from holdout_contract import HoldoutContract

    contract = HoldoutContract(pct=20)
    contract.is_holdout("patient-0417")        # -> bool, same answer everywhere
    train, holdout = contract.split(entity_ids)

See the README for why a hash beats a stored split file, and ``demo/`` for a
runnable demonstration of what grouped holdout is worth (+0.168 AUC of pure
illusion, on synthetic data where ground truth is known).

The core -- the contract, the splits and the verifier -- is stdlib-only, and
that is deliberate rather than incidental. The whole argument for hashing an ID
is that any process anywhere can answer "is this in the test set?" from the ID
alone; a serving system should not have to install numpy to find out. Only
``evaluate`` needs numpy, so it is imported lazily and ``pip install
holdout-contract`` stays dependency-free. ``tests/test_core_is_stdlib_only.py``
asserts this with numpy actually blocked, because the claim is easy to make and
easy to break -- a single eager import at the top of this file would undo it
silently.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from .contract import (
    PCT_DEFAULT,
    PCT_MAX,
    PCT_MIN,
    HoldoutContract,
    assert_disjoint,
    normalize_key,
)
from .split import group_folds, group_split, validation_mask
from .verify import Decision, Policy, Status, Verifier, VerificationReport, require_clean

if TYPE_CHECKING:  # pragma: no cover - for type checkers and editors only
    from .evaluate import (
        PairedResult,
        SelectionResult,
        paired_bootstrap,
        select_on_train,
    )

__version__ = "0.1.0"

# Names served from .evaluate, which needs numpy. Imported on first access so
# that the stdlib-only core stays importable without it.
_LAZY = {
    "paired_bootstrap": "evaluate",
    "PairedResult": "evaluate",
    "select_on_train": "evaluate",
    "SelectionResult": "evaluate",
    "scaffold_key": "chem",
    "scaffold_keys": "chem",
    "KEY_VERSION": "chem",
    "ACYCLIC_KEY": "chem",
}

# module -> the extra that installs what it needs
_EXTRAS = {"evaluate": "evaluate", "chem": "chem"}


def __getattr__(name: str) -> object:
    """Resolve the numpy-backed names on first use (PEP 562)."""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    try:
        module = importlib.import_module(f".{module_name}", __name__)
    except ImportError as exc:
        extra = _EXTRAS[module_name]
        needs = "numpy" if module_name == "evaluate" else "RDKit"
        raise ImportError(
            f"holdout_contract.{name} requires {needs}, which is not installed. "
            f"Install it with:  pip install 'holdout-contract[{extra}]'\n"
            "The rest of the library -- the contract, the splits and the "
            "verifier -- is stdlib-only and works without it."
        ) from exc

    value = getattr(module, name)
    globals()[name] = value  # cache, so this runs once
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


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
    "scaffold_key",
    "scaffold_keys",
    "KEY_VERSION",
    "ACYCLIC_KEY",
]
