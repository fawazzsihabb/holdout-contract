"""The README says the core is stdlib-only. Prove it with numpy blocked.

This is the kind of claim that is true when written and false three commits
later, because breaking it takes one eager import and produces no symptom in a
dev environment where numpy is always installed.

It was in fact false when first written: `__init__.py` imported `.evaluate`
eagerly, so `import holdout_contract.contract` -- a module using nothing but
`hashlib` and `re` -- raised ImportError without numpy, and numpy was a hard
install dependency. These tests run each import in a subprocess with numpy
genuinely unimportable.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"

# Installed as a meta_path finder so the block applies to every import
# machinery path, not just `import numpy` at the top level.
_BLOCK_NUMPY = textwrap.dedent(
    """
    import sys

    class _BlockNumpy:
        def find_spec(self, name, path=None, target=None):
            if name == "numpy" or name.startswith("numpy."):
                raise ImportError("numpy is blocked by this test")
            return None

    sys.meta_path.insert(0, _BlockNumpy())
    """
)

STDLIB_ONLY_MODULES = [
    "holdout_contract",
    "holdout_contract.contract",
    "holdout_contract.split",
    "holdout_contract.verify",
]


def _run_without_numpy(body: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", _BLOCK_NUMPY + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=REPO,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )


def test_the_numpy_block_actually_blocks_numpy() -> None:
    """Guard the guard.

    If the blocker silently stopped working -- as it did once, by using the
    `find_module` API that Python 3.12 removed -- every test below would pass
    while importing a fully numpy-equipped interpreter, verifying nothing.
    """
    result = _run_without_numpy("import numpy")
    assert result.returncode != 0, "numpy imported despite the block; the guard is broken"
    assert "blocked by this test" in result.stderr, result.stderr


@pytest.mark.parametrize("module", STDLIB_ONLY_MODULES)
def test_core_module_imports_without_numpy(module: str) -> None:
    result = _run_without_numpy(f"import {module}; print('ok')")
    assert result.returncode == 0, (
        f"{module} cannot be imported without numpy:\n{result.stderr}"
    )
    assert "ok" in result.stdout


def test_the_predicate_works_without_numpy() -> None:
    """Importing is not enough -- the thing has to answer."""
    result = _run_without_numpy(
        """
        from holdout_contract import HoldoutContract, group_folds, validation_mask
        c = HoldoutContract(pct=20)
        print(c.is_holdout("patient-0417"), c.realised_pct(["a", "b", "c"]) >= 0.0,
              group_folds(["a"])[0] in range(5), validation_mask(["a"])[0] in (True, False))
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "True", "True", "True"], result.stdout


def test_evaluate_raises_a_useful_error_without_numpy() -> None:
    """The lazy import must fail loudly and say what to install."""
    result = _run_without_numpy(
        """
        import holdout_contract
        try:
            holdout_contract.paired_bootstrap
        except ImportError as exc:
            print(exc)
        else:
            print("NO ERROR RAISED")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "NO ERROR RAISED" not in result.stdout
    assert "requires numpy" in result.stdout
    assert "holdout-contract[evaluate]" in result.stdout, (
        f"the error should name the extra to install; got:\n{result.stdout}"
    )


def test_chem_raises_a_useful_error_without_rdkit() -> None:
    """Same contract as evaluate/numpy, for chem/RDKit."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import sys

                class _BlockRDKit:
                    def find_spec(self, name, path=None, target=None):
                        if name == "rdkit" or name.startswith("rdkit."):
                            raise ImportError("rdkit is blocked by this test")
                        return None

                sys.meta_path.insert(0, _BlockRDKit())

                import holdout_contract
                print("core imported ok")

                # Unlike evaluate/numpy, chem imports RDKit inside the call
                # rather than at module scope, so referencing the name is fine
                # and DERIVING a key is what fails. Assert the call.
                fn = holdout_contract.scaffold_key
                print("attribute access ok")
                try:
                    fn("c1ccccc1")
                except ImportError as exc:
                    print(exc)
                else:
                    print("NO ERROR RAISED")
                """
            ),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=REPO,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0, result.stderr
    assert "core imported ok" in result.stdout
    assert "attribute access ok" in result.stdout
    assert "NO ERROR RAISED" not in result.stdout
    assert "requires RDKit" in result.stdout, result.stdout
    assert "holdout-contract[chem]" in result.stdout, (
        f"the error should name the extra to install; got:\n{result.stdout}"
    )


def test_unknown_attributes_still_raise_attribute_error() -> None:
    """A module __getattr__ must not turn typos into ImportErrors."""
    import holdout_contract

    with pytest.raises(AttributeError, match="no attribute 'no_such_name'"):
        holdout_contract.no_such_name


def test_lazy_names_are_still_exported() -> None:
    """Lazy loading must not silently drop anything from the public API."""
    import holdout_contract

    for name in holdout_contract.__all__:
        assert hasattr(holdout_contract, name), f"{name} is in __all__ but not importable"

    assert set(holdout_contract.__dir__()) == set(holdout_contract.__all__)


def test_numpy_is_not_a_hard_dependency() -> None:
    """The packaging metadata must match the claim."""
    tomllib = pytest.importorskip("tomllib" if sys.version_info >= (3, 11) else "tomli")
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))

    hard = config["project"].get("dependencies", [])
    assert not any("numpy" in d for d in hard), (
        f"numpy is a hard dependency {hard}; it belongs in an optional extra"
    )

    extras = config["project"]["optional-dependencies"]
    assert any("numpy" in d for d in extras.get("evaluate", [])), (
        "numpy should be installable via the 'evaluate' extra"
    )
