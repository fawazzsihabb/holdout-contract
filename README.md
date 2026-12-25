# holdout-contract

**A test set you can prove — deterministic, grouped, and identical in Python and JavaScript.**

Most leakage isn't exotic. It's a row-level split on data whose rows come in groups, or a test set that lives in a file the serving system has never heard of. Both are invisible: your metrics look *better*, nothing throws, and you find out in production.

This library makes holdout membership a pure function of the entity ID:

```python
is_holdout(key) = int(sha1(normalize(key))[:8], 16) % 100 < pct
```

No stored split. No seed to lose. No file to sync between a training job and a serving system.

---

## What that buys you

Run `python demo/01_group_leakage.py` — 800 synthetic patients, 6 measurements each, label attached to the *patient*:

```
  random k-fold    (LEAKY)   AUC 0.988 ± 0.001
  grouped by hash  (honest)  AUC 0.821 ± 0.037  (5 folds, version-independent)
  holdout contract (honest)  AUC 0.775         (1 split)

  Illusion from row-level splitting: +0.168 AUC
  Contract held out 990 rows / 165 patients (20.6% of patients, target 20%)
```

**0.988 is a mirage.** The model memorised patients it had already seen from a different angle. Nothing in the pipeline could have told you — the only symptom is a number that looks great.

That last line is a *single* draw, so it carries grouped CV's fold-to-fold spread (±0.037) and here it landed low. It is not a more precise estimate than k-fold, and the demo says so rather than quietly banking the flattering reading. **Use CV to estimate; use the contract to quarantine.** Different questions.

### A number that moved

The demo prints one more row than is quoted above — scikit-learn's own `GroupKFold` — and that row is left out of the quote on purpose, because it is not stable:

| | scikit-learn 1.7.2 | scikit-learn 1.10.0 |
|---|---|---|
| `GroupKFold` | AUC 0.811 ± 0.025 | **AUC 0.817 ± 0.021** |
| folds from the key hash | AUC 0.821 ± 0.037 | AUC 0.821 ± 0.037 |
| holdout contract | AUC 0.775 | AUC 0.775 |

This was not a planned demonstration. CI runs the demos on Python 3.10–3.13, pip resolves a different scikit-learn for 3.10, and the test that pins the README's numbers to the demos' real output went red on exactly one matrix cell.

`GroupKFold` guarantees that no entity straddles a fold — the part that matters for leakage — but it never promised *which* fold an entity lands in, and that assignment changed between releases. The shift is well inside the measurement's own spread and is not a bug. It does mean that a cross-validated figure quoted in a README or a paper can move when a dependency updates, with nothing in the pipeline to tell you.

Folds derived from the key hash can't move, so `group_folds` is in the library: same grouping guarantee, assignment pinned to the key. Every other line of that demo is byte-identical across both versions.

### Four properties that a shuffled split doesn't have

| | Why it matters |
|---|---|
| **Stateless** | Any process, any language, any machine answers identically from the ID alone. |
| **Order-independent** | New entities never move existing ones. A model trained last month is still evaluable today. |
| **Monotone** | Raising `pct` only ever *adds*. Tightening 20% → 30% can't retroactively contaminate anything. |
| **Grouped** | Every row of an entity lands on the same side. This is the actual leakage defence. |

Shrinking is refused outright, because entities released back into training may already have been used to evaluate — contamination that leaves no trace:

```python
HoldoutContract(30).widened_to(20)   # ValueError: refusing to shrink the holdout
```

---

## The same thing, on real molecules

Synthetic patients prove the mechanism. `demo/03_scaffold_leakage.py` runs it on medicinal chemistry, where group structure is the normal state of the data: compounds are made in *series* around a shared core, so dozens of analogues differ only in a substituent. Split those rows at random and the model predicts molecules whose near-twins it trained on.

```
  split by molecule (LEAKY)   R² 0.73 ± 0.03
  split by scaffold (honest)  R² 0.62 ± 0.06

  Optimism from ignoring the series: +0.11 R²
  Contract held out 274 compounds / 57 scaffolds (20.5% of scaffolds, target 20%)
```

Two decimals, deliberately. The scaffold *keys* are byte-identical across RDKit versions — a test pins their SHA-256 — but the forest's R² is not identical across scikit-learn versions:

| | sklearn 1.7.2 | sklearn 1.10.0 |
|---|---|---|
| split by molecule | 0.732 ± 0.032 | 0.731 ± 0.033 |
| split by scaffold | 0.624 ± 0.063 | 0.624 ± 0.061 |
| scaffold-key digest | `574e8aa6310144c7` | `574e8aa6310144c7` |

Quoting three decimals would claim a precision these numbers don't have — and CI caught the README doing exactly that, on the one matrix cell that resolves the older scikit-learn. **The split is reproducible; the score is an estimate.**

1017 ChEMBL compounds with measured activities, 278 Bemis-Murcko scaffolds, 83.7% of them in a multi-member series. The data arrives with `pip install rdkit` and is read from site-packages — nothing is downloaded at runtime and not one byte of molecular data is committed here.

### Why the key is hex and not a SMILES string

The obvious implementation — `is_holdout(murcko_scaffold_smiles)` — is silently wrong, and this is the part worth copying if you build something similar.

`normalize_key` **casefolds**. SMILES encodes aromaticity in letter case.

```python
normalize_key("c1ccccc1") == normalize_key("C1CCCCC1")   # True — benzene, cyclohexane
```

Benzene and cyclohexane are the same entity to this contract, in both languages. Across RDKit's bundled NCI 5K set that merges 1069 scaffolds into 1047 keys — 22 collisions, every one an aromatic/saturated pair: naphthalene with decalin, pyridine with piperidine, furan with tetrahydrofuran.

The direction is conservative for leakage, because over-grouping can't make an entity straddle a split. That is exactly what makes it dangerous: nothing throws, and every group count and realised percentage is computed on a key the contract then quietly mangles.

Casefolding is correct for the human-entered IDs the contract was built for, so `scaffold_key` fixes it on its own side — returning lowercase hex behind a `murcko-v1:` prefix, which survives `casefold` unchanged. The contract is untouched; it still just hashes a string.

```python
from holdout_contract import scaffold_key

scaffold_key("CC(=O)Oc1ccccc1C(=O)O")   # 'murcko-v1:8448043181b9a6b0'  (aspirin)
scaffold_key("Cc1ccccc1")               # 'murcko-v1:8448043181b9a6b0'  — same series
scaffold_key("C1CCCCC1")                # 'murcko-v1:9970801bfb1ef5d1'  — not benzene
```

The prefix earns its place twice: it namespaces molecular keys against IDs from other sources, and it versions the derivation, so a future change to Murcko perception is a visible migration rather than a silent re-split of a test set you have already published numbers against. A test pins the SHA-256 of all 1017 keys for exactly that reason — measured identical under RDKit 2026.9.2 and 2026.9.3, which matters because RDKit ships no cp310 wheel for 2026.9.3, so CI's Python 3.10 job runs 2026.9.2.

Two further traps, both handled explicitly rather than silently:

- **Acyclic molecules have no Murcko scaffold.** RDKit returns `""`, and 23% of its own NCI set is acyclic — so a naive key puts a quarter of the corpus in one indivisible group that flips into holdout all at once as `pct` widens. `scaffold_key` **raises** by default; `acyclic="group"` or `acyclic="individual"` are explicit opt-ins.
- **Unparsable SMILES returns `None`, it does not raise.** Unchecked, that surfaces as an opaque `AttributeError` inside RDKit. `strict=True` (the default) raises with the offending string.

Enantiomers deliberately share a key: `includeChirality` stays at RDKit's default of `False`, because with it on, a stereocentre inside the scaffold is preserved and enantiomers can land on *opposite* sides of the split — leakage in the other direction.

---

## The contract is enforced, not promised

Two implementations of one predicate will drift. The only question is whether you learn it from a test or from a quietly poisoned model six months later.

`tests/vectors.json` is the contract written as data; both language suites assert against it. On top of that, `tests/test_parity.py` fuzzes 2,000 generated keys × 4 percentages through Python *and* through a `node` subprocess, comparing every answer.

Both layers earn their place, and I know because I mutated the JS implementation and recorded what caught what:

| Mutation | Fixed vectors (first pass) | Fuzzing | Fixed vectors (now) |
|---|---|---|---|
| drop whitespace collapse in `normalizeKey` | caught | caught | caught |
| `<` → `<=` in `isHoldout` | **missed** | caught | caught |
| 8 → 7 hex chars in `bucketOf` | caught | caught | caught |

The off-by-one initially survived every hand-written vector, because none of them had `bucket == pct` — the only input where `<` and `<=` differ. Fuzzing caught it; the fix was to add four boundary vectors that pin the comparison exactly, so now both suites catch it independently.

That is the useful half of mutation testing: not the mutants it kills, but the one it doesn't.

Both languages have their own suite — **161 Python tests, 14 JavaScript tests** — and both assert against the same `vectors.json`. CI runs both runtimes **in the same job** and fails if any parity test *skips*; a parity suite that silently skips is a false green, which is worse than not having one.

---

## Honest tuning

A decision rule's knobs — threshold, aggregation, minimum confidence — are often the cheapest accuracy win available, and the easiest place to fool yourself. Sweep 24 variants, report the winner's score, and you've reported the maximum of 24 noisy draws.

`select_on_train` makes that structurally impossible: the holdout scorer isn't called until the choice is already made. From `demo/02_honest_tuning.py`:

```
  Selecting on the holdout (WRONG):
    threshold 0.70 -> holdout error 0.2212
    ...which is the minimum of 13 noisy draws, not an estimate of anything.

  Selecting on train, reporting holdout (HONEST):
    chose 0.65: train 0.2624, holdout 0.2468 (optimism -0.0156)
    incumbent 0.5: holdout 0.4038 (change -0.1571)

    Selection bias avoided: -0.0256

  Incumbent 0.50 vs chosen 0.65, on holdout patients:
    difference +0.1571 [+0.0737, +0.2405] (95% CI, n=78) — significant
```

`paired_bootstrap` resamples **units, not predictions**, preserving the pairing between the two models. That's what makes the interval tight enough to detect a consistent small edge buried in large between-unit variance — `tests/` asserts exactly that case.

Ties resolve toward the incumbent. A sweep that found nothing shouldn't churn production.

---

## Fail closed

Real pipelines leak records that have lost their entity key — renamed by hand, exported by an older tool, arrived by a different route. For those, "is this in my test set?" is genuinely unanswerable.

The instinct is to let them through. That instinct is what contaminates test sets. The cost is asymmetric: a dropped record costs a little training signal; a leaked one invalidates every number you will report.

```python
verifier = Verifier(contract=HoldoutContract(20),
                    known_holdout_ids=manifest_ids,
                    known_holdout_hashes=manifest_hashes)

report = verifier.verify(records)
report.summary()      # '1 train / 1 holdout / 1 dropped — clean'
require_clean(report, what="model-v3")    # raises if anything unverifiable got in
```

Signals are checked most-reliable-first — content hash, then manifest ID, then entity key — and *any* positive match routes to holdout. The content hash is the one that matters most in practice: it catches a holdout record copied out, renamed, and fed back as "new" data.

The escape hatch is loud. `Policy.USE_AND_TAINT` admits unverifiable records and permanently sets `clean=False`, so contamination propagates with the artifact instead of evaporating at the end of the session.

---

## Install

> **Not published yet.** Both names are free on PyPI and npm and the release
> workflows are in place, but no `v*` tag has been pushed, so the two commands
> below do not work today. Until then: `pip install git+https://github.com/fawazzsihabb/holdout-contract`.

```bash
pip install holdout-contract        # Python
npm install holdout-contract        # JavaScript
```

```python
from holdout_contract import HoldoutContract

contract = HoldoutContract(pct=20)
contract.is_holdout("patient-0417")        # False
train, holdout = contract.split(entity_ids)
contract.realised_pct(entity_ids)          # report this, not pct
```

```javascript
const { isHoldout } = require('holdout-contract');
isHoldout('patient-0417', 20);             // false — same answer, same bytes
```

`pip install holdout-contract` pulls in **nothing** — no numpy, no transitive anything. That is deliberate: the argument for hashing an ID is that any process anywhere can answer "is this in the test set?" from the ID alone, and a serving system should not need a numerics stack to find out. `numpy` is loaded lazily and only by `evaluate`:

```bash
pip install 'holdout-contract[evaluate]'   # + numpy, for paired_bootstrap / select_on_train
pip install 'holdout-contract[demo]'       # + scikit-learn, to run demo/
```

Reaching a numpy-backed name without it raises an `ImportError` naming the extra, rather than failing at the top of the file. `tests/test_core_is_stdlib_only.py` asserts all of this in a subprocess with numpy genuinely unimportable — the claim takes one eager import to break and produces no symptom in a dev environment where numpy is always present. It was false when first written, for exactly that reason.

```bash
pip install -e ".[dev]" && pytest -v     # 161 Python tests
npm ci && npm test                       # 14 JavaScript tests
```

Releases publish to both registries from a pushed `v*` tag via Trusted Publishing (OIDC) — no API tokens stored anywhere. See [RELEASING.md](RELEASING.md).

---

## When not to use this

- **Time-series.** If your test set must be *later* than training, hashing IDs is wrong — split on time.
- **Tiny datasets.** Below ~50 entities the realised percentage drifts badly from the target. `realised_pct` will tell you; `group_split` refuses an empty side outright.
- **Deliberately rotating test sets.** The contract is built so membership never changes. That's the point, and it's the wrong tool if you want otherwise.
- **Non-ASCII entity IDs.** Python's `casefold()` and JavaScript's `toLowerCase()` differ on a few exotic characters (German ß, Cherokee). The fuzz test covers the ASCII alphanumeric-plus-separators alphabet that real IDs use. Outside that, test before trusting.

A note on `sha1`: it's a portable fixed hash here, not a security primitive. Python's built-in `hash()` is salted per process and would give a different split every run; language-native hashes differ across runtimes. Portability is the whole requirement.

## License

MIT.
