"""Fail-closed verification: when you cannot prove a record is safe, don't use it.

The hash contract answers cleanly for any record that carries its entity key.
Real pipelines leak records that have lost theirs — a file renamed by hand, an
export from an older tool version, a copy that arrived through a different
route. For those, "is this in my test set?" is genuinely unanswerable.

The instinct is to let them through, because they are usually fine and dropping
data feels wasteful. That instinct is what contaminates test sets. The cost is
asymmetric: a dropped record costs you a little training signal, while a leaked
one silently invalidates every number you will report.

So the default here is to drop, and the escape hatch is *loud*: taking it marks
the resulting artifact ``clean=False``, which downstream consumers are expected
to refuse. Contamination becomes a property that propagates with the artifact
rather than a fact that evaporates at the end of the session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping, Sequence

from .contract import HoldoutContract, normalize_key

__all__ = ["Status", "Decision", "Verifier", "VerificationReport"]


class Status(str, Enum):
    """Where a record may be used."""

    TRAIN = "train"
    HOLDOUT = "holdout"
    UNVERIFIABLE = "unverifiable"


class Policy(str, Enum):
    """What to do with records whose status cannot be established."""

    DROP = "drop"
    """Discard them. The artifact stays clean. This is the default."""

    USE_AND_TAINT = "use_and_taint"
    """Use them, and mark the artifact ``clean=False`` for good."""


@dataclass(frozen=True)
class Decision:
    """Why a single record was routed where it was."""

    record_id: str
    status: Status
    reason: str


@dataclass
class VerificationReport:
    """Outcome of verifying a batch of records."""

    train: list[str] = field(default_factory=list)
    holdout: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    clean: bool = True
    """False once any unverifiable record has been admitted to training.

    Persist this alongside the artifact. A consumer that cannot see a ``True``
    here should assume contamination, not absence of evidence.
    """

    def summary(self) -> str:
        state = "clean" if self.clean else "TAINTED"
        return (
            f"{len(self.train)} train / {len(self.holdout)} holdout / "
            f"{len(self.dropped)} dropped — {state}"
        )


@dataclass
class Verifier:
    """Route records to train or holdout using every signal available.

    Signals are checked in order of reliability, and *any* positive match sends
    the record to holdout. The asymmetry is deliberate: a false positive costs
    one training record, a false negative costs the validity of the evaluation.

    Args:
        contract: The hash contract, used when a record carries its entity key.
        known_holdout_ids: Explicit record IDs from a published manifest.
        known_holdout_hashes: Content hashes of known holdout records, which
            catch byte-identical copies that arrived under a different name.
        policy: What to do with records that match nothing and carry no key.
    """

    contract: HoldoutContract
    known_holdout_ids: frozenset[str] = frozenset()
    known_holdout_hashes: frozenset[str] = frozenset()
    policy: Policy = Policy.DROP

    def __post_init__(self) -> None:
        self.known_holdout_ids = frozenset(
            normalize_key(i) for i in self.known_holdout_ids
        )
        self.known_holdout_hashes = frozenset(
            str(h).strip().lower() for h in self.known_holdout_hashes
        )

    def _classify(self, record: Mapping[str, object]) -> Decision:
        record_id = str(record.get("id", "<no id>"))

        content_hash = record.get("content_hash")
        if content_hash and str(content_hash).strip().lower() in self.known_holdout_hashes:
            return Decision(record_id, Status.HOLDOUT, "content hash matches a holdout record")

        if normalize_key(record_id) in self.known_holdout_ids:
            return Decision(record_id, Status.HOLDOUT, "id listed in the holdout manifest")

        entity = record.get("entity_key")
        if entity not in (None, ""):
            if self.contract.is_holdout(entity):
                return Decision(record_id, Status.HOLDOUT, f"entity {entity!r} hashes into the holdout")
            return Decision(record_id, Status.TRAIN, f"entity {entity!r} hashes into train")

        return Decision(
            record_id,
            Status.UNVERIFIABLE,
            "no entity key, no manifest entry, no content-hash match",
        )

    def verify(self, records: Iterable[Mapping[str, object]]) -> VerificationReport:
        """Classify a batch and report what happened to every record."""
        report = VerificationReport()
        for record in records:
            decision = self._classify(record)

            if decision.status is Status.UNVERIFIABLE:
                if self.policy is Policy.DROP:
                    report.dropped.append(decision.record_id)
                else:
                    report.train.append(decision.record_id)
                    report.clean = False
                    decision = Decision(
                        decision.record_id,
                        Status.TRAIN,
                        decision.reason + " — admitted under USE_AND_TAINT; artifact is now tainted",
                    )
            elif decision.status is Status.HOLDOUT:
                report.holdout.append(decision.record_id)
            else:
                report.train.append(decision.record_id)

            report.decisions.append(decision)
        return report


def require_clean(report: VerificationReport, *, what: str = "artifact") -> None:
    """Raise unless the report proves the data was verifiable end to end.

    Call this at the boundary where a model is promoted. "We think it was fine"
    is not a passing condition.
    """
    if not report.clean:
        raise RuntimeError(
            f"refusing to promote {what}: it was built from data containing "
            "records that could not be proven outside the holdout "
            f"({report.summary()})."
        )
