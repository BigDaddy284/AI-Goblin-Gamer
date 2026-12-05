"""The game's notebook (DESIGN.md §4): findings with their evidence, kept per game.

Findings are stored as plain records through storage; loading rebuilds them through their
constructors, so a damaged or hand-edited file can't smuggle in a finding without evidence
or with more confidence than its evidence allows.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from ai_goblin_gamer.core import Frame, GameId, GoblinError, InvalidValueError, StorageError
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding.findings import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Judgement,
    Verdict,
)

FINDINGS = "finding"
EXPORT_FORMAT = 1


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_thaw(v) for v in value]
    return value


def evidence_to_record(evidence: Evidence) -> dict[str, Any]:
    return {
        "kind": evidence.kind.value,
        "summary": evidence.summary,
        "frames": [f.number for f in evidence.frames],
        "trials": evidence.trials,
        "state": evidence.state,
        "supports": evidence.supports,
        "with_cheats": evidence.with_cheats,
        "details": _thaw(evidence.details),
    }


def evidence_from_record(record: Mapping[str, Any]) -> Evidence:
    frames = record["frames"]
    if not isinstance(frames, list):
        raise InvalidValueError("frames must be a list")
    return Evidence(
        EvidenceKind(record["kind"]),
        record["summary"],
        frames=tuple(Frame(n) for n in frames),
        trials=record["trials"],
        state=record["state"],
        supports=record["supports"],
        with_cheats=record["with_cheats"],
        details=record["details"],
    )


def finding_to_record(finding: Finding) -> dict[str, Any]:
    return {
        "subject": finding.subject,
        "claim": finding.claim,
        "confidence": finding.confidence.value,
        "evidence": [evidence_to_record(e) for e in finding.evidence],
        "judgements": [{"verdict": j.verdict.value, "note": j.note} for j in finding.judgements],
        "imported": finding.imported,
    }


def finding_from_record(record: Mapping[str, Any]) -> Finding:
    """Rebuild a finding; every rule of ``Finding`` and ``Evidence`` is checked again."""
    try:
        evidence = record["evidence"]
        judgements = record["judgements"]
        if not isinstance(evidence, list) or not isinstance(judgements, list):
            raise InvalidValueError("evidence and judgements must be lists")
        return Finding(
            record["subject"],
            record["claim"],
            Confidence(record["confidence"]),
            tuple(evidence_from_record(e) for e in evidence),
            tuple(Judgement(Verdict(j["verdict"]), j["note"]) for j in judgements),
            record["imported"],
        )
    except GoblinError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidValueError(f"not a valid finding record: {exc!r}") from exc


FindingWatcher = Callable[[Finding], object]


class Notebook:
    """Everything the lab knows about one game, by subject."""

    def __init__(self, game: GameId) -> None:
        if not isinstance(game, GameId):
            raise InvalidValueError(f"expected a GameId, got {game!r}")
        self.game = game
        self._findings: dict[str, Finding] = {}
        # True only for a notebook made empty in this session (DESIGN.md §3.5 "first time
        # seeing the game"); loading or importing makes it False for good.
        self._started_empty = True
        self._watcher: FindingWatcher | None = None

    @property
    def started_empty(self) -> bool:
        return self._started_empty

    def __len__(self) -> int:
        return len(self._findings)

    def __iter__(self) -> Iterator[Finding]:
        return iter(sorted(self._findings.values(), key=lambda f: f.subject))

    def get(self, subject: str) -> Finding | None:
        return self._findings.get(subject)

    @property
    def watcher(self) -> FindingWatcher | None:
        return self._watcher

    def watch(self, watcher: FindingWatcher | None) -> None:
        """Tell ``watcher`` each finding as ``record`` keeps it, on the thread that records it
        (loading and importing tell nobody: they record nothing new).

        One watcher at a time; None stops watching. Watching changes nothing that is kept; an
        error the watcher raises reaches the code that recorded, after the finding is kept.
        """
        if watcher is not None and not callable(watcher):
            raise InvalidValueError("a notebook watcher must be a function that takes a Finding")
        self._watcher = watcher

    def record(self, finding: Finding) -> Finding:
        """Keep a finding, replacing any earlier one about the same subject.

        When the lab's own finding meets an imported one with the same claim, the lab has
        seen it for itself: the evidence is merged and the imported mark is dropped.
        """
        if not isinstance(finding, Finding):
            raise InvalidValueError(f"expected a Finding, got {finding!r}")
        earlier = self._findings.get(finding.subject)
        if (
            earlier is not None
            and earlier.imported
            and not finding.imported
            and earlier.claim == finding.claim
        ):
            finding = Finding(
                finding.subject,
                finding.claim,
                finding.confidence,
                earlier.evidence + finding.evidence,
                earlier.judgements + finding.judgements,
                imported=False,
            )
        self._findings[finding.subject] = finding
        if self._watcher is not None:
            self._watcher(finding)
        return finding

    def recall(self, finding: Finding) -> Finding:
        """Keep a finding the lab made in an earlier session and has taken up again.

        What this notebook knows then no longer all comes from this session, so it stops
        counting as started empty (DESIGN.md §3.5 "first time seeing the game"), for good.
        """
        if not isinstance(finding, Finding):
            raise InvalidValueError(f"expected a Finding, got {finding!r}")
        self._started_empty = False
        return self.record(finding)

    # --- saving and loading ---------------------------------------------------------------

    def save(self, store: GameStore) -> None:
        self._check_store(store)
        store.put_all(FINDINGS, {f.subject: finding_to_record(f) for f in self})

    def save_finding(self, store: GameStore, subject: str) -> None:
        """Write the one finding about ``subject``, leaving the rest of the file as it is: a
        finding can be kept the moment it is recorded."""
        self._check_store(store)
        finding = self._findings.get(subject) if isinstance(subject, str) else None
        if finding is None:
            raise InvalidValueError(f"the notebook has no finding about {subject!r}")
        store.put(FINDINGS, subject, finding_to_record(finding))

    def save_findings(self, store: GameStore, subjects: Iterable[str]) -> None:
        """Write the findings about ``subjects`` in one transaction, leaving the rest of the
        file as it is: all of them are kept, or none. A subject the notebook has no finding
        about refuses the whole batch before anything is written (T-712)."""
        self._check_store(store)
        if isinstance(subjects, str) or not isinstance(subjects, Iterable):
            raise InvalidValueError(f"subjects must be a collection of subjects, got {subjects!r}")
        records: dict[str, dict[str, Any]] = {}
        for subject in subjects:
            finding = self._findings.get(subject) if isinstance(subject, str) else None
            if finding is None:
                raise InvalidValueError(f"the notebook has no finding about {subject!r}")
            records[subject] = finding_to_record(finding)
        with store.transaction():
            for subject, record in records.items():
                store.put(FINDINGS, subject, record)

    @classmethod
    def load(cls, store: GameStore) -> Notebook:
        notebook = cls(store.game)
        notebook._started_empty = False
        for subject, record in store.all(FINDINGS).items():
            try:
                finding = finding_from_record(record)
            except InvalidValueError as exc:
                raise StorageError(f"{store.path}: finding {subject!r} is damaged: {exc}") from exc
            if finding.subject != subject:
                raise StorageError(
                    f"{store.path}: finding {subject!r} is filed under the wrong name"
                )
            notebook._findings[subject] = finding
        return notebook

    def _check_store(self, store: GameStore) -> None:
        if not isinstance(store, GameStore):
            raise InvalidValueError(f"expected a GameStore, got {store!r}")
        if store.game != self.game:
            raise InvalidValueError("that store belongs to another game")

    # --- export and import ----------------------------------------------------------------

    def export(self, path: Path) -> None:
        document = {
            "format": EXPORT_FORMAT,
            "game": {
                "system": self.game.system,
                "algorithm": self.game.algorithm,
                "digest": self.game.digest,
            },
            "findings": [finding_to_record(f) for f in self],
        }
        try:
            Path(path).write_text(json.dumps(document, indent=2, sort_keys=True), "utf-8")
        except OSError as exc:
            raise StorageError(f"can't write {path}: {exc}") from exc

    def import_file(self, path: Path) -> int:
        """Add the findings of an exported notebook for the same game, marked *imported*.

        All or nothing: one finding without a valid evidence trail refuses the whole file.
        Findings the lab already holds are kept; imported ones never replace them.
        Returns how many findings were added.
        """
        try:
            document = json.loads(Path(path).read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise StorageError(f"can't read {path}: {exc}") from exc
        try:
            if document["format"] != EXPORT_FORMAT:
                raise StorageError(f"{path} is notebook export format {document['format']!r}")
            game = document["game"]
            source = GameId(game["system"], game["algorithm"], game["digest"])
            records = document["findings"]
            if not isinstance(records, list):
                raise InvalidValueError("findings must be a list")
        except (KeyError, TypeError) as exc:
            raise StorageError(f"{path} is not a notebook export") from exc
        except InvalidValueError as exc:
            raise StorageError(f"{path} is not a notebook export: {exc}") from exc
        if source != self.game:
            raise StorageError(f"{path} is the notebook of another game ({source.key})")
        incoming = []
        for index, record in enumerate(records):
            try:
                finding = finding_from_record(record)
            except InvalidValueError as exc:
                raise StorageError(
                    f"{path}: finding {index + 1} has no valid evidence trail ({exc}); "
                    "nothing was imported"
                ) from exc
            incoming.append(finding)
        added = 0
        for finding in incoming:
            if finding.subject in self._findings:
                continue
            self._findings[finding.subject] = Finding(
                finding.subject,
                finding.claim,
                finding.confidence,
                finding.evidence,
                finding.judgements,
                imported=True,
            )
            added += 1
        self._started_empty = False  # what it knows now came partly from elsewhere
        return added
