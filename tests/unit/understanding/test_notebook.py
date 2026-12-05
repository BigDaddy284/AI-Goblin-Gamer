from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ai_goblin_gamer.core import Frame, GameId, InvalidValueError, StorageError
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Judgement,
    Notebook,
    Verdict,
    finding_from_record,
    finding_to_record,
)

GAME = GameId("SNES", "sha1", "c" * 40)
OTHER = GameId("SNES", "sha1", "d" * 40)


def rich(subject: str = "the value at RAM 0x0012", claim: str = "goes down when hit") -> Finding:
    return Finding(
        subject,
        claim,
        Confidence.CONFIRMED,
        (
            Evidence(
                EvidenceKind.EXPERIMENT,
                "walked into it three times from a save state",
                frames=(Frame(120), Frame(121)),
                trials=3,
                state="s7",
                with_cheats=True,
                details={"region": "RAM", "address": 18, "values": [3, 2], "map": {"a": None}},
            ),
            Evidence(EvidenceKind.SCREEN_CHANGE, "the screen flashed", frames=(Frame(121),)),
        ),
        (Judgement(Verdict.AGREE, "looks right"),),
    )


def simple(subject: str, claim: str = "changes", *, imported: bool = False) -> Finding:
    evidence = (Evidence(EvidenceKind.MEMORY_CHANGE, f"saw {subject} change"),)
    return Finding(subject, claim, Confidence.MEDIUM, evidence, imported=imported)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[GameStore]:
    with GameStore(tmp_path / "notebooks", GAME) as opened:
        yield opened


# --- in memory ----------------------------------------------------------------------------


def test_record_get_iterate() -> None:
    notebook = Notebook(GAME)
    notebook.record(simple("b"))
    notebook.record(simple("a"))
    assert [f.subject for f in notebook] == ["a", "b"]
    assert len(notebook) == 2
    assert notebook.get("a") == simple("a")
    assert notebook.get("zzz") is None
    replacement = simple("a", "is a timer")
    assert notebook.record(replacement) == replacement
    assert notebook.get("a") == replacement


def test_only_findings_and_game_ids() -> None:
    with pytest.raises(InvalidValueError):
        Notebook("SNES")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        Notebook(GAME).record({"subject": "x"})  # type: ignore[arg-type]


# --- records ------------------------------------------------------------------------------


def test_record_round_trip() -> None:
    finding = rich()
    record = finding_to_record(finding)
    json.dumps(record, allow_nan=False)  # plain JSON
    assert finding_from_record(record) == finding


@pytest.mark.parametrize(
    "tamper",
    [
        lambda r: r.update(evidence=[]),
        lambda r: r.update(confidence="confirmed", evidence=r["evidence"][1:]),
        lambda r: r.update(confidence="certain"),
        lambda r: r["evidence"][0].update(kind="rumour"),
        lambda r: r["evidence"][0].update(trials=0),
        lambda r: r["evidence"][0].update(frames="120"),
        lambda r: r["evidence"][0].pop("summary"),
        lambda r: r["judgements"][0].update(verdict="maybe"),
        lambda r: r.pop("claim"),
        lambda r: r.update(evidence="lots"),
        lambda r: r.update(imported="no"),
    ],
)
def test_tampered_records_refused(tamper: Any) -> None:
    record = finding_to_record(rich())
    tamper(record)
    with pytest.raises(InvalidValueError):
        finding_from_record(record)


def test_non_mapping_record_refused() -> None:
    with pytest.raises(InvalidValueError):
        finding_from_record([1, 2])  # type: ignore[arg-type]


# --- saving and loading -------------------------------------------------------------------


def test_save_and_load(tmp_path: Path, store: GameStore) -> None:
    notebook = Notebook(GAME)
    notebook.record(rich())
    notebook.record(simple("lives", imported=True))
    notebook.save(store)
    store.close()
    with GameStore(tmp_path / "notebooks", GAME) as again:
        loaded = Notebook.load(again)
    assert list(loaded) == list(notebook)
    assert loaded.get("lives") is not None
    assert loaded.get("lives").imported  # type: ignore[union-attr]


def test_save_replaces_previous(store: GameStore) -> None:
    notebook = Notebook(GAME)
    notebook.record(simple("a"))
    notebook.save(store)
    fresh = Notebook(GAME)
    fresh.record(simple("b"))
    fresh.save(store)
    assert [f.subject for f in Notebook.load(store)] == ["b"]


def test_empty_store_loads_empty_notebook(store: GameStore) -> None:
    loaded = Notebook.load(store)
    assert len(loaded) == 0
    assert loaded.game == GAME


def test_damaged_finding_in_file_refused(store: GameStore) -> None:
    record = finding_to_record(rich())
    record["evidence"] = []
    store.put("finding", record["subject"], record)
    with pytest.raises(StorageError, match="damaged"):
        Notebook.load(store)


def test_finding_under_wrong_name_refused(store: GameStore) -> None:
    store.put("finding", "something else", finding_to_record(rich()))
    with pytest.raises(StorageError, match="wrong name"):
        Notebook.load(store)


def test_save_to_other_games_store_refused(tmp_path: Path) -> None:
    with GameStore(tmp_path, OTHER) as other, pytest.raises(InvalidValueError):
        Notebook(GAME).save(other)
    with pytest.raises(InvalidValueError):
        Notebook(GAME).save("store")  # type: ignore[arg-type]


# --- export and import --------------------------------------------------------------------


def test_export_import_round_trip(tmp_path: Path) -> None:
    source = Notebook(GAME)
    source.record(rich())
    source.record(simple("timer"))
    path = tmp_path / "export.json"
    source.export(path)
    target = Notebook(GAME)
    assert target.import_file(path) == 2
    for original in source:
        imported = target.get(original.subject)
        assert imported is not None
        assert imported.imported
        assert (imported.claim, imported.confidence, imported.evidence) == (
            original.claim,
            original.confidence,
            original.evidence,
        )
        assert imported.judgements == original.judgements


def test_import_is_all_or_nothing(tmp_path: Path) -> None:
    source = Notebook(GAME)
    source.record(simple("a"))
    source.record(simple("b"))
    path = tmp_path / "export.json"
    source.export(path)
    document = json.loads(path.read_text("utf-8"))
    document["findings"][1]["evidence"] = []
    path.write_text(json.dumps(document), "utf-8")
    target = Notebook(GAME)
    with pytest.raises(StorageError, match="nothing was imported"):
        target.import_file(path)
    assert len(target) == 0


def test_import_never_replaces_the_labs_own(tmp_path: Path) -> None:
    source = Notebook(GAME)
    source.record(simple("a", "is the score"))
    source.record(simple("b"))
    path = tmp_path / "export.json"
    source.export(path)
    target = Notebook(GAME)
    own = target.record(simple("a", "is a timer"))
    assert target.import_file(path) == 1
    assert target.get("a") == own


def test_own_matching_finding_clears_imported_mark(tmp_path: Path) -> None:
    source = Notebook(GAME)
    source.record(rich())
    path = tmp_path / "export.json"
    source.export(path)
    target = Notebook(GAME)
    target.import_file(path)
    seen = Finding(
        rich().subject,
        rich().claim,
        Confidence.MEDIUM,
        (Evidence(EvidenceKind.MEMORY_CHANGE, "saw it myself"),),
        (Judgement(Verdict.CORRECT, "rename it"),),
    )
    merged = target.record(seen)
    assert not merged.imported
    assert merged.evidence == rich().evidence + seen.evidence
    assert merged.judgements == rich().judgements + seen.judgements
    assert merged.confidence is Confidence.MEDIUM


def test_own_different_claim_replaces_imported(tmp_path: Path) -> None:
    source = Notebook(GAME)
    source.record(simple("a", "is lives"))
    path = tmp_path / "export.json"
    source.export(path)
    target = Notebook(GAME)
    target.import_file(path)
    replaced = target.record(simple("a", "is a timer"))
    assert target.get("a") == replaced
    assert not replaced.imported
    assert len(replaced.evidence) == 1


def test_imported_meeting_imported_stays_imported(tmp_path: Path) -> None:
    target = Notebook(GAME)
    target.record(simple("a", imported=True))
    again = target.record(simple("a", imported=True))
    assert again.imported
    assert len(again.evidence) == 1


def write(path: Path, document: Any) -> Path:
    path.write_text(json.dumps(document), "utf-8")
    return path


def test_import_refusals(tmp_path: Path) -> None:
    notebook = Notebook(GAME)
    good = Notebook(OTHER)
    good.record(simple("a"))
    good.export(tmp_path / "other.json")
    with pytest.raises(StorageError, match="another game"):
        notebook.import_file(tmp_path / "other.json")
    with pytest.raises(StorageError, match="can't read"):
        notebook.import_file(tmp_path / "missing.json")
    (tmp_path / "bad.json").write_text("{nope", "utf-8")
    with pytest.raises(StorageError, match="can't read"):
        notebook.import_file(tmp_path / "bad.json")
    game = {"system": GAME.system, "algorithm": GAME.algorithm, "digest": GAME.digest}
    for name, document in {
        "format": {"format": 99, "game": game, "findings": []},
        "shape": [1, 2],
        "no-game": {"format": 1, "findings": []},
        "bad-game": {
            "format": 1,
            "game": {"system": "", "algorithm": "x", "digest": "1"},
            "findings": [],
        },
        "findings": {"format": 1, "game": game, "findings": {"a": 1}},
    }.items():
        with pytest.raises(StorageError):
            notebook.import_file(write(tmp_path / f"{name}.json", document))
    assert len(notebook) == 0


def test_export_to_unwritable_place(tmp_path: Path) -> None:
    with pytest.raises(StorageError):
        Notebook(GAME).export(tmp_path / "no-such-folder" / "x.json")


# --- first time seeing the game (T-505) ---------------------------------------------------


def test_a_new_notebook_started_empty_even_after_the_lab_learns() -> None:
    notebook = Notebook(GAME)
    assert notebook.started_empty
    notebook.record(rich())  # what the lab learns itself this session keeps it fresh
    assert notebook.started_empty


def test_a_loaded_notebook_did_not_start_empty(store: GameStore) -> None:
    Notebook(GAME).save(store)  # even an empty saved notebook means the game was seen before
    assert not Notebook.load(store).started_empty


def test_an_imported_notebook_did_not_start_empty(tmp_path: Path) -> None:
    source = Notebook(GAME)
    source.record(simple("a"))
    path = tmp_path / "export.json"
    source.export(path)
    target = Notebook(GAME)
    target.import_file(path)
    assert not target.started_empty


def test_a_refused_import_leaves_the_notebook_fresh(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("not json", "utf-8")
    notebook = Notebook(GAME)
    with pytest.raises(StorageError):
        notebook.import_file(path)
    assert notebook.started_empty


# --- the watcher (T-613a) ----------------------------------------------------------------------


def test_a_watcher_is_told_each_finding_as_it_is_kept() -> None:
    book = Notebook(GAME)
    told: list[Finding] = []
    book.watch(told.append)
    assert book.watcher is not None
    first = book.record(simple("a"))
    second = book.record(simple("b"))
    newer = book.record(simple("a", "goes up"))  # replacing is told too
    assert told == [first, second, newer]
    assert [f.subject for f in book] == ["a", "b"]  # watching changes nothing kept
    assert book.get("a") == newer


def test_a_watcher_is_told_the_merged_finding(tmp_path: Path) -> None:
    source = Notebook(GAME)
    source.record(rich())
    path = tmp_path / "export.json"
    source.export(path)
    target = Notebook(GAME)
    told: list[Finding] = []
    target.watch(told.append)
    target.import_file(path)  # importing records nothing new: nobody is told
    assert told == []
    seen = Finding(
        rich().subject,
        rich().claim,
        Confidence.MEDIUM,
        (Evidence(EvidenceKind.MEMORY_CHANGE, "saw it myself"),),
    )
    merged = target.record(seen)
    assert told == [merged]
    assert not merged.imported


def test_loading_tells_nobody(store: GameStore) -> None:
    book = Notebook(GAME)
    book.record(simple("a"))
    book.save(store)
    loaded = Notebook.load(store)
    assert loaded.watcher is None  # a loaded notebook starts unwatched


def test_one_watcher_at_a_time_and_none_stops() -> None:
    book = Notebook(GAME)
    old: list[Finding] = []
    new: list[Finding] = []
    book.watch(old.append)
    book.watch(new.append)
    book.record(simple("a"))
    assert (len(old), len(new)) == (0, 1)
    book.watch(None)
    assert book.watcher is None
    book.record(simple("b"))
    assert len(new) == 1


def test_a_watchers_error_reaches_the_recorder_after_the_finding_is_kept() -> None:
    book = Notebook(GAME)

    def broken(_finding: Finding) -> None:
        raise RuntimeError("watcher broke")

    book.watch(broken)
    with pytest.raises(RuntimeError, match="watcher broke"):
        book.record(simple("a"))
    assert book.get("a") == simple("a")


def test_a_watcher_must_be_a_function() -> None:
    book = Notebook(GAME)
    with pytest.raises(InvalidValueError):
        book.watch("everything")  # type: ignore[arg-type]
    assert book.watcher is None


# --- T-628f: one finding written on its own ------------------------------------------------


def test_one_finding_is_written_and_the_rest_of_the_file_is_left(store: GameStore) -> None:
    before = Notebook(GAME)
    before.record(simple("old"))
    before.record(simple("other"))
    before.save(store)
    notebook = Notebook(GAME)  # knows nothing of what the file holds
    notebook.record(rich())
    notebook.record(simple("unsaved"))
    notebook.save_finding(store, rich().subject)
    loaded = Notebook.load(store)
    assert {f.subject: f for f in loaded} == {
        "old": simple("old"),
        "other": simple("other"),
        rich().subject: rich(),
    }


def test_writing_a_finding_again_replaces_what_the_file_had_for_it(store: GameStore) -> None:
    notebook = Notebook(GAME)
    notebook.record(simple("a", "changes"))
    notebook.record(simple("b"))
    notebook.save(store)
    notebook.record(simple("a", "goes down when hit"))
    notebook.save_finding(store, "a")
    loaded = Notebook.load(store)
    assert loaded.get("a") == simple("a", "goes down when hit")
    assert loaded.get("b") == simple("b")
    assert len(loaded) == 2


@pytest.mark.parametrize("subject", ["missing", "", None, 3, ["a"]])
def test_a_finding_the_notebook_doesnt_hold_cant_be_written(
    store: GameStore, subject: object
) -> None:
    notebook = Notebook(GAME)
    notebook.record(simple("a"))
    with pytest.raises(InvalidValueError, match="no finding about"):
        notebook.save_finding(store, subject)  # type: ignore[arg-type]
    assert len(Notebook.load(store)) == 0


def test_a_finding_isnt_written_to_another_games_file(tmp_path: Path) -> None:
    notebook = Notebook(GAME)
    notebook.record(simple("a"))
    other = GameId("NES", "sha1", "ff" * 20)
    with GameStore(tmp_path, other) as theirs:
        with pytest.raises(InvalidValueError, match="another game"):
            notebook.save_finding(theirs, "a")
        assert len(Notebook.load(theirs)) == 0
    with pytest.raises(InvalidValueError, match="expected a GameStore"):
        notebook.save_finding("the file", "a")  # type: ignore[arg-type]


def test_a_file_that_cant_be_written_says_so(store: GameStore) -> None:
    notebook = Notebook(GAME)
    notebook.record(simple("a"))
    store.close()
    with pytest.raises(StorageError, match="can't write to"):
        notebook.save_finding(store, "a")


# --- T-628e: a finding the lab made in an earlier session ----------------------------------


def test_a_recalled_finding_is_kept_and_the_notebook_no_longer_started_empty() -> None:
    notebook = Notebook(GAME)
    told: list[Finding] = []
    notebook.watch(told.append)
    assert notebook.started_empty
    assert notebook.recall(rich()) == rich()
    assert notebook.get(rich().subject) == rich()
    assert told == [rich()]  # recorded like any other: whoever watches is told
    assert not notebook.started_empty
    notebook.record(simple("a"))
    assert not notebook.started_empty  # for good


def test_only_a_finding_can_be_recalled() -> None:
    notebook = Notebook(GAME)
    with pytest.raises(InvalidValueError, match="expected a Finding"):
        notebook.recall("a finding")  # type: ignore[arg-type]
    assert notebook.started_empty  # a refusal changes nothing
    assert len(notebook) == 0


# --- T-712: a batch of findings, written in one transaction ----------------------------------


def counted_transactions(store: GameStore, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Counts each ``transaction()`` opened on ``store`` from now on."""
    opened: list[int] = []
    real = store.transaction

    @contextlib.contextmanager
    def counting() -> Iterator[None]:
        opened.append(1)
        with real():
            yield

    monkeypatch.setattr(store, "transaction", counting)
    return opened


def test_t3_a_batch_is_written_in_one_transaction_and_the_rest_left(
    store: GameStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = Notebook(GAME)
    before.record(simple("old"))
    before.save(store)
    notebook = Notebook(GAME)
    for subject in ("a", "b", "c"):
        notebook.record(simple(subject))
    notebook.record(simple("unsaved"))
    notebook.record(simple("a", "goes down when hit"))  # the later finding about "a" stands
    opened = counted_transactions(store, monkeypatch)
    puts: list[str] = []
    real_put = store.put

    def put(kind: str, key: str, record: dict[str, Any]) -> None:
        puts.append(key)
        real_put(kind, key, record)

    monkeypatch.setattr(store, "put", put)
    notebook.save_findings(store, ["a", "b", "c", "a"])  # a subject twice is written once
    assert opened == [1]  # one transaction for the whole batch
    assert puts == ["a", "b", "c"]
    loaded = Notebook.load(store)
    assert {f.subject: f for f in loaded} == {
        "old": simple("old"),
        "a": simple("a", "goes down when hit"),
        "b": simple("b"),
        "c": simple("c"),
    }
    notebook.save_findings(store, [])  # nothing to write: nothing changes
    assert len(Notebook.load(store)) == 4


@pytest.mark.parametrize("unknown", ["missing", "", None, 3, ["a"]])
def test_t3_an_unknown_subject_refuses_the_whole_batch_before_anything_is_written(
    store: GameStore, monkeypatch: pytest.MonkeyPatch, unknown: object
) -> None:
    notebook = Notebook(GAME)
    notebook.record(simple("a"))
    notebook.record(simple("b"))
    opened = counted_transactions(store, monkeypatch)
    with pytest.raises(InvalidValueError, match="no finding about"):
        notebook.save_findings(store, ["a", unknown, "b"])  # type: ignore[list-item]
    assert opened == []  # refused before the file was touched
    assert len(Notebook.load(store)) == 0


def test_t3_a_store_that_fails_part_way_keeps_none_of_the_batch(
    store: GameStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = Notebook(GAME)
    kept.record(simple("old"))
    kept.save(store)
    notebook = Notebook(GAME)
    for subject in ("a", "b", "c"):
        notebook.record(simple(subject))
    real_put = store.put
    calls: list[str] = []

    def failing(kind: str, key: str, record: dict[str, Any]) -> None:
        calls.append(key)
        if len(calls) == 3:
            raise StorageError("can't write to the file: the disk is full")
        real_put(kind, key, record)

    monkeypatch.setattr(store, "put", failing)
    with pytest.raises(StorageError, match="the disk is full"):
        notebook.save_findings(store, ["a", "b", "c"])
    assert calls == ["a", "b", "c"]  # a and b were written before c failed
    assert {f.subject for f in Notebook.load(store)} == {"old"}  # and none of them is kept
    monkeypatch.setattr(store, "put", real_put)
    notebook.save_findings(store, ["a", "b", "c"])  # the store goes on working afterwards
    assert {f.subject for f in Notebook.load(store)} == {"old", "a", "b", "c"}


def test_t3_a_batch_isnt_written_to_another_games_file_or_anything_else(tmp_path: Path) -> None:
    notebook = Notebook(GAME)
    notebook.record(simple("a"))
    with GameStore(tmp_path, OTHER) as theirs:
        with pytest.raises(InvalidValueError, match="another game"):
            notebook.save_findings(theirs, ["a"])
        assert len(Notebook.load(theirs)) == 0
    with pytest.raises(InvalidValueError, match="expected a GameStore"):
        notebook.save_findings("the file", ["a"])  # type: ignore[arg-type]
    with GameStore(tmp_path, GAME) as ours:
        for subjects in ("a", 3, None):  # one subject on its own, or not a collection at all
            with pytest.raises(InvalidValueError, match="collection of subjects"):
                notebook.save_findings(ours, subjects)  # type: ignore[arg-type]
        assert len(Notebook.load(ours)) == 0
