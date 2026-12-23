from __future__ import annotations

import sqlite3
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ai_goblin_gamer.core import GameId, InvalidValueError, StorageError
from ai_goblin_gamer.storage import FORMAT, GameStore, default_folder

GAME = GameId("NES", "sha1", "a" * 40)
OTHER = GameId("NES", "sha1", "b" * 40)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[GameStore]:
    with GameStore(tmp_path, GAME) as opened:
        yield opened


def test_file_named_by_game(tmp_path: Path, store: GameStore) -> None:
    assert store.path == tmp_path / f"{GAME.key}.sqlite"
    assert store.path.exists()
    with GameStore(tmp_path, OTHER) as other:
        assert other.path != store.path


def test_put_get_all_delete(store: GameStore) -> None:
    store.put("finding", "b", {"x": 1, "nested": {"y": [1, 2.5, None, True, "ü"]}})
    store.put("finding", "a", {"x": 2})
    store.put("cheat", "a", {"z": 3})
    assert store.get("finding", "b") == {"x": 1, "nested": {"y": [1, 2.5, None, True, "ü"]}}
    assert list(store.all("finding")) == ["a", "b"]
    assert store.get("finding", "missing") is None
    store.put("finding", "a", {"x": 3})
    assert store.get("finding", "a") == {"x": 3}
    assert store.delete("finding", "a")
    assert not store.delete("finding", "a")
    assert store.all("finding") == {"b": {"x": 1, "nested": {"y": [1, 2.5, None, True, "ü"]}}}
    assert store.all("cheat") == {"a": {"z": 3}}
    assert store.all("nothing") == {}


def test_usable_from_another_thread(store: GameStore) -> None:
    """The window opens the store; the lab's worker thread keeps its attempts in it (A-019)."""
    store.put("finding", "here", {"x": 1})
    errors: list[BaseException] = []

    def work() -> None:
        try:
            assert store.get("finding", "here") == {"x": 1}
            store.put("finding", "there", {"x": 2})
        except BaseException as error:  # reported below, on the test's thread
            errors.append(error)

    worker = threading.Thread(target=work)
    worker.start()
    worker.join()
    assert errors == []
    assert store.get("finding", "there") == {"x": 2}


def test_put_all_replaces_one_kind(store: GameStore) -> None:
    store.put("finding", "old", {"x": 1})
    store.put("cheat", "keep", {"z": 1})
    store.put_all("finding", {"new": {"x": 2}, "ключ": {"x": 3}})
    assert set(store.all("finding")) == {"new", "ключ"}
    assert store.all("cheat") == {"keep": {"z": 1}}
    store.put_all("finding", {})
    assert store.all("finding") == {}


def test_failed_put_all_keeps_old_records(store: GameStore) -> None:
    store.put_all("finding", {"a": {"x": 1}})
    with pytest.raises(InvalidValueError):
        store.put_all("finding", {"b": {"x": 2}, "c": {"x": float("nan")}})
    assert store.all("finding") == {"a": {"x": 1}}


def test_database_failure_during_put_all_rolls_back(store: GameStore) -> None:
    store.put_all("finding", {"a": {"x": 1}})
    store._db.execute(
        "CREATE TRIGGER no_c BEFORE INSERT ON records WHEN NEW.key = 'c' "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )
    with pytest.raises(StorageError):
        store.put_all("finding", {"b": {"x": 2}, "c": {"x": 3}})
    assert store.all("finding") == {"a": {"x": 1}}


@pytest.mark.parametrize(
    "record", [{"x": float("nan")}, {"x": float("inf")}, {"x": object()}, {"x": b"1"}, [1], "x"]
)
def test_records_must_be_plain_json(store: GameStore, record: Any) -> None:
    with pytest.raises(InvalidValueError):
        store.put("finding", "a", record)


@pytest.mark.parametrize(
    ("kind", "key"), [("", "a"), ("finding", ""), (" ", "a"), (1, "a"), ("finding", None)]
)
def test_kind_and_key_must_be_text(store: GameStore, kind: Any, key: Any) -> None:
    with pytest.raises(InvalidValueError):
        store.put(kind, key, {"x": 1})
    with pytest.raises(InvalidValueError):
        store.get(kind, key)
    with pytest.raises(InvalidValueError):
        store.delete(kind, key)


def test_reopen_from_new_object(tmp_path: Path, store: GameStore) -> None:
    store.put("finding", "a", {"x": 1})
    store.close()
    with GameStore(tmp_path, GAME) as again:
        assert again.get("finding", "a") == {"x": 1}


def test_other_games_file_refused(tmp_path: Path, store: GameStore) -> None:
    store.close()
    (tmp_path / f"{GAME.key}.sqlite").rename(tmp_path / f"{OTHER.key}.sqlite")
    with pytest.raises(StorageError, match="another game"):
        GameStore(tmp_path, OTHER)


def test_unknown_format_refused(tmp_path: Path, store: GameStore) -> None:
    with store._db:
        store._db.execute("UPDATE meta SET value = ? WHERE name = 'format'", (str(FORMAT + 1),))
    store.close()
    with pytest.raises(StorageError, match="format"):
        GameStore(tmp_path, GAME)


@pytest.mark.parametrize("body", ["{not json", "[1, 2]", "3"])
def test_damaged_records_refused(store: GameStore, body: str) -> None:
    with store._db:
        store._db.execute("INSERT INTO records VALUES ('finding', 'a', ?)", (body,))
    with pytest.raises(StorageError, match="damaged"):
        store.get("finding", "a")
    with pytest.raises(StorageError):
        store.all("finding")


def test_not_a_database_refused(tmp_path: Path) -> None:
    (tmp_path / f"{GAME.key}.sqlite").write_bytes(b"this is not sqlite" * 100)
    with pytest.raises(StorageError):
        GameStore(tmp_path, GAME)


def test_unusable_folder_refused(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(StorageError):
        GameStore(blocker / "notebooks", GAME)


def test_closed_store_raises_storage_error(store: GameStore) -> None:
    store.close()
    with pytest.raises(StorageError):
        store.all("finding")
    with pytest.raises(StorageError):
        store.put("finding", "a", {"x": 1})
    with pytest.raises(StorageError):
        store.delete("finding", "a")
    with pytest.raises(StorageError):
        store.put_all("finding", {})


def test_game_must_be_game_id(tmp_path: Path) -> None:
    with pytest.raises(InvalidValueError):
        GameStore(tmp_path, "NES")  # type: ignore[arg-type]


def test_default_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    if sys.platform == "win32":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    else:
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert default_folder() == tmp_path / "AIGoblinGamer" / "notebooks"
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert default_folder().parts[-2:] == ("AIGoblinGamer", "notebooks")
    assert Path.home() in default_folder().parents


# --- T-712: writes made inside transaction() join it -----------------------------------------


def seen_elsewhere(store: GameStore, kind: str = "finding") -> dict[str, dict[str, Any]]:
    """The records of ``kind`` as another connection to the same file sees them: only what
    has been committed."""
    with GameStore(store.path.parent, store.game) as other:
        return other.all(kind)


@pytest.mark.parametrize("write", ["put", "put_all", "delete"])
def test_t712_a_write_inside_a_transaction_that_then_fails_is_not_kept(
    store: GameStore, write: str
) -> None:
    store.put("finding", "kept", {"x": 0})

    def writes_then_fails() -> None:
        with store.transaction():
            store.put("finding", "a", {"x": 1})
            if write == "put":
                store.put("finding", "b", {"x": 2})
            elif write == "put_all":
                store.put_all("finding", {"c": {"x": 3}})
            else:
                assert store.delete("finding", "kept")
            raise RuntimeError("something after the writes failed")

    with pytest.raises(RuntimeError):
        writes_then_fails()
    assert store.all("finding") == {"kept": {"x": 0}}  # none of them, the delete undone too
    assert seen_elsewhere(store) == {"kept": {"x": 0}}


def test_t712_a_write_that_fails_inside_a_transaction_undoes_the_ones_before(
    store: GameStore,
) -> None:
    store._db.execute(
        "CREATE TRIGGER no_c BEFORE INSERT ON records WHEN NEW.key = 'c' "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )

    def three() -> None:
        with store.transaction():
            store.put("finding", "a", {"x": 1})
            store.put("finding", "b", {"x": 2})
            store.put("finding", "c", {"x": 3})  # refused by the file

    with pytest.raises(StorageError):
        three()
    assert store.all("finding") == {}
    store.put("finding", "d", {"x": 4})  # and the store goes on working afterwards
    assert seen_elsewhere(store) == {"d": {"x": 4}}


def test_t712_nested_transactions_commit_once_at_the_outer_end(store: GameStore) -> None:
    with store.transaction():
        store.put("finding", "a", {"x": 1})
        with store.transaction():
            store.put("finding", "b", {"x": 2})
        assert seen_elsewhere(store) == {}  # the inner end committed nothing
        assert store.delete("finding", "a")  # delete opens its own transaction() inside
        assert seen_elsewhere(store) == {}
        store.put("finding", "c", {"x": 3})
    assert seen_elsewhere(store) == {"b": {"x": 2}, "c": {"x": 3}}
    assert store._open == 0


def test_t712_a_write_outside_a_transaction_is_kept_at_once_as_before(store: GameStore) -> None:
    store.put("finding", "a", {"x": 1})
    assert seen_elsewhere(store) == {"a": {"x": 1}}
    store.put_all("finding", {"b": {"x": 2}})
    assert seen_elsewhere(store) == {"b": {"x": 2}}
    assert store.delete("finding", "b")
    assert seen_elsewhere(store) == {}
    with store.transaction():
        store.put("finding", "c", {"x": 3})
    store.put("finding", "d", {"x": 4})  # after a transaction, a write commits by itself again
    assert seen_elsewhere(store) == {"c": {"x": 3}, "d": {"x": 4}}


def test_a_write_does_not_wait_for_the_disk_and_is_there_after_closing(tmp_path: Path) -> None:
    # T-797: findings are kept on the window's thread, a transaction a batch. With the usual
    # journal each one waited for the disk several times, and a slow disk froze the window
    # (GitHub's Windows machines: 1 to 6 seconds).
    with GameStore(tmp_path, GAME) as store:
        assert store._db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert store._db.execute("PRAGMA synchronous").fetchone() == (1,)  # NORMAL
        store.put("finding", "one", {"n": 1})
        path = store.path
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # one file again
    with GameStore(tmp_path, GAME) as store:
        assert store.get("finding", "one") == {"n": 1}


def test_a_notebook_that_may_only_be_read_still_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T-797 review: asking for the write-ahead journal is itself a write.
    with GameStore(tmp_path, GAME) as store:
        store.put("finding", "one", {"n": 1})
        store._db.execute("PRAGMA journal_mode = DELETE").fetchone()  # as 0.2.0rc12 left it
        path = store.path
    real = sqlite3.connect
    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda _path, **options: real(f"{path.as_uri()}?mode=ro", uri=True, **options),
    )
    with GameStore(tmp_path, GAME) as store:
        assert store.get("finding", "one") == {"n": 1}


def test_a_long_job_s_findings_are_not_moved_into_the_notebook_until_it_closes(
    tmp_path: Path,
) -> None:
    # T-797: moving them waits for the disk, on the window's thread (up to a second on
    # GitHub's Windows machines), and by itself it is done after every 4 MB written.
    with GameStore(tmp_path, GAME) as store:
        before = store.path.stat().st_size
        for n in range(12):
            store.put("finding", f"{n}", {"text": "x" * 1_000_000})
        assert store.path.stat().st_size == before
        path = store.path
    assert path.stat().st_size > 12_000_000
    with GameStore(tmp_path, GAME) as store:
        assert store.get("finding", "11") == {"text": "x" * 1_000_000}
