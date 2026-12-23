"""Local storage of plain records, one SQLite file per game (DESIGN.md §4, §7).

Storage knows nothing about findings, cheats or runs: it keeps JSON records by kind and key.
The layer that owns a type converts it to and from these records.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from ai_goblin_gamer.core import GameId, InvalidValueError, StorageError

FORMAT = 1
APP_FOLDER = "AIGoblinGamer"
NETWORK_SUFFIX = ".network.npz"


def default_folder() -> Path:
    """Where notebooks live by default: the user's local application data folder."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / APP_FOLDER / "notebooks"


def _name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidValueError(f"{what} must be non-empty text")
    return value


def _encode(record: Mapping[str, Any]) -> str:
    if not isinstance(record, Mapping):
        raise InvalidValueError("a record must be a mapping")
    try:
        return json.dumps(record, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise InvalidValueError(f"a record must be plain JSON data: {exc}") from exc


# How many 4 KB pages of writes may wait beside the notebook (64 MB) before SQLite moves them
# into it, for which it waits for the disk. All are moved when the notebook is closed.
WAL_PAGES = 16_000


class GameStore:
    """The records of one game, in ``<folder>/<game key>.sqlite``."""

    def __init__(self, folder: Path, game: GameId) -> None:
        if not isinstance(game, GameId):
            raise InvalidValueError(f"expected a GameId, got {game!r}")
        self.game = game
        self.path = Path(folder) / f"{game.key}.sqlite"
        # The player's network, kept beside the notebook (T-734 Part F).
        self.network_path = Path(folder) / f"{game.key}{NETWORK_SUFFIX}"
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(
                f"can't create the notebook folder {self.path.parent}: {exc}"
            ) from exc
        self._open = 0  # transaction() blocks open now: writes inside them join the outermost
        try:
            # Opened on the window's thread, used by the lab's worker while it plays; one
            # thread at a time uses it (A-019).
            self._db = sqlite3.connect(self.path, check_same_thread=False)
        except sqlite3.Error as exc:
            raise StorageError(f"can't open the notebook file {self.path}: {exc}") from exc
        try:
            # A commit then does not wait for the disk (T-797): the window keeps findings on
            # its own thread, and a slow disk froze it. After a power cut the last writes may
            # be missing; the file is whole either way.
            with contextlib.suppress(sqlite3.OperationalError):  # a file that may only be read
                self._db.execute("PRAGMA journal_mode = WAL").fetchone()
            self._db.execute("PRAGMA synchronous = NORMAL")
            self._db.execute(f"PRAGMA wal_autocheckpoint = {WAL_PAGES}")
            with self._db:
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS records (kind TEXT NOT NULL, key TEXT NOT NULL, "
                    "body TEXT NOT NULL, PRIMARY KEY (kind, key))"
                )
                self._check_meta()
        except BaseException as exc:
            self._db.close()
            if isinstance(exc, sqlite3.Error):
                raise StorageError(f"can't open the notebook file {self.path}: {exc}") from exc
            raise

    def _check_meta(self) -> None:
        rows = dict(self._db.execute("SELECT name, value FROM meta").fetchall())
        if not rows:
            self._db.executemany(
                "INSERT INTO meta VALUES (?, ?)", [("format", str(FORMAT)), ("game", self.game.key)]
            )
            return
        if rows.get("game") != self.game.key:
            raise StorageError(f"{self.path} belongs to another game ({rows.get('game')!r})")
        if rows.get("format") != str(FORMAT):
            raise StorageError(
                f"{self.path} uses notebook format {rows.get('format')!r}; "
                f"this version reads format {FORMAT}"
            )

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> GameStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        """Group writes: all of them are kept, or none if anything fails. The writes made
        inside it (``put``, ``put_all``, ``delete``, and further ``transaction`` blocks) don't
        commit by themselves: the outermost block commits them all at its end, or none."""
        if self._open:  # inside another: that one commits or rolls back
            self._open += 1
            try:
                yield
            finally:
                self._open -= 1
            return
        self._open = 1
        try:
            with self._db:
                yield
        except sqlite3.Error as exc:
            raise StorageError(f"can't write to {self.path}: {exc}") from exc
        finally:
            self._open = 0

    def _writing(self) -> contextlib.AbstractContextManager[object]:
        """A write's own transaction, or none when it is made inside ``transaction``."""
        return contextlib.nullcontext() if self._open else self._db

    def put(self, kind: str, key: str, record: Mapping[str, Any]) -> None:
        body = _encode(record)
        _name(kind, "kind")
        _name(key, "key")
        try:
            with self._writing():
                self._db.execute(
                    "INSERT OR REPLACE INTO records VALUES (?, ?, ?)", (kind, key, body)
                )
        except sqlite3.Error as exc:
            raise StorageError(f"can't write to {self.path}: {exc}") from exc

    def put_all(self, kind: str, records: Mapping[str, Mapping[str, Any]]) -> None:
        """Replace every record of ``kind`` with ``records`` in one transaction."""
        _name(kind, "kind")
        bodies = {_name(k, "key"): _encode(r) for k, r in records.items()}
        try:
            with self._writing():
                self._db.execute("DELETE FROM records WHERE kind = ?", (kind,))
                self._db.executemany(
                    "INSERT INTO records VALUES (?, ?, ?)",
                    [(kind, k, b) for k, b in bodies.items()],
                )
        except sqlite3.Error as exc:
            raise StorageError(f"can't write to {self.path}: {exc}") from exc

    def get(self, kind: str, key: str) -> dict[str, Any] | None:
        row = self._query("SELECT body FROM records WHERE kind = ? AND key = ?", kind, key)
        return None if not row else self._decode(row[0][0])

    def all(self, kind: str) -> dict[str, dict[str, Any]]:
        rows = self._query("SELECT key, body FROM records WHERE kind = ? ORDER BY key", kind)
        return {key: self._decode(body) for key, body in rows}

    def delete(self, kind: str, key: str) -> bool:
        _name(kind, "kind")
        _name(key, "key")
        with self.transaction():
            cursor = self._db.execute("DELETE FROM records WHERE kind = ? AND key = ?", (kind, key))
        return cursor.rowcount > 0

    def save_network(self, data: bytes) -> None:
        """Keep the player's network (T-734): written whole to a file beside the notebook, then
        renamed into place, so the file is either the old one or the new one, never half."""
        if not isinstance(data, bytes | bytearray) or not data:
            raise InvalidValueError("a network is kept as non-empty bytes")
        part = self.network_path.with_name(self.network_path.name + ".part")
        try:
            with open(part, "wb") as file:
                file.write(bytes(data))
                file.flush()
                os.fsync(file.fileno())
            os.replace(part, self.network_path)
        except OSError as exc:
            with contextlib.suppress(OSError):
                part.unlink()
            raise StorageError(f"can't keep the network in {self.network_path}: {exc}") from exc

    def load_network(self) -> bytes | None:
        """The network kept for the game, or None when none is."""
        try:
            return self.network_path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise StorageError(f"can't read the network in {self.network_path}: {exc}") from exc

    def _query(self, sql: str, *args: str) -> list[Any]:
        for value in args:
            _name(value, "kind and key")
        try:
            return self._db.execute(sql, args).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"can't read {self.path}: {exc}") from exc

    def _decode(self, body: str) -> dict[str, Any]:
        try:
            value = json.loads(body)
        except ValueError as exc:
            raise StorageError(f"{self.path} holds a damaged record: {exc}") from exc
        if not isinstance(value, dict):
            raise StorageError(f"{self.path} holds a damaged record")
        return value
