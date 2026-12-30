"""Ready-made value maps: where a game keeps its score, lives and progress (T-762).

The maps are data shipped with the app (``ai_goblin_gamer/value_maps/<system>.json``, the
``data.json`` and ``scenario.json`` of the library named in the licence beside them), looked up by
a fingerprint of the game file. Nothing here knows any game: one reader for every map, and
which values count as progress, score, lives or level is chosen by rule from their names and
from the map's own reward and done blocks. A fact read through a map is "from a value map",
never "found by the lab".

A file that can't be read gives no map and a logged line, never an error."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = ["DoneRule", "ValueMap", "ValueSpec", "decode", "file_keys", "find", "shipped"]

_LOG = logging.getLogger(__name__)
_FOLDER = Path(__file__).parent.parent / "value_maps"
_KIND = re.compile(r"([<>|=])([uidn])([1-8])")
_PROGRESS = re.compile(r"progress|scroll(lo)?$")
_ZIP_MEMBERS = 16  # a zip's first files are fingerprinted, no more
_ZIP_MEMBER_MOST = 64 * 2**20  # and none bigger than this
_HEADER = 16  # the maps' keys leave out a 16-byte header where the file has one


def _parse(kind: object) -> tuple[bool, str, int]:
    match = _KIND.fullmatch(kind) if isinstance(kind, str) else None
    if match is None:
        raise ValueError(f"not a kind of value this reader knows: {kind!r}")
    return match[1] == ">", match[2], int(match[3])


def decode(kind: str, raw: bytes) -> int:
    """The number that ``raw`` holds, read as ``kind``: an order (``<`` low byte first, ``>``
    high byte first, ``|`` or ``=`` for one byte), a letter (``u`` unsigned, ``i`` signed,
    ``d`` two decimal digits a byte, ``n`` one decimal digit a byte) and a count of bytes."""
    big, letter, size = _parse(kind)
    if len(raw) < size:
        raise ValueError(f"the kind {kind!r} needs {size} bytes, got {len(raw)}")
    data = raw[:size] if big else raw[:size][::-1]
    if letter in "ui":
        return int.from_bytes(data, "big", signed=letter == "i")
    value = 0
    for byte in data:
        value = (
            value * 100 + (byte >> 4) * 10 + (byte & 15)
            if letter == "d"
            else value * 10 + (byte & 15)
        )
    return value


@dataclass(frozen=True)
class ValueSpec:
    """Where one value sits in the game's main memory, and how to read it."""

    address: int
    kind: str

    @property
    def size(self) -> int:
        return _parse(self.kind)[2]


@dataclass(frozen=True)
class DoneRule:
    """How the map says a go is over: ``op`` on the value, against ``reference`` if it has one."""

    op: str
    reference: int | None


@dataclass(frozen=True)
class ValueMap:
    values: Mapping[str, ValueSpec]
    reward: Mapping[str, float]
    done: Mapping[str, DoneRule]

    def read(self, ram: bytes) -> dict[str, int]:
        """Every value that lies inside ``ram`` (the game's main memory from its start)."""
        return {
            name: decode(spec.kind, ram[spec.address : spec.address + spec.size])
            for name, spec in self.values.items()
            if spec.address + spec.size <= len(ram)
        }

    @property
    def progress_names(self) -> tuple[str, ...]:
        """Values that grow as the game is got through."""
        return tuple(name for name in self.values if _PROGRESS.search(name.lower()))

    @property
    def level_names(self) -> tuple[str, ...]:
        """Values that count levels or stages (the low part, where one is kept in two)."""
        return tuple(name for name in self.values if _is_level(name.lower()))

    @property
    def lives_name(self) -> str | None:
        """The value that counts lives: the one the map ends a go on, else one so named."""
        for name in (*self.done, *self.values):
            if name in self.values and name.lower() in ("lives", "life"):
                return name
        return None

    @property
    def health_name(self) -> str | None:
        """The value that counts the player's health (T-823): the one so named, and no other;
        an enemy's, one of several players' or half of one goes by a longer name."""
        for wanted in ("health", "energy"):
            for name in self.values:
                if name.lower() == wanted:
                    return name
        return None

    @property
    def score_names(self) -> tuple[str, ...]:
        """Values the map rewards, or that are called a score."""
        apart = {*self.progress_names, *self.level_names, self.lives_name}
        return tuple(
            name
            for name in self.values
            if "score" in name.lower() or (self.reward.get(name, 0.0) > 0 and name not in apart)
        )


def _is_level(name: str) -> bool:
    return ("level" in name or "stage" in name) and "score" not in name and not name.endswith("hi")


def _keys_of(data: bytes) -> list[str]:
    keys = [hashlib.sha1(data).hexdigest()]
    if len(data) > _HEADER:
        keys.append(hashlib.sha1(data[_HEADER:]).hexdigest())
    return keys


def file_keys(path: Path) -> tuple[str, ...]:
    """The fingerprints a game file may be listed under: of the whole file, and of the file
    past a 16-byte header. For a zip (emulators open games kept in one) also those of each
    file inside it. The bytes are only hashed; nothing is read out of them."""
    try:
        data = path.read_bytes()
    except OSError:
        return ()
    keys = _keys_of(data)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for member in archive.infolist()[:_ZIP_MEMBERS]:
                if not member.is_dir() and member.file_size <= _ZIP_MEMBER_MOST:
                    keys.extend(_keys_of(archive.read(member)))
    except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError, ValueError):
        pass  # not a zip, or one that can't be opened: the file's own fingerprints stand
    return tuple(dict.fromkeys(keys))


def find(keys: Iterable[str], system: str, folder: Path | None = None) -> ValueMap | None:
    """The map listed under any of ``keys`` for ``system``; None if there is none."""
    games = _games(system, folder)
    for key in keys:
        raw = games.get(key.lower())
        if raw is not None:
            return _one(raw, key)
    return None


def shipped(system: str, folder: Path | None = None) -> dict[str, ValueMap]:
    """Every readable map for ``system``, by key."""
    found = {key: _one(raw, key) for key, raw in _games(system, folder).items()}
    return {key: a_map for key, a_map in found.items() if a_map is not None}


def _games(system: str, folder: Path | None) -> dict[str, object]:
    path = (folder or _FOLDER) / f"{system.lower()}.json"
    if not path.is_file():
        return {}
    try:
        games = json.loads(path.read_text(encoding="utf-8"))["games"]
        if not isinstance(games, dict):
            raise TypeError("its games are not a table")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _LOG.warning("The value map file %s can't be read: %s", path.name, exc)
        return {}
    return {str(key).lower(): raw for key, raw in games.items()}


def _one(raw: object, key: str) -> ValueMap | None:
    try:
        return _build(raw)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        _LOG.warning("The value map for %s can't be read: %s", key, exc)
        return None


def _table(raw: object, *names: str) -> dict[str, object]:
    """The table at ``names`` inside ``raw``; empty where the map has none."""
    for name in names:
        raw = raw.get(name, {}) if isinstance(raw, dict) else {}
    return raw if isinstance(raw, dict) else {}


def _whole(raw: object, what: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"{what} must be a whole number from 0, got {raw!r}")
    return raw


def _build(raw: object) -> ValueMap:
    if not isinstance(raw, dict):
        raise TypeError("it is not a table")
    values: dict[str, ValueSpec] = {}
    for name, spec in _table(raw, "data", "info").items():
        if not isinstance(spec, dict):
            raise TypeError(f"the value {name} is not a table")
        kind = spec.get("type")
        _parse(kind)
        values[name] = ValueSpec(_whole(spec.get("address"), f"the address of {name}"), str(kind))
    if not values:
        raise ValueError("it has no values")
    reward: dict[str, float] = {}
    for name, rule in _table(raw, "scenario", "reward", "variables").items():
        amount = rule.get("reward", 0.0) if isinstance(rule, dict) else None
        if isinstance(amount, bool) or not isinstance(amount, int | float):
            raise ValueError(f"the reward for {name} is not a number")
        reward[name] = float(amount)
    done: dict[str, DoneRule] = {}
    for name, rule in _table(raw, "scenario", "done", "variables").items():
        if not isinstance(rule, dict) or not isinstance(rule.get("op"), str):
            raise ValueError(f"the end rule for {name} has no op")
        reference = rule.get("reference")
        if isinstance(reference, bool) or not isinstance(reference, int | None):
            raise ValueError(f"the end rule for {name} has a reference that is not a whole number")
        done[name] = DoneRule(rule["op"], reference)
    return ValueMap(values, reward, done)
