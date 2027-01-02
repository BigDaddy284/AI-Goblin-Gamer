"""T-858: a run as a movie file that EmuHawk plays by itself. That a real one plays such a file to
the same end was checked by hand (TASK_TRACKER.md)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from ai_goblin_gamer.adapters.emuhawk_movie import preferred_core, save_movie
from ai_goblin_gamer.core import AdapterError, Button, GameId, InvalidValueError

GAME = GameId("NES", "sha1", "ab" * 20)
PAD = tuple(Button(name) for name in ("P1 A", "P1 Right", "P1 Start", "Power"))
A, RIGHT = PAD[:2]
MOVES = (frozenset[Button](), frozenset({RIGHT}), frozenset({A, RIGHT}))
STATE = bytes(range(256))


@pytest.fixture
def start(tmp_path: Path) -> Path:
    path = tmp_path / "start.State"
    with zipfile.ZipFile(path, "w") as made:
        made.writestr("BizState 1.0", "3")
        made.writestr("BizVersion.txt", "Version 2.11.1\r\n")
        made.writestr("Core.bin.zst", STATE)
        made.writestr("Framebuffer.bmp", b"a picture")
        made.writestr("SyncSettings.json", b'{"o": 1}')
    return path


def test_a_movie_holds_the_start_and_every_frames_buttons(tmp_path: Path, start: Path) -> None:
    to, before = tmp_path / "run.bk2", start.read_bytes()
    save_movie(to, start, GAME, PAD, MOVES, 2, "an engine")
    with zipfile.ZipFile(to) as movie:
        assert movie.read("Core.bin.zst") == STATE
        assert movie.read("SyncSettings.json") == b'{"o": 1}'
        header = dict(line.split(" ", 1) for line in movie.read("Header.txt").decode().splitlines())
        assert movie.read("Input Log.txt").decode().splitlines() == [
            "[Input]",
            "LogKey:#P1 A|P1 Right|P1 Start|Power|",
            *["|....|"] * 2,
            *["|.R..|"] * 2,
            *["|AR..|"] * 2,
            "[/Input]",
        ]
    assert header["Platform"] == "NES"
    assert header["GameName"] == "run"
    assert header["SHA1"] == "AB" * 20
    assert header["Core"] == "an engine"
    assert header["StartsFromSavestate"] == "True"
    assert header["emuVersion"] == header["OriginalEmuVersion"] == "Version 2.11.1"
    assert start.read_bytes() == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["run.bk2", "start.State"]


def test_one_of_the_same_name_is_replaced(tmp_path: Path, start: Path) -> None:
    to = tmp_path / "run.bk2"
    to.write_bytes(b"an older one")
    save_movie(to, start, GAME, PAD, MOVES, 4)
    assert zipfile.is_zipfile(to)


@pytest.mark.parametrize("left_out", ["Core.bin.zst", "BizVersion.txt"])
def test_a_start_that_is_not_emuhawks_is_refused(
    tmp_path: Path, start: Path, left_out: str
) -> None:
    other, to = tmp_path / "other.State", tmp_path / "run.bk2"
    with zipfile.ZipFile(start) as whole, zipfile.ZipFile(other, "w") as part:
        for name in whole.namelist():
            if name != left_out:
                part.writestr(name, whole.read(name))
    with pytest.raises(AdapterError):
        save_movie(to, other, GAME, PAD, MOVES, 4)
    assert not to.exists()


def test_what_the_disk_refuses_is_said_and_leaves_what_was_there(
    tmp_path: Path, start: Path
) -> None:
    to = tmp_path / "run.bk2"
    to.write_bytes(b"an older one")
    (tmp_path / "text.State").write_text("no zip")
    for wrong in (tmp_path / "none.State", tmp_path, tmp_path / "text.State"):
        with pytest.raises(AdapterError):
            save_movie(to, wrong, GAME, PAD, MOVES, 4)
    with pytest.raises(AdapterError):
        save_movie(tmp_path / "no folder" / "run.bk2", start, GAME, PAD, MOVES, 4)
    assert to.read_bytes() == b"an older one"
    assert len(list(tmp_path.iterdir())) == 3


def test_a_damaged_start_is_said(tmp_path: Path, start: Path) -> None:
    with zipfile.ZipFile(start, "w", zipfile.ZIP_DEFLATED) as made:
        made.writestr("BizVersion.txt", "Version 2.11.1")
        made.writestr("Core.bin", STATE * 40)
        at = made.getinfo("Core.bin").header_offset + 30 + len("Core.bin")
    content = bytearray(start.read_bytes())
    content[at : at + 20] = b"\xff" * 20
    start.write_bytes(content)
    with pytest.raises(AdapterError):
        save_movie(tmp_path / "run.bk2", start, GAME, PAD, MOVES, 4)
    assert not (tmp_path / "run.bk2").exists()


def test_a_run_that_can_not_be_is_refused(tmp_path: Path, start: Path) -> None:
    to = tmp_path / "run.bk2"
    for hold in (0, True, 1.5):
        with pytest.raises(InvalidValueError):
            save_movie(to, start, GAME, PAD, MOVES, hold)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        save_movie(to, start, GAME, PAD[1:], MOVES, 4)
    for pad in ((), (Button("P1|A"),)):
        with pytest.raises(InvalidValueError):
            save_movie(to, start, GAME, pad, (), 4)
    assert not to.exists()


def test_the_engine_is_the_one_the_user_has_chosen_for_that_console(tmp_path: Path) -> None:
    exe, config = tmp_path / "EmuHawk.exe", tmp_path / "config.ini"
    assert preferred_core(exe, "NES") == ""  # EmuHawk was never closed yet
    config.write_text(json.dumps({"PreferredCores": {"NES": "this", "X": 1}}), "utf-8-sig")
    assert preferred_core(exe, "NES") == "this"
    assert preferred_core(exe, "X") == preferred_core(exe, "SNES") == ""
    for text in ("", "[]", "{}", '{"PreferredCores": 3}'):
        config.write_text(text, "utf-8")
        assert preferred_core(exe, "NES") == ""
