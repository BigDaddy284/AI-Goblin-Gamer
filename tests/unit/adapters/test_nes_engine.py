"""T-816: a practice copy on EmuHawk's NES engine, a small program of its own. The engine is a
made-up one (``made_engine``); the real one is checked by hand on our side, as EmuHawk is."""

from __future__ import annotations

import hashlib
import io
import os
import struct
import subprocess
import sys
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from made_engine import AT, CLOCK, COMMAND, GAME, LIVES, START, WALL, MadeEngine, start_file

from ai_goblin_gamer.adapters.engine import FLAG, EngineAdapter, program
from ai_goblin_gamer.adapters.nes_engine import (
    HEIGHT,
    RAM_SIZE,
    WIDTH,
    QuickNes,
    game_file,
    library_beside,
    serve,
    start_point,
)
from ai_goblin_gamer.adapters.small import make_small
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capability,
    CapabilityError,
    GameId,
    InvalidValueError,
)
from ai_goblin_gamer.player.practice_env import shrink

LEFT, RIGHT, B = Button("P1 Left"), Button("P1 Right"), Button("P1 B")


@pytest.fixture
def game(tmp_path: Path) -> Path:
    path = tmp_path / "Ä game.nes"
    path.write_bytes(GAME)
    return path


@pytest.fixture
def copy(game: Path) -> Iterator[EngineAdapter]:
    adapter = EngineAdapter(Path("good"), game, command=COMMAND)
    adapter.connect()
    yield adapter
    adapter.close()


def ram(adapter: EngineAdapter) -> bytes:
    return adapter.read_memory("RAM", 0, RAM_SIZE)


def test_a_step_gives_the_picture_the_memory_and_the_small_picture(copy: EngineAdapter) -> None:
    before = copy.current_frame().number
    shown = copy.play_step({RIGHT}, 4)
    assert copy.current_frame().number == before + 4
    assert (shown.width, shown.height) == (WIDTH, HEIGHT)
    assert shown.pixels == WALL[:, START + 8 : START + 8 + WIDTH].tobytes()
    assert ram(copy)[AT] == START + 8
    assert copy.read_memory("RAM", AT, 2) == ram(copy)[AT : AT + 2]
    # the small picture came with it, and is what practice would have made of the big one
    assert shown.small is not None
    assert np.array_equal(shown.small, make_small(shown.width, shown.height, shown.pixels))
    assert shrink(shown) is shown.small


def test_buttons_held_frames_and_the_screen_one_by_one(copy: EngineAdapter) -> None:
    copy.set_buttons({LEFT})
    copy.advance_frames(300)  # more than one request holds
    assert ram(copy)[AT] == 0  # at the wall's end
    assert copy.screen().pixels == WALL[:, :WIDTH].tobytes()


def test_it_offers_what_practice_needs_and_no_writes(copy: EngineAdapter) -> None:
    offered = copy.capabilities.supported
    assert Capability.WRITE_MEMORY not in offered
    assert Capability.POWER_ON not in offered
    assert not any(region.writable for region in copy.capabilities.regions)
    with pytest.raises(CapabilityError):
        copy.write_memory("RAM", 0, b"\x01", source="a test")


def test_the_games_fingerprint_is_the_hash_of_its_file(copy: EngineAdapter) -> None:
    assert copy.game_id() == GameId("NES", "sha1", hashlib.sha1(GAME).hexdigest())


def test_states_bring_back_the_moment_with_its_picture(copy: EngineAdapter) -> None:
    copy.play_step({RIGHT}, 4)
    kept, memory, shown = copy.save_state(), ram(copy), copy.screen()
    frame = copy.current_frame()
    copy.play_step({RIGHT}, 40)
    copy.load_state(kept)
    assert (ram(copy), copy.screen(), copy.current_frame()) == (memory, shown, frame)
    copy.release_state(kept)
    with pytest.raises(InvalidValueError):
        copy.load_state(kept)


def test_the_starting_point_emuhawk_kept_is_where_it_begins(
    copy: EngineAdapter, tmp_path: Path
) -> None:
    copy.load_state_file(start_file(tmp_path / "start.State", at=200, clock=7))
    assert (ram(copy)[AT], ram(copy)[CLOCK]) == (200, 7)  # not a frame later
    assert copy.screen().pixels == WALL[:, 200 : 200 + WIDTH].tobytes()
    assert copy.handed_over
    assert copy.history.clean_start


@pytest.mark.parametrize("wrong", ["missing", "no zip", "no core", "empty core", "too long"])
def test_a_starting_point_of_another_kind_is_refused_and_the_copy_lives_on(
    copy: EngineAdapter, tmp_path: Path, wrong: str
) -> None:
    path = tmp_path / "start.State"
    if wrong == "no zip":
        path.write_bytes(b"something else")
    elif wrong != "missing":
        with zipfile.ZipFile(path, "w") as kept:
            name = "Other.bin" if wrong == "no core" else "Core.bin"
            kept.writestr(name, b"" if wrong == "empty core" else struct.pack("<I", 99) + b"abc")
    with pytest.raises(AdapterError, match="starting point"):
        copy.load_state_file(path)
    assert copy.play_step({RIGHT}, 1).width == WIDTH


def test_the_state_is_taken_out_whole(tmp_path: Path) -> None:
    assert start_point(start_file(tmp_path / "s", 1, 2, 3)) == struct.pack("<III", 1, 2, 3)


def test_a_game_in_a_zip_is_opened(tmp_path: Path) -> None:
    path = tmp_path / "game.zip"
    with zipfile.ZipFile(path, "w") as kept:
        kept.writestr("read me.txt", "x")
        kept.writestr("Game.NES", GAME)
    assert game_file(path) == GAME
    with zipfile.ZipFile(path, "a") as kept:
        kept.writestr("two.nes", GAME)
    with pytest.raises(AdapterError, match="2 NES games"):
        game_file(path)


def test_a_game_the_engine_does_not_know_is_said_and_nothing_is_left_running(
    tmp_path: Path,
) -> None:
    path = tmp_path / "other.nes"
    path.write_bytes(b"another game")
    started: list[subprocess.Popen[bytes]] = []

    def start(*args: object, **more: object) -> subprocess.Popen[bytes]:
        started.append(subprocess.Popen(*args, **more))  # type: ignore[call-overload]
        return started[-1]

    adapter = EngineAdapter(Path("good"), path, command=COMMAND, starter=start)
    with pytest.raises(AdapterError, match="Unsupported mapper"):
        adapter.connect()
    assert not adapter.is_connected
    assert started[0].wait(timeout=5) is not None


def test_what_the_engine_prints_does_not_reach_the_app(game: Path) -> None:
    adapter = EngineAdapter(Path("prints"), game, command=COMMAND)
    adapter.connect()
    assert adapter.play_step({RIGHT}, 4).width == WIDTH
    adapter.disconnect()


@pytest.mark.parametrize("kind", ["dies", "hangs"])
def test_a_copy_that_ends_or_hangs_is_an_error_soon(game: Path, kind: str) -> None:
    adapter = EngineAdapter(Path(kind), game, command=COMMAND, reply_timeout=2.0)
    adapter.connect()
    adapter.play_step({RIGHT}, 4)
    began = time.monotonic()
    with pytest.raises(AdapterError, match="stopped"):
        adapter.play_step({RIGHT}, 4)
    assert time.monotonic() - began < 20
    with pytest.raises(AdapterError):  # and stays one
        adapter.play_step({RIGHT}, 4)
    adapter.close()
    adapter.close()


def test_a_program_that_is_something_else_is_an_error(game: Path) -> None:
    adapter = EngineAdapter(
        Path("good"), game, command=[sys.executable, "-c", "print('hello there, all of you')"]
    )
    with pytest.raises(AdapterError, match="stopped"):
        adapter.connect()


def test_a_program_that_cannot_be_started_is_an_error(game: Path, tmp_path: Path) -> None:
    adapter = EngineAdapter(Path("good"), game, command=[str(tmp_path / "nothing here")])
    with pytest.raises(AdapterError, match="could not be started"):
        adapter.connect()


def test_the_program_ends_when_the_app_is_gone(game: Path) -> None:
    child = subprocess.Popen(COMMAND, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert child.stdin is not None
    child.stdin.close()
    assert child.wait(timeout=20) == 0
    assert child.stdout is not None
    child.stdout.close()


def test_disconnecting_ends_the_program(copy: EngineAdapter) -> None:
    running = copy._program
    copy.disconnect()
    assert running.poll() is not None


# --- the program as the app starts it ----------------------------------------------------------


def test_the_app_is_its_own_practice_program(game: Path, tmp_path: Path) -> None:
    """The real command, with no engine there: it answers, and says so."""
    adapter = EngineAdapter(tmp_path / "libquicknes.dll", game)
    with pytest.raises(AdapterError, match="can't be used"):
        adapter.connect()


def test_the_windows_build_starts_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert program() == [sys.executable, FLAG]


def test_the_program_does_not_load_the_learner_or_the_window() -> None:
    code = (
        "import sys, io\n"
        "import ai_goblin_gamer.cli, ai_goblin_gamer.adapters.nes_engine\n"
        "print([m for m in ('torch', 'PySide6') if m in sys.modules])"
    )
    said = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert said.stdout.strip() == "[]"


def test_requests_it_does_not_know_and_requests_cut_short() -> None:
    asks = struct.pack("<cI", b"P", 2) + b"\0\1" + struct.pack("<cI", b"?", 0) + b"S\1"
    answers = io.BytesIO()
    serve(io.BytesIO(asks), answers, MadeEngine)
    said = answers.getvalue()
    assert said.count(b"no game is open") == 2
    assert said[:1] == b"-"


def test_the_library_is_looked_for_beside_emuhawk(tmp_path: Path) -> None:
    exe = tmp_path / "EmuHawk.exe"
    assert library_beside(exe) is None
    (tmp_path / "dll").mkdir()
    name = "libquicknes.dll" if sys.platform == "win32" else "libquicknes.so"
    (tmp_path / "dll" / name).write_bytes(b"")
    assert library_beside(exe) == tmp_path / "dll" / name
    with pytest.raises(AdapterError, match="can't be used"):
        QuickNes(tmp_path / "dll" / name, GAME)


def test_a_life_and_memory_are_read_after_every_step(copy: EngineAdapter) -> None:
    copy.play_step({B}, 1)
    assert ram(copy)[LIVES] == 2
    assert os.getpid() != copy._program.pid
