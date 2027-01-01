"""T-844: the card is asked from a small program of its own."""

from __future__ import annotations

import io
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cartridge import FRAMES, POSITION, write_cartridge
from stand_in import COMMAND, LEFT, RIGHT, ask, kept, needs_opencl, way

from ai_goblin_gamer import cli
from ai_goblin_gamer.adapters.swift import program as module
from ai_goblin_gamer.adapters.swift.program import (
    FLAG,
    CardProgram,
    _hear,
    _send,
    card_line,
    program,
    serve,
)
from ai_goblin_gamer.core import AdapterError

PADS = np.array([0, LEFT, RIGHT], np.uint8)
HOW: dict[str, Any] = {"seconds": 1.0, "beyond": 0, "most": 4, "rest": 0.0}


@pytest.fixture
def card() -> Iterator[CardProgram]:
    made = CardProgram(command=COMMAND)
    yield made
    made.close()


def _ways() -> Any:
    return way(placed=(1, 0))


@needs_opencl
def test_a_game_goes_to_the_card_and_its_ways_come_back(card: CardProgram, tmp_path: Path) -> None:
    game = write_cartridge(tmp_path)
    before = game.read_bytes()
    assert card.open(game)
    held = [kept(at_16=100)]
    assert card.convert(held, np.full((1, 40), RIGHT, np.uint8)) > 0.9
    played, seen = card.show(held, np.full((1, 6), LEFT, np.uint8))
    assert played.tolist() == [6]
    assert seen[0, -1, [FRAMES, POSITION]].tolist() == [6, 94]
    asked = ask(pads=3, count_at=(POSITION, -1), stretch=8)
    found = card.beam(asked, PADS, held, _ways(), depth=2, **HOW)
    assert found[0].moves in {(1, 1), (2, 2)}
    whole, alone = card.pace()
    assert 0 < whole <= alone
    played, there = card.ends(held, np.full((1, 6), LEFT, np.uint8), np.array([4]))
    assert (played.tolist(), there[0, POSITION]) == ([6], 96)
    assert game.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [game.name]


@needs_opencl
def test_a_search_that_is_let_go_of_is_answered_soon(card: CardProgram, tmp_path: Path) -> None:
    card.open(write_cartridge(tmp_path))
    card.convert([kept()], np.full((1, 40), RIGHT, np.uint8))
    asked = ask(pads=3, count_at=(POSITION, -1), stretch=8)
    found: list[Any] = ["not yet"]

    def look() -> None:
        found[:] = card.beam(asked, PADS, [kept()], _ways(), **{**HOW, "seconds": 600}, depth=2000)

    looking = threading.Thread(target=look)
    looking.start()
    time.sleep(1)
    card.stop()
    looking.join(30)
    assert found == []
    assert card.show([kept()], np.zeros((1, 1), np.uint8))[0].tolist() == [1]  # and goes on


@needs_opencl
def test_what_goes_wrong_there_is_said_here_and_the_program_goes_on(
    card: CardProgram, tmp_path: Path
) -> None:
    path = tmp_path / "game.nes"
    path.write_bytes(b"no game at all")
    with pytest.raises(AdapterError):
        card.open(path)
    assert card._ask("open", write_cartridge(tmp_path, "other.nes"))
    with pytest.raises(AdapterError, match="unknown question"):
        card._ask("sing")


def test_nothing_is_asked_of_a_program_that_is_not_there(tmp_path: Path) -> None:
    card = CardProgram(command=COMMAND)
    card.stop()
    with pytest.raises(AdapterError, match="not running"):
        card.show([kept()], np.zeros((1, 1), np.uint8))
    with pytest.raises(AdapterError, match="could not be started"):
        CardProgram(command=[str(tmp_path / "nothing")]).open(tmp_path)


@pytest.mark.parametrize("said", ["raise SystemExit(3)", "print('hello' * 9)"])
def test_a_program_that_falls_over_is_an_error_and_no_more(said: str, tmp_path: Path) -> None:
    card = CardProgram(command=[sys.executable, "-c", said])
    with pytest.raises(AdapterError, match="stopped"):
        card.open(tmp_path)
    with pytest.raises(AdapterError, match="not running"):
        card.convert([kept()], np.zeros((1, 1), np.uint8))


def test_a_question_outstanding_ends_as_the_program_is_closed(tmp_path: Path) -> None:
    card = CardProgram(command=[sys.executable, "-c", "import time; time.sleep(60)"])
    said: list[str] = []

    def ask_it() -> None:
        try:
            card.open(tmp_path)
        except AdapterError as exc:
            said.append(str(exc))

    asking = threading.Thread(target=ask_it)
    asking.start()
    while card._program is None:
        time.sleep(0.01)
    running = card._program
    time.sleep(0.2)
    card.close()
    asking.join(20)
    assert not asking.is_alive()
    assert len(said) == 1
    assert running.poll() is not None
    card.close()


def test_a_program_closed_before_it_was_started_does_not_stay(tmp_path: Path) -> None:
    started: list[subprocess.Popen[bytes]] = []

    def starter(*given: Any, **how: Any) -> Any:
        started.append(subprocess.Popen(*given, **how))
        return started[-1]

    card = CardProgram(command=[sys.executable, "-c", "input()"], starter=starter)
    card.close()
    with pytest.raises(AdapterError):
        card.open(tmp_path)
    assert started[0].poll() is not None


def test_one_that_can_not_be_killed_holds_up_nobody(tmp_path: Path) -> None:
    class Stuck:  # in its driver
        def __init__(self) -> None:
            self.stdin, self.stdout = io.BytesIO(), self

        def kill(self) -> None: ...

        def wait(self, timeout: float) -> None:
            raise subprocess.TimeoutExpired("it", timeout)

        def close(self) -> None:
            raise AssertionError("this waits for whoever reads it")

    card = CardProgram(starter=lambda *given, **how: Stuck())
    card._start()
    card.end()
    assert card._program is None


def test_it_can_be_begun_again_after_it_was_ended(tmp_path: Path) -> None:
    says = "from ai_goblin_gamer.adapters.swift import program as p; "
    says += "p.best_device = lambda: None; p.main()"
    card = CardProgram(command=[sys.executable, "-c", says])
    assert card.hello() == ""
    card.end()
    with pytest.raises(AdapterError, match="not running"):
        card.pace()
    assert card.hello() == ""
    card.close()


def test_a_driver_that_never_answers_does_not_hold_up_the_self_check() -> None:
    with pytest.raises(AdapterError, match="stopped"):
        card_line([sys.executable, "-c", "import time; time.sleep(60)"], most=0.5)


def test_the_options_go_to_what_starts_it(tmp_path: Path) -> None:
    given: dict[str, Any] = {}

    def starter(command: list[str], **how: Any) -> Any:
        given.update(how, command=command)
        raise OSError("not today")

    with pytest.raises(AdapterError, match="not today"):
        CardProgram(starter=starter, options={"creationflags": 7}).open(tmp_path)
    assert given["creationflags"] == 7
    assert given["command"] == program()


def test_questions_are_answered_in_turn_until_there_are_no_more(tmp_path: Path) -> None:
    asks, answers = io.BytesIO(), io.BytesIO()
    _send(asks, ("show", ([kept()], np.zeros((1, 1))), {}))
    _send(asks, ("quit", (), {}))
    asks.seek(0)
    serve(asks, answers, stand_in=True)
    answers.seek(0)
    assert _hear(answers) == (False, "no game is on the card")
    assert _hear(answers) == (False, "unknown question 'quit'")
    with pytest.raises(EOFError):
        _hear(answers)


# --- how the app starts it ------------------------------------------------------------------------


def test_the_app_starts_itself_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    assert program() == [sys.executable, "-m", "ai_goblin_gamer", FLAG]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert program() == [sys.executable, FLAG]
    monkeypatch.setattr(module, "main", lambda: 7)
    assert cli.main([FLAG]) == 7


def test_the_flag_is_not_in_the_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert FLAG not in capsys.readouterr().out


@needs_opencl
def test_what_is_said_of_the_card() -> None:
    assert card_line(COMMAND).endswith(" can help the search")


def test_that_there_is_no_card_is_no_fault() -> None:
    none = "from ai_goblin_gamer.adapters.swift import program as p; "
    none += "p.best_device = lambda: None; p.main()"
    assert card_line([sys.executable, "-c", none]) == "no graphics card for it: it does without"


def test_a_copy_without_its_files_says_so() -> None:
    broken = "import sys; sys.modules['pyopencl'] = None; "
    broken += "from ai_goblin_gamer.adapters.swift.program import main; main()"
    with pytest.raises(AdapterError, match="pyopencl"):
        card_line([sys.executable, "-c", broken])


def test_how_much_is_left_to_others_is_told_while_it_works_and_has_no_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # T-853: in the middle of a look, and the questions after it have their own answers
    told: list[float] = []
    at_it = threading.Event()

    def leave(self: object, rest: float) -> None:
        told.append(rest)
        at_it.set()

    def beam(self: object, *_given: object) -> float:
        assert at_it.wait(10)
        return told[-1]

    monkeypatch.setattr(module._Served, "leave", leave)
    monkeypatch.setattr(module._Served, "beam", beam)
    asks, answers = io.BytesIO(), io.BytesIO()
    _send(asks, ("beam", (), {}))
    _send(asks, ("leave", (0.25,), {}))
    _send(asks, ("pace", (), {}))
    asks.seek(0)
    serve(asks, answers)
    answers.seek(0)
    assert [_hear(answers), _hear(answers)] == [(True, 0.25), (True, (0.0, 0.0))]


def test_a_program_that_is_not_there_is_told_nothing() -> None:
    CardProgram(command=["nothing"]).leave(0.5)
