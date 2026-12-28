"""T-819: full speed asked of Windows, and what the log says of the PC's speed."""

from __future__ import annotations

import ctypes
import re
import sys
from typing import Any

import pytest

from ai_goblin_gamer.adapters import pc_speed
from ai_goblin_gamer.adapters.pc_speed import full_speed, idle_seconds, in_words, pc_note

THIS_ONE = 7001  # the stand-in's handle for the asking program
OTHER = 7002  # and for the one it opened


class Windows:
    """A stand-in for the few calls of Windows' kernel32 that are made."""

    def __init__(self, *, refuses: tuple[int, ...] = (), gone: bool = False) -> None:
        self.refuses, self.gone = refuses, gone
        self.asked: list[tuple[int, int, int, int, int, int]] = []
        self.opened: list[tuple[int, int]] = []
        self.closed: list[int] = []

    def GetCurrentProcess(self) -> int:  # noqa: N802 - Windows' own name
        return THIS_ONE

    def OpenProcess(self, access: int, _inherit: bool, pid: int) -> int | None:  # noqa: N802
        self.opened.append((access, pid))
        return None if self.gone else OTHER

    def CloseHandle(self, handle: int) -> int:  # noqa: N802
        self.closed.append(handle)
        return 1

    def SetProcessInformation(self, handle: int, kind: int, what: Any, size: int) -> int:  # noqa: N802
        state = ctypes.cast(what, ctypes.POINTER(ctypes.c_uint32 * 3)).contents
        self.asked.append((handle, kind, size, state[0], state[1], state[2]))
        return 0 if state[1] in self.refuses else 1


# Q1
def test_this_program_is_not_to_be_slowed_and_keeps_its_timers() -> None:
    windows = Windows()
    assert full_speed(kernel=windows) is True
    # Kind 4 is ProcessPowerThrottling; three numbers of 4 bytes: version 1, which of them we
    # settle (1 the speed, 4 the timers), and which of those are slowed: none.
    assert windows.asked == [(THIS_ONE, 4, 12, 1, 5, 0)]
    assert windows.opened == []
    assert windows.closed == []


def test_another_program_is_opened_asked_for_and_let_go() -> None:
    windows = Windows()
    assert full_speed(4321, kernel=windows) is True
    assert windows.opened == [(0x0200, 4321)]  # only the right to set
    assert [asked[0] for asked in windows.asked] == [OTHER]
    assert windows.closed == [OTHER]


# Q2
def test_a_windows_that_knows_only_the_speed_is_asked_for_that() -> None:
    windows = Windows(refuses=(5,))
    assert full_speed(kernel=windows) is True
    assert [(asked[4], asked[5]) for asked in windows.asked] == [(5, 0), (1, 0)]


# Q3
def test_refused_is_said() -> None:
    windows = Windows(refuses=(5, 1))
    assert full_speed(4321, kernel=windows) is False
    assert windows.closed == [OTHER]


def test_a_program_that_is_gone_is_no_trouble() -> None:
    windows = Windows(gone=True)
    assert full_speed(4321, kernel=windows) is False
    assert windows.asked == []
    assert windows.closed == []


def test_an_older_windows_without_the_call_is_no_trouble() -> None:
    class Older(Windows):
        def SetProcessInformation(self, *_: Any) -> int:  # noqa: N802
            raise AttributeError("function 'SetProcessInformation' not found")

    windows = Older()
    assert full_speed(4321, kernel=windows) is False
    assert windows.closed == [OTHER]


# Q4
def test_off_windows_nothing_is_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pc_speed, "ON_WINDOWS", False)
    assert full_speed() is False
    assert full_speed(4321) is False
    assert pc_note() == ""


# Q5
@pytest.mark.parametrize(
    ("percent", "idle", "said"),
    [
        (
            61.6,
            2580.0,
            "This PC: the processor ran at 62% of its rated speed; last used 43 minutes ago.",
        ),
        (
            131.2,
            59.0,
            "This PC: the processor ran at 131% of its rated speed; last used just now.",
        ),
        (
            100.0,
            60.0,
            "This PC: the processor ran at 100% of its rated speed; last used 1 minute ago.",
        ),
        (88.0, None, "This PC: the processor ran at 88% of its rated speed."),
        (None, 7200.0, "This PC: last used 120 minutes ago."),
        (None, None, ""),
        (0.0, None, ""),  # a virtual machine that does not tell
    ],
)
def test_the_note_in_words(percent: float | None, idle: float | None, said: str) -> None:
    assert in_words(percent, idle) == said


def test_how_long_ago_survives_the_clock_that_starts_again() -> None:
    assert idle_seconds(now=90_000, last=30_000) == 60.0
    assert idle_seconds(now=4_000, last=0xFFFF_FFFF - 999) == 5.0  # Windows' clock wraps


def test_a_reading_that_breaks_gives_no_note(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> float:
        raise OSError("no such counter")

    monkeypatch.setattr(pc_speed, "ON_WINDOWS", True)
    monkeypatch.setattr(pc_speed, "_processor", broken)
    monkeypatch.setattr(pc_speed, "_idle", lambda: 120.0)
    assert pc_note() == "This PC: last used 2 minutes ago."
    monkeypatch.setattr(pc_speed, "_idle", broken)
    assert pc_note() == ""


# Q6
@pytest.mark.skipif(sys.platform != "win32", reason="Windows' own functions")
def test_windows_itself_agrees_and_tells() -> None:
    assert full_speed() is True
    pc_note()  # the first reading only starts the measuring
    sum(k * k for k in range(3_000_000))
    note = pc_note()
    assert note == "" or re.fullmatch(
        r"This PC: (the processor ran at \d+% of its rated speed)?(; )?"
        r"(last used (just now|\d+ minutes? ago))?\.",
        note,
    ), note
