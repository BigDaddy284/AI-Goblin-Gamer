"""T-819: full speed asked of Windows, and what the log says of the PC's speed."""

from __future__ import annotations

import ctypes
import logging
import sys
import time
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


@pytest.mark.parametrize(("pid", "which"), [(None, "the app"), (4321, "a practice copy")])
def test_a_refusal_is_written_in_the_log(
    pid: int | None, which: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=pc_speed.__name__)
    full_speed(pid, kernel=Windows())
    assert caplog.messages == []
    full_speed(pid, kernel=Windows(refuses=(5, 1)))
    assert len(caplog.messages) == 1
    assert f"did not accept the request not to slow {which}" in caplog.messages[0]


# Q5
RAN, USED = "The processor ran at", "the PC was last used"


@pytest.mark.parametrize(
    ("fast", "busy", "idle", "said"),
    [
        (
            61.6,
            97.8,
            2580.0,
            f"{RAN} 62% of its rated speed and was 98% busy; {USED} 43 minutes ago",
        ),
        (131.2, 0.0, 59.0, f"{RAN} 131% of its rated speed and was 0% busy; {USED} just now"),
        (100.0, None, 60.0, f"{RAN} 100% of its rated speed; {USED} 1 minute ago"),
        (88.0, 40.2, None, f"{RAN} 88% of its rated speed and was 40% busy"),
        (None, None, 7200.0, "The PC was last used 120 minutes ago"),
    ],
)
def test_the_note_in_words(
    fast: float | None, busy: float | None, idle: float | None, said: str
) -> None:
    assert in_words(fast, busy, idle) == f"{said}."


def test_no_note_where_windows_tells_nothing() -> None:
    assert in_words(None, None, None) == ""
    assert in_words(0.0, 50.0, None) == ""  # a virtual machine that does not tell the speed


def test_how_long_ago_survives_the_clock_that_starts_again() -> None:
    assert idle_seconds(now=90_000, last=30_000) == 60.0
    assert idle_seconds(now=4_000, last=0xFFFF_FFFF - 999) == 5.0  # Windows' clock wraps
    assert idle_seconds(now=30_000, last=30_016) == 0.0  # Windows may be a little ahead


def test_a_reading_that_breaks_gives_no_note(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> float:
        raise OSError("no such counter")

    monkeypatch.setattr(pc_speed, "ON_WINDOWS", True)
    monkeypatch.setattr(pc_speed, "_processor", broken)
    monkeypatch.setattr(pc_speed, "_idle", lambda: 120.0)
    assert pc_note() == "The PC was last used 2 minutes ago."
    monkeypatch.setattr(pc_speed, "_idle", broken)
    assert pc_note() == ""


def test_counters_that_cannot_be_had_are_tried_once(monkeypatch: pytest.MonkeyPatch) -> None:
    tried: list[int] = []

    def none() -> None:
        tried.append(1)
        raise OSError("no such counter")

    monkeypatch.setattr(pc_speed, "ON_WINDOWS", True)
    monkeypatch.setattr(pc_speed, "_READER", None)
    monkeypatch.setattr(pc_speed, "_BROKEN", False)
    monkeypatch.setattr(pc_speed, "_Processor", none)
    monkeypatch.setattr(pc_speed, "_idle", lambda: None)
    assert [pc_note(), pc_note()] == ["", ""]
    assert tried == [1]


# Q6
@pytest.mark.skipif(sys.platform != "win32", reason="Windows' own functions")
def test_windows_itself_accepts() -> None:
    assert full_speed() is True


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' own functions")
def test_windows_itself_tells_the_processors_speed_and_the_last_use() -> None:
    """Asked for directly: the note hides what breaks."""
    counts = pc_speed._Processor()
    counts.read()
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        sum(k * k for k in range(10_000))
    fast, busy = counts.read()
    print("the processor, as Windows tells it:", fast, busy)
    assert fast is not None
    assert busy is not None
    assert 5 < fast < 400
    assert 0 < busy <= 100.5
    idle = pc_speed._idle()
    assert idle is not None
    assert idle >= 0
