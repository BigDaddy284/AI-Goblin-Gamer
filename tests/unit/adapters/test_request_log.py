"""How fast the emulator answers (T-623a): counts and times, summed up now and then."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters.request_log import RequestStats
from ai_goblin_gamer.core import InvalidValueError


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_a_summary_after_each_ten_seconds_of_use() -> None:
    clock = Clock()
    reports: list[str] = []
    stats = RequestStats(reports.append, clock=clock)
    for _ in range(25):  # one request a second, each taking 20 ms
        clock.now += 1
        stats.record("READ", 0.02, 8192)
    # Use began 20 ms before the first answer; each summary comes with the first request that
    # ends ten or more seconds after that: the 11th (at 10.02 s) and the 22nd.
    assert len(reports) == 2
    assert reports[0] == (
        "EmuHawk answered 11 requests in 10.0 s: READ 11 (average 20 ms, longest 20 ms, 90.1 kB)"
    )
    assert reports[1].startswith("EmuHawk answered 11 requests in 10.0 s: READ 11 ")
    stats.flush()  # the connection ends: the rest
    assert reports[2].startswith("EmuHawk answered 3 requests in 2.0 s: READ 3 ")
    stats.flush()  # nothing more to say
    assert len(reports) == 3


def test_per_command_busiest_first_with_failures() -> None:
    clock = Clock()
    reports: list[str] = []
    stats = RequestStats(reports.append, every=60, clock=clock)
    clock.now += 0.5
    stats.record("ADVANCE", 0.016, 3)
    stats.record("READ", 0.090, 8192, ok=False)  # the longest first: the longest is kept
    stats.record("READ", 0.030, 8192)
    stats.record("FRAME", 0.001, 2_000_000)
    stats.record("GAME", 0.002, 12)
    clock.now += 1.5
    assert stats.summary() == (
        "EmuHawk answered 5 requests in 1.5 s: READ 2 (average 60 ms, longest 90 ms, 16.4 kB), "
        "ADVANCE 1 (average 16 ms, longest 16 ms, 3 B), GAME 1 (average 2 ms, longest 2 ms, "
        "12 B), FRAME 1 (average 1 ms, longest 1 ms, 2.0 MB); 1 failed"
    )
    assert reports == []


def test_the_first_request_counts_from_when_it_began() -> None:
    clock = Clock()
    reports: list[str] = []
    stats = RequestStats(reports.append, clock=clock)
    clock.now += 12
    stats.record("ADVANCE", 12.0, 3)  # a long advance: it alone is ten seconds of use
    assert reports == [
        "EmuHawk answered 1 requests in 12.0 s: ADVANCE 1 (average 12000 ms, longest 12000 ms, 3 B)"
    ]


def test_the_frames_run_are_said_and_start_again_with_each_report() -> None:
    clock = Clock()
    reports: list[str] = []
    stats = RequestStats(reports.append, clock=clock)
    for _ in range(4):
        clock.now += 3
        stats.record("ADVANCE", 1.0, 400, frames=8)
        stats.record("SCREEN", 0.0, 5000)
    assert reports == [
        "EmuHawk answered 7 requests and ran 32 frames in 10.0 s: ADVANCE 4 (average 1000 ms, "
        "longest 1000 ms, 1.6 kB), SCREEN 3 (average 0 ms, longest 0 ms, 15.0 kB)"
    ]
    clock.now += 1
    stats.record("ADVANCE", 0.5, 400, ok=False)  # failed: no frames to count
    assert stats.summary().startswith("EmuHawk answered 2 requests in 1.0 s: ")
    stats.record("ADVANCE", 0.5, 400, frames=1)
    assert stats.summary().startswith("EmuHawk answered 3 requests and ran 1 frames in 1.0 s: ")


def test_nothing_counted() -> None:
    reports: list[str] = []
    stats = RequestStats(reports.append)
    assert stats.summary() == "EmuHawk: no requests"
    stats.flush()
    assert reports == []


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"every": 0}, "positive"),
        ({"every": -1}, "positive"),
        ({"every": True}, "positive"),
        ({"every": "10"}, "positive"),
        ({"clock": 5}, "callables"),
    ],
)
def test_bad_settings(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(InvalidValueError, match=match):
        RequestStats(print, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="callables"):
        RequestStats(None)  # type: ignore[arg-type]


def test_the_wait_for_pictures_is_said_beside_the_requests() -> None:
    # T-792: a practice step's reply comes when its frames have run; EmuHawk then makes the
    # picture. Without the second time the log couldn't say which of the two is slow.
    clock = Clock()
    reports: list[str] = []
    stats = RequestStats(reports.append, every=60, clock=clock)
    clock.now += 1
    stats.record("PRACTICE", 0.025, 30)
    stats.picture(0.010, 4000)
    stats.record("PRACTICE", 0.025, 30)
    stats.picture(0.030, 5000)
    assert stats.summary() == (
        "EmuHawk answered 2 requests in 0.0 s: PRACTICE 2 (average 25 ms, longest 25 ms, 60 B); "
        "then 2 pictures (average 20 ms, longest 30 ms, 9.0 kB)"
    )
    stats.flush()
    stats.record("READ", 0.02, 10)
    assert "picture" not in stats.summary()  # counted afresh after each report
