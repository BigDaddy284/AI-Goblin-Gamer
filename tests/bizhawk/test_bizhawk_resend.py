"""T-631: the lab sends a request again when no reply comes, and nothing is done twice.

The user's run of 0.1.0rc5 ended when EmuHawk lost one byte of one request after about three
million of them: it acted on a cut-off message, read every later one from the wrong place,
and sat paused. Here the fake bridge stands in for EmuHawk; the real script, under a mock
EmuHawk that can lose a byte, is in ``test_lua_bridge.py``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import pytest
from fake_bridge import Behaviour, FakeBridge

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter, frame_command
from ai_goblin_gamer.core import AdapterError, Frame

MakePair = Callable[..., tuple[BizHawkAdapter, FakeBridge]]
USUAL = 0.5  # the usual wait for a reply with the suite's adapters


def copies(bridge: FakeBridge, command: str) -> list[float]:
    """When each copy of the first request for ``command`` arrived, from the first one."""
    at = [
        when
        for text, when in zip(bridge.received, bridge.received_at, strict=True)
        if text.split(" ")[1] == command
    ]
    return [round(when - at[0], 2) for when in at]


def said(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str]]:
    return [
        (r.levelname, r.getMessage())
        for r in caplog.records
        if r.name == "ai_goblin_gamer.adapters.bizhawk" and "EmuHawk" in r.getMessage()
    ]


def test_every_request_carries_its_check() -> None:
    assert frame_command("7 FRAME") == b"10 7 FRAME #7"
    long = "1234567 BUTTONS 50312041,5031204c656674"  # the user's: two buttons, a 7-digit id
    assert frame_command(long) == b"43 " + long.encode() + b" #39"
    with pytest.raises(UnicodeEncodeError):
        frame_command("7 FRAME é")


def test_the_fake_drops_what_fails_its_check_as_the_bridge_does(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    assert adapter.current_frame() == Frame(0)
    assert all(" #" not in text for text in bridge.received)  # kept without the check
    assert bridge.damaged == []


def test_a_request_lost_on_the_way_is_sent_again_and_answered(
    make_pair: MakePair, caplog: pytest.LogCaptureFixture
) -> None:
    """With no patience at all (the window's own reads): one lost request doesn't lose the
    link, as it did before."""
    adapter, bridge = make_pair(Behaviour(deaf_until={"FRAME": 2}))
    assert adapter.patience == 0
    began = time.monotonic()
    with caplog.at_level(logging.INFO, logger="ai_goblin_gamer"):
        assert adapter.current_frame() == Frame(0)
    assert USUAL - 0.1 < time.monotonic() - began < 2 * USUAL
    assert copies(bridge, "FRAME") == [0.0, pytest.approx(USUAL, abs=0.2)]
    sent = [text for text in bridge.received if " FRAME" in text]
    assert sent[0] == sent[1]  # the same request, the same id
    levels = [level for level, _ in said(caplog)]
    assert levels == ["WARNING", "INFO"]
    assert said(caplog)[0][1] == (
        "EmuHawk has not answered for 0.5 s; waiting up to 0.5 s more (a menu left open in "
        "EmuHawk, or its window being moved, holds the game up until it is let go). The "
        "request (FRAME) has been sent again, in case it was lost on the way"
    )
    assert said(caplog)[1][1].startswith("EmuHawk answered again after 0.")
    assert said(caplog)[1][1].endswith(" s (asked 2 times)")
    assert adapter.game_id().system == "PRACTICE"  # and the link goes on working


def test_asked_again_each_time_the_wait_has_doubled_until_patience_runs_out(
    make_pair: MakePair, caplog: pytest.LogCaptureFixture
) -> None:
    adapter, bridge = make_pair(Behaviour(silent={"FRAME"}))
    adapter.patience = 2.6
    began = time.monotonic()
    with (
        caplog.at_level(logging.INFO, logger="ai_goblin_gamer"),
        pytest.raises(AdapterError, match=r"EmuHawk stopped answering \(nothing for 3\.\d s\)"),
    ):
        adapter.current_frame()
    assert 3.3 < time.monotonic() - began < 4.2  # the usual 0.5 s and the patience, in 0.5 s
    # Sent, then again after 0.5 s, 1 s and 2 s of waiting; the next would be at 4 s.
    assert copies(bridge, "FRAME") == [
        0.0,
        pytest.approx(0.5, abs=0.2),
        pytest.approx(1.0, abs=0.2),
        pytest.approx(2.0, abs=0.2),
    ]
    assert [text for _, text in said(caplog)][1:3] == [
        "EmuHawk still has not answered FRAME after 1 s; sent it again",
        "EmuHawk still has not answered FRAME after 2 s; sent it again",
    ]
    assert [level for level, _ in said(caplog)] == ["WARNING", "INFO", "INFO", "WARNING"]


def test_without_patience_it_asks_again_once_then_the_link_is_lost(make_pair: MakePair) -> None:
    adapter, bridge = make_pair(Behaviour(silent={"FRAME"}))
    began = time.monotonic()
    with pytest.raises(AdapterError, match=r"EmuHawk stopped answering \(timed out\)"):
        adapter.current_frame()
    assert 2 * USUAL - 0.1 < time.monotonic() - began < 3 * USUAL - 0.1
    assert copies(bridge, "FRAME") == [0.0, pytest.approx(USUAL, abs=0.2)]


def test_a_slow_answer_is_asked_for_again_but_done_once(
    make_pair: MakePair, caplog: pytest.LogCaptureFixture
) -> None:
    adapter, bridge = make_pair(Behaviour(held_up={"ADVANCE": 1.3}))
    adapter.seconds_per_frame = 0.0  # the usual wait for an advance is then the usual 0.5 s
    adapter.patience = 5
    assert adapter.advance_frames(3) == Frame(3)
    assert bridge.game.frame == 3  # carried out once, though asked three times
    # The two repeated replies arrive before the next request's own: passed over. (And once
    # the bridge has answered that one, it has read everything sent before it: the frame
    # number is no longer asked for after an advance, T-632, so nothing else waits for it.)
    assert adapter.game_id().system == "PRACTICE"
    assert len(copies(bridge, "ADVANCE")) == 3
    assert adapter.current_frame() == Frame(3)
    assert adapter.advance_frames(2) == Frame(5)
    assert bridge.game.frame == 5


def test_a_slow_screenshot_is_asked_for_again_and_the_picture_is_the_one(
    make_pair: MakePair,
) -> None:
    adapter, bridge = make_pair(Behaviour(held_up={"SCREEN": 0.8}))
    adapter.patience = 5
    before = adapter.advance_frames(1)
    image = adapter.screen()
    # The repeated reply line is passed over first; and once this is answered the bridge has
    # read everything sent before it.
    assert adapter.game_id().system == "PRACTICE"
    assert len(copies(bridge, "SCREEN")) == 2
    again = adapter.screen()
    assert (again.width, again.height, again.pixels) == (image.width, image.height, image.pixels)
    assert adapter.current_frame() == before
    assert len([text for text in bridge.received if " SCREEN" in text]) == 3


def test_a_reply_to_an_earlier_request_is_passed_over(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(stale_first={"FRAME"}))
    adapter.advance_frames(4)
    assert adapter.current_frame() == Frame(4)  # not the 999 of the stale reply
    assert adapter.is_connected


def test_a_reply_to_a_request_not_yet_sent_is_a_protocol_error(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(wrong_id={"FRAME"}))
    with pytest.raises(AdapterError, match=r"protocol error: reply to request \d+, expected \d+"):
        adapter.current_frame()
    with pytest.raises(AdapterError, match="lost"):
        adapter.game_id()


def test_the_greeting_is_not_asked_for_again(make_pair: MakePair) -> None:
    """Only a request is sent again: waiting for the script's greeting sends nothing."""
    adapter, bridge = make_pair(Behaviour(greeting_delay=1.2), connect=False)
    adapter.connect()
    assert [text.split(" ")[1] for text in bridge.received] == ["CAPS"]
    assert bridge.damaged == []


def test_the_bridge_hanging_up_while_asked_again_is_said_plainly(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(hang_up_after={"FRAME": 0.8}))
    adapter.patience = 30
    began = time.monotonic()
    with pytest.raises(AdapterError, match="EmuHawk closed the connection"):
        adapter.current_frame()
    assert time.monotonic() - began < 3


class Gone:
    """A socket whose other end has gone: sending fails as the system says it does."""

    def __init__(self, error: OSError) -> None:
        self.error = error
        self.closed = False

    def settimeout(self, _seconds: float) -> None:
        pass

    def sendall(self, _data: bytes) -> None:
        raise self.error

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (BrokenPipeError(32, "Broken pipe"), "EmuHawk closed the connection"),
        (ConnectionResetError(104, "reset"), "EmuHawk closed the connection"),
        (ConnectionAbortedError(10053, "aborted"), "EmuHawk closed the connection"),
        (OSError(5, "no route"), r"the link to EmuHawk failed: \[Errno 5\] no route"),
    ],
)
def test_a_send_that_fails_says_why(make_pair: MakePair, error: OSError, said: str) -> None:
    adapter, _ = make_pair()
    real = adapter._bridge
    assert real is not None
    gone = Gone(error)
    adapter._bridge = gone  # type: ignore[assignment]
    try:
        with pytest.raises(AdapterError, match=said):
            adapter.current_frame()
        assert gone.closed  # the link is given up
        assert not adapter.is_connected or adapter._bridge is None
    finally:
        real.close()


def test_a_lost_request_is_asked_for_again_long_before_the_usual_wait_is_over(
    make_pair: MakePair, caplog: pytest.LogCaptureFixture
) -> None:
    # T-791, the user's night with 0.2.0rc9: 220 requests were lost, each answered at once
    # when asked for again, but only after the practice copies' usual wait of 30 s, which
    # all twelve copies sat through.
    adapter, bridge = make_pair(Behaviour(deaf_until={"FRAME": 2}))
    adapter.ask_sooner = 0.1
    began = time.monotonic()
    with caplog.at_level(logging.INFO, logger="ai_goblin_gamer"):
        assert adapter.current_frame() == Frame(0)
    assert time.monotonic() - began < USUAL - 0.1
    sent = [text for text in bridge.received if " FRAME" in text]
    assert len(sent) == 2
    assert sent[0] == sent[1]  # the same request, the same id: the bridge does it once
    assert [level for level, _ in said(caplog)] == ["INFO"]
    assert said(caplog)[0][1].startswith("EmuHawk answered FRAME after 0.")
    assert said(caplog)[0][1].endswith(" s, asked 2 times")
    assert adapter.game_id().system == "PRACTICE"  # and the link goes on working


def test_asking_sooner_changes_neither_how_long_it_waits_nor_what_is_done(
    make_pair: MakePair,
) -> None:
    adapter, bridge = make_pair(Behaviour(silent={"FRAME"}))
    adapter.ask_sooner = 0.1
    began = time.monotonic()
    with pytest.raises(AdapterError, match=r"EmuHawk stopped answering \(timed out\)"):
        adapter.current_frame()
    assert 2 * USUAL - 0.1 < time.monotonic() - began < 3 * USUAL - 0.1
    # At 0.1, 0.2 and 0.4 s, then as before once the usual 0.5 s are over.
    assert copies(bridge, "FRAME") == [
        pytest.approx(at, abs=0.2) for at in (0.0, 0.1, 0.2, 0.4, 0.5)
    ]


def test_every_copy_sent_is_counted_in_what_the_log_says(
    make_pair: MakePair, caplog: pytest.LogCaptureFixture
) -> None:
    # T-791 (review): the copies sent within the usual wait were left out of the count.
    adapter, bridge = make_pair(Behaviour(deaf_until={"FRAME": 5}))
    adapter.ask_sooner = 0.1
    with caplog.at_level(logging.INFO, logger="ai_goblin_gamer"):
        assert adapter.current_frame() == Frame(0)
    assert len(copies(bridge, "FRAME")) == 5
    assert said(caplog)[-1][1].endswith(" s (asked 5 times)")


def test_a_slow_step_asked_for_sooner_is_done_once(make_pair: MakePair) -> None:
    adapter, bridge = make_pair(Behaviour(held_up={"ADVANCE": 0.35}))
    adapter.seconds_per_frame = 0.0
    adapter.ask_sooner = 0.1
    assert adapter.advance_frames(3) == Frame(3)
    assert bridge.game.frame == 3
    assert adapter.game_id().system == "PRACTICE"  # the repeated replies are passed over


def test_a_request_for_many_frames_is_given_their_time_before_it_is_asked_for_again(
    make_pair: MakePair,
) -> None:
    adapter, bridge = make_pair(Behaviour(held_up={"ADVANCE": 0.3}))
    adapter.seconds_per_frame = 0.1
    adapter.ask_sooner = 0.1
    assert adapter.advance_frames(5) == Frame(5)  # 0.5 s for the frames, then 0.1 s
    assert copies(bridge, "ADVANCE") == [0.0]


def test_the_app_asks_again_after_a_second() -> None:
    assert BizHawkAdapter.ask_sooner == 1.0


def test_the_wait_for_each_picture_is_timed(make_pair: MakePair) -> None:
    # T-792
    adapter, _bridge = make_pair()
    adapter.stats.flush()
    adapter.screen()
    adapter.play_step(frozenset(), 2)
    assert "; then 2 pictures (average " in adapter.stats.summary()
