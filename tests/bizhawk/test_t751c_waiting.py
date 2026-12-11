"""T-751c, AC 1: the bridge's waiting loop, the real goblin_bridge.lua under the mock EmuHawk.

While EmuHawk is unpaused (the user playing to the moment to hand over) a script waiting in
``emu.yield()`` is woken twice a frame, and each look for a message holds EmuHawk's own thread
for up to the socket's time-out: looking on every wake ran the game at half speed on a real
EmuHawk (the planner's reading 1). So the bridge looks on every 12th wake while unpaused and on
every wake while paused. The test is the lab here: it listens, takes the greeting and sends
messages itself, and wakes the script one wake at a time (``by_hand``).
"""

from __future__ import annotations

import socket
import time
from collections.abc import Iterator

import pytest
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters.bizhawk import GREETING, FrameReader, frame_command

IDLE_SKIP = 12  # the script's own number: a look on every 12th wake while unpaused


class Lab:
    """The lab's end of the socket, by hand: one request at a time, replies read as they come."""

    def __init__(self) -> None:
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(1)
        self.port = self.server.getsockname()[1]
        self.sock: socket.socket | None = None
        self.reader = FrameReader()
        self.next_id = 1

    def accept(self) -> str:
        self.server.settimeout(5)
        self.sock, _ = self.server.accept()
        self.sock.settimeout(5)
        return self.wait_reply()

    def send(self, command: str) -> str:
        """Send a request; its id."""
        assert self.sock is not None
        request_id = str(self.next_id)
        self.next_id += 1
        self.sock.sendall(frame_command(f"{request_id} {command}"))
        return request_id

    def reply(self) -> str | None:
        """A reply already sent, or None: nothing waits."""
        assert self.sock is not None
        self.sock.setblocking(False)
        try:
            while True:
                chunk = self.sock.recv(65536)
                if not chunk:
                    break
                self.reader.feed(chunk)
        except BlockingIOError:
            pass
        finally:
            self.sock.setblocking(True)
            self.sock.settimeout(5)
        return self.reader.next_message()

    def wait_reply(self, seconds: float = 5.0) -> str:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            message = self.reply()
            if message is not None:
                return message
            time.sleep(0.005)
        raise TimeoutError("no reply")

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
        self.server.close()


Pair = tuple[Lab, MockEmuHawk]


@pytest.fixture
def pair() -> Iterator[Pair]:
    lab = Lab()
    emuhawk = MockEmuHawk(lab.port, reconnect=False)
    emuhawk.by_hand = True  # the test wakes the script, one wake at a time
    emuhawk.start()
    try:
        assert lab.accept().startswith(GREETING)
        settled(emuhawk)
        yield lab, emuhawk
    finally:
        emuhawk.stop()
        lab.close()
        assert emuhawk.errors == []


def settled(emuhawk: MockEmuHawk) -> None:
    """Wait until the script is waiting in emu.yield() for its next wake."""
    end = time.monotonic() + 5
    while emuhawk.yielded <= emuhawk.woken:
        assert time.monotonic() < end, "the script never yielded"
        time.sleep(0.002)


def wakes_until_reply(lab: Lab, emuhawk: MockEmuHawk, request_id: str, most: int = 50) -> int:
    """Wake the script one wake at a time until the request is answered: how many wakes."""
    for count in range(1, most + 1):
        emuhawk.wake()
        message = lab.reply()
        if message is not None:
            assert message.startswith(f"R{request_id} OK"), message
            return count
    raise AssertionError(f"no reply in {most} wakes")


def test_unpaused_120_wakes_with_no_message_look_10_times(pair: Pair) -> None:
    _, emuhawk = pair
    assert emuhawk.paused  # the script pauses EmuHawk before it greets
    emuhawk.paused = False  # the user unpauses (EmuHawk's Pause key)
    looks, frames = emuhawk.looks, emuhawk.free_frames
    emuhawk.wake(120)
    assert emuhawk.looks - looks == 10
    assert emuhawk.free_frames - frames == 120  # the game ran a frame on every wake


def test_paused_every_wake_looks(pair: Pair) -> None:
    _, emuhawk = pair
    looks, frames = emuhawk.looks, emuhawk.free_frames
    emuhawk.wake(30)
    assert emuhawk.looks - looks == 30
    assert emuhawk.free_frames == frames  # paused: nothing ran


@pytest.mark.parametrize("before", [0, 1, 5, 11, 12, 13])
def test_a_message_while_unpaused_is_answered_within_12_wakes(pair: Pair, before: int) -> None:
    lab, emuhawk = pair
    emuhawk.paused = False
    emuhawk.wake(before)  # the message comes at some point of the count
    request_id = lab.send("FRAME")
    assert lab.reply() is None
    assert wakes_until_reply(lab, emuhawk, request_id) <= IDLE_SKIP
    assert not emuhawk.paused  # FRAME changes nothing: the user plays on


def test_the_longest_wait_while_unpaused_is_12_wakes(pair: Pair) -> None:
    """Sent just after a look, the message waits the whole count: the 12th wake answers it."""
    lab, emuhawk = pair
    emuhawk.paused = False
    looks = emuhawk.looks
    while emuhawk.looks == looks:  # up to the next look
        emuhawk.wake()
    request_id = lab.send("FRAME")
    assert wakes_until_reply(lab, emuhawk, request_id) == IDLE_SKIP


def test_a_message_while_paused_is_answered_on_the_next_wake(pair: Pair) -> None:
    lab, emuhawk = pair
    emuhawk.wake(5)
    request_id = lab.send("FRAME")
    assert wakes_until_reply(lab, emuhawk, request_id) == 1


def test_pause_while_unpaused_then_every_wake_looks_again(pair: Pair) -> None:
    lab, emuhawk = pair
    emuhawk.paused = False
    emuhawk.wake(3)
    request_id = lab.send("PAUSE")
    assert wakes_until_reply(lab, emuhawk, request_id) <= IDLE_SKIP
    assert emuhawk.paused
    looks = emuhawk.looks
    emuhawk.wake(7)
    assert emuhawk.looks - looks == 7


def test_after_an_advance_the_next_message_is_taken_on_the_next_wake(pair: Pair) -> None:
    lab, emuhawk = pair
    request_id = lab.send("ADVANCE 3")
    assert wakes_until_reply(lab, emuhawk, request_id) == 1
    assert emuhawk.paused  # ADVANCE ends paused
    request_id = lab.send("FRAME")
    emuhawk.wake()
    reply = lab.reply()
    assert reply == f"R{request_id} OK 3"


def test_after_an_advance_from_unpaused_the_next_message_is_taken_on_the_next_wake(
    pair: Pair,
) -> None:
    """The user had unpaused; the lab's ADVANCE leaves EmuHawk paused, so the count no longer
    holds the lab's next request back."""
    lab, emuhawk = pair
    emuhawk.paused = False
    emuhawk.wake(2)
    request_id = lab.send("ADVANCE 1")
    assert wakes_until_reply(lab, emuhawk, request_id) <= IDLE_SKIP
    assert emuhawk.paused
    request_id = lab.send("FRAME")
    assert wakes_until_reply(lab, emuhawk, request_id) == 1
