"""T-739 (AC 1): the play sign recorded on the way into play may name bytes of a memory area that
is then left out as a view; the whole demonstration still runs step 3, and the lives test gives
the result the same emulator gives without that area. The emulator is scripted in the test; it
holds no fact of any game.

The game is T-731's long level (``test_demonstration.py``), moved into a 2,048-byte area "RAM",
with a 65,536-byte area "Bus" that shows RAM four times over (at offsets 0x0000, 0x0800, 0x1000
and 0x1800) and is 0 elsewhere. Bus comes first in the emulator's order of areas, so the sign
names its bytes first. Right and Left move byte 0 by one a frame, and bytes 0x100 to 0x10F
follow it (byte 0 plus 1 to 16), so that RAM changes in enough bytes for Bus to be judged a
view of it. Health (byte 1, from 3) loses one at fixed frames that come at uneven gaps; at
none it stays at none for 10 frames (byte 6 holds the frame it ran out at), then a life goes
(byte 2, from 3) and health is 3 again. When the last life goes the game is over for 60 frames
(byte 7 counts them down, the pad moving nothing), then it starts over. Bytes 4 and 5 count the
frames played in the level; after 500 of them with health above none, the level ends: byte 3
goes up by one and the screen changes colour with it.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable

from hand_over import bring_to_play

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatStatus
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    MemoryRegion,
)
from ai_goblin_gamer.player.demonstration import (
    Demonstration,
    DemoSettings,
    StepOutcome,
    demonstrate,
)
from ai_goblin_gamer.understanding import LIVES_TEST, PLAY_START, PlayStart

GAPS = (31, 53, 37, 67, 43, 41, 59)  # frames between hits, over and over
CYCLE = sum(GAPS)
HITS = frozenset(sum(GAPS[: k + 1]) % CYCLE for k in range(len(GAPS)))
DEATH = 10  # frames at no health before a life goes
LENGTH = 500  # frames of play in a level
X, HEALTH, LIVES, LEVEL, TIME_LO, TIME_HI, OUT_AT, OVER = range(8)
GAME_OVER = 60
MIDDLE = 100
FOLLOW, FOLLOWERS = 0x100, 16  # bytes that follow X: X + 1 to X + 16
RAM_SIZE, BUS_SIZE = 2048, 65536
MIRRORS = (0x0000, 0x0800, 0x1000, 0x1800)  # where Bus shows RAM
GAME = GameId("TEST", "crc32", "00000739")
SETTINGS = DemoSettings(
    far=False,  # T-755b: today's steps, as this test pins them
    explore_frames=300,
    limit_frames=20,
    reach_frames=1200,
    attempt_frames=60,
    tries=1,
    practise_frames=200,
    reach_most=1200,
    level_frames=2400,  # T-753b: step 3's unbroken play, as T-731's long level has it
)
LEFT, RIGHT, IDLE = Button("Left"), Button("Right"), Button("Idle")


class Mirrored(EmulatorAdapter):
    """The long level of the module's notes. ``bus`` False: the emulator offers RAM alone. Every
    read asked of the adapter is kept in ``asked`` as (region, address, length), refused ones
    too."""

    def __init__(self, *, bus: bool = True) -> None:
        super().__init__()
        self.bus = bus
        self.ram = bytearray(RAM_SIZE)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.asked: list[tuple[str, int, int]] = []
        self._reset()

    def _reset(self) -> None:
        self.ram[:] = bytes(RAM_SIZE)
        self.ram[HEALTH] = self.ram[LIVES] = 3
        self._place(MIDDLE)
        self.frame = 0

    def _place(self, x: int) -> None:
        self.ram[X] = x
        for k in range(FOLLOWERS):
            self.ram[FOLLOW + k] = x + 1 + k

    def read_memory(self, region: str, address: int, length: int) -> bytes:
        self.asked.append((region, address, length))
        return super().read_memory(region, address, length)

    def _do_connect(self) -> Capabilities:
        ram = MemoryRegion("RAM", RAM_SIZE, True)
        regions = (MemoryRegion("Bus", BUS_SIZE, True), ram) if self.bus else (ram,)
        return Capabilities(frozenset(Capability), regions, (LEFT, RIGHT, IDLE))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self._tick()
            self.frame += 1

    def _tick(self) -> None:
        ram = self.ram
        if ram[OVER]:  # the game is over; nothing moves until it starts over
            ram[OVER] -= 1
            if ram[OVER] == 0:
                ram[LEVEL] = ram[TIME_LO] = ram[TIME_HI] = 0
                ram[LIVES] = 3
                self._place(MIDDLE)
            return
        step = (RIGHT in self.held) - (LEFT in self.held)
        self._place(min(max(ram[X] + step, 0), 200))
        if ram[HEALTH] == 0:
            if (self.frame - ram[OUT_AT]) % 256 < DEATH:
                return
            ram[LIVES] = max(ram[LIVES] - 1, 0)
            ram[HEALTH] = 3
            if ram[LIVES] == 0:
                ram[OVER] = GAME_OVER
            return
        time = (ram[TIME_LO] | ram[TIME_HI] << 8) + 1
        if time >= LENGTH:
            ram[LEVEL] += 1
            time = 0
        ram[TIME_LO], ram[TIME_HI] = time & 0xFF, time >> 8
        if self.frame % CYCLE in HITS:
            ram[HEALTH] -= 1
            if ram[HEALTH] == 0:
                ram[OUT_AT] = self.frame % 256

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _bus(self) -> bytes:
        shown = bytes(self.ram) * len(MIRRORS)
        return shown + bytes(BUS_SIZE - len(shown))

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        whole = self._bus() if region == "Bus" else self.ram
        return bytes(whole[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        for k, byte in enumerate(data):
            at = address + k
            if region == "RAM":
                self.ram[at] = byte
            elif at < RAM_SIZE * len(MIRRORS):  # Bus: a write lands in the RAM it shows
                self.ram[at % RAM_SIZE] = byte

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(4, 4, bytes([self.ram[LEVEL] * 85 % 256]) * 48)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"m{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self._reset()


class Watched(Mirrored):
    """``Mirrored``, also noting how many reads had been asked when areas were left out."""

    def __init__(self, *, bus: bool = True) -> None:
        super().__init__(bus=bus)
        self.left_at: int | None = None

    def leave_out(self, names: Iterable[str]) -> None:
        super().leave_out(names)
        self.left_at = len(self.asked)


def run(*, bus: bool) -> tuple[Watched, Demonstration]:
    game = Watched(bus=bus)
    game.connect()
    bring_to_play(game)  # T-751b: the test stands in for the user
    return game, demonstrate(game, settings=SETTINGS)


@functools.cache
def runs() -> dict[bool, tuple[Watched, Demonstration]]:
    """The whole demonstration with Bus and without it, each run once for the module."""
    return {bus: run(bus=bus) for bus in (True, False)}


SCORE = re.compile(r"-?\d+\.\d+")


def scores_hidden(text: str) -> str:
    """The text with every practice score written as "S" (they come from the network's
    sampling, as in T-734's tests)."""
    return "\n".join(
        SCORE.sub("S", line) if "attempt score" in line else line for line in text.splitlines()
    )


# Written out by hand. Step 3 of both runs. Updated on purpose by T-743: the practice line's
# words (old: "practised 3 attempts: attempt score from S to S").
# Updated on purpose by T-753b: step 3 plays on with the lives cheat in one unbroken play and
# names the level's end from it (old, after the practice line: "reached a part of the game not
# reached before", the cheat's two lines, "found with infinite lives: RAM 0x0003 goes up with a
# scene change (2 times)", "what that showed, checked again with a long play and no cheats:",
# "progress: a level ends when RAM 0x0003 goes up with a scene change (seen 2 times) [high, 2
# pieces of evidence] (seen only with cheats on)").
STEP_3 = """3. Make an infinite-lives cheat, test it, and reach somewhere new with it: done
   practised 3 attempts: the network's game part went from S to S on average (first and last \
10 of 3 attempts), best S; with the bonus for new places, which shrinks as fewer places are new, \
its attempt score went from S to S
   cheat: infinite lives: keep RAM 0x0002 (lives) at 3, its highest seen value (works)
   lives values tried for the infinite-lives cheat: RAM 0x0002 (kept the game going)
   found with the cheat on: a level ends when RAM 0x0003 goes up with a burst of screen change \
(seen 4 times in one unbroken play of 2,400 frames)"""
LIVES_CLAIM = (
    "holding RAM 0x0002 at 3 kept the game going: with RAM 0x0001 (health) at 0, without it the "
    "game ended at frame 300, and with it the game was in play at all 6 checks over 1800 frames"
)
VIEWS_LINE = (
    "   Bus shows RAM (4 times): left out, so each byte is watched once; every byte of it that "
    "changed is in an area it shows"
)
FOLLOWING = tuple(range(FOLLOW, FOLLOW + FOLLOWERS))


def sign_of(demo: Demonstration) -> tuple[tuple[str, int, str, str], ...]:
    assert demo.notebook is not None
    found = demo.notebook.get(PLAY_START)
    assert found is not None
    way = PlayStart.from_finding(found)
    assert way is not None
    return way.opposed


def test_ac1_the_way_in_records_the_sign_in_both_areas_then_bus_is_left_out() -> None:
    game, demo = runs()[True]
    in_ram = [("RAM", a, "Right", "Left") for a in (X, *FOLLOWING)]
    in_bus = [("Bus", mirror + a, "Right", "Left") for mirror in MIRRORS for a in (X, *FOLLOWING)]
    assert sign_of(demo) == (*in_bus, *in_ram)  # Bus first: the emulator's order of areas
    assert game.left_out == ("Bus",)
    assert [r.name for r in game.capabilities.regions] == ["RAM"]
    lines = demo.steps[1].text().splitlines()
    assert lines[2] == VIEWS_LINE
    # Without Bus the same way in records the sign in RAM alone, and nothing is left out.
    plain, alone = runs()[False]
    assert sign_of(alone) == tuple(in_ram)
    assert plain.left_out == ()
    assert alone.steps[1].text().splitlines()[2] == "   no memory area shows another's bytes"


def test_ac1_the_whole_demonstration_runs_step_3_and_the_lives_test_as_without_bus() -> None:
    for bus in (True, False):
        game, demo = runs()[bus]
        assert demo.notebook is not None
        assert [s.outcome for s in demo.steps[:4]] == [StepOutcome.DONE] * 4
        assert "stopped" not in demo.steps[2].text()
        assert scores_hidden(demo.steps[2].text()) == STEP_3
        lives = demo.notebook.get(f"{LIVES_TEST}RAM 0x0002")
        assert lives is not None
        assert lives.claim == LIVES_CLAIM
        assert lives.evidence[0].details["lives_test"] == CheatStatus.WORKS.value
        # After Bus was left out, nothing asked to read it (a refused read would have stopped
        # step 3, as it did on main: "no memory region named 'Bus'").
        if bus:
            assert game.left_at is not None
            after = game.asked[game.left_at :]
            assert after
            assert all(region == "RAM" for region, _, _ in after)
            assert any(region == "Bus" for region, _, _ in game.asked[: game.left_at])
    # The same result with Bus as without it: every step but the areas listed and left out.
    with_bus, without = runs()[True][1], runs()[False][1]
    texts = [scores_hidden(s.text()).splitlines() for s in with_bus.steps]
    plain = [scores_hidden(s.text()).splitlines() for s in without.steps]
    assert texts[0][3] == "   memory: Bus (65536 bytes), RAM (2048 bytes)"
    assert plain[0][3] == "   memory: RAM (2048 bytes)"
    assert texts[1][2] == VIEWS_LINE
    texts[0][3], texts[1][2] = plain[0][3], plain[1][2]
    assert texts == plain
