"""Finding the game's own settings on its opening screens (T-508a1), on scripted games."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    CapabilityError,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import (
    SETTING,
    SETTINGS,
    Choice,
    Confidence,
    Notebook,
    PlayStart,
    Press,
    StartPress,
    find_settings,
    reach_play,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0000508a")
SCREEN, LEVEL, SOUND, POS, TIMER, NOISE, PREVIOUS, WAIT, FROZEN = range(9)
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Jump", "Start", "Select"))
LEFT, RIGHT, JUMP, START, SELECT = BUTTONS


class Setup(EmulatorAdapter):
    """Opening screens, each left by Start; then play, where a clock runs and Left/Right move.

    With ``levels``, Left and Right pick one of three levels on the first screen. With
    ``sound``, Select turns the sound on and off on the second screen. With ``freeze``, Jump
    on the first screen stops the game for good. With ``restless``, the noise carries on
    from one power-on to the next, so no two plays are alike.
    """

    def __init__(
        self,
        screens: int,
        *,
        levels: bool = False,
        sound: bool = False,
        freeze: bool = False,
        restless: bool = False,
    ) -> None:
        super().__init__()
        self.screens = screens
        self.levels, self.sound, self.freeze, self.restless = levels, sound, freeze, restless
        self.ram = bytearray(16)
        self.frame = 0
        self.entropy = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.supported = frozenset(Capability)

    def _do_connect(self) -> Capabilities:
        return Capabilities(self.supported, (MemoryRegion("RAM", 16, True),), BUTTONS)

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
        if ram[FROZEN]:
            return
        self.entropy += 1
        ram[NOISE] = (ram[NOISE] * 5 + 3 + (self.entropy if self.restless else 0)) % 256
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PREVIOUS]
        ram[PREVIOUS] = mask
        if ram[WAIT]:
            ram[WAIT] -= 1
            return

        def tapped(button: Button) -> bool:
            return bool(new & (1 << BUTTONS.index(button)))

        if ram[SCREEN] < self.screens:
            if ram[SCREEN] == 0 and self.levels:
                if tapped(LEFT):
                    ram[LEVEL] = max(0, ram[LEVEL] - 1)
                if tapped(RIGHT):
                    ram[LEVEL] = min(2, ram[LEVEL] + 1)
            if ram[SCREEN] == 0 and self.freeze and tapped(JUMP):
                ram[FROZEN] = 1
            if ram[SCREEN] == 1 and self.sound and tapped(SELECT):
                ram[SOUND] ^= 1
            if tapped(START):
                ram[SCREEN] += 1
                ram[WAIT] = 8
                if ram[SCREEN] == self.screens:
                    ram[TIMER] = 250
            return
        ram[TIMER] = max(0, ram[TIMER] - 1)
        ram[POS] = (ram[POS] + 2 * ((RIGHT in self.held) - (LEFT in self.held))) % 256

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(16)
        self.frame = 0


def game(screens: int = 1, **options: bool) -> Setup:
    adapter = Setup(screens, **options)
    adapter.connect()
    return adapter


def way_in(adapter: Setup) -> PlayStart:
    adapter.power_on()
    return reach_play(adapter)


def by_choice(finding_details: list[dict[str, object]]) -> dict[tuple[object, ...], object]:
    return {
        (d["screen"], d["button"], d["taps"]): d["value"]
        for d in finding_details
        if d["kind"] == "setting"
    }


def through(screens: int) -> PlayStart:
    """The way in, each opening screen left by tapping Start (as reach_play would find it)."""
    steering = (LEFT.name, RIGHT.name)
    presses = tuple(
        StartPress(START, Press.TAP, steering if k == screens - 1 else ()) for k in range(screens)
    )
    return PlayStart(Frame(0), (), presses, Frame(0), 30, 10)


def settings_of(adapter: Setup, **kwargs: int) -> tuple[list[str], list[dict[str, object]]]:
    found = find_settings(adapter, through(adapter.screens), **kwargs)
    subjects = [f.subject for f in found]
    details = [dict(e.details) for f in found for e in f.evidence if e.details["kind"] == "setting"]
    return subjects, details


# --- normal use ---------------------------------------------------------------------------


def test_a_level_picked_on_the_title_is_found_with_each_of_its_values() -> None:
    adapter = game(1, levels=True)
    found = find_settings(adapter, way_in(adapter))
    assert [f.subject for f in found] == [f"{SETTING}RAM 0x{LEVEL:04X}"]
    finding = found[0]
    assert finding.confidence is Confidence.HIGH
    assert finding.evidence
    assert all(e.supports for e in finding.evidence)
    unchosen = [dict(e.details) for e in finding.evidence if e.details["kind"] != "setting"]
    assert unchosen == [{"kind": "setting unchosen", "region": "RAM", "address": LEVEL, "value": 0}]
    details = [dict(e.details) for e in finding.evidence if e.details["kind"] == "setting"]
    assert {d["address"] for d in details} == {LEVEL}
    assert all(tuple(d["values"]) == (0, 1, 2) for d in details)
    assert all(d["plain"] == 0 for d in details)
    seen = by_choice(details)
    assert seen[(0, "Right", 1)] == 1
    assert seen[(0, "Right", 2)] == 2
    assert seen[(0, "Right", 3)] == 2  # the game stops at its last level
    assert (0, "Left", 1) not in seen  # already at the first level: Left changes nothing
    assert "0 with no choice made" in finding.claim
    assert "1 after Right tapped once on opening screen 1" in finding.claim
    assert "2 after Right tapped 2 times on opening screen 1" in finding.claim


def test_settings_on_two_screens_are_each_found_where_they_are_made() -> None:
    subjects, details = settings_of(game(2, levels=True, sound=True))
    assert subjects == [f"{SETTING}RAM 0x{LEVEL:04X}", f"{SETTING}RAM 0x{SOUND:04X}"]
    sound = by_choice([d for d in details if d["address"] == SOUND])
    assert sound == {(1, "Select", 1): 1, (1, "Select", 3): 1}  # tapped twice: back to off
    assert all(d["screen"] == 0 for d in details if d["address"] == LEVEL)


def test_values_that_move_in_play_are_not_settings() -> None:
    subjects, details = settings_of(game(1, levels=True))
    addresses = {d["address"] for d in details}
    assert addresses == {LEVEL}
    assert not {TIMER, NOISE, PREVIOUS, POS} & addresses
    assert len(subjects) == 1


def test_more_taps_and_a_longer_hold_are_honoured() -> None:
    adapter = game(1, levels=True)
    found = find_settings(adapter, way_in(adapter), taps=1, hold=40, gap=4)
    chosen = [e for e in found[0].evidence if e.details["kind"] == "setting"]
    assert {e.details["taps"] for e in chosen} == {1}
    assert "held still for 40 frames" in chosen[0].summary


def test_findings_can_be_kept_in_the_notebook() -> None:
    adapter = game(1, levels=True)
    notebook = Notebook(GAME)
    for finding in find_settings(adapter, way_in(adapter)):
        notebook.record(finding)
    assert notebook.get(f"{SETTING}RAM 0x{LEVEL:04X}") is not None


def test_a_choice_describes_itself() -> None:
    assert Choice(0, "Right", 1).describe() == "Right tapped once on opening screen 1"
    assert Choice(2, "Left", 3).describe() == "Left tapped 3 times on opening screen 3"


# --- not found and not sure ----------------------------------------------------------------


def test_a_game_with_no_choices_says_not_found() -> None:
    adapter = game(2)
    found = find_settings(adapter, through(2))
    assert len(found) == 1
    assert found[0].subject == SETTINGS
    assert found[0].confidence is Confidence.UNKNOWN
    assert found[0].claim.startswith("not found")
    assert not found[0].evidence[0].supports
    assert "tried" in found[0].evidence[0].summary


def test_no_way_into_play_says_not_found() -> None:
    adapter = game(1, levels=True)
    adapter.power_on()
    nowhere = PlayStart(Frame(0), (), (), Frame(0), 30, 10)
    found = find_settings(adapter, nowhere)
    assert [f.subject for f in found] == [SETTINGS]
    assert "no opening screens" in found[0].evidence[0].summary


def test_a_choice_that_stops_the_game_is_not_a_setting() -> None:
    subjects, details = settings_of(game(1, levels=True, freeze=True))
    assert subjects == [f"{SETTING}RAM 0x{LEVEL:04X}"]
    assert FROZEN not in {d["address"] for d in details}


def test_a_value_the_buttons_also_change_in_play_is_not_a_setting() -> None:
    adapter = game(1, levels=True)
    start = way_in(adapter)
    # A way in whose last press is already in play: tapping Right before it moves the player.
    steering = (RIGHT.name, LEFT.name)
    longer = PlayStart(
        start.start,
        start.responsive_before,
        (*start.presses, StartPress(RIGHT, Press.HOLD, steering)),
        start.reached,
        start.frames,
        start.settle,
    )
    found = find_settings(adapter, longer)
    assert [f.subject for f in found] == [f"{SETTING}RAM 0x{LEVEL:04X}"]


def test_a_game_that_never_plays_the_same_way_twice_is_not_sure() -> None:
    adapter = game(1, levels=True, restless=True)
    found = find_settings(adapter, through(1))
    assert [f.subject for f in found] == [SETTINGS]
    assert found[0].confidence is Confidence.UNKNOWN
    assert found[0].claim.startswith("not sure")
    assert "didn't repeat" in found[0].evidence[0].summary


# --- honesty and data integrity ----------------------------------------------------------


def test_only_buttons_are_pressed_and_the_game_is_put_back() -> None:
    adapter = game(2, levels=True, sound=True)
    start = through(2)
    adapter.power_on()
    adapter.set_buttons([START])
    adapter.advance_frames(5)
    before, frame = bytes(adapter.ram), adapter.frame
    find_settings(adapter, start)
    assert len(adapter.write_log) == 0
    assert adapter.history.clean
    assert adapter.states == {}  # every save state it made was let go
    assert bytes(adapter.ram) == before
    assert adapter.frame == frame
    assert adapter.held == frozenset()


def test_the_same_game_gives_the_same_findings() -> None:
    first = find_settings(game(2, levels=True, sound=True), through(2))
    second = find_settings(game(2, levels=True, sound=True), through(2))
    assert first == second


# --- the practice game -------------------------------------------------------------------


@pytest.mark.parametrize("seed", [13, 99])
def test_practice_game_has_one_setting_with_three_values(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    found = find_settings(adapter, reach_play(adapter))
    assert len(found) == 1
    assert found[0].subject.startswith(SETTING)
    assert found[0].confidence is Confidence.HIGH
    chosen = [e for e in found[0].evidence if e.details["kind"] == "setting"]
    values = {tuple(e.details["values"]) for e in chosen}
    assert len(values) == 1
    assert len(next(iter(values))) == 3
    assert len(adapter.write_log) == 0
    assert adapter.history.clean


# --- invalid input and failure handling ----------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [{"taps": 0}, {"taps": True}, {"taps": 1.5}, {"hold": 3}, {"hold": "60"}, {"gap": 0}],
)
def test_bad_arguments_refused(bad: dict[str, object]) -> None:
    adapter = game(1, levels=True)
    start = way_in(adapter)
    with pytest.raises(InvalidValueError):
        find_settings(adapter, start, **bad)  # type: ignore[arg-type]


def test_something_other_than_a_way_in_is_refused() -> None:
    with pytest.raises(InvalidValueError):
        find_settings(game(1), "start")  # type: ignore[arg-type]


def test_a_way_in_not_found_from_power_on_is_refused_and_the_game_put_back() -> None:
    adapter = game(1, levels=True)
    adapter.power_on()
    adapter.advance_frames(7)
    start = reach_play(adapter)  # began on frame 7, not at power-on
    before, frame = bytes(adapter.ram), adapter.frame
    with pytest.raises(InvalidValueError, match="power-on"):
        find_settings(adapter, start)
    assert bytes(adapter.ram) == before
    assert adapter.frame == frame
    assert adapter.states == {}


@pytest.mark.parametrize("missing", [Capability.POWER_ON, Capability.SAVE_STATES])
def test_an_emulator_that_cant_do_what_is_needed_is_refused(missing: Capability) -> None:
    adapter = Setup(1, levels=True)
    adapter.supported = frozenset(Capability) - {missing}
    adapter.connect()
    start = PlayStart(Frame(0), (), (StartPress(START, Press.TAP, ("Left",)),), Frame(0), 30, 10)
    with pytest.raises(CapabilityError):
        find_settings(adapter, start)
