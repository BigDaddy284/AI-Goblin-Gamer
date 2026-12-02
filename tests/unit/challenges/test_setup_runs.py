"""Counted runs at a chosen setting (T-508a3), on a scripted game and the practice game.

The scripted game: opening screens left by Start; on the first, Left and Right pick one of
three levels (1 until changed); with ``sound``, Select turns the sound on and off on the
second. In play, holding Right walks on, and a progress value rises once far enough. The
lab's own reach_play and find_settings fill the notebook; only the level end is hand-made.
"""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import (
    Challenge,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    SetUp,
    play_counted_run,
    prove_counted_run,
    set_up,
)
from ai_goblin_gamer.cheats import CheatEngine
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
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    PLAY_START,
    SETTING,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    PlayStart,
    Press,
    StartPress,
    find_settings,
    reach_play,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0508a300")
SCREEN, LEVEL, SOUND, POS, PROGRESS, NOISE, PREVIOUS, WAIT, BOOTED = range(9)
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Jump", "Start", "Select"))
LEFT, RIGHT, JUMP, START, SELECT = BUTTONS
LEVEL_SETTING = f"{SETTING}RAM 0x{LEVEL:04X}"
SOUND_SETTING = f"{SETTING}RAM 0x{SOUND:04X}"


class Opening(EmulatorAdapter):
    def __init__(self, screens: int, *, sound: bool = False) -> None:
        super().__init__()
        self.screens, self.sound = screens, sound
        self.ram = bytearray(16)
        self.frame = 0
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
        if not ram[BOOTED]:
            ram[BOOTED], ram[LEVEL] = 1, 1  # the game picks the middle level when it boots
        ram[NOISE] = (ram[NOISE] * 5 + 3) % 256
        mask = sum(1 << BUTTONS.index(b) for b in self.held)
        new = mask & ~ram[PREVIOUS]
        ram[PREVIOUS] = mask
        if ram[WAIT]:
            ram[WAIT] -= 1
            return

        def tapped(button: Button) -> bool:
            return bool(new & (1 << BUTTONS.index(button)))

        if ram[SCREEN] < self.screens:
            if ram[SCREEN] == 0:
                if tapped(LEFT):
                    ram[LEVEL] = max(0, ram[LEVEL] - 1)
                if tapped(RIGHT):
                    ram[LEVEL] = min(2, ram[LEVEL] + 1)
            if ram[SCREEN] == 1 and self.sound and tapped(SELECT):
                ram[SOUND] ^= 1
            if tapped(START):
                ram[SCREEN] += 1
                ram[WAIT] = 8
            return
        ram[POS] = (ram[POS] + 2 * ((RIGHT in self.held) - (LEFT in self.held))) % 256
        if ram[POS] >= 60 and not ram[PROGRESS]:
            ram[PROGRESS] = 1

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


def through(screens: int) -> PlayStart:
    """The way in, each screen left by tapping Start (what reach_play records)."""
    steering = (LEFT.name, RIGHT.name)
    presses = tuple(
        StartPress(START, Press.TAP, steering if k == screens - 1 else ()) for k in range(screens)
    )
    return PlayStart(Frame(0), (), presses, Frame(0), 30, 10)


def level_end() -> Finding:
    details = {"region": "RAM", "address": PROGRESS, "size": 1, "order": None, "after": 1}
    seen = tuple(
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(n),), details=details)
        for n in (1, 2)
    )
    return Finding(END_OF_LEVEL, "a level ends when RAM 0x0004 goes up", Confidence.HIGH, seen)


def learned(screens: int = 1, *, sound: bool = False) -> tuple[Opening, Notebook]:
    """The scripted game, and a notebook with what the lab itself found about its opening."""
    adapter = Opening(screens, sound=sound)
    adapter.connect()
    book = Notebook(GAME)
    adapter.power_on()
    way = reach_play(adapter) if screens == 1 else through(screens)
    assert way.found
    book.record(way.to_finding())
    for finding in find_settings(adapter, way):
        book.record(finding)
    book.record(level_end())
    return adapter, book


def at(*chosen: tuple[str, int]) -> Challenge:
    rules = tuple(Rule(RuleKind.SETTING, setting=s, value=v) for s, v in chosen)
    return Challenge("set up", Finish.LEVEL, rules)


def walk_right(latest: FrameRecord) -> list[Button]:
    return [RIGHT]


# --- reaching the start -----------------------------------------------------------------------


@pytest.mark.parametrize("value", [0, 1, 2])
def test_each_chosen_value_is_reached_as_a_clean_start(value: int) -> None:
    adapter, book = learned()
    made = set_up(adapter, book, at((LEVEL_SETTING, value)))
    assert made.done
    assert made.start is not None
    assert adapter.state_history(made.start).clean_start
    adapter.advance_frames(30)
    adapter.load_state(made.start)
    assert adapter.ram[LEVEL] == value
    assert adapter.ram[SCREEN] == 1  # at the play moment, past the opening screen
    if value == 1:
        assert "no choice needed" in made.reason
    else:
        button = "Right" if value == 2 else "Left"
        assert f"{button} tapped once on opening screen 1" in made.reason


def test_two_settings_on_two_screens_are_set_together() -> None:
    adapter, book = learned(2, sound=True)
    made = set_up(adapter, book, at((LEVEL_SETTING, 0), (SOUND_SETTING, 1)))
    assert made.done
    assert made.start is not None
    adapter.load_state(made.start)
    assert (adapter.ram[LEVEL], adapter.ram[SOUND]) == (0, 1)
    assert "opening screen 2" in made.reason


def test_only_buttons_are_pressed_and_only_the_start_is_kept() -> None:
    adapter, book = learned()
    before = set(adapter.states)
    made = set_up(adapter, book, at((LEVEL_SETTING, 2)))
    assert made.start is not None
    assert len(adapter.write_log) == 0
    assert set(adapter.states) - before == {made.start.id}
    assert adapter.held == frozenset()


# --- counted runs from it ---------------------------------------------------------------------


def test_a_counted_run_at_the_chosen_setting_passes_and_is_proven() -> None:
    adapter, book = learned()
    challenge = at((LEVEL_SETTING, 2))
    made = set_up(adapter, book, challenge)
    engine = CheatEngine(adapter)
    run = play_counted_run(
        adapter, engine, book, challenge, walk_right, start=made.start, max_frames=200
    )
    assert run.verdict.outcome is Outcome.PASSED, run.verdict.reason
    proven = prove_counted_run(adapter, engine, book, run)
    assert proven.proven, proven.proof
    assert len(adapter.write_log) == 0


def test_the_same_run_from_power_on_fails_the_setup_rule() -> None:
    adapter, book = learned()
    challenge = at((LEVEL_SETTING, 2))
    engine = CheatEngine(adapter)
    run = play_counted_run(adapter, engine, book, challenge, walk_right, max_frames=200)
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.rule == "with RAM 0x0001 at 2"


# --- not done, and why ------------------------------------------------------------------------


def test_a_value_the_lab_never_saw_is_not_set_up() -> None:
    adapter, book = learned()
    made = set_up(adapter, book, at((LEVEL_SETTING, 7)))
    assert made == SetUp(None, made.reason)
    assert not made.done
    assert "never saw RAM 0x0001 at 7" in made.reason
    assert adapter.states == {}


def test_a_setting_the_lab_never_found_is_not_set_up() -> None:
    adapter, book = learned()
    made = set_up(adapter, book, at((f"{SETTING}RAM 0x0009", 1)))
    assert not made.done
    assert "hasn't found that setting" in made.reason


def test_without_a_way_into_play_nothing_is_set_up() -> None:
    adapter, full = learned()
    book = Notebook(GAME)
    for finding in full:
        if finding.subject != PLAY_START:
            book.record(finding)
    made = set_up(adapter, book, at((LEVEL_SETTING, 2)))
    assert not made.done
    assert made.reason == "the lab hasn't found its way into play yet"
    assert adapter.states == {}


def test_a_way_in_not_found_from_power_on_is_not_followed() -> None:
    adapter, full = learned()
    book = Notebook(GAME)
    for finding in full:
        if finding.subject != PLAY_START:
            book.record(finding)
    late = through(1)
    book.record(PlayStart(Frame(5), (), late.presses, Frame(45), 30, 10).to_finding())
    made = set_up(adapter, book, at((LEVEL_SETTING, 2)))
    assert not made.done
    assert "from frame 5, not from power-on" in made.reason
    assert adapter.states == {}


def test_choices_that_no_longer_give_the_value_are_reported() -> None:
    adapter, book = learned()
    original = adapter._tick

    def stuck_title() -> None:  # Right no longer moves the choice
        held = adapter.held
        adapter.held = held - {RIGHT} if adapter.ram[SCREEN] == 0 else held
        original()
        adapter.held = held

    adapter._tick = stuck_title  # type: ignore[method-assign]
    made = set_up(adapter, book, at((LEVEL_SETTING, 2)))
    assert not made.done
    assert made.reason == "after the opening choices, RAM 0x0001 was 1, not 2"
    assert adapter.states == {}


# --- the practice game ------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [13, 99])
def test_each_practice_setting_value_is_reached(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    book = Notebook(adapter.game_id())
    way = reach_play(adapter)
    book.record(way.to_finding())
    (setting,) = find_settings(adapter, way)
    book.record(setting)
    details = next(e.details for e in setting.evidence if e.details["kind"] == "setting")
    region, address = str(details["region"]), int(details["address"])
    for value in details["values"]:
        made = set_up(adapter, book, at((setting.subject, int(value))))
        assert made.done, made.reason
        assert made.start is not None
        assert adapter.state_history(made.start).clean_start
        assert adapter.read_memory(region, address, 1)[0] == value
    assert len(adapter.write_log) == 0


# --- the way in, kept and read back -----------------------------------------------------------


def test_the_way_in_is_read_back_from_its_finding() -> None:
    _, book = learned()
    finding = book.get(PLAY_START)
    assert finding is not None
    way = PlayStart.from_finding(finding)
    assert way is not None
    assert way.to_finding() == finding
    with pytest.raises(InvalidValueError):
        PlayStart.from_finding(level_end())


# --- invalid input ----------------------------------------------------------------------------


def test_a_challenge_with_nothing_to_set_up_is_refused() -> None:
    adapter, book = learned()
    with pytest.raises(InvalidValueError, match="sets nothing up"):
        set_up(adapter, book, Challenge("plain", Finish.LEVEL))


def test_bad_arguments_are_refused() -> None:
    adapter, book = learned()
    with pytest.raises(InvalidValueError):
        set_up(adapter, "book", at((LEVEL_SETTING, 2)))  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        set_up(adapter, book, "challenge")  # type: ignore[arg-type]


def test_an_emulator_without_save_states_is_refused() -> None:
    _, book = learned()
    adapter = Opening(1)
    adapter.supported = frozenset(Capability) - {Capability.SAVE_STATES}
    adapter.connect()
    with pytest.raises(CapabilityError):
        set_up(adapter, book, at((LEVEL_SETTING, 2)))
