"""What buttons do together, by experiment (T-630a), against a tiny scripted game whose rules
are defined right here. Nothing in it is any real game's."""

from __future__ import annotations

import dataclasses
import itertools
import json
import random

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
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
    TOGETHER,
    Confidence,
    EvidenceKind,
    Finding,
    Held,
    Together,
    finding_from_record,
    finding_to_record,
    learn_controls,
    learn_together,
    together,
)
from practice_adapter import PracticeAdapter

LEFT, RIGHT, UP, FIRE, TURBO, STOP, NOTHING, DICE = (
    Button(n) for n in ("Left", "Right", "Up", "Fire", "Turbo", "Stop", "Nothing", "Dice")
)
PAD = (LEFT, RIGHT, UP, FIRE, TURBO, STOP, NOTHING)
X, Y, SHOTS, TIMER, COPY, NOISE, DEAF, ROLL = range(8)


class ScriptedPad(EmulatorAdapter):
    """The rules, every frame:

    - RAM[TIMER] goes up by one, unless Stop is held: then nothing below happens either.
    - Right moves RAM[X] up, Left down, both together not at all; with Turbo held as well the
      step is 2. Turbo does nothing on its own.
    - Up moves RAM[Y] up. Fire adds one to RAM[SHOTS]. Nothing does nothing.
    - Dice writes a random number to RAM[ROLL] (the dice are not part of a save state).
    - RAM[COPY] is the buttons held, one bit each (a copy of the pad), whatever else happens.
    - With ``noisy``, RAM[NOISE] is random every frame.
    - While RAM[DEAF] is not 0 the game doesn't answer to the pad (only the timer runs).
    """

    def __init__(self, *, noisy: bool = False, buttons: tuple[Button, ...] = PAD) -> None:
        super().__init__()
        self.buttons = buttons
        self.ram = bytearray(8)
        self.ram[X] = 100
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.noisy = noisy
        self.rng = random.Random(4)
        self.loads = 0
        self.advanced = 0
        self.fail_on_load: int | None = None

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 8),), self.buttons)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "0badf00d")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.advanced += 1
            self.frame += 1
            held = self.held
            self.ram[COPY] = sum(1 << i for i, b in enumerate(self.buttons) if b in held)
            if self.noisy:
                self.ram[NOISE] = self.rng.randrange(256)
            if self.ram[DEAF]:
                self.ram[TIMER] = (self.ram[TIMER] + 1) % 256
                continue
            if STOP in held:
                continue
            self.ram[TIMER] = (self.ram[TIMER] + 1) % 256
            step = 2 if TURBO in held else 1
            if RIGHT in held and LEFT not in held:
                self.ram[X] = (self.ram[X] + step) % 256
            if LEFT in held and RIGHT not in held:
                self.ram[X] = (self.ram[X] - step) % 256
            if UP in held:
                self.ram[Y] = (self.ram[Y] + 1) % 256
            if FIRE in held:
                self.ram[SHOTS] = (self.ram[SHOTS] + 1) % 256
            if DICE in held:
                self.ram[ROLL] = self.rng.randrange(256)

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
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.loads += 1
        if self.fail_on_load is not None and self.loads >= self.fail_on_load:
            self.fail_on_load = None
            raise RuntimeError("emulator stopped answering")
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def started(**options: object) -> ScriptedPad:
    game = ScriptedPad(**options)  # type: ignore[arg-type]
    game.connect()
    game.advance_frames(5)
    return game


def names(*buttons: Button) -> tuple[str, ...]:
    return tuple(b.name for b in buttons)


# Written out by hand from the rules above: the sets that do something of their own...
ADDING_PAIRS = [
    (LEFT, UP),
    (LEFT, FIRE),
    (LEFT, TURBO),
    (RIGHT, UP),
    (RIGHT, FIRE),
    (RIGHT, TURBO),
    (UP, FIRE),
]
ADDING_THREES = [
    (LEFT, UP, FIRE),
    (LEFT, UP, TURBO),
    (LEFT, FIRE, TURBO),
    (RIGHT, UP, FIRE),
    (RIGHT, UP, TURBO),
    (RIGHT, FIRE, TURBO),
]
# ...and, for some of the others, the smaller part each plays out exactly as.
SAME_AS = {
    (TURBO,): (),
    (NOTHING,): (),
    (LEFT, RIGHT): (),  # they cancel
    (LEFT, STOP): (STOP,),  # ignored while Stop is held
    (LEFT, NOTHING): (LEFT,),
    (UP, TURBO): (UP,),  # Turbo changes only how far Left and Right go
    (FIRE, TURBO): (FIRE,),
    (TURBO, NOTHING): (),
    (STOP, NOTHING): (STOP,),
    (LEFT, RIGHT, UP): (UP,),
    (LEFT, RIGHT, TURBO): (),
    (LEFT, RIGHT, STOP): (STOP,),
    (LEFT, UP, NOTHING): (LEFT, UP),
    (LEFT, TURBO, NOTHING): (LEFT, TURBO),
    (UP, FIRE, TURBO): (UP, FIRE),
    (UP, TURBO, NOTHING): (UP,),
    (FIRE, TURBO, STOP): (STOP,),
    (TURBO, STOP, NOTHING): (STOP,),
}


def test_every_set_is_judged_against_its_smaller_parts() -> None:
    game = started()
    found = learn_together(game)
    assert (found.frames, found.repeats, found.asked, found.most) == (20, 2, 3, 3)
    assert (found.start, found.state) == (Frame(5), "s0")
    assert [h.buttons for h in found.held] == [
        names(*buttons) for size in (1, 2, 3) for buttons in itertools.combinations(PAD, size)
    ]
    assert len(found.held) == 7 + 21 + 35
    assert all(h.known for h in found.held)
    assert found.answered
    assert found.adding(2) == tuple(names(*pair) for pair in ADDING_PAIRS)
    assert found.adding(3) == tuple(names(*three) for three in ADDING_THREES)
    assert found.adding() == found.adding(2) + found.adding(3)
    assert len(found.same(2)) == 21 - 7
    assert len(found.same(3)) == 35 - 6
    assert found.unknown() == ()
    singles = {h.buttons: h.adds for h in found.held if len(h.buttons) == 1}
    assert singles == {
        ("Left",): True,
        ("Right",): True,
        ("Up",): True,
        ("Fire",): True,
        ("Turbo",): False,
        ("Stop",): True,  # it holds the timer still
        ("Nothing",): False,
    }
    for buttons, part in SAME_AS.items():
        held = found.of(names(*buttons))
        assert held is not None
        assert held.same_as == names(*part), buttons
        assert held.adds is False
    assert found.copies == (("RAM", COPY),)  # every button changes it: not compared
    assert found.set_aside == ()


def test_a_button_that_only_changes_what_another_does_is_found_together_with_it() -> None:
    found = learn_together(started(), buttons=[LEFT, UP, TURBO, NOTHING])
    turbo, pair = found.of(["Turbo"]), found.of(["Turbo", "Left"])
    three = found.of(["Left", "Up", "Turbo"])
    assert turbo is not None
    assert pair is not None
    assert three is not None
    assert (turbo.adds, turbo.same_as) == (False, ())
    assert (pair.adds, pair.same_as) == (True, None)
    assert (three.adds, three.same_as) == (True, None)
    assert pair.buttons == ("Left", "Turbo")  # in the emulator's order for its buttons
    assert found.adding() == (("Left", "Up"), ("Left", "Turbo"), ("Left", "Up", "Turbo"))


def test_a_byte_that_changes_on_its_own_is_set_aside_and_changes_nothing() -> None:
    quiet, noisy = learn_together(started()), learn_together(started(noisy=True))
    assert noisy.set_aside == (("RAM", NOISE),)
    assert noisy.copies == (("RAM", COPY),)
    assert noisy.held == quiet.held
    assert noisy.claim().endswith(
        " (1 memory byte every button changes was not compared; 1 memory byte that changed on "
        "its own with nothing pressed was set aside)"
    )


def test_a_set_that_doesnt_repeat_is_not_known_and_neither_is_any_set_holding_it() -> None:
    pad = (LEFT, UP, DICE, NOTHING)
    found = learn_together(started(buttons=pad), buttons=pad)
    for held in found.held:
        assert held.known == ("Dice" not in held.buttons), held
        assert (held.adds is None) == ("Dice" in held.buttons)
    assert found.adding() == (("Left", "Up"),)
    assert found.same() == (("Left", "Nothing"), ("Up", "Nothing"), ("Left", "Up", "Nothing"))
    assert found.unknown(2) == (("Left", "Dice"), ("Up", "Dice"), ("Dice", "Nothing"))
    assert len(found.unknown(3)) == 3
    assert found.claim() == (
        "held for 20 frames: 1 of the 6 pairs do something neither button does alone (Left+Up), "
        "2 play out exactly as a smaller part of them does, 3 are not known (different results "
        "each time); 0 of the 4 threes do something no smaller part of them does, 1 play out "
        "exactly as a smaller part of them does, 3 are not known (different results each time) "
        "(1 memory byte every button changes was not compared)"
    )
    assert found.to_finding().confidence is Confidence.CONFIRMED


def test_a_set_with_a_part_that_doesnt_repeat_is_not_known_though_it_repeats_itself() -> None:
    """Stop holds everything still, the dice too: Dice+Stop plays out the same every time. But
    it can't be said to do something Dice doesn't, when what Dice does is not known."""
    pad = (LEFT, DICE, STOP)
    found = learn_together(started(buttons=pad), buttons=pad)
    both = found.of(["Dice", "Stop"])
    assert both == Held(("Dice", "Stop"), None, known=False)
    assert found.of(["Left", "Stop"]) == Held(("Left", "Stop"), ("Stop",))
    assert found.unknown() == (("Left", "Dice"), ("Dice", "Stop"), ("Left", "Dice", "Stop"))


def test_only_the_regions_asked_for_are_recorded() -> None:
    game = started()
    assert learn_together(game, ["RAM"], frames=2).adding(2) == tuple(
        names(*pair) for pair in ADDING_PAIRS
    )
    with pytest.raises(InvalidValueError):
        learn_together(game, ["Nope"])


def test_where_no_button_changes_anything_nothing_is_known() -> None:
    game = started()
    game.ram[DEAF] = 1
    found = learn_together(game)
    assert [h.buttons for h in found.held] == [(b.name,) for b in PAD]  # no set was tried
    assert all(h.same_as == () for h in found.held)
    assert not found.answered
    assert (found.adding(), found.same(), found.unknown()) == ((), (), ())
    finding = found.to_finding()
    assert finding.confidence is Confidence.UNKNOWN
    assert finding.claim == (
        "no button alone changed anything within 20 frames from this moment, so what buttons "
        "do together is not known (1 memory byte every button changes was not compared)"
    )
    assert not finding.evidence[0].supports
    assert game.advanced == 5 + (1 + 7) * 2 * 20  # nothing pressed and each button, twice


def test_the_game_is_back_where_it_started_with_no_button_held() -> None:
    game = started()
    game.set_buttons([FIRE])
    game.advance_frames(3)
    before = (bytes(game.ram), game.frame)
    loads, advanced = game.loads, game.advanced
    learn_together(game, frames=6)
    assert (bytes(game.ram), game.frame) == before
    assert game.held == frozenset()
    trials = (1 + 7 + 21 + 35) * 2
    assert game.loads - loads == trials + 1  # one for each trial, and one to go back
    assert game.advanced - advanced == trials * 6
    assert game.write_log.is_clean
    assert game.states == {}  # its own save state is let go


def test_an_emulator_that_fails_part_way_is_told_and_the_game_put_back() -> None:
    game = started()
    before = (bytes(game.ram), game.frame)
    game.fail_on_load = 40
    with pytest.raises(AdapterError, match="emulator stopped answering"):
        learn_together(game)
    assert (bytes(game.ram), game.frame) == before
    assert game.held == frozenset()
    assert game.states == {}


def test_the_finding_carries_the_experiment_and_reads_back_the_same() -> None:
    found = learn_together(started(noisy=True), frames=12, repeats=3)
    finding = found.to_finding()
    assert finding.subject == TOGETHER == "buttons held together"
    assert finding.confidence is Confidence.CONFIRMED
    assert finding.claim == found.claim()
    assert finding.claim.startswith(
        "held for 12 frames: 7 of the 21 pairs do something neither button does alone "
        "(Left+Up, Left+Fire, Left+Turbo, Right+Up, Right+Fire, Right+Turbo, Up+Fire), 14 play "
        "out exactly as a smaller part of them does; 6 of the 35 threes do something no smaller "
        "part of them does (Left+Up+Fire, Left+Up+Turbo, Left+Fire+Turbo, Right+Up+Fire, "
        "Right+Up+Turbo, Right+Fire+Turbo), 29 play out exactly as a smaller part of them does ("
    )
    (evidence,) = finding.evidence
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert (evidence.frames, evidence.trials, evidence.state) == ((Frame(5),), 3, "s0")
    assert evidence.supports
    assert evidence.summary == (
        "from frame 5, played 12 frames with nothing pressed and with each set of up to 3 "
        "buttons held, 3 times each, and compared the memory on every frame"
    )
    assert len(evidence.details["sets"]) == 63
    assert dict(evidence.details["sets"][7]) == {
        "buttons": ("Left", "Right"),
        "known": True,
        "same_as": (),
    }
    kept = finding_from_record(json.loads(json.dumps(finding_to_record(finding))))
    assert Together.from_finding(kept) == found
    assert Together.from_finding(finding) == found


def without(finding: Finding, change: object) -> Finding:
    """The finding with its details changed by ``change`` (a key to remove, or a dict)."""
    details = dict(finding.evidence[0].details)
    if isinstance(change, str):
        del details[change]
    else:
        assert isinstance(change, dict)
        details.update(change)
    evidence = dataclasses.replace(finding.evidence[0], details=details)
    return dataclasses.replace(finding, evidence=(evidence,))


@pytest.mark.parametrize(
    "change",
    [
        "frames",
        "repeats",
        "asked",
        "most",
        "sets",
        "set_aside",
        "copies",
        {"frames": "20"},
        {"frames": True},
        {"most": 0},
        {"asked": 1},  # less than the largest size tried
        {"sets": [{"buttons": ["A"], "known": True}]},  # no same_as
        {"sets": [{"buttons": "A", "known": True, "same_as": None}]},
        {"sets": [{"buttons": ["A"], "known": "yes", "same_as": None}]},
        {"sets": [{"buttons": ["A"], "known": True, "same_as": ["B"]}]},
        {"sets": [{"buttons": [], "known": True, "same_as": None}]},
        {"sets": [{"buttons": ["A", "A"], "known": True, "same_as": None}]},
        {"sets": [{"buttons": ["A"], "known": False, "same_as": []}]},
        {"sets": [{"buttons": ["A"], "known": True, "same_as": None}] * 2},
        {"sets": [{"buttons": ["A", "B", "C", "D"], "known": True, "same_as": None}]},
        {"copies": [["RAM"]]},
        {"set_aside": [["RAM", "4"]]},
    ],
)
def test_a_damaged_finding_is_refused(change: object) -> None:
    finding = learn_together(started(), buttons=[LEFT, UP]).to_finding()
    with pytest.raises(InvalidValueError, match="a damaged 'buttons held together' finding"):
        Together.from_finding(without(finding, change))


def test_only_its_own_finding_is_read() -> None:
    game = started()
    control = learn_controls(game, frames=4)[0].to_finding()
    with pytest.raises(InvalidValueError, match="expected the 'buttons held together' finding"):
        Together.from_finding(control)
    with pytest.raises(InvalidValueError, match="expected the 'buttons held together' finding"):
        Together.from_finding(None)  # type: ignore[arg-type]
    finding = learn_together(game, buttons=[LEFT, UP]).to_finding()
    stateless = dataclasses.replace(finding.evidence[0], state=None)
    with pytest.raises(InvalidValueError, match="a damaged"):
        Together.from_finding(dataclasses.replace(finding, evidence=(stateless,)))
    framed = dataclasses.replace(finding.evidence[0], frames=(Frame(1), Frame(2)))
    with pytest.raises(InvalidValueError, match="a damaged"):
        Together.from_finding(dataclasses.replace(finding, evidence=(framed,)))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"frames": 0}, "frames must be a positive integer"),
        ({"frames": True}, "frames must be a positive integer"),
        ({"frames": 2.0}, "frames must be a positive integer"),
        ({"repeats": 1}, "repeats must be at least 2"),
        ({"repeats": True}, "repeats must be at least 2"),
        ({"most": 1}, "most must be at least 2 buttons together"),
        ({"most": True}, "most must be at least 2 buttons together"),
        ({"buttons": [LEFT]}, "give at least two different buttons"),
        ({"buttons": [LEFT, LEFT]}, "give at least two different buttons"),
        ({"buttons": []}, "give at least two different buttons"),
        ({"buttons": [LEFT, Button("Nope")]}, "the emulator did not report a button"),
    ],
)
def test_invalid_input_is_refused_before_anything_is_played(
    kwargs: dict[str, object], message: str
) -> None:
    game = started()
    with pytest.raises(InvalidValueError, match=message):
        learn_together(game, **kwargs)  # type: ignore[arg-type]
    assert (game.loads, game.advanced, game.states) == (0, 5, {})


def test_an_emulator_without_input_is_not_asked() -> None:
    class NoPad(ScriptedPad):
        def _do_connect(self) -> Capabilities:
            caps = frozenset(Capability) - {Capability.INPUT}
            return Capabilities(caps, (MemoryRegion("RAM", 8),), ())

    game = NoPad()
    game.connect()
    with pytest.raises(CapabilityError):
        learn_together(game)


def test_more_buttons_asked_for_than_there_are() -> None:
    found = learn_together(started(), buttons=[LEFT, UP], most=5, frames=3)
    assert (found.asked, found.most) == (2, 2)
    assert [h.buttons for h in found.held] == [("Left",), ("Up",), ("Left", "Up")]
    assert found.claim() == (
        "held for 3 frames: 1 of the 1 pairs do something neither button does alone (Left+Up) "
        "(1 memory byte every button changes was not compared)"
    )


def test_fours_can_be_asked_for() -> None:
    found = learn_together(started(), buttons=[LEFT, UP, FIRE, TURBO], most=4, frames=3)
    assert found.adding(4) == (("Left", "Up", "Fire", "Turbo"),)
    assert "; 1 of the 1 fours do something no smaller part of them does (" in found.claim()


def test_with_too_many_sets_the_largest_size_is_left_out_and_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert together.LIMIT == 400
    assert together.sets_up_to(7, 3) == 63
    assert together.sets_up_to(7, 2) == 28
    monkeypatch.setattr(together, "LIMIT", 62)
    game = started()
    found = learn_together(game, frames=2)
    assert (found.asked, found.most) == (3, 2)
    assert len(found.held) == 28
    assert found.adding() == tuple(names(*pair) for pair in ADDING_PAIRS)
    assert found.claim().endswith(
        " (threes were not tried: too many sets; 1 memory byte every button changes was not "
        "compared)"
    )
    monkeypatch.setattr(together, "LIMIT", 63)
    assert learn_together(game, frames=2).most == 3  # exactly the limit is not too many
    monkeypatch.setattr(together, "LIMIT", 1)
    alone = learn_together(game, frames=2)  # never fewer than each button alone
    assert (alone.most, len(alone.held)) == (1, 7)
    assert alone.claim() == (
        "held for 2 frames: only single buttons were tried (pairs and threes were not tried: "
        "too many sets; 1 memory byte every button changes was not compared)"
    )


def test_two_buttons_alone_cannot_tell_a_pad_copy_from_what_they_do() -> None:
    """With Left and Right only, RAM[X] is changed by "every button": it is taken for a copy
    of the pad and not compared, as T-304 warns. The finding then says nothing is known,
    rather than guess."""
    found = learn_together(started(), buttons=[LEFT, RIGHT])
    assert found.copies == (("RAM", X), ("RAM", COPY))
    assert not found.answered
    assert found.to_finding().confidence is Confidence.UNKNOWN


@pytest.mark.parametrize(
    "kwargs",
    [
        {"buttons": ()},
        {"buttons": ("A", "A")},
        {"buttons": ["A"]},
        {"buttons": ("A", 3)},
        {"buttons": ("A", "")},
        {"buttons": ("A",), "same_as": ("A",)},
        {"buttons": ("A", "B"), "same_as": ("C",)},
        {"buttons": ("A", "B"), "same_as": ["A"]},
        {"buttons": ("A",), "same_as": (), "known": False},
        {"buttons": ("A",), "known": 1},
    ],
)
def test_a_held_set_that_makes_no_sense_is_refused(kwargs: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        Held(**kwargs)  # type: ignore[arg-type]


def test_what_a_held_set_adds() -> None:
    assert Held(("A", "B")).adds is True
    assert Held(("A", "B"), ("A",)).adds is False
    assert Held(("A",), ()).adds is False
    assert Held(("A", "B"), known=False).adds is None


@pytest.mark.parametrize(
    "change",
    [
        {"start": 5},
        {"state": ""},
        {"state": None},
        {"frames": 0},
        {"repeats": 1},
        {"most": 0},
        {"most": True},
        {"asked": 1},
        {"held": [Held(("A",))]},
        {"held": (Held(("A",)), Held(("A",)))},
        {"held": (Held(("A", "B", "C")),)},
        {"held": ("A",)},
        {"set_aside": [("RAM", 1)]},
        {"copies": (("RAM", True),)},
        {"copies": (("RAM",),)},
        {"copies": ((1, 1),)},
    ],
)
def test_a_result_that_makes_no_sense_is_refused(change: dict[str, object]) -> None:
    good = {
        "start": Frame(5),
        "state": "s0",
        "frames": 20,
        "repeats": 2,
        "asked": 2,
        "most": 2,
        "held": (Held(("A",)), Held(("B",)), Held(("A", "B"))),
    }
    assert Together(**good).adding() == (("A", "B"),)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        Together(**{**good, **change})  # type: ignore[arg-type]


def test_asking_about_a_set() -> None:
    found = Together(Frame(1), "s", 20, 2, 2, 2, (Held(("A",)), Held(("A", "B"), ("A",))))
    assert found.of(["B", "A"]) == Held(("A", "B"), ("A",))  # in any order
    assert found.of(["B"]) is None
    assert found.same() == (("A", "B"),)
    assert found.same(3) == ()
    # Where no button alone does anything the moment doesn't answer to the pad: whatever is
    # listed about larger sets, nothing is said.
    quiet = (Held(("A",), ()), Held(("B",), ()), Held(("A", "B")), Held(("A", "C"), ("A",)))
    silent = Together(Frame(1), "s", 20, 2, 2, 2, quiet)
    assert not silent.answered
    assert (silent.adding(), silent.same(), silent.unknown()) == ((), (), ())


def test_practice_game_black_box() -> None:
    """On the practice game, known only through its adapter: every set is tried, the result
    repeats, the game is put back and nothing is written."""
    adapter = PracticeAdapter(7)
    adapter.connect()
    region = adapter.capabilities.regions[0].name
    buttons = adapter.capabilities.buttons
    # Press every button in turn for a while so the game is somewhere past its first screen.
    for i in range(120):
        adapter.set_buttons([buttons[(i // 20) % len(buttons)]])
        adapter.advance_frames(1)
    adapter.set_buttons([])
    size = adapter.capabilities.region(region).size
    before = (adapter.current_frame(), adapter.read_memory(region, 0, size))
    first = learn_together(adapter, [region])
    assert (adapter.current_frame(), adapter.read_memory(region, 0, size)) == before
    again = learn_together(adapter, [region])
    assert dataclasses.replace(first, state="s") == dataclasses.replace(again, state="s")
    assert len(first.held) == together.sets_up_to(len(buttons), 3)
    assert {len(h.buttons) for h in first.held} == {1, 2, 3}
    assert all(h.known for h in first.held)
    assert adapter.write_log.is_clean
    finding = first.to_finding()
    assert finding.confidence is Confidence.CONFIRMED
    assert Together.from_finding(finding) == first
