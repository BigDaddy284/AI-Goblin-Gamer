"""What gets the player out of danger (T-614a), on the test scroller (tests/helpers).

The scroller's player walks into an enemy holding Right; the enemy costs one health and knocks
the player back. Each test works out what to expect by playing the game by hand.
"""

from __future__ import annotations

import itertools

import pytest
from scroller_game import (
    GAME,
    HEALTH,
    JUMP,
    LEFT,
    LIVES,
    POS_LO,
    RIGHT,
    START,
    Scroller,
    connected,
    lab_notebook,
)

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.core import Button, GameId, InvalidValueError
from ai_goblin_gamer.understanding import (
    ESCAPES,
    MEASURED,
    Confidence,
    Notebook,
    Role,
    Watched,
    danger_moments,
    hit_value,
    measure_escapes,
)
from ai_goblin_gamer.understanding.escapes import ESCAPE, NOTHING, hold

HEALTHY = Watched("RAM 0x0001", "RAM", HEALTH)
WALK = [[RIGHT]] * 120  # into the first enemy and on into it twice more


def playing() -> tuple[Scroller, StateHandle]:
    """The scroller just after Start, its state saved: the lab's clean start."""
    game = Scroller()
    game.connect()
    game.power_on()
    game.set_buttons([START])
    game.advance_frames(1)
    game.set_buttons([])
    return game, game.save_state()


def series(game: Scroller, start: StateHandle, play: list[list[Button]]) -> list[int]:
    """Health before each frame of the play and after the last, played by hand."""
    game.load_state(start)
    out = [game.ram[HEALTH]]
    for held in play:
        game.set_buttons(held)
        game.advance_frames(1)
        out.append(game.ram[HEALTH])
    game.set_buttons([])
    return out


def hits(game: Scroller, start: StateHandle, play: list[list[Button]]) -> list[int]:
    values = series(game, start, play)
    return [i for i in range(1, len(values)) if values[i] < values[i - 1]]


def escapes_by_hand(
    game: Scroller, moment: StateHandle, held: frozenset[Button], frames: int
) -> bool:
    game.load_state(moment)
    before = game.ram[HEALTH]
    for _ in range(frames):
        game.set_buttons(held)
        game.advance_frames(1)
        if game.ram[HEALTH] < before:
            game.set_buttons([])
            return False
        before = game.ram[HEALTH]
    game.set_buttons([])
    return True


def where(game: Scroller) -> tuple[bytes, int]:
    return bytes(game.ram), game.frame


def test_moments_of_danger_come_before_each_hit() -> None:
    game, start = playing()
    found = hits(game, start, WALK)
    assert len(found) == 3  # the walk is hit three times, close together
    game.load_state(start)
    game.advance_frames(5)  # somewhere else, to be put back
    before = where(game)
    for lead, expected in ((5, found), (15, found[:1])):  # 15: the later ones would overlap
        moments = danger_moments(game, HEALTHY, start, [WALK], lead=lead)
        assert where(game) == before  # put back
        assert len(moments) == len(expected)
        for moment, hit in zip(moments, expected, strict=True):
            assert game.state_history(moment).clean  # only the lab's own inputs led there
            game.load_state(moment)
            assert game.frame == start_frame(game, start) + hit - lead
            assert series(game, moment, WALK[:lead])[-1] < series(game, moment, WALK[:lead])[-2]
        game.load_state(start)
        game.advance_frames(5)


def start_frame(game: Scroller, start: StateHandle) -> int:
    game.load_state(start)
    return game.frame


def test_plays_in_order_at_most_so_many_and_none_without_a_hit() -> None:
    game, start = playing()
    stay = [[LEFT]] * 60  # never hit
    assert danger_moments(game, HEALTHY, start, [stay]) == ()
    assert game.held == frozenset()  # no button left held
    assert danger_moments(game, HEALTHY, start, [WALK], lead=100) == ()  # hit before the lead
    first = hits(game, start, WALK)[0]
    assert danger_moments(game, HEALTHY, start, [WALK], lead=first) == ()  # not the start itself
    assert len(danger_moments(game, HEALTHY, start, [WALK], lead=first - 1)) == 1
    both = danger_moments(game, HEALTHY, start, [stay, WALK, WALK], lead=5)
    assert len(both) == 6  # three from each walk, in the order played
    frames = []
    for moment in both:
        game.load_state(moment)
        frames.append(game.frame)
    assert frames == sorted(frames[:3]) + sorted(frames[3:])
    assert frames[:3] == frames[3:]  # the same walk twice: the same moments
    assert len(danger_moments(game, HEALTHY, start, [WALK, WALK], lead=5, most=1)) == 1
    assert len(danger_moments(game, HEALTHY, start, [WALK, WALK], lead=5, most=4)) == 4


class Healed(Scroller):
    """Health goes up once, part way along the walk: going up is no hit."""

    def _tick(self) -> None:
        super()._tick()
        if self.pos == 60 and RIGHT in self.held:
            self.ram[HEALTH] += 1


class Moody(Scroller):
    """Loses a health early on every second load: a replay that doesn't play the same way."""

    def __init__(self) -> None:
        super().__init__()
        self.loads = 0

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.loads += 1

    def _tick(self) -> None:
        super()._tick()
        if self.loads % 2 == 0 and self.frame == 10:
            self.ram[HEALTH] -= 1


def started(game: Scroller) -> StateHandle:
    game.connect()
    game.power_on()
    game.set_buttons([START])
    game.advance_frames(1)
    game.set_buttons([])
    return game.save_state()


def test_only_a_fall_is_a_hit_and_a_replay_must_play_the_same() -> None:
    healed = Healed()
    begin = started(healed)
    values = series(healed, begin, WALK)
    assert any(b > a for a, b in itertools.pairwise(values))  # it went up once
    falls = hits(healed, begin, WALK)
    assert len(danger_moments(healed, HEALTHY, begin, [WALK], lead=5)) == len(falls)
    moody = Moody()
    begin = started(moody)
    assert danger_moments(moody, HEALTHY, begin, [WALK], lead=5) == ()  # the replay differed
    game, start = playing()
    with pytest.raises(InvalidValueError):
        danger_moments(game, Watched("far", "RAM", 40), start, [WALK])  # outside the memory
    # the position, two bytes low first, only falls if read the wrong way round (past 255)
    over = [[RIGHT, JUMP]] * 140  # jumping all the way: never hit, past position 255
    low_first = Watched("RAM 0x0002-0x0003", "RAM", POS_LO, 2)
    assert danger_moments(game, low_first, start, [over]) == ()
    high_first = Watched("RAM 0x0002-0x0003", "RAM", POS_LO, 2, "big")
    assert len(danger_moments(game, high_first, start, [over])) == 1


class Fickle(Scroller):
    """Plays differently each time a state is loaded while Jump is held: never steady."""

    def __init__(self) -> None:
        super().__init__()
        self.loads = 0

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.loads += 1

    def _tick(self) -> None:
        super()._tick()
        if JUMP in self.held and self.loads % 2 and self.ram[HEALTH]:
            self.ram[HEALTH] -= 1


def test_each_action_counted_against_its_own_replay() -> None:
    game, start = playing()
    book = lab_notebook(connected())  # the same game's notebook: health and lives named
    writes = len(game.write_log)
    before = where(game)
    result = measure_escapes(game, book, start, [WALK], lead=5, after=10)
    assert where(game) == before
    assert len(game.write_log) == writes  # nothing written
    assert result.watched is not None
    assert result.watched.address == HEALTH
    assert (result.moments, result.frames, result.reason) == (3, 15, "")
    moments = danger_moments(game, HEALTHY, start, [WALK], lead=5)
    actions = {
        NOTHING: frozenset[Button](),
        **{hold(b): frozenset({b}) for b in (LEFT, RIGHT, JUMP, START)},
    }
    assert [f.subject for f in result.findings] == [f"{ESCAPES}{name}" for name in actions]
    for finding, (name, held) in zip(result.findings, actions.items(), strict=True):
        by_hand = [escapes_by_hand(game, m, held, 15) for m in moments]
        got = [e.details["escaped"] for e in finding.evidence]
        assert got == by_hand, name
        assert f"got out of it {sum(by_hand)} of 3 times" in finding.claim
        assert f"({round(100 * sum(by_hand) / 3)}%)" in finding.claim
        assert "health didn't go down within 15 frames" in finding.claim
        assert finding.confidence is Confidence.CONFIRMED
        assert all(
            e.details["check"] == ESCAPE and e.details["lead"] == 5 for e in finding.evidence
        )
        assert all(e.trials == 2 and not e.with_cheats for e in finding.evidence)
        assert book.get(finding.subject) == finding
    counts = {f.subject: sum(e.details["escaped"] for e in f.evidence) for f in result.findings}
    assert counts[ESCAPES + hold(RIGHT)] == 0  # walking on into the enemy never gets out
    assert max(counts.values()) == 3  # and something always does
    measured = [f for f in book if f.subject.startswith(MEASURED)]
    assert len(measured) == len(actions)  # the damage each took, measured too
    assert result.lines() == (
        "what gets out of a hit, from 3 moment(s) 5 frames before one: "
        + ", ".join(f"{name} {counts[ESCAPES + name]} of 3" for name in actions),
    )


def test_one_moment_is_high_and_unsteady_ones_are_left_out() -> None:
    game, start = playing()
    one = measure_escapes(game, lab_notebook(connected()), start, [WALK], most=1)
    assert one.moments == 1
    assert all(f.confidence is Confidence.HIGH for f in one.findings)
    assert "from 1 moment 15 frames before a hit" in one.findings[0].claim
    fickle = Fickle()
    begin = started(fickle)
    book = lab_notebook(connected())
    result = measure_escapes(fickle, book, begin, [WALK], lead=5)
    assert result.moments == 3
    assert ESCAPES + hold(JUMP) not in {f.subject for f in result.findings}  # never steady
    assert book.get(ESCAPES + hold(JUMP)) is None
    assert len(result.findings) == 4
    assert f"{hold(JUMP)} unsteady," in result.lines()[0]  # said, not counted


def test_nothing_measured_says_why() -> None:
    game, start = playing()
    bare = Notebook(GAME)
    nothing = measure_escapes(game, bare, start, [WALK])
    assert (nothing.watched, nothing.test, nothing.findings) == (None, None, ())
    assert nothing.lines() == (
        "what gets out of a hit: not measured (no value is named as health or lives)",
    )
    assert len(bare) == 0
    book = lab_notebook(connected())
    calm = measure_escapes(game, book, start, [[[LEFT]] * 60])
    assert calm.findings == ()
    assert calm.lines() == ("what gets out of a hit: not measured (no hit in the lab's own plays)",)


def test_the_hit_value_is_health_else_lives() -> None:
    book = lab_notebook(connected())
    hit = hit_value(book)
    assert hit is not None
    assert (hit[0], hit[1].address) == (Role.HEALTH, HEALTH)
    only_lives = Notebook(GAME)
    only_lives.record(book.get(Role.LIVES.subject))  # type: ignore[arg-type]
    hit = hit_value(only_lives)
    assert hit is not None
    assert (hit[0], hit[1].address) == (Role.LIVES, LIVES)
    assert hit_value(Notebook(GAME)) is None


@pytest.mark.parametrize(
    "bad",
    [
        {"plays": []},
        {"plays": "Right"},
        {"plays": [[]]},
        {"plays": [["Right"]]},
        {"plays": [[["Right"]]]},
        {"plays": [[RIGHT]]},
        {"lead": 0},
        {"lead": True},
        {"lead": 1.5},
        {"after": -1},
        {"most": 0},
        {"start": "s1"},
    ],
)
def test_invalid_input_is_refused(bad: dict[str, object]) -> None:
    game, start = playing()
    book = lab_notebook(connected())
    args: dict[str, object] = {"start": start, "plays": [WALK], **bad}
    plays, begin = args.pop("plays"), args.pop("start")
    with pytest.raises(InvalidValueError):
        measure_escapes(game, book, begin, plays, **args)  # type: ignore[arg-type]
    if "after" not in args:
        with pytest.raises(InvalidValueError):
            danger_moments(game, HEALTHY, begin, plays, **args)  # type: ignore[arg-type]


def test_wrong_notebook_or_value_refused() -> None:
    game, start = playing()
    with pytest.raises(InvalidValueError):
        measure_escapes(game, "notes", start, [WALK])  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        measure_escapes(game, Notebook(GameId("TEST", "crc32", "99999999")), start, [WALK])
    with pytest.raises(InvalidValueError):
        danger_moments(game, "health", start, [WALK])  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        hit_value("notes")  # type: ignore[arg-type]
