"""Show mode's run strip (T-616b): the route, done, current and to come, and the counters."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pytest
from scroller_game import (
    GAME,
    HEALTH,
    JUMP,
    LEVEL,
    LIVES,
    NO_DAMAGE,
    RIGHT,
    connected,
    finding,
    lab_notebook,
    place,
)

from ai_goblin_gamer.challenges import RunMoment, play_counted_run, watching_runs
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.cheats.scouting import ROUTE
from ai_goblin_gamer.core import Button, Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player.reaching import REACHED
from ai_goblin_gamer.ui.run_strip import (
    CANT_COUNT,
    NO_ROUTE,
    Stage,
    StageState,
    Strip,
    StripTracker,
    known_stages,
    progress_value,
    strip_text,
)
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    STAGES,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    Watched,
)

DONE, CURRENT, TO_COME = StageState.DONE, StageState.CURRENT, StageState.TO_COME
LEVEL_PLACE = "RAM 0x0005"


def book_with(*findings: Finding, level: bool = True, roles: Iterable[Role] = Role) -> Notebook:
    book = Notebook(GAME)
    if level:
        details = place(LEVEL, value_subject=LEVEL_PLACE)
        book.record(finding(END_OF_LEVEL, "a level ends", Confidence.HIGH, details))
    for role, address in ((Role.HEALTH, HEALTH), (Role.LIVES, LIVES)):
        if role in roles:
            details = place(address, named=f"RAM 0x{address:04X}", role=role.value)
            book.record(finding(role.subject, "named", Confidence.CONFIRMED, details))
    for each in findings:
        book.record(each)
    return book


def scouted(subject: str, values: list[int]) -> Finding:
    details = {"value_subject": subject, "steps": [[10 * n, v] for n, v in enumerate(values)]}
    evidence = Evidence(EvidenceKind.RECORDING, "scouted", with_cheats=True, details=details)
    return Finding(ROUTE, "went up", Confidence.MEDIUM, (evidence,))


def reached(subject: str, before: int, after: int) -> Finding:
    details = {"value_subject": subject, "before": before, "after": after, "cheat": "c1"}
    evidence = Evidence(
        EvidenceKind.EXPERIMENT, "reached", trials=1, with_cheats=True, details=details
    )
    return Finding(f"{REACHED}{subject}", "reached", Confidence.MEDIUM, (evidence,))


def stages_looked_at(values: tuple[int, ...], *, supports: bool) -> Finding:
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        "looked",
        trials=2,
        supports=supports,
        details={"kind": "stages", "values": values},
    )
    return Finding(
        STAGES, "stages", Confidence.MEDIUM if supports else Confidence.UNKNOWN, (evidence,)
    )


def record(number: int, *, level: int, health: int, lives: int) -> FrameRecord:
    ram = bytearray(16)
    ram[LEVEL], ram[HEALTH], ram[LIVES] = level, health, lives
    return FrameRecord(Frame(100 + number), frozenset(), {"RAM": bytes(ram)})


def play(
    tracker: StripTracker,
    book: Notebook | None,
    series: list[tuple[int, int, int]],
    *,
    replay: bool = False,
) -> list[Strip]:
    return [
        tracker.see(RunMoment(NO_DAMAGE, record(n, level=lv, health=h, lives=li), n, replay), book)
        for n, (lv, h, li) in enumerate(series)
    ]


def test_the_route_is_every_value_the_lab_has_seen_progress_reach() -> None:
    book = book_with(
        scouted(LEVEL_PLACE, [2, 3]),
        reached(LEVEL_PLACE, 3, 5),
        reached("RAM 0x0009", 8, 9),
        stages_looked_at((1, 6), supports=False),  # looked at, though none ended by itself
    )
    progress = progress_value(book)
    assert progress == Watched(LEVEL_PLACE, "RAM", LEVEL)
    assert known_stages(book, progress) == {1, 2, 3, 5, 6}
    assert known_stages(book_with(), progress) == set()
    other = book_with(scouted("RAM 0x0009", [7]), reached("RAM 0x0009", 8, 9))
    assert known_stages(other, progress) == set()  # routes of another value


@pytest.mark.parametrize(
    "level",
    [
        finding(END_OF_LEVEL, "a guess", Confidence.GUESS, place(LEVEL, value_subject="x")),
        finding(END_OF_LEVEL, "named", Confidence.HIGH, place(LEVEL)),  # no value named
        finding(END_OF_LEVEL, "named", Confidence.HIGH, {"value_subject": "x"}),  # nowhere
        finding(
            END_OF_LEVEL, "cheats", Confidence.HIGH, place(LEVEL, value_subject="x")
        ).marked_with_cheats(),
    ],
)
def test_no_route_without_the_labs_own_progress_value(level: Finding) -> None:
    book = book_with(scouted("x", [2]), level=False)
    book.record(level)
    assert progress_value(book) is None
    strip = play(StripTracker(), book, [(1, 3, 2)])[-1]
    assert (strip.progress, strip.stages) == (None, ())
    assert NO_ROUTE in strip_text(strip)


def test_stages_done_current_and_to_come_with_the_runs_own_values() -> None:
    book = book_with(scouted(LEVEL_PLACE, [2, 4]))
    strips = play(StripTracker(), book, [(1, 3, 2), (1, 3, 2), (3, 3, 2), (3, 3, 2)])
    assert strips[0].stages == (Stage(1, CURRENT), Stage(2, TO_COME), Stage(4, TO_COME))
    assert strips[-1].stages == (
        Stage(1, DONE),
        Stage(2, DONE),  # passed over: below the current stage
        Stage(3, CURRENT),  # reached in the run itself, though never seen before
        Stage(4, TO_COME),
    )
    assert strips[-1].current == Stage(3, CURRENT)
    assert strip_text(strips[-1]) == (
        f"{NO_DAMAGE.name} | level counter: ✓1 ✓2 ▶3 ·4 | health lost 0 | lives lost 0 | 0.1 s"
    )
    assert strips[-1].progress == "level counter"  # its plain name, as the Map gives it


def test_counters_count_every_fall_and_never_count_a_rise_back() -> None:
    series = [
        (1, 5, 3),
        (1, 4, 3),
        (1, 4, 3),
        (1, 6, 3),
        (1, 3, 2),
        (1, 3, 2),
        (1, 1, 4),
        (1, 1, 3),
    ]
    strips = play(StripTracker(), book_with(), series)
    assert [(s.health_lost, s.lives_lost) for s in strips] == [
        (0, 0),
        (1, 0),
        (1, 0),
        (1, 0),  # a rise isn't taken off
        (4, 1),
        (4, 1),
        (6, 1),
        (6, 2),
    ]
    assert [s.frames for s in strips] == list(range(len(series)))
    assert strips[-1].seconds == pytest.approx(7 / 60)


def test_cant_count_a_value_the_lab_hasnt_named() -> None:
    book = book_with(roles=[Role.LIVES])
    strip = play(StripTracker(), book, [(1, 3, 2), (1, 1, 1)])[-1]
    assert (strip.health_lost, strip.lives_lost) == (None, 1)
    assert f"health lost {CANT_COUNT}" in strip_text(strip)
    unknown = play(StripTracker(), None, [(1, 3, 2), (1, 1, 1)])[-1]
    assert (unknown.progress, unknown.stages, unknown.health_lost, unknown.lives_lost) == (
        None,
        (),
        None,
        None,
    )


def test_a_new_run_starts_again_and_a_replay_says_so() -> None:
    tracker = StripTracker()
    book = book_with()
    first = play(tracker, book, [(1, 3, 2), (2, 1, 2)])[-1]
    assert (first.health_lost, first.frames, first.replay) == (2, 1, False)
    again = play(tracker, book_with(scouted(LEVEL_PLACE, [5])), [(1, 3, 2)], replay=True)[-1]
    assert (again.health_lost, again.frames, again.replay) == (0, 0, True)
    assert again.stages == (Stage(1, CURRENT), Stage(5, TO_COME))  # the run before is gone
    assert strip_text(again).startswith(f"Replay of {NO_DAMAGE.name} |")


@pytest.mark.parametrize("jump", [False, True])  # one takes hits, one reaches a new level
def test_a_real_run_on_the_test_scroller(jump: bool) -> None:
    game = connected()
    book = lab_notebook(game)
    tracker = StripTracker()
    strips: list[Strip] = []
    start_health = game.ram[HEALTH]
    buttons = [RIGHT, JUMP] if jump else [RIGHT]

    def player(_record: FrameRecord) -> list[Button]:
        return buttons

    with watching_runs(lambda m: strips.append(tracker.see(m, book))):
        run = play_counted_run(
            game,
            CheatEngine(game),
            book,
            NO_DAMAGE,
            player,
            start=game.save_state(),
            max_frames=700,
        )
    last = strips[-1]
    assert last.frames == len(run.inputs)
    assert last.health_lost == start_health - game.ram[HEALTH]  # it never heals
    assert (last.health_lost > 0) is not jump
    assert last.lives_lost == 0
    assert last.current == Stage(game.ram[LEVEL], CURRENT)
    assert (game.ram[LEVEL] > 1) is jump
    assert all(s.state is DONE for s in last.stages if s.value < game.ram[LEVEL])


def test_a_value_that_cant_be_read_is_left_out() -> None:
    tracker = StripTracker()
    book = book_with(scouted(LEVEL_PLACE, [2, 3]))
    play(tracker, book, [(2, 3, 2), (2, 2, 2)])
    for memory in ({}, {"RAM": bytes(LEVEL)}):  # no such region; ends before the values
        unread = FrameRecord(Frame(1), frozenset(), memory)
        strip = tracker.see(RunMoment(NO_DAMAGE, unread, 0), book)
        assert strip.stages == (Stage(2, TO_COME), Stage(3, TO_COME))  # nothing carried over
        assert strip.current is None
        assert (strip.health_lost, strip.lives_lost) == (0, 0)
    tracker.see(moment(0), book)  # health 3
    tracker.see(RunMoment(NO_DAMAGE, FrameRecord(Frame(2), frozenset(), {}), 1), book)
    fell = tracker.see(RunMoment(NO_DAMAGE, record(2, level=1, health=1, lives=2), 2), book)
    assert fell.health_lost == 2  # counted from the last value read


def moment(number: int, *, replay: bool = False) -> RunMoment:
    return RunMoment(NO_DAMAGE, record(number, level=1, health=3, lives=2), number, replay)


def test_moments_must_follow_on_in_one_run() -> None:
    tracker = StripTracker()
    with pytest.raises(InvalidValueError, match="no run"):
        tracker.strip()
    with pytest.raises(InvalidValueError, match="doesn't follow"):
        tracker.see(moment(1), None)  # a run begins at 0
    tracker.see(moment(0), None)
    with pytest.raises(InvalidValueError, match="doesn't follow"):
        tracker.see(moment(2), None)
    with pytest.raises(InvalidValueError, match="doesn't follow"):
        tracker.see(moment(1, replay=True), None)  # a run can't turn into its replay
    assert tracker.see(moment(1), None).frames == 1


BAD: Any = "nonsense"


@pytest.mark.parametrize(
    "call",
    [
        lambda: StripTracker().see(BAD, None),
        lambda: StripTracker().see(moment(0), BAD),
        lambda: progress_value(BAD),
        lambda: known_stages(BAD, Watched("x", "RAM", 0)),
        lambda: known_stages(Notebook(GAME), BAD),
        lambda: strip_text(BAD),
    ],
)
def test_invalid_input_is_refused(call: Any) -> None:
    with pytest.raises(InvalidValueError):
        call()
