"""Show mode's end card (T-616c): only for a proven pass, from the run's own frames."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import Any

import pytest
from scroller_game import (
    GAME,
    HEALTH,
    JUMP,
    LIVES,
    NO_DAMAGE,
    RIGHT,
    Scroller,
    connected,
    finding,
    lab_notebook,
    place,
)

from ai_goblin_gamer.challenges import (
    Challenge,
    CountedRun,
    Finish,
    Outcome,
    ReplayProof,
    Verdict,
    play_counted_run,
    prove_counted_run,
)
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Button, Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.ui.end_card import (
    MASTERED,
    NOT_KEPT,
    NOT_NAMED,
    EndCard,
    count_hits,
    end_card,
    end_card_text,
)
from ai_goblin_gamer.understanding import Confidence, Notebook, Role, Watched

FINISH_ONLY = Challenge("finish the first level", Finish.LEVEL)  # hits allowed


def clean(_record: FrameRecord) -> list[Button]:
    return [RIGHT, JUMP]  # jumps every enemy on the test scroller


class TakesHits:
    """Walks into the first enemy until it has been hit ``hits`` times, then jumps on."""

    def __init__(self, game: Scroller, hits: int) -> None:
        self.game, self.start, self.hits = game, game.ram[HEALTH], hits

    def __call__(self, _record: FrameRecord) -> list[Button]:
        hurt = self.start - self.game.ram[HEALTH] >= self.hits
        return [RIGHT, JUMP] if hurt else [RIGHT]


def played(challenge: Challenge, player: Any, *, prove: bool = True) -> tuple[CountedRun, Scroller]:
    game = connected()
    book = lab_notebook(game)
    engine = CheatEngine(game)
    start = game.save_state()
    run = play_counted_run(game, engine, book, challenge, player(game), start=start)
    return (prove_counted_run(game, engine, book, run) if prove else run), game


def book_naming(roles: Iterable[Role]) -> Notebook:
    book = Notebook(GAME)
    for role, address in ((Role.HEALTH, HEALTH), (Role.LIVES, LIVES)):
        if role in roles:
            details = place(address, named=f"RAM 0x{address:04X}", role=role.value)
            book.record(finding(role.subject, "named", Confidence.CONFIRMED, details))
    return book


def test_a_proven_pass_gets_the_card() -> None:
    run, _ = played(NO_DAMAGE, lambda _g: clean)
    assert run.proven
    card = end_card(run, book_naming(Role))
    assert card == EndCard(NO_DAMAGE.name, len(run.inputs), 0, "health")
    assert card.title == f"{MASTERED}{NO_DAMAGE.name}"
    assert end_card_text(card) == f"You have mastered {NO_DAMAGE.name} | time 00:04 | hits taken 0"


def test_hits_taken_are_counted_from_the_runs_own_frames() -> None:
    run, game = played(FINISH_ONLY, lambda g: TakesHits(g, 1))
    assert run.proven
    hurt = 3 - game.ram[HEALTH]  # what the game itself says happened (a hit takes 1)
    assert 0 < hurt < 3  # hit, and never floored at 0
    card = end_card(run, book_naming(Role))
    assert card is not None
    # T-755c: a challenge with no no-damage rule counts the lives lost, not the hits taken.
    # Before: assert card.hits == hurt; assert card.hits_text == f"hits taken {hurt}"
    assert (card.hits, card.hit_value, card.lives_lost) == (0, "lives", True)  # no life lost
    assert card.frames == len(run.inputs)
    assert card.hits_text == "lives lost 0"


def test_only_a_proven_pass_gets_a_card() -> None:
    book = book_naming(Role)
    failed, _ = played(NO_DAMAGE, lambda g: TakesHits(g, 1))
    assert failed.verdict.outcome is Outcome.FAILED
    assert end_card(failed, book) is None
    unproven, _ = played(NO_DAMAGE, lambda _g: clean, prove=False)
    assert unproven.passed
    assert end_card(unproven, book) is None  # not replayed yet
    proven, _ = played(NO_DAMAGE, lambda _g: clean)
    broken = dataclasses.replace(proven, proof=ReplayProof(False, "the replay differed"))
    assert end_card(broken, book) is None
    unjudged = dataclasses.replace(
        proven, verdict=Verdict(Outcome.CANT_BE_JUDGED, "no", unmet=("health isn't named",))
    )
    assert end_card(unjudged, book) is None


def test_hits_cant_be_counted_without_the_value_or_the_frames() -> None:
    run, _ = played(NO_DAMAGE, lambda _g: clean)
    nothing = end_card(run, book_naming(()))
    assert nothing == EndCard(NO_DAMAGE.name, len(run.inputs), None, why=NOT_NAMED)
    assert nothing.hits_text == f"hits can't be counted ({NOT_NAMED})"
    forgotten = end_card(dataclasses.replace(run, record=None), book_naming(Role))
    assert forgotten == EndCard(NO_DAMAGE.name, len(run.inputs), None, "health", NOT_KEPT)
    assert NOT_KEPT in end_card_text(forgotten)


def test_lives_when_health_isnt_named() -> None:
    run, _ = played(FINISH_ONLY, lambda g: TakesHits(g, 1))
    card = end_card(run, book_naming([Role.LIVES]))
    assert card is not None
    assert (card.hit_value, card.hits) == ("lives", 0)  # it lost no lives


def frames(values: list[int | None]) -> tuple[FrameRecord, ...]:
    return tuple(
        FrameRecord(Frame(n), frozenset(), {} if v is None else {"RAM": bytes([0, v])})
        for n, v in enumerate(values)
    )


def test_each_fall_is_one_hit_and_a_rise_is_not_counted_back() -> None:
    watched = Watched("health", "RAM", 1)
    assert count_hits(frames([5, 4, 4, 2, 6, 6, 5]), watched) == 3
    assert count_hits(frames([5, None, 3, None]), watched) == 1  # unread frames left out
    assert count_hits(frames([]), watched) == 0
    assert count_hits(frames([5, 4]), Watched("health", "RAM", 1, size=2)) == 0  # past the end


@pytest.mark.parametrize(
    ("frames_played", "time"),
    [
        (0, "00:00"),
        (29, "00:00"),
        (30, "00:01"),  # to the nearest second
        (60, "00:01"),
        (65 * 60 + 29, "01:05"),
        (61 * 3600, "61:00"),
    ],
)
def test_the_time_is_game_time(frames_played: int, time: str) -> None:
    assert EndCard("c", frames_played, 0).time == time


BAD: Any = "nonsense"


@pytest.mark.parametrize(
    "call",
    [
        lambda: end_card(BAD, Notebook(GAME)),
        lambda: end_card(played(NO_DAMAGE, lambda _g: clean)[0], BAD),
        lambda: end_card_text(BAD),
        lambda: EndCard(" ", 1, 0),
        lambda: EndCard("c", -1, 0),
        lambda: EndCard("c", True, 0),
        lambda: EndCard("c", 1, -1),
        lambda: EndCard("c", 1, None),  # no reason given
        lambda: EndCard("c", None, 0),  # type: ignore[arg-type]
    ],
)
def test_invalid_input_is_refused(call: Any) -> None:
    with pytest.raises(InvalidValueError):
        call()
