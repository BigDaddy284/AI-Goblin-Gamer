"""T-734 Part E: step 3 with the network, and the counted attempts it guides (AC E1 to E4).
Every game here is scripted in the tests; nothing in it is any real game's."""

from __future__ import annotations

import functools
import time
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from charger_game import LEFT, LEVEL, LIVES, RIGHT, START, Charger, X, lab_notebook
from hand_over import bring_to_play
from scroller_game import NO_DAMAGE
from scroller_game import connected as scroller
from scroller_game import lab_notebook as scroller_notebook

from ai_goblin_gamer.challenges import Challenge, Finish, Rule, RuleKind
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Button, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import demonstration, explore_inputs, reaching
from ai_goblin_gamer.player import player as player_module
from ai_goblin_gamer.player.demonstration import (
    NOW_PRACTISING,
    NOW_SCOUTING,
    NOW_UNBROKEN,
    TITLES,
    DemoSettings,
    DemoStep,
    StepOutcome,
    demonstrate,
)
from ai_goblin_gamer.player.learning import (
    PRACTICE,
    PRACTICE_WITH_CHEATS,
    GameEnvironment,
    practise,
)
from ai_goblin_gamer.player.network import Network
from ai_goblin_gamer.player.player import AttemptSettings, PlayerAI, PlayerSettings, attempt
from ai_goblin_gamer.player.reaching import ReachOutcome, reach_further
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)
from practice_adapter import PracticeAdapter

# E1: practice long enough to learn the charging; up to four stretches with infinite lives.
E1_SETTINGS = DemoSettings(
    far=False,  # T-755b: today's steps, as this test pins them
    explore_frames=60,
    limit_frames=20,
    reach_frames=3_000,
    attempt_frames=60,
    tries=1,
    practise_frames=100_000,
    reach_most=12_000,
    level_frames=12_000,  # T-753b: step 3's unbroken play, as long as the scouting was at most
)
LEVEL_VALUE = f"RAM 0x{LEVEL:04X}"
NO_LIVES_LOST = Challenge("no lives lost", Finish.LEVEL, (Rule(RuleKind.NO_LIVES_LOST),))


def charger(**options: object) -> Charger:
    game = Charger(**options)  # type: ignore[arg-type]
    game.connect()
    return game


# T-736: the lives cheat works only if it keeps the game going, so the game step 3 plays must
# be able to end: there, health running out costs a life (and the lab knows the sign of play).
E1_GAME = {"health_costs_lives": True}


def first_play(game: Charger, book: Notebook, settings: DemoSettings) -> list[list[Button]]:
    """Step 2's first exploring play, from where the game is (put back afterwards)."""
    back = game.save_state()
    play = explore_inputs(game, book, settings.explore_frames)
    game.load_state(back)
    game.release_state(back)
    return play


@pytest.fixture
def seeded(request: pytest.FixtureRequest) -> Iterator[int]:
    """Step 3's practice and play drawn from the seed given (the demonstration uses 0)."""
    seed: int = request.param
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(demonstration, "practise", functools.partial(practise, seed=seed))
        patch.setattr(demonstration, "reach_further", functools.partial(reach_further, seed=seed))
        yield seed


def step_3(
    game: Charger, settings: DemoSettings, *, sign: bool = True
) -> tuple[DemoStep, list[str], Notebook]:
    """The demonstration's step 3 on ``game``, from what the lab knows of it (lives, health,
    the game score and its own control tests; no level end), from the clean start.

    Updated on purpose by T-736: step 2's first exploring play is kept as step 2 keeps it
    (the lives cheat's test plays it); the game's health costs lives (``E1_GAME``), so the
    test can see the game end without the cheat.

    T-753b: ``sign`` False: step 3's ``reach_further`` is not handed the sign and the moves, so
    it plays the network's scouting with the cheat as before (with them, a cheat that works is
    played on with in one unbroken play instead)."""
    if not sign:
        handed = getattr(demonstration, "reach_further")  # noqa: B009 - not exported

        def without(*args: Any, **kwargs: Any) -> Any:
            kwargs.pop("opposed")
            kwargs.pop("moves")
            return handed(*args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(demonstration, "reach_further", without)
            return step_3(game, settings)
    book = lab_notebook(game)
    texts: list[str] = []
    state = demonstration._Run(
        game, settings, lambda _: None, lambda _: None, lambda _: None, now=texts.append
    )
    state.notebook, state.engine, state.start = book, CheatEngine(game), game.save_state()
    state.plays = [first_play(game, book, settings)]
    for number in (1, 2):  # steps 1 and 2, as done
        state.steps.append(DemoStep(number, TITLES[number - 1], StepOutcome.DONE, ()))
    demonstration._reach(state)
    return state.steps[2], texts, book


@pytest.mark.parametrize("seeded", [0, 1, 2], indirect=True)
def test_e1_step_3_practises_plays_on_with_the_cheat_and_finds_the_level_end(
    seeded: int,
) -> None:
    game = charger(**E1_GAME)  # T-736 (see ``step_3``)
    # T-753b: was `step_3(game, E1_SETTINGS)`; the network's scouting is played only where
    # reach_further is not handed the sign and the moves (see ``step_3``; with them, E2 below)
    step, texts, book = step_3(game, E1_SETTINGS, sign=False)
    lines = step.lines
    assert step.outcome is StepOutcome.DONE, step.text()
    assert lines[0].startswith("practised ")
    practice = book.get(PRACTICE)
    assert practice is not None
    first, last = (
        practice.evidence[0].details["first_average"],
        practice.evidence[0].details["last_average"],
    )
    assert last > first  # it got better before it scouted
    assert lines[1] == "reached a part of the game not reached before"
    assert lines[2] == (
        "cheat: infinite lives: keep RAM 0x0002 (lives) at 3, its highest seen value (works)"
    )
    # Updated on purpose by T-736: the lives values tried are said after the cheat (old: the
    # level end found was lines[3]).
    assert lines[3] == (
        "lives values tried for the infinite-lives cheat: RAM 0x0002 (kept the game going)"
    )
    assert lines[4].startswith(f"found with infinite lives: {LEVEL_VALUE} goes up with a scene ")
    found = book.get(f"progress: {LEVEL_VALUE}")
    assert found is not None
    assert found.found_with_cheats
    scouted = book.get(PRACTICE_WITH_CHEATS)
    assert scouted is not None
    assert scouted.found_with_cheats
    frames = scouted.evidence[0].details["frames"]
    assert frames <= E1_SETTINGS.reach_most
    assert frames % E1_SETTINGS.reach_frames == 0
    assert NOW_PRACTISING in texts
    assert texts.index(NOW_PRACTISING) < texts.index(NOW_SCOUTING)
    # the game was put back where it was, and every cheat is off
    assert game.ram[LIVES] == 3
    assert game.ram[LEVEL] == 1


def test_e1_without_practice_and_the_network_the_novelty_explorer_does_not() -> None:
    """The same game and the same frames with infinite lives, played as on main (T-733's
    explorer): the score never rises ten times in a level, and no level end is seen."""
    game = charger(**E1_GAME)  # T-736 (see ``step_3``)
    book = lab_notebook(game)
    told: list[str] = []
    reach = reach_further(
        game,
        CheatEngine(game),
        book,
        frames=E1_SETTINGS.reach_frames,
        most=E1_SETTINGS.reach_most,
        progress=told.append,
        inputs=first_play(game, book, E1_SETTINGS),  # T-736: the lives cheat's test plays it
    )
    assert reach.outcome is ReachOutcome.NO_LEVEL_END
    assert reach.frames == 12_000
    assert reach.practice is None
    assert told == [
        "frame 3000 of up to 12000, no level end seen yet",
        "frame 6000 of up to 12000, no level end seen yet",
        "frame 9000 of up to 12000, no level end seen yet",
        "frame 12000 of up to 12000, no level end seen yet",
    ]
    assert max(r.records[-1].memory["RAM"][LEVEL] for r in reach.recordings) == 1


def test_e2_where_no_level_ever_ends_no_level_end_after_reach_most_frames() -> None:
    game = charger(rises_per_level=1000, **E1_GAME)  # never: no level ever ends (T-736: E1_GAME)
    settings = DemoSettings(
        far=False,  # T-755b: today's steps, as this test pins them
        explore_frames=60,
        limit_frames=20,
        reach_frames=3_000,
        attempt_frames=60,
        tries=1,
        practise_frames=4_000,
        reach_most=12_000,
        level_frames=12_000,  # T-753b: step 3's unbroken play
    )
    step, texts, book = step_3(game, settings)
    assert step.outcome is StepOutcome.NOT_DONE
    # T-753b: step 3 plays on with the lives cheat in one unbroken play of `level_frames`
    # (12,000) in place of the network's scouting up to `reach_most` (12,000). Old lines: "no
    # level end seen in 12000 frames, even with infinite lives" first; "frame 3000 of up to
    # 12000, no level end seen yet" to "frame 12000 of up to 12000, ..." said while scouting;
    # the scouting's practice finding (PRACTICE_WITH_CHEATS) kept with 12,000 frames.
    assert step.lines[1:] == (
        "cheat: infinite lives: keep RAM 0x0002 (lives) at 3, its highest seen value (works)",
        "lives values tried for the infinite-lives cheat: RAM 0x0002 (kept the game going)",
        "no level end seen in 12,000 frames of one unbroken play, even with the cheat on",
    )
    playing = [t.removeprefix(f"{NOW_UNBROKEN}: ") for t in texts if t.startswith(NOW_UNBROKEN)]
    assert playing == ["frame 5,000 of 12,000", "frame 10,000 of 12,000"]
    assert NOW_SCOUTING in texts
    assert book.get(PRACTICE_WITH_CHEATS) is None  # the network did not play with the cheat
    assert not [f for f in book if f.subject.startswith("progress: ")]
    level = book.get(END_OF_LEVEL)
    assert level is None or not level.claim.startswith("a level")


def test_e2_reach_most_less_than_the_stretch_is_refused() -> None:
    with pytest.raises(InvalidValueError, match="reach_most"):
        DemoSettings(reach_frames=100, reach_most=99)
    for bad in (0, True, 1.5):
        with pytest.raises(InvalidValueError):
            DemoSettings(practise_frames=bad)  # type: ignore[arg-type]
    game = charger()
    with pytest.raises(InvalidValueError, match="most must be at least frames"):
        reach_further(game, CheatEngine(game), lab_notebook(game), frames=100, most=99)
    defaults = DemoSettings()
    assert (defaults.practise_frames, defaults.reach_most) == (72_000, 54_000)


# --- E3: the player with a policy ---------------------------------------------------------------


def policy_for(game: Charger, book: Notebook, favourite: str) -> Network:
    """A network that sees the game as practice does and always likes ``favourite`` best."""
    spec = GameEnvironment(game, book, start=game.save_state()).spec
    net = Network(spec.names(), spec.actions, seed=0, spec={"observation": spec.to_data()})
    net.params["wp"][:] = 0.0
    net.params["bp"][:] = 0.0
    net.params["bp"][spec.actions.index(favourite)] = 1.0
    return net


def record_of(game: Charger) -> FrameRecord:
    return FrameRecord(game.current_frame(), frozenset(), {"RAM": bytes(game.ram)})


# Plan change (6 December): the network's move is played without a full search only under the
# carry's conditions (A-029). So the first move of a run is always a full search, and these tests
# turn carrying off, so that what the player does after it is the network's or a search.
NO_CARRY = PlayerSettings(carry_on=False)


def one_move(player: PlayerAI, game: Charger) -> frozenset[Button]:
    """Play one whole move (8 frames) as the player chooses it; the buttons it began with."""
    first = player(record_of(game))
    held = frozenset(first or ())
    game.set_buttons(held)
    game.advance_frames(1)
    while player.queue:
        game.set_buttons(player(record_of(game)) or ())
        game.advance_frames(1)
    return held


def test_e3_the_networks_move_is_played_when_its_line_breaks_nothing() -> None:
    game = charger()
    book = lab_notebook(game)
    net = policy_for(game, book, "hold Right")
    player = PlayerAI(game, book, NO_LIVES_LOST, settings=NO_CARRY, policy=net)
    one_move(player, game)
    assert (player.thoughts, player.policy_moves) == (1, 0)  # the first move: a full search
    assert player._last_best is not None
    assert player._last_best > 0
    at = game.ram[X]
    held = player(record_of(game))
    assert held == frozenset({RIGHT})
    assert player.queue == [frozenset({RIGHT})] * 7  # the rest of the 8-frame move
    assert (player.thoughts, player.policy_moves) == (1, 1)  # no full search for it
    assert player.carried == 1  # counted toward the next full search
    assert game.ram[X] == at  # imagining it put the game back


def test_e3_the_player_searches_when_the_networks_line_breaks_a_guard() -> None:
    game = charger()
    book = lab_notebook(game)
    net = policy_for(game, book, "hold Left")
    player = PlayerAI(game, book, NO_LIVES_LOST, settings=NO_CARRY, policy=net)
    one_move(player, game)
    assert (player.thoughts, player.policy_moves) == (1, 0)
    game.ram[X] = 30  # holding Left two moves on reaches the pit: a life is lost
    held = player(record_of(game))
    assert player.policy_moves == 0
    assert player.thoughts == 2  # it searched instead
    assert LEFT not in (held or frozenset()) or RIGHT in (held or frozenset())
    assert game.ram[X] == 30
    # the same network from a safe place, after a full search: its move is played
    game = charger()
    player = PlayerAI(game, book, NO_LIVES_LOST, settings=NO_CARRY, policy=net)
    one_move(player, game)
    assert player(record_of(game)) == frozenset({LEFT})
    assert player.policy_moves == 1


def test_e3_the_last_move_played_is_what_the_network_sees_next() -> None:
    game = charger()
    book = lab_notebook(game)
    net = policy_for(game, book, "hold Right")
    player = PlayerAI(game, book, NO_LIVES_LOST, settings=NO_CARRY, policy=net)
    seen: list[np.ndarray] = []
    real = net.best

    def best(x: np.ndarray) -> int:
        seen.append(np.asarray(x))
        return real(x)

    net.best = best  # type: ignore[method-assign, assignment]
    searched = one_move(player, game)  # a full search: the network isn't asked
    assert seen == []
    assert one_move(player, game) == frozenset({RIGHT})
    assert one_move(player, game) == frozenset({RIGHT})
    last = [x[-len(net.actions) :] for x in seen]
    names = list(net.actions)
    chosen = next(o.name for o in player.options if frozenset(o.steps[0]) == searched)
    assert last[0].tolist() == [float(n == chosen) for n in names]  # the search's move
    assert last[1].tolist() == [float(n == "hold Right") for n in names]  # the network's


def test_e3_without_a_policy_nothing_is_asked_of_a_network() -> None:
    game = charger()
    book = lab_notebook(game)
    player = PlayerAI(game, book, NO_LIVES_LOST, settings=NO_CARRY)
    for _ in range(3):
        one_move(player, game)
    assert (player.thoughts, player.policy_moves) == (3, 0)


# --- E7: a safe move that changes nothing can't be played for ever -----------------------------


class Still(Charger):
    """The charging game frozen: no button does anything; only a clock beside the position (at
    RAM 0x0001) counts every frame, so every future sees something new, the same for each."""

    def _tick(self) -> None:
        self.ram[1] = (self.ram[1] + 1) % 256


def still() -> tuple[Still, Notebook]:
    game = Still()
    game.connect()
    book = lab_notebook(game)
    # what the lab would believe had Right once moved the position: it explores beside it
    held = Evidence(
        EvidenceKind.EXPERIMENT,
        "held Right",
        trials=2,
        details={"button": "Right", "touched": [["RAM", X]]},
    )
    book.record(Finding("control: Right", "Right moves RAM 0x0000", Confidence.HIGH, (held,)))
    return game, book


@pytest.mark.parametrize("carry_on", [False, True])
def test_e7_a_full_search_at_least_every_carry_most_plus_one_moves(carry_on: bool) -> None:
    game, book = still()
    net = policy_for(game, book, "hold Fire")  # safe, and changes nothing
    settings = PlayerSettings(carry_on=carry_on)
    player = PlayerAI(game, book, NO_LIVES_LOST, settings=settings, policy=net)
    kinds = ""  # S a full search, N the network's move, C a carried move
    for _ in range(30):  # within the clock's 256 frames: every future still sees something new
        before = (player.thoughts, player.policy_moves, player.carries)
        one_move(player, game)
        after = (player.thoughts, player.policy_moves, player.carries)
        (kind,) = [k for k, b, a in zip("SNC", before, after, strict=True) if a == b + 1]
        kinds += kind
        assert game.ram[X] == START  # nothing moved
    most = settings.carry_most
    assert most == 8
    runs = [len(r) for r in kinds.split("S")[1:]]
    assert kinds[0] == "S"
    assert max(runs) <= most  # a full search at least every carry_most + 1 moves
    if carry_on:  # carried moves fill the room; carried and the network's count together
        assert kinds == ("S" + "C" * most) * 3 + "SCC"
    else:  # the network's move, as long as the bound lets it, then a full search
        assert kinds == ("S" + "N" * most) * 3 + "SNN"


def test_e3_a_policy_that_doesnt_fit_the_player_is_refused() -> None:
    game = charger()
    book = lab_notebook(game)
    with pytest.raises(InvalidValueError, match="doesn't say how it sees"):
        PlayerAI(game, book, NO_LIVES_LOST, policy=Network(3, 2, seed=0))
    net = policy_for(game, book, "hold Right")
    narrow = player_module.PlayerSettings(pairs=False)
    with pytest.raises(InvalidValueError, match="moves this player hasn't"):
        PlayerAI(game, book, NO_LIVES_LOST, settings=narrow, policy=net)
    with pytest.raises(InvalidValueError, match="Network"):
        PlayerAI(game, book, NO_LIVES_LOST, policy="net")  # type: ignore[arg-type]


# --- E4: a counted attempt with the network is as honest as without -----------------------------


def test_e4_a_counted_attempt_with_the_network_has_cheats_off_no_writes_and_a_replay() -> None:
    """The scripted side-scroller, whose level the player finishes without a network, with a
    network set by hand to like "hold Right+Jump" best (no training, so the same on every
    machine): its move is played where the carry's conditions let it (plan change of 6
    December), and the counted run is as honest as without it."""
    game = scroller()
    book = scroller_notebook(game)
    engine = CheatEngine(game)
    spec = GameEnvironment(game, book, start=game.save_state()).spec
    net = Network(spec.names(), spec.actions, seed=0, spec={"observation": spec.to_data()})
    net.params["wp"][:] = 0.0
    net.params["bp"][:] = 0.0
    net.params["bp"][spec.actions.index("hold Right+Jump")] = 1.0
    game.power_on()
    switched: list[object] = []
    engine.add_listener(switched.append)
    writes = len(game.write_log)
    players: list[PlayerAI] = []
    real_init = PlayerAI.__init__

    def init(self: PlayerAI, *args: object, **kwargs: object) -> None:
        real_init(self, *args, **kwargs)  # type: ignore[arg-type]
        players.append(self)

    verified: list[object] = []
    real_verify = engine.verify_off

    def verify_off(off: object) -> None:
        real_verify(off)  # type: ignore[arg-type]
        verified.append(off)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(PlayerAI, "__init__", init)
        patch.setattr(engine, "verify_off", verify_off)
        report = attempt(
            game, engine, book, NO_DAMAGE, settings=AttemptSettings(tries=1), policy=net
        )
    (player,) = players
    assert player.policy is net
    assert player.policy_moves == 9  # the network chose moves (measured: 9 of them)
    assert switched == []  # no cheat was ever switched
    assert len(verified) >= 2  # verified off before the run, and again at its close
    assert engine.active == ()
    assert len(game.write_log) == writes  # nothing written
    run = report.runs[0]
    assert run.passed, report.lines
    assert report.proven is run
    assert run.proof is not None
    assert run.proof.holds  # replayed from the clean start: the same verdict


# --- T-736 (AC 6, fourth plan change): step 3 with the network asks the frame at most once per
# frame played, and at most 4 times practice's requests per frame --------------------------------

REQUESTS_PER_FRAME_RATIO = 4.0  # the plan's bound: play's requests per frame / practice's
ASKED = (  # every request the lab can make of an emulator once connected
    "_do_game_id",
    "_do_current_frame",
    "_do_advance_frames",
    "_do_set_speed",
    "_do_read_memory",
    "_do_write_memory",
    "_do_screen",
    "_do_set_buttons",
    "_do_save_state",
    "_do_load_state",
    "_do_release_state",
    "_do_power_on",
)


class CountedCharger(Charger):
    """E1's emulator, counting every request made of it while a part (``part``) is named:
    ``requests[(part, request)]``."""

    def __init__(self, **options: bool) -> None:
        super().__init__(**options)  # type: ignore[arg-type]
        self.part = ""
        self.requests: Counter[tuple[str, str]] = Counter()
        self.run: Counter[str] = Counter()  # the frames the emulator ran, by part

    def _do_advance_frames(self, count: int) -> None:
        if self.part:
            self.run[self.part] += count
        super()._do_advance_frames(count)


def _counting(name: str) -> Callable[..., object]:
    asked = getattr(CountedCharger, name)

    def counted(self: CountedCharger, *args: object) -> object:
        if self.part:
            self.requests[(self.part, name.removeprefix("_do_"))] += 1
        return asked(self, *args)

    return counted


for _name in ASKED:
    setattr(CountedCharger, _name, _counting(_name))


def step_3_counted(
    seed: int,
) -> tuple[dict[str, int], dict[str, Counter[str]], dict[str, float], Counter[str]]:
    """E1's step 3 with ``seed``: by part (``practice``, then ``play``, the network's play with
    infinite lives in stretches, progress searches after each stretch included), the frames
    played, the requests made of the emulator by kind, the seconds taken, and every frame the
    emulator ran (looks at whether the game is in play included)."""
    game = CountedCharger(**E1_GAME)
    game.connect()
    seconds: dict[str, float] = {}

    def counted(name: str, run: Callable[..., object]) -> Callable[..., object]:
        def counting(*args: object, **kwargs: object) -> object:
            game.part, began = name, time.perf_counter()
            try:
                return run(*args, **kwargs)
            finally:
                seconds[name], game.part = time.perf_counter() - began, ""

        return counting

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            demonstration, "practise", counted("practice", functools.partial(practise, seed=seed))
        )
        patch.setattr(demonstration, "reach_further", functools.partial(reach_further, seed=seed))
        patch.setattr(reaching, "_learn", counted("play", reaching._learn))
        step, _, book = step_3(game, E1_SETTINGS, sign=False)  # T-753b: the network's play
    assert step.outcome is StepOutcome.DONE, step.text()  # E1's outcome, as in its own test
    practice, play = book.get(PRACTICE), book.get(PRACTICE_WITH_CHEATS)
    assert practice is not None
    assert play is not None
    frames = {
        "practice": practice.evidence[0].details["frames"],
        "play": play.evidence[0].details["frames"],
    }
    requests: dict[str, Counter[str]] = {"practice": Counter(), "play": Counter()}
    for (part, name), count in game.requests.items():
        requests[part][name] += count
    return frames, requests, seconds, game.run


@pytest.mark.slow
def test_ac6_step_3_asks_the_frame_once_per_frame_and_at_most_4_times_practices_requests() -> None:
    """T-736 (AC 6, as the fourth plan change has it), on E1's emulator with seeds 0, 1 and 2:
    in step 3's play with the network and infinite lives (recording every frame, the cheat
    writing every frame, the progress search after each stretch), the frame is asked of the
    emulator at most once per frame it runs (the frame ``advance_frames`` gives is used), and
    the play makes at most ``REQUESTS_PER_FRAME_RATIO`` times as many requests per frame played
    as practice does there; the frames and requests of the three seeds are added up, and E1's
    outcome is unchanged (each seed's step 3 DONE). The requests by kind and the frames per
    second of both are printed for the report; the speeds are not tested."""
    frames = {"practice": 0, "play": 0}
    asked = {"practice": 0, "play": 0}
    seconds = {"practice": 0.0, "play": 0.0}
    kinds: dict[str, Counter[str]] = {"practice": Counter(), "play": Counter()}
    run: Counter[str] = Counter()
    for seed in (0, 1, 2):
        played, requests, took, ran = step_3_counted(seed)
        for part in frames:
            assert played[part] > 0
            frames[part] += played[part]
            asked[part] += sum(requests[part].values())
            seconds[part] += took[part]
            kinds[part] += requests[part]
        run += ran
        # the frame asked at most once for each frame the play ran (the looks at whether the
        # game is in play are frames it ran too: 6,800 for seed 0, 6,000 of them its play's),
        # the frame each advance gives used by the writes and holds that follow it; and once
        # after each state loaded, where the frame isn't known until asked (measured: seed 0
        # asked 6,841 times, with 42 loads; 14,361 times before the frame was kept)
        allowed = ran["play"] + requests["play"]["load_state"]
        assert requests["play"]["current_frame"] <= allowed, (seed, requests["play"], ran)
    per_frame = {part: asked[part] / frames[part] for part in frames}
    print(
        "frames",
        frames,
        "frames run",
        dict(run),
        "requests",
        {part: dict(kinds[part]) for part in kinds},
        "requests per frame",
        per_frame,
        "frames per second",
        {part: round(frames[part] / seconds[part]) for part in frames},
    )
    assert per_frame["play"] <= REQUESTS_PER_FRAME_RATIO * per_frame["practice"], per_frame


# --- E6: the practice game, every step, the default settings -----------------------------------


# T-736 (AC 10): the lives value whose infinite-lives cheat kept the game going, by seed: the
# first one tried, on every seed (measured on T-736's branch with the default settings).
LIVES_KEPT = {
    1: "RAM 0x01C1",
    2: "RAM 0x01F0",
    3: "RAM 0x00C3",
    4: "RAM 0x01AA",
    5: "RAM 0x00FD",
    6: "RAM 0x010C",
    7: "RAM 0x0154",
    13: "RAM 0x0068",
    99: "RAM 0x00A6",
}


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6, 7, 13, 99])
def test_e6_the_practice_game_does_all_seven_steps_at_the_default_settings(seed: int) -> None:
    """Plan change (6 December): seed 2 failed step 3 when the network played it with a
    progress value named; now that it plays there as on main, every seed is done. The practice
    game is reached through its adapter only, as every lab test does.

    T-736 (AC 7 and AC 10) adds: the infinite-lives cheat's test kept the game going with the
    first lives value tried, and the step says so."""
    game = PracticeAdapter(seed)
    game.connect()
    bring_to_play(game)  # T-751b: the test stands in for the user
    # T-755b: today's steps, as this test pins them
    demo = demonstrate(game, settings=DemoSettings(far=False))
    assert demo.complete, demo.report()
    assert [s.outcome for s in demo.steps] == [StepOutcome.DONE] * 7
    assert demo.steps[2].lines[0].startswith("practised ")
    assert demo.steps[2].lines[1] == "reached a part of the game not reached before"
    lives = [line for line in demo.steps[2].lines if line.startswith("lives values tried")]
    assert lives == [  # T-736 (AC 10)
        f"lives values tried for the infinite-lives cheat: {LIVES_KEPT[seed]} (kept the game going)"
    ]
