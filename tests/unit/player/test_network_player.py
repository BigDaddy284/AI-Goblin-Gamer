"""T-734 Part E: step 3 with the network, and the counted attempts it guides (AC E1 to E4).
Every game here is scripted in the tests; nothing in it is any real game's."""

from __future__ import annotations

import functools
from collections.abc import Iterator

import numpy as np
import pytest
from charger_game import FIRE, LEFT, LEVEL, LIVES, RIGHT, START, Charger, X, lab_notebook, place

from ai_goblin_gamer.challenges import Challenge, Finish, Rule, RuleKind
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player import player as player_module
from ai_goblin_gamer.player.demonstration import (
    NOW_PRACTISING,
    NOW_SCOUTING,
    TITLES,
    DemoSettings,
    DemoStep,
    StepOutcome,
)
from ai_goblin_gamer.player.learning import (
    PRACTICE,
    PRACTICE_WITH_CHEATS,
    GameEnvironment,
    practise,
)
from ai_goblin_gamer.player.network import Network
from ai_goblin_gamer.player.player import AttemptSettings, PlayerAI, attempt
from ai_goblin_gamer.player.reaching import ReachOutcome, reach_further
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
)

# E1: practice long enough to learn the charging; up to four stretches with infinite lives.
E1_SETTINGS = DemoSettings(
    explore_frames=60,
    limit_frames=20,
    reach_frames=3_000,
    attempt_frames=60,
    tries=1,
    practise_frames=100_000,
    reach_most=12_000,
)
LEVEL_VALUE = f"RAM 0x{LEVEL:04X}"
NO_LIVES_LOST = Challenge("no lives lost", Finish.LEVEL, (Rule(RuleKind.NO_LIVES_LOST),))


def charger(**options: object) -> Charger:
    game = Charger(**options)  # type: ignore[arg-type]
    game.connect()
    return game


@pytest.fixture
def seeded(request: pytest.FixtureRequest) -> Iterator[int]:
    """Step 3's practice and play drawn from the seed given (the demonstration uses 0)."""
    seed: int = request.param
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(demonstration, "practise", functools.partial(practise, seed=seed))
        patch.setattr(demonstration, "reach_further", functools.partial(reach_further, seed=seed))
        yield seed


def step_3(game: Charger, settings: DemoSettings) -> tuple[DemoStep, list[str], Notebook]:
    """The demonstration's step 3 on ``game``, from what the lab knows of it (lives, health,
    the game score and its own control tests; no level end), from the clean start."""
    book = lab_notebook(game)
    texts: list[str] = []
    state = demonstration._Run(
        game, settings, lambda _: None, lambda _: None, lambda _: None, now=texts.append
    )
    state.notebook, state.engine, state.start = book, CheatEngine(game), game.save_state()
    for number in (1, 2):  # steps 1 and 2, as done
        state.steps.append(DemoStep(number, TITLES[number - 1], StepOutcome.DONE, ()))
    demonstration._reach(state)
    return state.steps[2], texts, book


@pytest.mark.parametrize("seeded", [0, 1, 2], indirect=True)
def test_e1_step_3_practises_plays_on_with_the_cheat_and_finds_the_level_end(
    seeded: int,
) -> None:
    game = charger()
    step, texts, book = step_3(game, E1_SETTINGS)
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
    assert lines[3].startswith(f"found with infinite lives: {LEVEL_VALUE} goes up with a scene ")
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
    game = charger()
    book = lab_notebook(game)
    told: list[str] = []
    reach = reach_further(
        game,
        CheatEngine(game),
        book,
        frames=E1_SETTINGS.reach_frames,
        most=E1_SETTINGS.reach_most,
        progress=told.append,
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
    game = charger(rises_per_level=1000)  # never: no level ever ends
    settings = DemoSettings(
        explore_frames=60,
        limit_frames=20,
        reach_frames=3_000,
        attempt_frames=60,
        tries=1,
        practise_frames=4_000,
        reach_most=12_000,
    )
    step, texts, book = step_3(game, settings)
    assert step.outcome is StepOutcome.NOT_DONE
    assert step.lines[1:] == (
        "no level end seen in 12000 frames, even with infinite lives",
        "cheat: infinite lives: keep RAM 0x0002 (lives) at 3, its highest seen value (works)",
    )
    scouting = [t.removeprefix(f"{NOW_SCOUTING}: ") for t in texts if t.startswith(NOW_SCOUTING)]
    assert [t for t in scouting if t.startswith("frame ")] == [
        "frame 3000 of up to 12000, no level end seen yet",
        "frame 6000 of up to 12000, no level end seen yet",
        "frame 9000 of up to 12000, no level end seen yet",
        "frame 12000 of up to 12000, no level end seen yet",
    ]
    scouted = book.get(PRACTICE_WITH_CHEATS)
    assert scouted is not None
    assert scouted.evidence[0].details["frames"] == 12_000
    assert not [f for f in book if f.subject.startswith("progress: ")]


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


def test_e3_the_networks_move_is_played_when_its_line_breaks_nothing() -> None:
    game = charger()
    book = lab_notebook(game)
    player = PlayerAI(game, book, NO_LIVES_LOST, policy=policy_for(game, book, "hold Right"))
    held = player(record_of(game))
    assert held == frozenset({RIGHT})
    assert player.queue == [frozenset({RIGHT})] * 7  # the rest of the 8-frame move
    assert player.policy_moves == 1
    assert player.thoughts == 0  # no full search
    assert game.ram[X] == START  # imagining it put the game back


def test_e3_the_player_searches_when_the_networks_line_breaks_a_guard() -> None:
    game = charger()
    book = lab_notebook(game)
    game.ram[X] = 30  # holding Left two moves on reaches the pit: a life is lost
    player = PlayerAI(game, book, NO_LIVES_LOST, policy=policy_for(game, book, "hold Left"))
    held = player(record_of(game))
    assert player.policy_moves == 0
    assert player.thoughts == 1  # it searched instead
    assert LEFT not in (held or frozenset()) or RIGHT in (held or frozenset())
    assert game.ram[X] == 30
    # the same network from a safe place: its move is played
    game.ram[X] = START
    player = PlayerAI(game, book, NO_LIVES_LOST, policy=policy_for(game, book, "hold Left"))
    assert player(record_of(game)) == frozenset({LEFT})
    assert player.policy_moves == 1


def test_e3_the_last_move_played_is_what_the_network_sees_next() -> None:
    game = charger()
    book = lab_notebook(game)
    net = policy_for(game, book, "hold Fire")
    player = PlayerAI(game, book, NO_LIVES_LOST, policy=net)
    seen: list[np.ndarray] = []
    real = net.best

    def best(x: np.ndarray) -> int:
        seen.append(np.asarray(x))
        return real(x)

    net.best = best  # type: ignore[method-assign, assignment]
    for _ in range(9):
        held = player(record_of(game))
        game.set_buttons(held or ())
        game.advance_frames(1)
    assert held == frozenset({FIRE})
    fire = net.actions.index("hold Fire")
    assert seen[0][-len(net.actions) :].tolist() == [0.0] * len(net.actions)
    after = seen[1][-len(net.actions) :]
    assert after[fire] == 1.0
    assert after.sum() == 1.0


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
    """A game where charging can start where play starts (the zone takes in the start), so the
    network's most likely move, practised, finishes the level; the level end is what step 3
    would have found (E1), given here as a finding."""
    game = charger(zone=(START - 10, 130))
    book = lab_notebook(game)
    level = place(LEVEL, value_subject=LEVEL_VALUE, after=2)
    seen = tuple(
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(k),), details=level) for k in (1, 2)
    )
    book.record(Finding(END_OF_LEVEL, "a level ends", Confidence.HIGH, seen))
    engine = CheatEngine(game)
    trained = practise(game, engine, book, start=game.save_state(), frames=20_000)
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
            game,
            engine,
            book,
            NO_LIVES_LOST,
            settings=AttemptSettings(tries=1),
            policy=trained.network,
        )
    (player,) = players
    assert player.policy is trained.network
    assert player.policy_moves > 0  # the network chose moves
    assert switched == []  # no cheat was ever switched
    assert len(verified) >= 2  # verified off before the run, and again at its close
    assert engine.active == ()
    assert len(game.write_log) == writes  # nothing written
    run = report.runs[0]
    assert run.passed, report.lines
    assert report.proven is run
    assert run.proof is not None
    assert run.proof.holds  # replayed from the clean start: the same verdict
