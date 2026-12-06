"""The player AI, against the scripted side-scroller in tests/helpers/scroller_game.py.

The game: a title screen that Start leaves. Then Right and Left move a two-byte position by 2
a frame; Jump (from the ground) lifts the player for 16 frames. Enemies stand at fixed places;
touching one on the ground costs one health and knocks the player back. Reaching position 500
finishes the level. A noise byte changes every frame whatever is pressed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from scroller_game import (
    AIR,
    GAME,
    HEALTH,
    JUMP,
    LEFT,
    LEVEL,
    LIVES,
    MODE,
    NO_DAMAGE,
    NOISE,
    POS_HI,
    POS_LO,
    RIGHT,
    connected,
    lab_notebook,
)

from ai_goblin_gamer.challenges import (
    Challenge,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    load_counted_runs,
    play_counted_run,
)
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import (
    Frame,
    GameId,
    InvalidValueError,
)
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import (
    AttemptSettings,
    Guard,
    PlayerAI,
    PlayerSettings,
    aims_for,
    attempt,
    moves,
)
from ai_goblin_gamer.player.player import REVISIT_SHARE
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    Condition,
    Goal,
    Notebook,
    PlayRule,
    RuleBook,
    Watched,
)

# --- moves and aims -----------------------------------------------------------------------


def test_moves_are_nothing_each_button_and_each_pair() -> None:
    options = moves([LEFT, RIGHT, JUMP], 4)
    assert [o.name for o in options] == [
        "nothing",
        "hold Left",
        "hold Right",
        "hold Jump",
        "hold Left+Right",
        "hold Left+Jump",
        "hold Right+Jump",
    ]
    assert all(len(o.steps) == 4 for o in options)
    assert options[-1].steps[0] == frozenset({RIGHT, JUMP})
    assert len(moves([LEFT, RIGHT, JUMP], 4, pairs=False)) == 4
    with pytest.raises(InvalidValueError):
        moves(["Left"], 4)  # type: ignore[list-item]


def test_aims_follow_the_challenge_and_the_notebook() -> None:
    game = connected()
    notebook = lab_notebook(game)
    aims = aims_for(NO_DAMAGE, notebook)
    assert aims.guards == ((Watched("RAM 0x0001", "RAM", HEALTH), Guard.NEVER_DOWN),)
    assert aims.progress == Watched("RAM 0x0005", "RAM", LEVEL)
    assert aims.keep == (Watched("RAM 0x0007", "RAM", LIVES),)
    explored = {address for _, address in aims.explore}
    assert {MODE, POS_LO, AIR} <= explored  # the bytes its own control tests saw move
    assert POS_HI in explored  # beside a moved byte: where a wider value carries
    assert NOISE not in explored  # it changes whatever is pressed, and isn't beside one
    assert aims.describe() == (
        "never lets RAM 0x0001 go down",
        "aims to raise RAM 0x0005 (the end of a level)",
        "tries not to lose RAM 0x0007",
        f"explores {len(aims.explore)} memory bytes the buttons move or that are beside them",
    )
    lives = Challenge("no lives lost", Finish.LEVEL, (Rule(RuleKind.NO_LIVES_LOST),))
    aims = aims_for(lives, notebook)
    assert [w.subject for w, _ in aims.guards] == ["RAM 0x0007"]
    assert [w.subject for w in aims.keep] == ["RAM 0x0001"]
    with pytest.raises(InvalidValueError):
        aims_for(NO_DAMAGE, "notebook")  # type: ignore[arg-type]


def test_without_findings_there_is_nothing_to_aim_for_but_the_rules() -> None:
    aims = aims_for(NO_DAMAGE, Notebook(GAME))
    assert aims.guards == ()
    assert aims.progress is None
    assert aims.explore == ()


# --- playing ------------------------------------------------------------------------------


def test_the_player_finishes_the_level_unhurt_and_the_replay_proves_it(tmp_path: Path) -> None:
    game = connected()
    notebook = lab_notebook(game)
    engine = CheatEngine(game)
    switched_on: list[bool] = []
    engine.add_listener(switched_on.append)
    kept_before = set(game.states)  # the lab's own experiments keep their start states
    with GameStore(tmp_path, GAME) as store:
        report = attempt(game, engine, notebook, NO_DAMAGE, store=store)
        stored = load_counted_runs(store)
    assert report.proven is not None, report.lines
    run = report.proven
    assert run.passed
    assert len(report.runs) == 1
    assert report.lines[0].startswith(
        "attempt 1 (looking 2 moves ahead, keeping 3): passed: finish a level at frame "
    )
    assert "replay: " in report.lines[0]
    assert any("Start" in step for step in run.inputs)  # it left the title screen by itself
    assert any("Jump" in step for step in run.inputs)  # and jumped the enemies
    assert switched_on == []  # no cheat was ever on
    assert list(stored.values()) == [replace(run, record=None)]
    assert set(game.states) == kept_before  # nothing imagined during the attempt was kept


def test_a_reliable_rule_adds_its_move_and_an_unreliable_one_does_not() -> None:
    game = connected()
    notebook = lab_notebook(game)
    book = RuleBook(GAME)
    health = Watched("RAM 0x0001", "RAM", HEALTH)
    actions = {"leap": (("Jump", "Right"),) * 3, "walk": (("Right",),) * 3}
    playing = Condition("RAM", MODE, frozenset({1}))
    rule = PlayRule("rule-1", health, Goal.KEEP, "leap", ("walk",), actions, ("x",), (playing,))
    book.add(rule, "test")
    player = PlayerAI(game, notebook, NO_DAMAGE, book=book)
    game.power_on()
    title = FrameRecord(Frame(0), frozenset(), {"RAM": bytes(game.ram)})
    assert player._rule_moves(title) == ()  # the rule's condition doesn't hold yet
    game.ram[MODE] = 1
    record = FrameRecord(Frame(0), frozenset(), {"RAM": bytes(game.ram)})
    (extra,) = player._rule_moves(record)
    assert extra.name == "rule-1: leap"
    assert extra.steps == (frozenset({JUMP, RIGHT}),) * 3
    book.change(replace(rule, reliable=False), "test")
    assert player._rule_moves(record) == ()
    elsewhere = Condition("VRAM", 0, frozenset({1}))
    book.add(
        PlayRule("rule-2", health, Goal.KEEP, "leap", ("walk",), actions, ("x",), (elsewhere,)),
        "test",
    )
    assert player._rule_moves(record) == ()  # its condition is on memory not recorded


def test_with_no_safe_move_the_player_stops() -> None:
    game = connected()
    notebook = lab_notebook(game)
    game.doom = 40  # from frame 40 every future loses health
    player = PlayerAI(game, notebook, NO_DAMAGE, settings=PlayerSettings(depth=1, beam=1))
    run = play_counted_run(game, CheatEngine(game), notebook, NO_DAMAGE, player, max_frames=900)
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.reason.endswith("the finish wasn't reached")
    # It played every frame before the drain (frames 0 to 39), then stopped rather than be hurt.
    assert len(run.inputs) == 40
    assert game.ram[HEALTH] == 3
    assert player.stopped is not None
    assert player.stopped.startswith("no safe move")


def test_attempts_think_harder_after_a_failure(tmp_path: Path) -> None:
    game = connected()
    notebook = lab_notebook(game)
    engine = CheatEngine(game)
    shallow = PlayerSettings(move_frames=4, depth=1, beam=1, pairs=False)
    settings = AttemptSettings(player=shallow, tries=4, max_frames=900)
    with GameStore(tmp_path, GAME) as store:
        report = attempt(game, engine, notebook, NO_DAMAGE, settings=settings, store=store)
        assert len(load_counted_runs(store)) == len(report.runs)
    assert len(report.runs) >= 2
    assert not report.runs[0].passed
    assert report.proven is report.runs[-1]
    assert report.lines[1].startswith("attempt 2 (looking 2 moves ahead, keeping 2)")


def test_a_challenge_that_cant_be_judged_isnt_retried() -> None:
    game = connected()
    notebook = lab_notebook(game)
    lives = Challenge("no continues", Finish.LEVEL, (Rule(RuleKind.NO_CONTINUES),))
    settings = AttemptSettings(tries=3, max_frames=900)
    report = attempt(game, CheatEngine(game), notebook, lives, settings=settings)
    assert len(report.runs) == 1
    assert report.runs[0].verdict.outcome is Outcome.CANT_BE_JUDGED
    assert report.proven is None


# --- invalid input ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"move_frames": 0},
        {"depth": True},
        {"beam": 1.5},
        {"pairs": "yes"},
    ],
)
def test_bad_player_settings_refused(bad: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        PlayerSettings(**bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [{"tries": 0}, {"max_frames": -1}, {"player": "deep"}],
)
def test_bad_attempt_settings_refused(bad: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        AttemptSettings(**bad)  # type: ignore[arg-type]


def test_bad_player_arguments_refused() -> None:
    game = connected()
    notebook = Notebook(GAME)
    with pytest.raises(InvalidValueError):
        PlayerAI(game, notebook, NO_DAMAGE, settings="deep")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        PlayerAI(game, notebook, NO_DAMAGE, book=RuleBook(GameId("TEST", "crc32", "99999999")))
    with pytest.raises(InvalidValueError):
        attempt(game, CheatEngine(game), notebook, NO_DAMAGE, settings="x")  # type: ignore[arg-type]


def test_player_settings_get_deeper() -> None:
    assert PlayerSettings(depth=2, beam=3).deeper() == PlayerSettings(depth=3, beam=4)


# --- watching an attempt (T-605a) -----------------------------------------------------------


class StopWatchingError(Exception):
    pass


def test_watching_sees_every_real_frame_and_each_line_as_it_is_made() -> None:
    game = connected()
    notebook = lab_notebook(game)
    shallow = PlayerSettings(move_frames=4, depth=1, beam=1, pairs=False)
    settings = AttemptSettings(player=shallow, tries=4, max_frames=900)
    seen: list[int] = []
    said: list[tuple[str, int]] = []
    report = attempt(
        game,
        CheatEngine(game),
        notebook,
        NO_DAMAGE,
        settings=settings,
        watch=lambda record: seen.append(record.frame.number),
        say=lambda line: said.append((line, len(seen))),
    )
    assert [line for line, _ in said] == list(report.lines)
    # Each line came as soon as its attempt was done: after its run (and replay), not later.
    expected = 0
    for run, (_, frames_seen) in zip(report.runs, said, strict=True):
        assert run.record is not None
        recorded = [r.frame.number for r in run.record.recording.records[1:]]
        assert seen[expected : expected + len(recorded)] == recorded  # the run, frame by frame
        expected += len(recorded)
        if run.passed:
            replayed = seen[expected : expected + len(run.inputs)]
            assert replayed == recorded  # the replay: the same frames again
            expected += len(run.inputs)
        assert frames_seen == expected
    assert len(seen) == expected  # nothing imagined while thinking ahead was shown


def test_watching_changes_nothing() -> None:
    first = connected()
    plain = attempt(first, CheatEngine(first), lab_notebook(first), NO_DAMAGE)
    game = connected()
    watched = attempt(
        game, CheatEngine(game), lab_notebook(game), NO_DAMAGE, watch=lambda _: None, say=len
    )
    assert [r.verdict for r in watched.runs] == [r.verdict for r in plain.runs]
    assert [r.inputs for r in watched.runs] == [r.inputs for r in plain.runs]
    assert [r.proof for r in watched.runs] == [r.proof for r in plain.runs]


def test_a_watcher_that_raises_stops_the_attempt(tmp_path: Path) -> None:
    game = connected()
    notebook = lab_notebook(game)
    count = 0

    def stop_soon(record: FrameRecord) -> None:
        nonlocal count
        count += 1
        if count == 30:
            raise StopWatchingError

    said: list[str] = []
    with GameStore(tmp_path, GAME) as store, pytest.raises(StopWatchingError):
        attempt(
            game,
            CheatEngine(game),
            notebook,
            NO_DAMAGE,
            store=store,
            watch=stop_soon,
            say=said.append,
        )
    with GameStore(tmp_path, GAME) as store:
        assert load_counted_runs(store) == {}  # the unfinished run isn't kept
    assert said == []
    assert len(game.write_log) == 0
    assert game.held == frozenset()  # no button left held


@pytest.mark.parametrize("bad", [{"watch": "frames"}, {"say": 3}])
def test_a_watcher_that_isnt_a_function_is_refused(bad: dict[str, object]) -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        attempt(game, CheatEngine(game), lab_notebook(game), NO_DAMAGE, **bad)  # type: ignore[arg-type]


# --- T-713: novelty is the same whatever the hash seed -----------------------------------------

ROOT = Path(__file__).resolve().parents[3]
PATHS = ("practice", "tests/contract", "tests/bizhawk", "tests/helpers", "packaging")  # as pytest
HASH_SEEDS = ("0", "1", "2", "3")

# Run in a fresh Python: a player that explores 256 bytes has seen 13 moments, the k-th of them
# k times; a future through all 13 reaches their 3,328 situations, each seen before. Its novelty
# (what each seen situation adds, 1 / (1 + times seen), summed over them, averaged and weighted;
# nothing new), exactly, as the hex of the float. Before T-713, on Python 3.11, it differed in
# its last bits from one hash seed to another (0x1.62b529884d529p-4 with PYTHONHASHSEED=0,
# ...d534p-4 with 1).
NOVELTY = """
import json
from dataclasses import replace

from scroller_game import NO_DAMAGE, connected, lab_notebook

from ai_goblin_gamer.core import Frame
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import PlayerAI, PlayerSettings, aims_for

SIZE = 256
game = connected()
notebook = lab_notebook(game)
aims = replace(
    aims_for(NO_DAMAGE, notebook),
    guards=(),
    keep=(),
    progress=None,
    stages=(),
    explore=tuple(("RAM", a) for a in range(SIZE)),
)
player = PlayerAI(game, notebook, NO_DAMAGE, settings=PlayerSettings(revisits=True), aims=aims)


def moment(k):
    ram = bytes((a * 7 + k) % 256 for a in range(SIZE))
    return FrameRecord(Frame(k), frozenset(), {"RAM": ram})


for k in range(1, 14):
    for _ in range(k):
        player._see(moment(k))
future = [moment(0), *(moment(k) for k in range(1, 14))]
print(json.dumps({"novelty": player._novelty(future).hex(), "seen": len(player.seen)}))
"""


def novelty_with_hash_seed(seed: str) -> dict[str, object]:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = seed
    env["PYTHONPATH"] = os.pathsep.join(
        [*(str(ROOT / p) for p in PATHS), *filter(None, [env.get("PYTHONPATH")])]
    )
    done = subprocess.run(
        [sys.executable, "-c", NOVELTY],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stderr
    said: dict[str, object] = json.loads(done.stdout.strip().splitlines()[-1])
    return said


def test_t713_novelty_is_the_same_under_every_hash_seed() -> None:
    """T-713 T2 (AC 2): the same situations seen and reached, built into a set whose order
    follows the hash seed (PYTHONHASHSEED 0, 1, 2 and 3): the same novelty, to the last bit."""
    said = [novelty_with_hash_seed(seed) for seed in HASH_SEEDS]
    assert said[0]["seen"] == 13 * 256
    assert 0 < float.fromhex(str(said[0]["novelty"])) < REVISIT_SHARE  # nothing new
    for seed, other in zip(HASH_SEEDS[1:], said[1:], strict=True):
        assert other == said[0], f"PYTHONHASHSEED={seed}"
