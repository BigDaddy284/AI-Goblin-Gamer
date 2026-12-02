"""Thinking ahead, against a scripted game defined here.

The game: a hazard every 20 frames (when the timer reaches 10, 30, 50...) takes one health
unless Down is held. Holding Right runs forward, but not while ducking. Reaching position 40
finishes the level (the level value goes up and the position starts again).
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterable, Sequence

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import (
    Challenge,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    play_counted_run,
    prove_counted_run,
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
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder
from ai_goblin_gamer.player import (
    Aim,
    Guard,
    Option,
    Plan,
    Scorer,
    WroteWhileThinkingError,
    imagining,
    think_ahead,
    watching_thoughts,
)
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Goal,
    Notebook,
    Role,
    Watched,
)

GAME = GameId("TEST", "crc32", "00000510")
HEALTH, POS, TIMER, LEVEL = range(4)
DOWN, RIGHT = Button("Down"), Button("Right")


class Scripted(EmulatorAdapter):
    def __init__(self, capabilities: frozenset[Capability] = frozenset(Capability)) -> None:
        super().__init__()
        self.supported = capabilities
        self.ram = bytearray(8)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self._reset()

    def _reset(self) -> None:
        self.ram[:] = bytes(8)
        self.ram[HEALTH], self.ram[LEVEL] = 5, 1
        self.frame = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(self.supported, (MemoryRegion("RAM", 8, writable=True),), (DOWN, RIGHT))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            ram[TIMER] = (ram[TIMER] + 1) % 240
            if RIGHT in self.held and DOWN not in self.held:
                ram[POS] += 1
                if ram[POS] >= 40:
                    ram[POS], ram[LEVEL] = 0, ram[LEVEL] + 1
            if ram[TIMER] % 20 == 10 and DOWN not in self.held:
                ram[HEALTH] = max(ram[HEALTH] - 1, 0)
            self.frame += 1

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
        self._reset()


HEALTH_VALUE = Watched("RAM 0x0000", "RAM", HEALTH)
POS_VALUE = Watched("RAM 0x0001", "RAM", POS)
LEVEL_VALUE = Watched("RAM 0x0003", "RAM", LEVEL)
RUN, DUCK = Option.hold("run", [RIGHT], 5), Option.hold("duck", [DOWN], 5)
SCORER = Scorer(
    aims=(Aim(POS_VALUE, Goal.RAISE), Aim(LEVEL_VALUE, Goal.RAISE, 100.0)),
    guards=((HEALTH_VALUE, Guard.NEVER_DOWN),),
)


def connected(capabilities: frozenset[Capability] = frozenset(Capability)) -> Scripted:
    game = Scripted(capabilities)
    game.connect()
    game.power_on()
    return game


def snapshot(game: Scripted) -> tuple[Frame, bytes, int, frozenset[Button]]:
    return game.current_frame(), bytes(game.ram), len(game.states), game.held


# --- choosing -----------------------------------------------------------------------------


def test_it_ducks_only_when_the_hazard_is_coming() -> None:
    game = connected()
    plan = think_ahead(game, [RUN, DUCK], SCORER)
    assert plan.choice == RUN  # the hazard at frame 10 is two moves away
    assert plan.line[0] == "run"
    game.set_buttons([RIGHT])
    game.advance_frames(5)
    plan = think_ahead(game, [RUN, DUCK], SCORER)
    assert plan.choice == DUCK  # running now would be hit at frame 10
    assert plan.line == ("duck", "run")
    assert plan.score == 5.0
    assert plan.reason == "imagined 4 futures; the best went duck then run"


def test_the_game_is_put_back_and_no_state_is_left_behind() -> None:
    game = connected()
    game.set_buttons([RIGHT])
    game.advance_frames(3)
    before = snapshot(game)
    history = game.history
    think_ahead(game, [RUN, DUCK, Option.hold("wait", [], 5)], SCORER, depth=3, beam=2)
    assert snapshot(game)[:3] == before[:3]
    assert game.history == history
    assert game.write_log.is_clean


def test_futures_follow_the_beam() -> None:
    game = connected()
    wait = Option.hold("wait", [], 5)
    assert think_ahead(game, [RUN, DUCK, wait], SCORER, depth=1).futures == 3
    assert think_ahead(game, [RUN, DUCK, wait], SCORER, depth=2, beam=2).futures == 3 + 2 * 3
    assert think_ahead(game, [RUN, DUCK, wait], SCORER, depth=3, beam=2).futures == 3 + 6 + 6
    assert think_ahead(game, [RUN, DUCK, wait], SCORER, depth=3, beam=1).futures == 3 + 3 + 3


def test_ties_go_to_the_earlier_option() -> None:
    game = connected()
    one, two = Option.hold("wait", [], 3), Option.hold("also wait", [], 3)
    keep = Scorer(guards=((HEALTH_VALUE, Guard.NEVER_DOWN),))
    assert think_ahead(game, [one, two], keep).choice == one
    assert think_ahead(game, [two, one], keep).choice == two


def test_when_every_future_breaks_something_there_is_no_choice() -> None:
    game = connected()
    game.set_buttons([])
    game.advance_frames(8)
    plan = think_ahead(game, [RUN, Option.hold("wait", [], 5)], SCORER)
    assert plan.choice is None
    assert plan.score is None
    assert plan.line == ()
    assert plan.futures == 2
    assert plan.reason == "every imagined future broke something"


def test_a_failing_evaluation_still_puts_the_game_back() -> None:
    game = connected()
    before = snapshot(game)

    def broken(records: Sequence[FrameRecord]) -> float | None:
        if len(records) > 6:
            raise RuntimeError("bad evaluation")
        return 1.0

    with pytest.raises(RuntimeError):
        think_ahead(game, [RUN, DUCK], broken)
    assert snapshot(game)[:3] == before[:3]


def test_a_write_while_thinking_is_an_error() -> None:
    game = connected()
    game.add_frame_hook(lambda: game._do_write_memory("RAM", POS, b"\x00"))  # not logged
    plan = think_ahead(game, [RUN, DUCK], SCORER)  # an unlogged change isn't a write
    assert plan.choice is not None
    game.add_frame_hook(lambda: write(game))
    before = snapshot(game)
    with pytest.raises(WroteWhileThinkingError, match="memory write"):
        think_ahead(game, [RUN, DUCK], SCORER)
    assert snapshot(game)[:3] == before[:3]


def write(game: Scripted) -> None:
    game.write_memory("RAM", HEALTH, b"\x05", source="hook")


# --- the tree of futures (T-615a) -----------------------------------------------------------


def played_by_hand(
    game: Scripted, line: tuple[str, ...], options: Sequence[Option]
) -> float | None:
    """The scorer's verdict on a line of options, played from where the game is now."""
    by_name = {o.name: o for o in options}
    here = game.save_state()
    try:
        records = [Recorder(game, ["RAM"], screen=False).start()]
        for name in line:
            recorder = Recorder(game, ["RAM"], screen=False)
            recorder.start()
            records += [recorder.step(held) for held in by_name[name].steps]
        return SCORER(records)
    finally:
        game.load_state(here)
        game.release_state(here)


def test_the_plan_keeps_every_future_it_tried() -> None:
    game = connected()
    game.set_buttons([RIGHT])
    game.advance_frames(5)
    wait = Option.hold("wait", [], 5)
    options = [RUN, DUCK, wait]
    plan = think_ahead(game, options, SCORER, depth=2, beam=2)
    first, second = plan.tried[:3], plan.tried[3:]
    assert [f.line for f in first] == [("run",), ("duck",), ("wait",)]
    assert all(len(f.line) == 2 for f in second)
    kept_first = [f.line[0] for f in first if f.kept]
    assert len(plan.tried) == plan.futures == 3 + 3 * len(kept_first)
    assert [f.line[0] for f in second] == [n for n in kept_first for _ in options]  # in order
    assert [f.line[1] for f in second] == ["run", "duck", "wait"] * len(kept_first)
    for future in plan.tried:  # each score is the scorer's own verdict on that line
        assert future.score == played_by_hand(game, future.line, options)
    assert any(f.score is None for f in plan.tried)  # running into the hazard broke a rule
    assert not any(f.kept for f in plan.tried if f.score is None)
    for level in (first, second):
        assert sum(f.kept for f in level) <= 2  # the beam
        scored = sorted((f for f in level if f.score is not None), key=lambda f: -(f.score or 0))
        assert {f.line for f in level if f.kept} == {f.line for f in scored[:2]}
    assert any(f.line == plan.line and f.kept for f in plan.tried)  # the chosen line was kept


def test_the_tree_when_nothing_survives_and_one_level_deep() -> None:
    game = connected()
    game.set_buttons([])
    game.advance_frames(8)
    told: list[Plan] = []
    with watching_thoughts(told.append):
        broke = think_ahead(game, [RUN, Option.hold("wait", [], 5)], SCORER)
    assert told == [broke]  # a thought with no safe move is told too
    assert [(f.line, f.score, f.kept) for f in broke.tried] == [
        (("run",), None, False),
        (("wait",), None, False),
    ]
    game = connected()
    one = think_ahead(game, [RUN, DUCK], SCORER, depth=1, beam=1)
    assert [f.line for f in one.tried] == [("run",), ("duck",)]
    assert [f.kept for f in one.tried] == [True, False]  # only the best one, the beam of 1
    wide = think_ahead(connected(), [RUN, DUCK, Option.hold("wait", [], 5)], SCORER, beam=2)
    assert [f.kept for f in wide.tried[:3]] == [True, True, False]  # a tie: the earlier kept
    assert [f.score for f in wide.tried[:3]] == [5.0, 0.0, 0.0]
    assert sum(f.kept for f in wide.tried[3:]) == 2


def test_watching_thoughts_tells_each_plan_once_the_game_is_back() -> None:
    game = connected()
    heard: list[tuple[Plan, tuple[Frame, bytes, int]]] = []

    def listen(plan: Plan) -> None:
        heard.append((plan, snapshot(game)[:3]))

    before = snapshot(game)[:3]
    with watching_thoughts(listen):
        plan = think_ahead(game, [RUN, DUCK], SCORER)
    assert heard == [(plan, before)]  # told the plan made, with the game put back first
    think_ahead(game, [RUN, DUCK], SCORER)
    assert len(heard) == 1  # closed: nobody is told
    elsewhere: list[Plan] = []
    with watching_thoughts(listen):
        thread = threading.Thread(target=lambda: elsewhere.append(think_ahead(game, [RUN], SCORER)))
        thread.start()
        thread.join()
    assert len(elsewhere) == 1
    assert len(heard) == 1  # a plan made on another thread isn't told here


def test_watchers_nest_and_a_listener_error_reaches_the_caller() -> None:
    game = connected()
    outer: list[Plan] = []
    inner: list[Plan] = []
    with watching_thoughts(outer.append):
        think_ahead(game, [RUN], SCORER)
        with watching_thoughts(inner.append):
            think_ahead(game, [RUN], SCORER)
        think_ahead(game, [RUN], SCORER)
    assert (len(outer), len(inner)) == (2, 1)

    def broken(_plan: Plan) -> None:
        raise RuntimeError("the window fell over")

    before = snapshot(game)
    with watching_thoughts(broken), pytest.raises(RuntimeError, match="fell over"):
        think_ahead(game, [RUN, DUCK], SCORER)
    assert snapshot(game)[:3] == before[:3]  # the game was put back before it was told
    with pytest.raises(InvalidValueError), watching_thoughts("print"):  # type: ignore[arg-type]
        pass


def test_watching_changes_nothing_in_a_counted_run() -> None:
    def run_it(listen: bool) -> tuple[tuple[tuple[str, ...], ...], int]:
        game = connected()
        engine = CheatEngine(game)
        challenge = Challenge("finish unhurt", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))
        thinker = Thinker(game)
        heard: list[Plan] = []
        with watching_thoughts(heard.append) if listen else contextlib.nullcontext():
            run = play_counted_run(game, engine, lab_notebook(), challenge, thinker, max_frames=200)
        assert run.passed
        if listen:
            assert len(heard) == thinker.thoughts  # every thought told
        return run.inputs, thinker.thoughts

    assert run_it(True) == run_it(False)


# --- imagined frames and real ones (T-616a) ------------------------------------------------


def test_every_imagined_frame_is_told_apart_from_the_real_run() -> None:
    game = connected()
    frames: list[tuple[bool, int]] = []
    game.watch_frames(lambda _frame, count: frames.append((imagining(), count)))
    futures: list[int] = []
    challenge = Challenge("finish unhurt", Finish.LEVEL, (Rule(RuleKind.NO_DAMAGE),))
    thinker = Thinker(game)
    with watching_thoughts(lambda plan: futures.append(plan.futures)):
        assert not imagining()
        run = play_counted_run(
            game, CheatEngine(game), lab_notebook(), challenge, thinker, max_frames=200
        )
    game.watch_frames(None)
    assert run.passed
    imagined = sum(count for flag, count in frames if flag)
    real = sum(count for flag, count in frames if not flag)
    assert imagined == 5 * sum(futures)  # every option is five frames
    assert real == len(run.inputs)  # and every frame of the run itself is real
    assert not imagining()


def test_imagining_inside_the_search_only_and_on_its_own_thread() -> None:
    game = connected()
    inside: list[bool] = []
    elsewhere: list[bool] = []

    def evaluate(records: Sequence[FrameRecord]) -> float | None:
        inside.append(imagining())
        if not elsewhere:
            thread = threading.Thread(target=lambda: elsewhere.append(imagining()))
            thread.start()
            thread.join()
        return SCORER(records)

    think_ahead(game, [RUN, DUCK], evaluate)
    assert inside
    assert all(inside)
    assert elsewhere == [False]  # another thread isn't imagining
    assert not imagining()

    def broken(_records: Sequence[FrameRecord]) -> float | None:
        raise RuntimeError("bad evaluation")

    with pytest.raises(RuntimeError):
        think_ahead(game, [RUN], broken)
    assert not imagining()  # an error ends it too

    def nested(records: Sequence[FrameRecord]) -> float | None:
        think_ahead(game, [RUN], SCORER)  # thinking inside thinking
        inside.append(imagining())
        return SCORER(records)

    inside.clear()
    think_ahead(game, [RUN], nested)
    assert inside
    assert all(inside)  # still imagining once the inner one ends
    assert not imagining()


# --- in a counted run ---------------------------------------------------------------------


def finding(subject: str, claim: str, level: Confidence, details: dict[str, object]) -> Finding:
    evidence = [
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(1),), details=details),
        Evidence(EvidenceKind.RECORDING, "seen again", frames=(Frame(2),), details=details),
    ]
    if level is Confidence.CONFIRMED:
        evidence.append(
            Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details)
        )
    return Finding(subject, claim, level, tuple(evidence))


def lab_notebook() -> Notebook:
    book = Notebook(GAME)
    place = {"region": "RAM", "size": 1, "order": None}
    level = {**place, "address": LEVEL, "value_subject": "RAM 0x0003", "after": 2}
    book.record(finding(END_OF_LEVEL, "a level ends", Confidence.HIGH, level))
    health = {**place, "address": HEALTH, "named": "RAM 0x0000", "role": Role.HEALTH.value}
    book.record(finding(Role.HEALTH.subject, "RAM 0x0000 is health", Confidence.CONFIRMED, health))
    return book


class Thinker:
    """Thinks ahead before every move, then plays the chosen move's frames."""

    def __init__(self, game: Scripted) -> None:
        self.game = game
        self.queue: list[frozenset[Button]] = []
        self.thoughts = 0

    def __call__(self, record: FrameRecord) -> Iterable[Button] | None:
        if not self.queue:
            plan = think_ahead(self.game, [RUN, DUCK], SCORER)
            self.thoughts += 1
            if plan.choice is None:
                return None
            self.queue = list(plan.choice.steps)
        return self.queue.pop(0)


def test_a_counted_run_that_thinks_ahead_passes_and_its_replay_proves_it() -> None:
    game = connected()
    engine = CheatEngine(game)
    notebook = lab_notebook()
    challenge = Challenge(
        "finish the level unhurt, no rewinds",
        Finish.LEVEL,
        (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.NO_REWINDS)),
    )
    thinker = Thinker(game)
    run = play_counted_run(game, engine, notebook, challenge, thinker, max_frames=200)
    assert run.passed, run.verdict
    assert run.record is not None
    assert run.record.rewinds == ()
    assert thinker.thoughts >= 10
    assert ("Down",) in run.inputs
    assert ("Right",) in run.inputs
    assert len(game.states) == 0  # nothing imagined was kept
    proven = prove_counted_run(game, engine, notebook, run)
    assert proven.proven
    assert len(game.states) == 0


def test_a_challenge_can_turn_thinking_ahead_off() -> None:
    game = connected()
    engine = CheatEngine(game)
    notebook = lab_notebook()
    challenge = Challenge(
        "finish the level unhurt, no thinking ahead",
        Finish.LEVEL,
        (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.NO_THINKING_AHEAD)),
    )
    run = play_counted_run(game, engine, notebook, challenge, Thinker(game), max_frames=200)
    assert run.verdict.outcome is Outcome.FAILED
    assert run.verdict.rule == "no thinking ahead"
    assert run.verdict.frame == Frame(0)  # the first decision
    assert run.looked_ahead[:3] == (Frame(0), Frame(5), Frame(10))  # every new move
    assert run.record is not None
    assert run.record.rewinds == ()  # it always came back, so it's not a rewind
    replayed = prove_counted_run(game, engine, notebook, run)
    assert replayed.proof is not None
    assert replayed.proof.holds  # the replay reaches the same failure
    assert not replayed.proven


# --- the scorer ---------------------------------------------------------------------------


def record(**values: int) -> FrameRecord:
    ram = bytearray(8)
    for name, value in values.items():
        ram[{"health": HEALTH, "pos": POS, "level": LEVEL}[name]] = value
    return FrameRecord(Frame(0), frozenset(), {"RAM": bytes(ram)})


def test_scorer_aims_and_guards() -> None:
    path = [record(health=5, pos=1), record(health=5, pos=4), record(health=5, pos=3)]
    assert Scorer(aims=(Aim(POS_VALUE, Goal.RAISE, 2.0),))(path) == 4.0
    assert Scorer(aims=(Aim(POS_VALUE, Goal.LOWER),))(path) == -2.0
    assert Scorer(aims=(Aim(POS_VALUE, Goal.KEEP),))(path) == -1.0
    assert Scorer(guards=((POS_VALUE, Guard.NEVER_DOWN),))(path) is None
    assert Scorer(guards=((HEALTH_VALUE, Guard.NEVER_CHANGES),))(path) == 0.0
    assert Scorer(guards=((POS_VALUE, Guard.NEVER_CHANGES),))(path) is None
    big = Watched("two bytes", "RAM", HEALTH, 2, "big")
    assert Scorer(aims=(Aim(big, Goal.RAISE),))(path) == 2.0  # 0x0501 -> 0x0503
    with pytest.raises(InvalidValueError, match="isn't in the recorded memory"):
        Scorer(aims=(Aim(Watched("far", "RAM", 7, 2), Goal.RAISE),))(path)
    with pytest.raises(InvalidValueError, match="isn't in the recorded memory"):
        Scorer(aims=(Aim(Watched("other", "VRAM", 0), Goal.RAISE),))(path)


def test_bad_scorers_refused() -> None:
    with pytest.raises(InvalidValueError):
        Scorer()
    with pytest.raises(InvalidValueError):
        Scorer(aims=("pos",))  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        Scorer(guards=((POS_VALUE, "never down"),))  # type: ignore[arg-type]


# --- invalid input ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda: Option("", (frozenset(),)),
        lambda: Option("x", ()),
        lambda: Option("x", ((DOWN,),)),  # type: ignore[arg-type]
        lambda: Option("x", [frozenset()]),  # type: ignore[arg-type]
        lambda: Option.hold("x", [DOWN], 0),
        lambda: Option.hold("x", [DOWN], True),
    ],
)
def test_bad_options_refused(build: object) -> None:
    with pytest.raises(InvalidValueError):
        build()  # type: ignore[operator]


@pytest.mark.parametrize(
    "change",
    [
        {"options": []},
        {"options": [RUN, RUN]},
        {"options": ["run"]},
        {"depth": 0},
        {"beam": 0},
        {"beam": True},
        {"evaluate": "best"},
    ],
)
def test_bad_thinking_refused(change: dict[str, object]) -> None:
    game = connected()
    arguments: dict[str, object] = {
        "adapter": game,
        "options": [RUN, DUCK],
        "evaluate": SCORER,
        **change,
    }
    with pytest.raises(InvalidValueError):
        think_ahead(**arguments)  # type: ignore[arg-type]
    assert len(game.states) == 0


def test_thinking_needs_save_states() -> None:
    game = connected(frozenset(Capability) - {Capability.SAVE_STATES})
    with pytest.raises(CapabilityError):
        think_ahead(game, [RUN], SCORER)
