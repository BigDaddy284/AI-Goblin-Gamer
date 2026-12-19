"""The first working demonstration (DESIGN.md §10, T-512e).

Every step of §10 in order, on whatever game the adapter is connected to, with a plain-words
line for each. A step that can't be done says why, and the steps that needed it say they were
skipped and why; nothing is claimed that wasn't shown. Inside a step, a one-line text says what
the lab is doing right now, just before it starts (T-702).
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.challenges import (
    Challenge,
    CountedRun,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    lives_place,
    play_counted_run,
    prove_counted_run,
)
from ai_goblin_gamer.challenges.runs import Player
from ai_goblin_gamer.cheats import (
    Cheat,
    CheatEngine,
    CheatsOnError,
    CheatStatus,
    check_limits,
    find_running_out_costs,
)
from ai_goblin_gamer.core import Button, Capability, Frame, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.views import find_views
from ai_goblin_gamer.player.clean_run import CLEAN_STEP, CleanLine, find_clean_line
from ai_goblin_gamer.player.exploring import explore_inputs
from ai_goblin_gamer.player.learning import Practice, practice_claim, practise
from ai_goblin_gamer.player.network import Network
from ai_goblin_gamer.player.player import AttemptSettings, attempt, learned_together, moves
from ai_goblin_gamer.player.reaching import (
    PROGRESS,
    ReachOutcome,
    reach_further,
    recheck_further,
)
from ai_goblin_gamer.player.showing import replay_with_cheat
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    FIND_ROUNDS,
    GAME_SCORE,
    HAND_LOOKS,
    SETBACK,
    Confidence,
    ControlEffect,
    Evidence,
    EvidenceKind,
    Finding,
    LevelPlay,
    MappingSettings,
    Notebook,
    Role,
    changes_by_region,
    find_away_buttons,
    find_setback,
    find_stop_buttons,
    hand_over,
    learn_controls,
    learn_together,
    map_game,
    measure_escapes,
    play_sign,
    rejudge_end_of_level,
    setback_place,
    stop_buttons,
    usable_sign,
    views_finding,
)
from ai_goblin_gamer.understanding.level_end import LEVEL_FRAMES, check_level_frames
from ai_goblin_gamer.understanding.places import first_details
from ai_goblin_gamer.understanding.starting import NEAR_STEP, Opposed

LOG = logging.getLogger(__name__)

CHALLENGE = Challenge(
    "finish the first level without losing a life, no cheats",
    Finish.LEVEL,
    (Rule(RuleKind.NO_LIVES_LOST), Rule(RuleKind.NO_CHEATS)),
)
# T-755b: with ``DemoSettings.far`` the run needs no level's end: it gets as far as it can.
CHALLENGE_FAR = Challenge(
    "get as far as you can without losing a life, no cheats",
    Finish.FAR,
    (Rule(RuleKind.NO_LIVES_LOST), Rule(RuleKind.NO_CHEATS)),
)
FAR_FRAMES = 600_000  # step 5's look-ahead budget with ``far`` (T-755b)


class StepOutcome(Enum):
    DONE = "done"
    NOT_DONE = "not done"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class DemoStep:
    number: int
    title: str
    outcome: StepOutcome
    lines: tuple[str, ...]

    def text(self) -> str:
        head = f"{self.number}. {self.title}: {self.outcome.value}"
        return "\n".join([head, *(f"   {line}" for line in self.lines)])


@dataclass(frozen=True, slots=True)
class DemoSettings:
    explore_frames: int = 900  # each of the two steered mapping plays
    limit_frames: int = 120
    reach_frames: int = 4500  # each stretch with infinite lives, then again without cheats
    attempt_frames: int = 3000  # the most frames one counted attempt may play
    tries: int = 3
    practise_frames: int = 72_000  # the network's practice without cheats before scouting
    reach_most: int = 54_000  # the most frames played with infinite lives (T-733)
    setback_rounds: tuple[int, ...] = FIND_ROUNDS  # the setback finder's long plays (T-748d5)
    level_frames: int = LEVEL_FRAMES  # step 3's unbroken play with the cheat on (T-753b)
    # T-755b: no level's end needed. Step 3 makes and tests the cheat and plays nothing more;
    # step 5 looks ahead for the longest line with no setback in ``far_frames`` frames and plays
    # it as the counted run of CHALLENGE_FAR. With ``far`` False every step is as before.
    far: bool = True
    far_frames: int = FAR_FRAMES

    def __post_init__(self) -> None:
        for name in (
            "explore_frames",
            "limit_frames",
            "reach_frames",
            "attempt_frames",
            "tries",
            "practise_frames",
            "reach_most",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise InvalidValueError(f"{name} must be a whole number of at least 1")
        check_level_frames(self.level_frames, "level_frames")
        if not isinstance(self.far, bool):
            raise InvalidValueError(f"far must be True or False, got {self.far!r}")
        far = self.far_frames
        if isinstance(far, bool) or not isinstance(far, int) or far < CLEAN_STEP:
            raise InvalidValueError(f"far_frames must be a whole number of at least {CLEAN_STEP}")
        if self.reach_most < self.reach_frames:
            raise InvalidValueError("reach_most must be at least reach_frames")
        rounds = self.setback_rounds
        if (
            not isinstance(rounds, tuple)
            or not rounds
            or not all(not isinstance(f, bool) and isinstance(f, int) and f >= 1 for f in rounds)
        ):
            raise InvalidValueError(
                "setback_rounds must be one or more whole numbers of at least 1"
            )


@dataclass(frozen=True, slots=True)
class Demonstration:
    steps: tuple[DemoStep, ...]
    notebook: Notebook | None = None
    run: CountedRun | None = None  # the counted run, if one was played
    cheated: CountedRun | None = None  # the same inputs with a cheat on
    cheat: Cheat | None = None  # the cheat it made and tested, if it got that far
    start: StateHandle | None = None  # the starting point it saved (T-751e), None if none

    @property
    def complete(self) -> bool:
        """Every step of DESIGN.md §10 was done."""
        return len(self.steps) == len(TITLES) and all(
            s.outcome is StepOutcome.DONE for s in self.steps
        )

    def report(self) -> str:
        return "\n".join(s.text() for s in self.steps)


TITLES = (
    "Connect to the emulator",
    "Map lives, health, position and progress",
    "Make an infinite-lives cheat, test it, and reach somewhere new with it",
    "Turn all cheats off and verify they are off",
    f'Run the challenge "{CHALLENGE.name}" from a clean start',
    "Show the verdict, and the same challenge failing with a cheat on",
    "Replay the passing run from the clean start and get the same verdict",
)
# T-755b: the titles with ``far``; steps 3 and 5 differ, the others are TITLES'.
FAR_TITLES = (
    *TITLES[:2],
    "Make an infinite-lives cheat and test it",
    TITLES[3],
    f'Run the challenge "{CHALLENGE_FAR.name}" from a clean start',
    *TITLES[5:],
)


def run_plan(settings: DemoSettings | None = None) -> tuple[tuple[str, ...], Challenge]:
    """The seven steps' titles and the challenge step 5 plays with ``settings`` (the defaults
    when None): FAR_TITLES and CHALLENGE_FAR with ``far``, else TITLES and CHALLENGE. The one
    place the runner and the Lab tab read them from (T-755b, plan change 3)."""
    plan = DemoSettings() if settings is None else settings
    if not isinstance(plan, DemoSettings):
        raise InvalidValueError(f"expected DemoSettings or None, got {plan!r}")
    return (FAR_TITLES, CHALLENGE_FAR) if plan.far else (TITLES, CHALLENGE)


def titles(settings: DemoSettings | None = None) -> tuple[str, ...]:
    """The seven steps' titles with ``settings`` (``run_plan``'s)."""
    return run_plan(settings)[0]


def _doing(step: int, what: str) -> str:
    return f"step {step} of {len(TITLES)}: {what}"


# What the lab is doing right now, each said just before the work it names starts (T-702).
NOW_CONNECTING = _doing(1, "connecting to the emulator")
NOW_HAND_OVER = _doing(2, "checking it can steer the game where it was handed over")
NOW_VIEWS = _doing(2, "finding memory areas that show others")
NOW_CONTROLS = _doing(2, "learning what each button does")
NOW_AWAY = _doing(2, "finding the buttons that take control away")
NOW_TOGETHER = _doing(2, "learning what buttons do together")
NOW_SETBACK = _doing(2, "finding what goes down at a setback")
NOW_NAMING = _doing(2, "naming lives, health, position and progress")
NOW_LIMITS = _doing(2, "testing limits with cheats")
NOW_RUNNING_OUT = _doing(2, "measuring what running out costs")
NOW_ESCAPES = _doing(2, "measuring what gets out of a hit")
NOW_PRACTISING = _doing(3, "practising with the network")
NOW_SCOUTING = _doing(3, "scouting further with a cheat")
NOW_RECHECKING = _doing(3, "checking again without cheats")
NOW_UNBROKEN = _doing(3, "one unbroken play with the cheat on")  # T-753b
NOW_CHEATS_OFF = _doing(4, "turning every cheat off and checking")
NOW_CLEAN_LINE = _doing(5, "looking ahead with save states for a line of play with no setback")
NOW_CHALLENGE = _doing(5, "playing the challenge")
NOW_CHEATED_REPLAY = _doing(6, "replaying the run with the cheat on")
NOW_PROOF = _doing(7, "replaying the run to prove it")
EXPLORE_PLAYS = 2  # the steered mapping plays of step 2
EXPLORE_TOLD_EVERY = 30  # an exploring play says how far along it is every this many frames
VIEW_MOMENTS = 8  # the moments find_views reads every memory area at (T-704)
VIEW_FRAMES = 10  # the frames between them
ALL_VIEWS = "memory areas that show others: every memory area would be left out, so none is"


def now_naming(stage: str) -> str:
    """The text for a stage of naming lives, health, position and progress (T-711)."""
    return f"{NOW_NAMING}: {stage}"


def now_exploring(play: int, done: int | None = None, frames: int | None = None) -> str:
    """The text for an exploring play: as it starts, or ``done`` of its ``frames`` in."""
    text = _doing(2, f"playing to explore, play {play} of {EXPLORE_PLAYS}")
    return text if done is None else f"{text}, frame {done} of {frames}"


def _role_line(notebook: Notebook, subject: str, label: str) -> str:
    finding = notebook.get(subject)
    if finding is None:
        return f"{label}: not looked for"
    where = " (seen only with cheats on)" if finding.found_with_cheats else ""
    return (
        f"{label}: {finding.claim} [{finding.confidence.value}, {len(finding.evidence)} "
        f"piece{'s' * (len(finding.evidence) != 1)} of evidence]{where}"
    )


# The deliberate choices the demonstration says as it makes them (show mode's decision cards).
LEARN_WITH_CHEATS = (
    "test values with cheats on, only to learn what happens at their limits; "
    "nothing found this way counts toward a run"
)
SCOUT_WITH_CHEATS = (
    "cheat on purpose, only to scout: keep lives from running out to see further; "
    "nothing played with it counts"
)
CHEATS_OFF = "turn every cheat off and check they are off before any counted run"
PLAY_CLEAN = "play the challenge from the clean start saved when play began, every input its own"
SHOW_REFUSAL = "replay the same inputs with the cheat on, to show the referee refuses a cheated run"


class _Run:
    """The demonstration's state as it goes."""

    def __init__(
        self,
        adapter: EmulatorAdapter,
        settings: DemoSettings,
        say: Callable[[str], None],
        look: Callable[[Notebook], object],
        decide: Callable[[str], object],
        known: Notebook | None = None,
        now: Callable[[str], None] | None = None,
    ) -> None:
        self.adapter, self.settings, self.say, self.look = adapter, settings, say, look
        self.decide = decide
        self.now: Callable[[str], None] = now or (lambda _: None)  # what it is doing right now
        self.known = known  # what is kept for the game from earlier sessions, if anything
        self.steps: list[DemoStep] = []
        self.notebook: Notebook | None = None
        self.engine: CheatEngine | None = None
        self.start: StateHandle | None = None
        self.plays: list[list[list[Button]]] = []
        self.cheat: Cheat | None = None
        self.run: CountedRun | None = None
        self.cheated: CountedRun | None = None
        self.store: GameStore | None = None  # where the network is kept, if anywhere
        self.network: Network | None = None  # the network trained in step 3 (T-734)

    def add(self, outcome: StepOutcome, *lines: str) -> bool:
        step = DemoStep(
            len(self.steps) + 1, titles(self.settings)[len(self.steps)], outcome, tuple(lines)
        )
        self.steps.append(step)
        self.say(step.text())
        if self.notebook is not None:
            self.look(self.notebook)
        return outcome is StepOutcome.DONE

    def skip_rest(self, why: str) -> None:
        while len(self.steps) < len(TITLES):
            self.add(StepOutcome.SKIPPED, why)


def demonstrate(
    adapter: EmulatorAdapter,
    *,
    settings: DemoSettings | None = None,
    say: Callable[[str], None] | None = None,
    look: Callable[[Notebook], object] | None = None,
    decide: Callable[[str], object] | None = None,
    known: Notebook | None = None,
    now: Callable[[str], None] | None = None,
    store: GameStore | None = None,
) -> Demonstration:
    """Run DESIGN.md §10 steps 1 to 7 in order on the connected game, saying each step.

    The user has brought the game to the moment the lab is to start from (T-751b, the
    hand-over): step 2 tells the adapter the game is handed over (``take_over``), starts from
    that moment, never powers the game on and never searches a way into play. When the lab's
    work ends, however it ends, the game is put back at that starting point.

    ``look`` is told the lab's notebook as it stands after each step (on this thread), and
    ``decide`` each deliberate choice just before it is carried out. ``known`` is what is kept
    for the game from earlier sessions: it is checked as before and no longer read (the way
    into play it records is not followed: the user hands the game over). ``now`` is told, in
    one line, what the lab is doing right now, just before it starts (T-702). ``store``, when given,
    keeps the network the lab trains for the game, and gives it back next time (T-734).
    """
    plan = DemoSettings() if settings is None else settings
    if not isinstance(plan, DemoSettings):
        raise InvalidValueError(f"expected DemoSettings, got {plan!r}")
    for name, told, takes in (
        ("say", say, "a line of text"),
        ("look", look, "a notebook"),
        ("decide", decide, "a line of text"),
        ("now", now, "a line of text"),
    ):
        if told is not None and not callable(told):
            raise InvalidValueError(f"{name} must be a function that takes {takes}")
    if known is not None and not isinstance(known, Notebook):
        raise InvalidValueError(f"known must be a Notebook or None, got {known!r}")
    if store is not None and not isinstance(store, GameStore):
        raise InvalidValueError(f"store must be a GameStore or None, got {store!r}")
    quiet = lambda _: None  # noqa: E731
    state = _Run(adapter, plan, say or quiet, look or quiet, decide or quiet, known, now)
    state.store = store
    try:
        for step in (_connect, _map, _reach, _cheats_off, _challenge, _verdicts, _replay):
            done = len(state.steps)
            try:
                ok = step(state)
            except GoblinError as exc:
                if len(state.steps) == done:
                    state.add(StepOutcome.NOT_DONE, f"stopped: {exc}")
                ok = False
            if not ok and not _far_goes_on(state, step):
                state.skip_rest(f"step {len(state.steps)} wasn't done")
                break
    finally:  # however it ends, stopped from outside too: no cheat on, no button held
        if state.engine is not None:
            with contextlib.suppress(GoblinError):
                state.engine.all_off()
        if adapter.is_connected:
            with contextlib.suppress(GoblinError):
                adapter.set_buttons(())
        _back_to_start(state)
    return Demonstration(
        tuple(state.steps), state.notebook, state.run, state.cheated, state.cheat, state.start
    )


def _far_goes_on(state: _Run, step: Callable[[_Run], bool]) -> bool:
    """T-755b: with ``far``, a step not done that does not skip the rest. Step 3, when the
    notebook holds the value the referee reads for "no lives lost" (``lives_place``: the
    proven setback value, else the lives naming) and there is a starting point: steps 4 to 7
    run. Step 6, when step 5's run was proved (plan change 2): step 7 shows the replay's
    proof."""
    if not state.settings.far:
        return False
    if step is _reach:
        return (
            state.notebook is not None
            and lives_place(state.notebook) is not None
            and state.start is not None
        )
    if step is _verdicts:
        return state.run is not None and state.run.proven
    return False


# What the seven steps do without: a speed setting, and a moment kept as a file (T-761).
_NOT_NEEDED = frozenset({Capability.SPEED, Capability.STATE_FILES})


def _connect(state: _Run) -> bool:
    adapter = state.adapter
    state.now(NOW_CONNECTING)
    try:
        if not adapter.is_connected:
            adapter.connect()
        caps = adapter.capabilities
        game = adapter.game_id()
    except GoblinError as exc:
        return state.add(StepOutcome.NOT_DONE, f"couldn't connect: {exc}")
    missing = [c.value for c in Capability if not caps.supports(c) and c not in _NOT_NEEDED]
    if missing:
        return state.add(
            StepOutcome.NOT_DONE,
            f"connected to {game.system} game {game.digest}, but the emulator can't: "
            + ", ".join(missing),
        )
    state.notebook = Notebook(game)
    state.engine = CheatEngine(adapter)
    return state.add(
        StepOutcome.DONE,
        f"connected: {game.system} game, fingerprint {game.algorithm} {game.digest}",
        f"buttons: {', '.join(b.name for b in caps.buttons)}",
        f"memory: {', '.join(f'{r.name} ({r.size} bytes)' for r in caps.regions)}",
    )


def _back_to_start(state: _Run) -> None:
    """Put the game back at the user's starting point when the lab's work ends (T-751b): the
    user gets the game at their starting moment with a history nothing was written in, so they
    can play on from it and hand it over again. A failure is logged, never raised."""
    adapter, start = state.adapter, state.start
    if start is None or not adapter.is_connected:
        return
    try:
        adapter.load_state(start)
        frame = adapter.current_frame().number
    except GoblinError as exc:
        LOG.warning("The game could not be put back at the starting point: %s", exc)
        return
    LOG.info("The game is back at the starting point (frame %d)", frame)


def no_sign_line(frame: int) -> str:
    """Step 2's one line when the lab can't steer anything where the game was handed over."""
    return (
        "the lab can't see that it steers anything where the game was handed over "
        f"(frame {frame}): at {HAND_LOOKS} moments over {(HAND_LOOKS - 1) * NEAR_STEP} frames "
        "no held button raises a value another lowers. Hand the game over at a moment where "
        "the player can move, such as the start of a level or of a life, and press Take over "
        "from here again."
    )


def _learn_together(state: _Run) -> str:
    """Find out what buttons held together do, from the start of play: the step's line."""
    adapter, book = state.adapter, state.notebook
    assert book is not None
    caps = adapter.capabilities
    if len(caps.buttons) < 2:
        return "buttons held together: the pad has fewer than two buttons, so there is none"
    state.now(NOW_TOGETHER)
    # The memory the lab thinks ahead with, as think_ahead chooses it. No writes: a clean start.
    watched = [r.name for r in caps.regions if r.writable] or [r.name for r in caps.regions]
    together = learn_together(adapter, watched)
    book.record(together.to_finding())
    LOG.info("Buttons held together: %s", together.claim())
    return f"buttons held together: {together.claim()}"


def _find_stop_buttons(state: _Run) -> str:
    """Find the buttons that stop the game, at the moment play starts, with the memory the lab
    thinks ahead with (T-731 Part B): step 2's line on it. No move the lab plays holds one."""
    adapter, book = state.adapter, state.notebook
    assert book is not None
    caps = adapter.capabilities
    watched = [r.name for r in caps.regions if r.writable] or [r.name for r in caps.regions]
    finding = book.record(find_stop_buttons(adapter, watched).to_finding())
    LOG.info("Buttons that stop the game: %s", finding.claim)
    return f"buttons that stop the game: {finding.claim}"


AWAY_NOT_TESTED = "buttons that take control away: not tested (no sign of play)"
SETBACK_LABEL = "what goes down at a setback"
SETBACK_NOT_LOOKED = f"{SETBACK_LABEL}: not looked for (no sign of play)"


def _sign_and_moves(state: _Run) -> tuple[Opposed, list[tuple[Button, ...]]]:
    """The sign of play the lab can read and its own moves, each move's buttons in the
    emulator's order: what the setback finder plays with (T-748d5) and the no-setback cheat's
    test plays again (T-751d)."""
    adapter, book = state.adapter, state.notebook
    assert book is not None
    caps = adapter.capabilities
    options = moves(caps.buttons, 1, together=learned_together(book), leave_out=stop_buttons(book))
    chosen = [tuple(b for b in caps.buttons if b in option.steps[0]) for option in options]
    return usable_sign(adapter, play_sign(book)), chosen


def _find_setback(state: _Run) -> str:
    """Find the value that goes down at a setback, from the start of play, with the lab's own
    moves (T-748d5): step 2's line on it. The game is put back where it was."""
    adapter, book = state.adapter, state.notebook
    assert book is not None
    state.now(NOW_SETBACK)
    sign, chosen = _sign_and_moves(state)
    search = find_setback(
        adapter,
        sign,
        chosen,
        rounds=state.settings.setback_rounds,
        progress=lambda text: state.now(f"{NOW_SETBACK}: {text}"),
        restart=True,  # a go's end puts the game back at the user's starting point (T-751b)
    )
    if search is None:
        LOG.info("What goes down at a setback: not looked for (no sign of play)")
        return SETBACK_NOT_LOOKED
    finding = book.record(search.to_finding())
    LOG.info("What goes down at a setback: %s", finding.claim)
    return _role_line(book, SETBACK, SETBACK_LABEL)


def _find_away_buttons(state: _Run) -> str:
    """Find the buttons whose tap takes control away, at the moment play starts, with the lab's
    own ``control`` (T-748d4): step 2's line on it. No move the lab plays holds one."""
    adapter, book = state.adapter, state.notebook
    assert book is not None
    state.now(NOW_AWAY)
    found = find_away_buttons(
        adapter,
        usable_sign(adapter, play_sign(book)),
        progress=lambda text: state.now(f"{NOW_AWAY}: {text}"),  # the moment it is at (T-752a)
    )
    if found is None:
        LOG.info("Buttons that take control away: not tested (no sign of play)")
        return AWAY_NOT_TESTED
    finding = book.record(found.to_finding())
    LOG.info("Buttons that take control away: %s", finding.claim)
    return f"buttons that take control away: {finding.claim}"


def _leave_out_views(state: _Run) -> str:
    """Find the memory areas that only show other areas' bytes and leave them out of everything
    the lab watches from here on (T-704): step 2's line on it."""
    adapter, book = state.adapter, state.notebook
    assert book is not None
    state.now(NOW_VIEWS)
    views = find_views(adapter, moments=VIEW_MOMENTS, frames=VIEW_FRAMES)
    names = [v.region for v in views]
    if len(set(names)) >= len(adapter.capabilities.regions):  # can't happen by the rule
        LOG.warning("Memory areas that show others: %s", ALL_VIEWS)
        return ALL_VIEWS
    if names:
        adapter.leave_out(names)
    finding = book.record(views_finding(views, moments=VIEW_MOMENTS, frames=VIEW_FRAMES))
    LOG.info("Memory areas that show others: %s", finding.claim)
    return finding.claim


def by_region_line(effects: Iterable[ControlEffect]) -> str:
    """The log's line on where the buttons' changes lie at the start of play (T-706)."""
    areas = "; ".join(
        f"{c.region}: {c.shared} shared by every button, {c.set_aside} set aside, own: "
        + ", ".join(f"{button} {count}" for button, count in c.own)
        for c in changes_by_region(effects)
    )
    return f"What the buttons changed at the start of play, by memory area: {areas or 'nothing'}"


def _map(state: _Run) -> bool:
    adapter, book, engine, plan = state.adapter, state.notebook, state.engine, state.settings
    assert book is not None
    assert engine is not None
    adapter.take_over()  # the user brought the game here: the lab starts from this moment
    state.now(NOW_HAND_OVER)
    found = hand_over(adapter)
    book.record(found.to_finding())
    if not found.shows_play:
        return state.add(StepOutcome.NOT_DONE, no_sign_line(found.start.number))
    state.start = adapter.save_state()  # nothing written since the hand-over: a clean start
    views = _leave_out_views(state)  # before anything is learned: each byte watched once
    state.now(NOW_CONTROLS)
    effects = learn_controls(adapter, frames=20)
    for effect in effects:
        book.record(effect.to_finding())
    LOG.info("%s", by_region_line(effects))  # a measurement for the log only (T-706)
    stopping = _find_stop_buttons(state)
    away = _find_away_buttons(state)
    held = _learn_together(state)
    setback = _find_setback(state)
    state.plays = [_explore(state, play) for play in range(1, EXPLORE_PLAYS + 1)]
    state.now(NOW_NAMING)
    map_game(
        adapter,
        book,
        MappingSettings(play_frames=plan.explore_frames, plays=2),
        inputs=state.plays,
        progress=lambda stage: state.now(now_naming(stage)),
    )
    state.decide(LEARN_WITH_CHEATS)
    state.now(NOW_LIMITS)
    check_limits(
        adapter,
        engine,
        book,
        frames=plan.limit_frames,
        progress=lambda text: state.now(f"{NOW_LIMITS}: {text}"),
    )
    state.now(NOW_RUNNING_OUT)
    find_running_out_costs(
        adapter,
        engine,
        book,
        state.plays[0],
        progress=lambda text: state.now(f"{NOW_RUNNING_OUT}: {text}"),
        # the holds in the memory areas of the sign of play first (T-741)
        first_regions=sorted({place[0] for place in usable_sign(adapter, play_sign(book))}),
    )
    state.now(NOW_ESCAPES)
    escapes = measure_escapes(adapter, book, state.start, state.plays)  # no cheats: none on
    way_in = f"started where the user handed the game over (frame {found.start.number})"
    if found.waited:
        way_in += f"; waited {found.waited} frames of nothing until a held button moved something"
    lines = [
        way_in,
        views,
        held,
        stopping,
        away,
        setback,
        _role_line(book, Role.LIVES.subject, "lives"),
        _role_line(book, Role.HEALTH.subject, "health"),
        _role_line(book, Role.POSITION.subject, "position"),
        _role_line(book, END_OF_LEVEL, "progress"),
        _role_line(book, GAME_SCORE, "game score"),
        *escapes.lines(),
    ]
    lives = book.get(Role.LIVES.subject)
    named = lives is not None and lives.confidence > Confidence.UNKNOWN
    # done when lives is named, or when what goes down at a setback is confirmed (T-748d5)
    done = named or setback_place(book) is not None
    return state.add(StepOutcome.DONE if done else StepOutcome.NOT_DONE, *lines)


def _explore(state: _Run, play: int) -> list[list[Button]]:
    """One steered mapping play, saying as it goes how far along it is."""

    def progress(done: int, frames: int) -> None:
        if done % EXPLORE_TOLD_EVERY == 0 or done == frames:
            state.now(now_exploring(play, done, frames))

    assert state.notebook is not None
    state.now(now_exploring(play))
    return explore_inputs(
        state.adapter, state.notebook, state.settings.explore_frames, progress=progress
    )


def _reach(state: _Run) -> bool:
    adapter, book, engine, plan = state.adapter, state.notebook, state.engine, state.settings
    assert book is not None
    assert engine is not None
    assert state.start is not None
    if plan.far:
        return _reach_far(state)
    state.now(NOW_PRACTISING)
    practice = practise(
        adapter,
        engine,
        book,
        start=state.start,
        frames=plan.practise_frames,
        store=state.store,
        progress=lambda text: state.now(f"{NOW_PRACTISING}: {text}"),
    )
    state.network = practice.network
    lines = [practised_line(practice)]
    state.decide(SCOUT_WITH_CHEATS)
    state.now(NOW_SCOUTING)
    sign, chosen = _sign_and_moves(state)  # the no-setback cheat's test plays them (T-751d)
    reach = reach_further(
        adapter,
        engine,
        book,
        frames=plan.reach_frames,
        most=plan.reach_most,
        progress=lambda text: state.now(f"{NOW_SCOUTING}: {text}"),
        network=state.network,
        start=state.start,
        store=state.store,
        inputs=state.plays[0] if state.plays else None,  # T-736: the lives cheat's test plays it
        opposed=sign,
        moves=chosen,
        unbroken=lambda text: state.now(f"{NOW_UNBROKEN}: {text}"),
        level_frames=plan.level_frames,
    )
    if reach.practice is not None:
        state.network = reach.practice.network
    state.cheat = reach.cheat  # made and tested, whether or not it reached anywhere new
    level = reach.level  # the unbroken play with the cheat on, if one was made (T-753b)
    lines.extend([reach.line] if level is None else [])  # T-753b: its own line comes last
    setback = reach.setback
    for tried in reach.setbacks or ((setback,) if setback is not None else ()):  # T-751d, T-752b
        LOG.info(
            "Step 3's cheat: %s (%s): %s",
            tried.cheat.description,
            tried.cheat.status.value,
            tried.reason,
        )
    for tried in reach.setbacks[:-1]:  # every no-setback cheat tested before the last (T-752b)
        lines.append(f"cheat: {tried.cheat.description} ({tried.cheat.status.value})")
        lines.append(f"the cheat's test: {tried.reason}")
    if setback is not None and setback.status is not CheatStatus.WORKS:
        # it did not work, so the lives search ran: its cheat and test first
        lines.append(f"cheat: {setback.cheat.description} ({setback.cheat.status.value})")
        lines.append(f"the cheat's test: {setback.reason}")
    if reach.cheat is not None:
        lines.append(f"cheat: {reach.cheat.description} ({reach.cheat.status.value})")
    if setback is not None and setback.status is CheatStatus.WORKS and reach.setback_line:
        lines.append(reach.setback_line)
    if reach.lives_line is not None:  # each lives value whose cheat was tested (T-736)
        lines.append(reach.lives_line)
    if level is not None:
        # T-753b: the level's end from one unbroken play; no recheck without cheats here (step 5
        # sees the level's end without cheats, T-753d)
        lines.append(unbroken_line(level))
        found = level.claim() is not None
        return state.add(StepOutcome.DONE if found else StepOutcome.NOT_DONE, *lines)
    for value, (was, now) in sorted(reach.new.items()):
        lines.append(f"{value} reached {now}; before, the highest seen was {was}")
    if not reach.before:  # no progress value was named: any recorded was found in this play
        lines.extend(_found_line(book, subject) for subject in reach.recorded)
    if reach.outcome is not ReachOutcome.REACHED_NEW:
        return state.add(StepOutcome.NOT_DONE, *lines)
    rejudge_end_of_level(book, reach.recordings, with_cheats=True)
    state.now(NOW_RECHECKING)
    recheck_further(adapter, book, frames=plan.reach_frames)
    lines.append("what that showed, checked again with a long play and no cheats:")
    lines.append(_role_line(book, END_OF_LEVEL, "progress"))
    return state.add(StepOutcome.DONE, *lines)


def _reach_far(state: _Run) -> bool:
    """Step 3 with ``far`` (T-755b): the cheats are made and tested and nothing more is played
    (no practice, no unbroken play, no scouting). Its lines are the cheat lines; done when a
    cheat it made works."""
    adapter, book, engine = state.adapter, state.notebook, state.engine
    assert book is not None
    assert engine is not None
    state.decide(SCOUT_WITH_CHEATS)
    state.now(NOW_SCOUTING)
    sign, chosen = _sign_and_moves(state)
    reach = reach_further(
        adapter,
        engine,
        book,
        frames=state.settings.reach_frames,
        most=state.settings.reach_most,
        progress=lambda text: state.now(f"{NOW_SCOUTING}: {text}"),
        start=state.start,
        store=state.store,
        inputs=state.plays[0] if state.plays else None,
        opposed=sign,
        moves=chosen,
        scout=False,
    )
    state.cheat = reach.cheat
    tested = reach.outcome is ReachOutcome.TESTED
    lines = [] if tested else [reach.line]  # why no cheat works, as today's line says it
    setback = reach.setback
    for tried in reach.setbacks or ((setback,) if setback is not None else ()):
        LOG.info(
            "Step 3's cheat: %s (%s): %s",
            tried.cheat.description,
            tried.cheat.status.value,
            tried.reason,
        )
    for tried in reach.setbacks[:-1]:
        lines.append(f"cheat: {tried.cheat.description} ({tried.cheat.status.value})")
        lines.append(f"the cheat's test: {tried.reason}")
    if setback is not None and setback.status is not CheatStatus.WORKS:
        lines.append(f"cheat: {setback.cheat.description} ({setback.cheat.status.value})")
        lines.append(f"the cheat's test: {setback.reason}")
    if reach.cheat is not None:
        lines.append(f"cheat: {reach.cheat.description} ({reach.cheat.status.value})")
    if setback is not None and setback.status is CheatStatus.WORKS and reach.setback_line:
        lines.append(reach.setback_line)
    if reach.lives_line is not None:
        lines.append(reach.lives_line)
    return state.add(StepOutcome.DONE if tested else StepOutcome.NOT_DONE, *lines)


def unbroken_line(level: LevelPlay) -> str:
    """Step 3's line on the unbroken play with the cheat on (T-753b)."""
    claim = level.claim()
    if claim is None:
        return (
            f"no level end seen in {level.frames:,} frames of one unbroken play, "
            "even with the cheat on"
        )
    return f"found with the cheat on: {claim}"


def practised_line(practice: Practice) -> str:
    """Step 3's line on the network's practice without cheats (T-734): its game part and its
    attempt score, as the practice finding says them (T-743)."""
    count = len(practice.attempts)
    game = (
        practice.game_first_average or 0.0,
        practice.game_last_average or 0.0,
        practice.game_best or 0.0,
    )
    score = (practice.first_average or 0.0, practice.last_average or 0.0)
    return f"practised {count} attempt{'s' * (count != 1)}: " + practice_claim(count, game, score)


def _found_line(book: Notebook, subject: str) -> str:
    """Step 3's line on a progress value found in its own play with infinite lives (T-731)."""
    finding = book.get(subject)
    assert finding is not None  # just recorded
    times = sum(1 for e in finding.evidence if e.supports)
    value = subject.removeprefix(PROGRESS)
    return (
        f"found with infinite lives: {value} goes up with a scene change "
        f"({times} time{'s' * (times != 1)})"
    )


def _cheats_off(state: _Run) -> bool:
    engine = state.engine
    assert engine is not None
    state.decide(CHEATS_OFF)
    state.now(NOW_CHEATS_OFF)
    proof = engine.all_off()
    try:
        engine.verify_off(proof)
    except CheatsOnError as exc:
        return state.add(StepOutcome.NOT_DONE, str(exc))
    return state.add(
        StepOutcome.DONE,
        "every cheat is off, nothing runs before frames, and nothing has been written since",
    )


def _challenge(state: _Run) -> bool:
    adapter, book, engine, plan = state.adapter, state.notebook, state.engine, state.settings
    assert book is not None
    assert engine is not None
    state.decide(PLAY_CLEAN)
    if plan.far:
        return _far_run(state)
    level = _level_finding(book)
    if setback_place(book) is not None and level is not None and state.start is not None:
        return _clean_run(state, level)  # T-753d: the run built before it is played
    state.now(NOW_CHALLENGE)
    report = attempt(
        adapter,
        engine,
        book,
        CHALLENGE,
        start=state.start,
        settings=AttemptSettings(tries=plan.tries, max_frames=plan.attempt_frames),
        policy=state.network,
    )
    state.run = report.proven or (report.runs[-1] if report.runs else None)
    passed = report.proven is not None
    return state.add(StepOutcome.DONE if passed else StepOutcome.NOT_DONE, *report.lines)


def _level_finding(book: Notebook) -> tuple[Finding, Mapping[str, Any]] | None:
    """The lab's own ``END_OF_LEVEL`` finding at medium or above and its place (region, address,
    size), even one seen only with cheats on; None without one (T-753d)."""
    finding = book.get(END_OF_LEVEL)
    if finding is None or finding.imported or finding.confidence < Confidence.MEDIUM:
        return None
    details = first_details(finding)
    if details is None:
        return None
    region, address, size = details.get("region"), details.get("address"), details.get("size", 1)
    if (
        not isinstance(region, str)
        or isinstance(address, bool)
        or not isinstance(address, int)
        or isinstance(size, bool)
        or not isinstance(size, int)
    ):
        return None
    return finding, details


def _clean_run(state: _Run, level: tuple[Finding, Mapping[str, Any]]) -> bool:
    """Step 5 with a proven setback value and a level's end (T-753d): look ahead with save
    states for a line of play with no setback, then play its inputs as the counted run from the
    starting point with no state loaded, judged by the referee, and replay it for proof."""
    adapter, book, engine = state.adapter, state.notebook, state.engine
    assert book is not None
    assert engine is not None
    assert state.start is not None
    setback = setback_place(book)
    assert setback is not None
    finding, place = level
    _, chosen = _sign_and_moves(state)
    state.now(NOW_CLEAN_LINE)
    line = find_clean_line(
        adapter,
        chosen,
        setback[1],
        place,
        start=state.start,
        progress=lambda text: state.now(f"{NOW_CLEAN_LINE}: {text}"),
    )
    if not line.found:
        return state.add(StepOutcome.NOT_DONE, no_clean_line(line))
    book.record(finding.with_evidence(clean_evidence(line, place)))
    state.now(NOW_CHALLENGE)
    run = play_counted_run(
        adapter,
        engine,
        book,
        CHALLENGE,
        line_player(adapter, line),
        start=state.start,
        max_frames=len(line.inputs),
    )
    if run.passed:
        run = prove_counted_run(adapter, engine, book, run)
    state.run = run
    lines = [clean_line(line), run_line(run)]
    if run.passed and run.proof is not None:
        lines.append(f"replay: {run.proof.reason}")
    return state.add(StepOutcome.DONE if run.proven else StepOutcome.NOT_DONE, *lines)


NO_FAR_VALUE = (
    "no value is known to go down when a life is lost, so a run with no life lost can't be "
    "built or judged"
)


def _far_run(state: _Run) -> bool:
    """Step 5 with ``far`` (T-755b): look ahead with save states for the longest line of play
    with no setback in ``far_frames`` frames (``find_clean_line`` with no level value), then
    play its inputs as the counted run of CHALLENGE_FAR from the starting point with no state
    loaded, judged by the referee, and replay it for proof when it passed. The old attempts are
    never played. The line is built on the value the referee reads for "no lives lost"
    (``lives_place``: the proven setback value, else the lives naming; plan change 1)."""
    adapter, book, engine = state.adapter, state.notebook, state.engine
    assert book is not None
    assert engine is not None
    setback = lives_place(book)
    if setback is None or state.start is None:
        return state.add(StepOutcome.NOT_DONE, NO_FAR_VALUE)
    _, chosen = _sign_and_moves(state)
    state.now(NOW_CLEAN_LINE)
    line = find_clean_line(
        adapter,
        chosen,
        setback[1],
        None,
        start=state.start,
        budget=state.settings.far_frames,
        ground=True,  # T-756b: the far line gains ground
        progress=lambda text: state.now(f"{NOW_CLEAN_LINE}: {text}"),
    )
    if not line.found:
        return state.add(StepOutcome.NOT_DONE, no_far_line(line))
    state.now(NOW_CHALLENGE)
    run = play_counted_run(
        adapter,
        engine,
        book,
        CHALLENGE_FAR,
        line_player(adapter, line),
        start=state.start,
        max_frames=len(line.inputs),
    )
    if run.passed:
        run = prove_counted_run(adapter, engine, book, run)
    state.run = run
    lines = [far_line(line), run_line(run)]
    if run.passed and run.proof is not None:
        lines.append(f"replay: {run.proof.reason}")
    return state.add(StepOutcome.DONE if run.proven else StepOutcome.NOT_DONE, *lines)


def far_line(line: CleanLine) -> str:
    """Step 5's first line with ``far`` when a line was found (T-755b): its length, in frames
    and in play at 60 frames a second (whole seconds, rounded down), and what it took."""
    frames = len(line.inputs)
    minutes, seconds = divmod(frames // 60, 60)
    backs = f"{line.backs} step{'s' * (line.backs != 1)} taken back"
    return (
        "looked ahead with save states for a line of play with no setback: the longest is "
        f"{frames:,} frames ({minutes} min {seconds} s of play) after trying {line.played:,} "
        f"frames ({backs})"
    )


def no_far_line(line: CleanLine) -> str:
    """Step 5's line with ``far`` when no line was found (T-755b)."""
    return f"no line of play with no setback was found in {line.played:,} frames tried"


def line_player(adapter: EmulatorAdapter, line: CleanLine) -> Player:
    """A player that gives the line's inputs in order, one a frame, and stops after the last."""
    named = {b.name: b for b in adapter.capabilities.buttons}
    given = iter(line.inputs)

    def player(_record: object) -> Iterable[Button] | None:
        step = next(given, None)
        return None if step is None else [named[name] for name in step]

    return player


def clean_evidence(line: CleanLine, place: Mapping[str, Any]) -> Evidence:
    """The level's end seen in the lab's own play with no cheat on: the line's rise (T-753d)."""
    region, address = str(place["region"]), int(place["address"])
    value = f"{region} 0x{address:04X}"
    frames = len(line.inputs)
    return Evidence(
        EvidenceKind.RECORDING,
        f"in the lab's own play with no cheat on, {value} went from {line.level_before} to "
        f"{line.level_after} at frame {frames:,}",
        frames=(Frame(frames),),
        with_cheats=False,
        details={
            "kind": "progress",
            "region": region,
            "address": address,
            "size": int(place.get("size", 1)),
            "order": str(place.get("order", "little")),
            "before": line.level_before,
            "after": line.level_after,
            "value_subject": value,
        },
    )


def clean_line(line: CleanLine) -> str:
    """Step 5's first line when a line of play with no setback was found (T-753d)."""
    backs = f"{line.backs} step{'s' * (line.backs != 1)} taken back"
    return (
        "looked ahead with save states for a line of play with no setback: found one of "
        f"{len(line.inputs):,} frames after trying {line.played:,} frames ({backs})"
    )


def no_clean_line(line: CleanLine) -> str:
    """Step 5's line when no line of play with no setback was found (T-753d)."""
    return (
        f"no line of play to a level's end with no setback was found in {line.played:,} frames "
        f"tried (the longest got to frame {line.furthest:,})"
    )


def run_line(run: CountedRun) -> str:
    """A counted run's verdict, as an attempt words it."""
    line = f"{run.verdict.outcome.value}: {run.verdict.reason}"
    if run.verdict.score is not None:
        line += f"; score: {run.verdict.score.describe()}"
    return line


def _verdicts(state: _Run) -> bool:
    adapter, book, engine, run, cheat = (
        state.adapter,
        state.notebook,
        state.engine,
        state.run,
        state.cheat,
    )
    assert book is not None
    assert engine is not None
    assert run is not None
    if cheat is None:  # T-755b: with ``far`` step 3 may have made none
        return state.add(StepOutcome.NOT_DONE, "no cheat was made to show the refusal with")
    state.decide(SHOW_REFUSAL)
    state.now(NOW_CHEATED_REPLAY)
    state.cheated = replay_with_cheat(adapter, engine, book, run, cheat)
    verdict = state.cheated.verdict
    lines = [
        f"verdict: {run.verdict.outcome.value}: {run.verdict.reason}",
        f"the same inputs with {cheat.id} on: {verdict.outcome.value}: {verdict.reason}",
    ]
    failed = verdict.outcome is Outcome.FAILED
    return state.add(StepOutcome.DONE if failed else StepOutcome.NOT_DONE, *lines)


def _replay(state: _Run) -> bool:
    state.now(NOW_PROOF)
    run = state.run
    assert run is not None
    proof = run.proof
    if proof is None:
        return state.add(StepOutcome.NOT_DONE, "the run was never replayed")
    return state.add(StepOutcome.DONE if proof.holds else StepOutcome.NOT_DONE, proof.reason)
