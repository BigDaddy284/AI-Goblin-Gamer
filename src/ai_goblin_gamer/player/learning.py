"""Practice: the network learns to play by PPO on the lab's own attempt score (T-734 Part D).

``GameEnvironment`` turns the emulator into PPO's environment. Its actions are the player's
moves for the pad (``moves``), each held ``action_frames`` frames, leaving out every button
the lab found to stop the game. Its observation is the ``ObservationSpec`` of
``player/observing.py``. Its reward for each action step, the lab's **attempt score**, is
made only from what the lab found itself, each named value compared at the end of the step
with the end of the step before:

- +1 when a named progress value went up;
- +1 when the game score value went up;
- -1 when health went down;
- -5 when lives went down;
- -5 when the proven setback value went down a little (T-748d6): by 1 to ``SMALL_FALL``, the
  setback finder's own measure of a setback's fall (a bigger fall is the count being set anew,
  not a setback); once a step however far it fell;
- +0.01 for each (area, address, value) of the explore places (``aims_for``) never seen
  before in this practice (counted over the whole practice, not each attempt).

With a proven setback value (step 2's confirmed setback finding, T-748d5) the observation names
neither lives nor health (``player/observing.py``), so the lines for health and lives do not
apply and the setback's line does; a setback counts as "lives went down" for everything that
follows from that below. With none, lives and health as named, and the setback's line does not
apply. At the first start of a practice one log line says which it is.

An attempt starts from ``start`` (a save state: the clean start) and ends when lives go down (when
no cheat is on) or after ``episode_frames``. When the lab knows the sign of play (the "how play
starts" finding's opposed bytes), it also asks every ``PLAY_CHECK`` frames whether the pad steers
something steadily while the game goes on by itself (``control``, T-748b with T-748b2's alive;
T-736 asked ``in_play``). In control: two opposed buttons of the sign, each held, push some byte of
the sign's memory areas steadily apart, at ``MIN_MOVES`` frames or more of the hold, and the bytes
that change while nothing is held from the same moment (alive) are at least a quarter
(``ALIVE_SHARE``) of what they were at the start of play. That least is worked out once, at the
first start of the practice (``alive_least_of``), and handed to every check. In control the count
of checks without control goes back to 0; out of it the count goes up, and when it reaches
``LOST_CHECKS`` the game has ended, and the attempt ends with the lives penalty (unless lives
already went down at that step). A jump or a hit in live play leaves control away for a check or
two; a screen where a byte moves once per press (a choice screen), or where the pad scrolls a
picture while nothing goes on by itself, is not in control. The count starts at 0 with each
attempt. With a cheat given, it is on from the first action, and between actions too (T-736:
switching it around every action was slow); it is switched off and verified off at every in-play
check, when an attempt ends or the game is put back to the start, on an error and at the end, so no
save state is taken or loaded with it on (the look at the first start too). Without one nothing is
ever written. At the first start one log line says how many bytes changed while nothing was held
and the least for in control; at the end of practice one says how many attempts ended because the
game was no longer in play.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.challenges import Challenge, Finish
from ai_goblin_gamer.cheats import Cheat, CheatEngine
from ai_goblin_gamer.core import Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.recording import Recorder, Recording
from ai_goblin_gamer.player.network import Array, Network
from ai_goblin_gamer.player.observing import (
    HEALTH,
    LIVES,
    PROGRESS,
    SCORE,
    SETBACK,
    ObservationSpec,
    observation_spec,
)
from ai_goblin_gamer.player.player import aims_for, learned_together, moves
from ai_goblin_gamer.player.ppo import PPO, Update
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    alive_least_of,
    control,
    play_sign,
    stop_buttons,
    usable_sign,
)
from ai_goblin_gamer.understanding.starting import SMALL_FALL

LOG = logging.getLogger(__name__)

PRACTICE = "practice with the network"
PRACTICE_WITH_CHEATS = "practice with the network, with cheats"
PROGRESS_REWARD = 1.0
SCORE_REWARD = 1.0
HEALTH_PENALTY = -1.0
LIVES_PENALTY = -5.0
SETBACK_PENALTY = -5.0  # the proven setback value went down a little (T-748d6)
NEW_PLACE_REWARD = 0.01
ACTION_FRAMES = 4
PLAY_CHECK = 300  # frames between two looks at whether the game is still in play (T-736)
LOST_CHECKS = 4  # checks in a row without control before the game counts as ended (T-748b)
EPISODE_FRAMES = 3600
AVERAGE_OF = 10  # the first and last attempts averaged in what practice says
SCREEN_EVERY = 4  # a recorded practice keeps the screen every this many frames
RECORD_CHUNK = 300  # a recorded practice starts a new recording every this many frames, as
# step 3's plays always have (reaching.DEFAULT_CHUNK): values are found within each piece
# Only used for the explore places: no rule of it is kept to in practice.
_PRACTICE = Challenge("practice", Finish.LEVEL)

Tell = Callable[[str], None]


def _whole(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidValueError(f"{what} must be a whole number of at least 1, got {value!r}")
    return value


class GameEnvironment:
    """The game as PPO's environment (see the module's docstring)."""

    def __init__(  # noqa: PLR0913 - the environment's parts, each a keyword
        self,
        adapter: EmulatorAdapter,
        notebook: Notebook,
        *,
        start: StateHandle,
        action_frames: int = ACTION_FRAMES,
        episode_frames: int = EPISODE_FRAMES,
        cheat: Cheat | None = None,
        engine: CheatEngine | None = None,
        spec: ObservationSpec | None = None,
        record: bool = False,
    ) -> None:
        if not isinstance(notebook, Notebook):
            raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
        if not isinstance(start, StateHandle):
            raise InvalidValueError(f"start must be a save state, got {start!r}")
        self.action_frames = _whole(action_frames, "action_frames")
        self.episode_frames = _whole(episode_frames, "episode_frames")
        if cheat is not None and not isinstance(cheat, Cheat):
            raise InvalidValueError(f"expected a Cheat, got {cheat!r}")
        if cheat is not None and not isinstance(engine, CheatEngine):
            raise InvalidValueError("a cheat needs the cheat engine that switches it on")
        caps = adapter.capabilities
        for needed in (
            Capability.INPUT,
            Capability.FRAME_ADVANCE,
            Capability.READ_MEMORY,
            Capability.SAVE_STATES,
        ):
            caps.require(needed)
        if adapter.game_id() != notebook.game:
            raise InvalidValueError("that notebook belongs to another game")
        self.adapter, self.notebook, self.start = adapter, notebook, start
        self.cheat, self.engine = cheat, engine
        self.options = moves(
            caps.buttons,
            self.action_frames,
            together=learned_together(notebook),
            leave_out=stop_buttons(notebook),
        )
        names = tuple(o.name for o in self.options)
        if spec is None:
            spec = observation_spec(adapter, notebook, names)
        elif spec.actions != names:
            raise InvalidValueError("that observation's actions aren't this game's moves")
        self.spec = spec
        self.explore = aims_for(_PRACTICE, notebook).explore
        self._explore_areas = tuple(sorted({region for region, _ in self.explore}))
        self.record = bool(record)
        self.screen = record and caps.supports(Capability.SCREEN)
        self.seen: set[tuple[str, int, int]] = set()  # explore places seen in this practice
        self.attempts: list[float] = []  # each finished attempt's score
        # Each finished attempt's game part (T-743): its score without the bonus for new
        # places, a measure that doesn't shrink by itself as fewer places are new.
        self.game_attempts: list[float] = []
        self.score = 0.0  # the attempt under way, so far
        self.game_score = 0.0  # its game part, so far
        self.frames = 0  # frames of the attempt under way
        self.played = 0  # frames played in all
        self._recordings: list[Recording] = []
        # The sign of play, if known (T-736), its bytes in memory areas left out as views left
        # aside (T-739): with none left, no check is made, as with no sign.
        self.sign = usable_sign(adapter, play_sign(notebook))
        self.ended_games = 0  # attempts ended because the game was no longer in play
        self._next_check = PLAY_CHECK
        self._away = 0  # checks in a row without control in the attempt under way (T-748b)
        # The least alive for in control, worked out once at the first start with a sign
        # (T-748b2); None (not yet, or no usable sign): no checks.
        self._least: int | None = None
        self.on_attempt: Callable[[int, float], object] | None = None
        self._recorder: Recorder | None = None
        self._values: dict[str, int | None] = {}
        self._last: int | None = None
        self._started = False
        self._said = False  # the line on what practice goes by, at the first start (T-748d6)
        self._on = False  # the cheat is on, between actions too (T-736, step 3's speed)

    @property
    def recordings(self) -> tuple[Recording, ...]:
        """Each recorded attempt that played at least one frame, in order."""
        return tuple(r for r in self._recordings if len(r) >= 2)

    # --- PPO's environment ------------------------------------------------------------------

    def reset(self) -> Array:
        """Back to the start for a new attempt."""
        self.cheat_off()  # never a save state loaded with the cheat on (T-736)
        self.adapter.load_state(self.start)
        self.adapter.set_buttons(())
        if not self._said:
            self._said = True
            LOG.info("%s", self.goes_by())
        if self._least is None and self.sign:
            self._least = self._alive_least()
        self.score, self.game_score, self.frames, self._last = 0.0, 0.0, 0, None
        self._next_check = PLAY_CHECK
        self._away = 0
        self._started = True
        if self.record:
            self._new_recording()
        memory = self._memory()
        self._values = self._named(memory)
        self._new_places(memory)  # where it starts is seen, and earns nothing
        return self.spec.observe(memory, None)

    def step(self, action: int) -> tuple[Array, float, bool]:
        if not self._started:
            raise InvalidValueError("reset the environment before stepping it")
        if isinstance(action, bool) or not isinstance(action, int | np.integer):
            raise InvalidValueError(f"an action is a number, got {action!r}")
        if not 0 <= action < len(self.options):
            raise InvalidValueError(f"no action {action}: there are {len(self.options)}")
        held = self.options[int(action)].steps[0]
        if self._recorder is not None and len(self._recorder.recording) > RECORD_CHUNK:
            self._new_recording()
        if self.cheat is not None and not self._on:
            assert self.engine is not None
            self.engine.switch_on(self.cheat)  # and left on between actions (T-736)
            self._on = True
        try:
            if self._recorder is not None:
                self._recorder.hold(held, self.action_frames)  # set once an action (T-736)
            else:
                self.adapter.set_buttons(held)
                self.adapter.advance_frames(self.action_frames)
        except BaseException:
            self.cheat_off()
            raise
        self.frames += self.action_frames
        self.played += self.action_frames
        memory = self._memory()
        values = self._named(memory)
        reward, lives_lost = self._reward(self._values, values)
        game = reward  # the game part: all but the bonus for new places (T-743)
        reward += NEW_PLACE_REWARD * self._new_places(memory)
        game_over = self._game_ended()
        if game_over and not lives_lost:
            reward += LIVES_PENALTY  # the game ended: as bad as a life lost (T-736)
            game += LIVES_PENALTY
        self._values = values
        self._last = int(action)
        self.score += reward
        self.game_score += game
        done = (
            (lives_lost and self.cheat is None) or game_over or self.frames >= self.episode_frames
        )
        if done:
            self.cheat_off()
            self._end_attempt()
        return self.spec.observe(memory, self._last), reward, done

    # --- the parts --------------------------------------------------------------------------

    def _new_recording(self) -> None:
        regions = [name for name, _ in _recorded(self.adapter)]
        self._recorder = Recorder(
            self.adapter, regions, screen=self.screen, screen_every=SCREEN_EVERY
        )
        self._recorder.start()
        self._recordings.append(self._recorder.recording)

    def _memory(self) -> dict[str, bytes]:
        memory = self.spec.read(self.adapter)
        for area in self._explore_areas:
            if area not in memory and area in {r.name for r in self.adapter.capabilities.regions}:
                size = self.adapter.capabilities.region(area).size
                memory[area] = self.adapter.read_memory(area, 0, size)
        return memory

    def _named(self, memory: dict[str, bytes]) -> dict[str, int | None]:
        return {v.label: self.spec.value(memory, v) for v in self.spec.values}

    def _reward(
        self, before: dict[str, int | None], after: dict[str, int | None]
    ) -> tuple[float, bool]:
        """The attempt score's change from the named values, and whether lives went down."""
        reward = 0.0
        lives_lost = False
        for label, now in after.items():
            was = before.get(label)
            if was is None or now is None or now == was:
                continue
            if label.startswith(PROGRESS) and now > was:
                reward += PROGRESS_REWARD
            elif label == SCORE and now > was:
                reward += SCORE_REWARD
            elif label == HEALTH and now < was:
                reward += HEALTH_PENALTY
            elif label == LIVES and now < was:
                reward += LIVES_PENALTY
                lives_lost = True
            elif label == SETBACK and -SMALL_FALL <= now - was <= -1:
                reward += SETBACK_PENALTY  # a setback counts as lives going down (T-748d6)
                lives_lost = True
        return reward, lives_lost

    def goes_by(self) -> str:
        """What this practice's penalty goes by (T-748d6): the proven setback value, or lives
        and health as named."""

        def where(label: str) -> str | None:
            for value in self.spec.values:
                if value.label == label:
                    return f"{value.watched.region} 0x{value.watched.address:04X}"
            return None

        setback = where(SETBACK)
        if setback is not None:
            return (
                f"Practice: a setback costs {-SETBACK_PENALTY:g} ({setback} going down, proven "
                "in step 2)"
            )
        named = ", ".join(
            f"{label} {at}" if (at := where(label)) is not None else f"{label} not named"
            for label in (LIVES, HEALTH)
        )
        return f"Practice: no proven setback value; lives and health as named: {named}"

    def _alive_least(self) -> int | None:
        """At the first start (the cheat off): ``control`` there, and the least alive for in
        control from it (``alive_least_of``); None with no usable sign (T-748b2)."""
        now = control(self.adapter, self.sign)
        if now is None:
            return None
        least = alive_least_of(now)
        LOG.info(
            "Practice: at the start %d byte(s) change while nothing is held; in control needs "
            "%d or more",
            now.alive,
            least,
        )
        return least

    def _game_ended(self) -> bool:
        """At each ``PLAY_CHECK`` frames of the attempt, with a sign of play known: whether the
        game is no longer in play, that is control was away at ``LOST_CHECKS`` checks in a row
        (T-748b), each check asked with the least alive from the first start (T-748b2). The game
        is put back exactly; nothing is written."""
        if not self.sign or self._least is None or self.frames < self._next_check:
            return False
        self.cheat_off()  # the check plays from a save state: never with the cheat on (T-736)
        while self._next_check <= self.frames:
            self._next_check += PLAY_CHECK
        now = control(self.adapter, self.sign, alive_least=self._least)
        if now is None:
            return False
        if now.held:
            self._away = 0
            return False
        self._away += 1
        if self._away >= LOST_CHECKS:
            self.ended_games += 1
            return True
        return False

    def _new_places(self, memory: dict[str, bytes]) -> int:
        new = 0
        for region, address in self.explore:
            data = memory.get(region)
            if data is None or address >= len(data):
                continue
            key = (region, address, data[address])
            if key not in self.seen:
                self.seen.add(key)
                new += 1
        return new

    def _end_attempt(self) -> None:
        self.attempts.append(self.score)
        self.game_attempts.append(self.game_score)
        if self.on_attempt is not None:
            self.on_attempt(len(self.attempts), self.score)
        self.score, self.game_score, self.frames = 0.0, 0.0, 0
        self._started = False  # PPO resets it next

    def finish(self) -> None:
        """An attempt still under way when practice ends counts as one, as far as it got; the
        cheat is switched off and verified off."""
        self.cheat_off()
        if self._started and self.frames > 0:
            self._end_attempt()

    def cheat_off(self) -> None:
        """Switch the cheat off and verify it off, when it is on. Step 3's cheat stays on
        between actions (T-736, step 3's speed: switching it on and off around every action
        cost as much as the network's training); it is off at every in-play check, when an
        attempt ends, when the environment is reset, on an error and at the end."""
        if not self._on:
            return
        assert self.engine is not None
        self._on = False
        self.engine.verify_off(self.engine.all_off())


def _recorded(adapter: EmulatorAdapter) -> tuple[tuple[str, int], ...]:
    regions = adapter.capabilities.regions
    chosen = [r for r in regions if r.writable] or list(regions)
    return tuple((r.name, r.size) for r in chosen)


@dataclass(frozen=True, slots=True)
class Practice:
    """What a practice did: each attempt's score, the updates' numbers, and the network."""

    network: Network
    attempts: tuple[float, ...]
    updates: tuple[Update, ...]
    frames: int  # frames played
    fresh: str | None  # why it started a new network; None when it carried one on
    finding: Finding
    recordings: tuple[Recording, ...] = ()
    game_attempts: tuple[float, ...] = ()  # each attempt's game part (T-743)

    @property
    def best(self) -> float | None:
        return max(self.attempts) if self.attempts else None

    @property
    def first_average(self) -> float | None:
        return _average(self.attempts[:AVERAGE_OF])

    @property
    def last_average(self) -> float | None:
        return _average(self.attempts[-AVERAGE_OF:])

    @property
    def game_best(self) -> float | None:
        return max(self.game_attempts) if self.game_attempts else None

    @property
    def game_first_average(self) -> float | None:
        return _average(self.game_attempts[:AVERAGE_OF])

    @property
    def game_last_average(self) -> float | None:
        return _average(self.game_attempts[-AVERAGE_OF:])


def _average(scores: Sequence[float]) -> float | None:
    return sum(scores) / len(scores) if scores else None


def attempt_text(number: int, score: float, game: float, games: Sequence[float]) -> str:
    """What practice says after each attempt: its attempt score and its game part (T-743),
    with the best game part and the last ``AVERAGE_OF`` games' average so far (``games``)."""
    last = _average(games[-AVERAGE_OF:])
    return (
        f"practice attempt {number}: attempt score {score:.2f}, game part {game:.2f} "
        f"(best game part {max(games):.2f}, last {AVERAGE_OF} average "
        f"{last if last is not None else 0.0:.2f})"
    )


def _network_for(
    spec: ObservationSpec,
    *,
    network: Network | None,
    store: GameStore | None,
    seed: int,
) -> tuple[Network, str | None]:
    """The network to train: the one given, else the one kept for the game when its layout
    is this one, else a new one, with why."""
    inputs, actions = spec.names(), spec.actions
    if network is not None:
        if network.inputs == inputs and network.actions == actions:
            return network, None
        why = "the network from before sees the game another way"
    elif store is not None:
        kept = store.load_network()
        if kept is None:
            why = "no network is kept for this game yet"
        else:
            try:
                return Network.from_bytes(kept, inputs=inputs, actions=actions), None
            except InvalidValueError as exc:
                why = f"the kept network can't be used: {exc}"
    else:
        why = "no network is kept for this game yet"
    fresh = Network(inputs, actions, seed=seed, spec={"observation": spec.to_data()})
    return fresh, why


def practise(  # noqa: PLR0913 - practice's parts, each a keyword after the first three
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    *,
    start: StateHandle,
    frames: int,
    cheat: Cheat | None = None,
    store: GameStore | None = None,
    progress: Tell | None = None,
    seed: int = 0,
    network: Network | None = None,
    stretch: int | None = None,
    look: Callable[[GameEnvironment], bool] | None = None,
    record: bool = False,
    episode_frames: int = EPISODE_FRAMES,
    action_frames: int = ACTION_FRAMES,
) -> Practice:
    """Train the network by PPO for ``frames`` frames, from ``start`` each attempt.

    The network is the one given, else the one kept for the game in ``store`` when its
    layout matches, else a new one (and ``progress`` is told why). It is saved back to
    ``store``, the game is put back where it was, and the finding "practice with the network"
    is recorded. ``progress`` is told after each attempt "practice attempt K: ...".

    With ``stretch`` (frames) and ``look``, it practises in stretches and after each asks
    ``look(environment)`` whether to stop; it stops too when the next stretch would go past
    ``frames``. ``record`` keeps a recording of each attempt (in ``recordings``).
    """
    total = _check(
        adapter,
        engine,
        frames=frames,
        stretch=stretch,
        progress=progress,
        look=look,
        store=store,
        network=network,
        seed=seed,
        cheat=cheat,
    )
    env = GameEnvironment(
        adapter,
        notebook,
        start=start,
        action_frames=action_frames,
        episode_frames=episode_frames,
        cheat=cheat,
        engine=engine if cheat is not None else None,
        record=record,
    )
    tell: Tell = progress if progress is not None else (lambda _: None)
    env.on_attempt = lambda k, score: tell(
        attempt_text(k, score, env.game_attempts[-1], env.game_attempts)
    )
    net, fresh = _network_for(env.spec, network=network, store=store, seed=seed)
    if fresh is not None:
        LOG.info("Practice starts a new network: %s", fresh)
        tell(f"practice: starting a new network ({fresh})")
    ppo = PPO(net, seed=seed)
    updates = _train(adapter, engine, env, ppo, total, stretch, look, cheat)
    LOG.info(
        "Practice: %d of %d attempt(s) ended because the game was no longer in play "
        "(control away at %d checks in a row)",
        env.ended_games,
        len(env.attempts),
        LOST_CHECKS,
    )
    if store is not None:
        store.save_network(net.to_bytes())
    finding = notebook.record(_finding(env, cheat))
    return Practice(
        net,
        tuple(env.attempts),
        tuple(updates),
        env.played,
        fresh,
        finding,
        env.recordings,
        tuple(env.game_attempts),
    )


def _train(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    env: GameEnvironment,
    ppo: PPO,
    total: int,
    stretch: int | None,
    look: Callable[[GameEnvironment], bool] | None,
    cheat: Cheat | None,
) -> list[Update]:
    """Train, then put the game back where it was, every cheat off (verified when one was
    used; without one, nothing may have been written)."""
    writes = len(adapter.write_log)
    updates: list[Update] = []
    back = adapter.save_state()
    try:
        if stretch is None:
            updates += ppo.train(env, max(total // env.action_frames, 1))
        else:
            steps = max(stretch // env.action_frames, 1)
            for _ in range(total // stretch):
                updates += ppo.train(env, steps)
                if look is not None and look(env):
                    break
        env.finish()
    except BaseException:
        with contextlib.suppress(GoblinError):
            engine.all_off()
            adapter.set_buttons(())
            adapter.load_state(back)
            adapter.release_state(back)
        raise
    proof = engine.all_off()
    adapter.set_buttons(())
    adapter.load_state(back)
    adapter.release_state(back)
    if cheat is None:
        if len(adapter.write_log) != writes:
            raise InvalidValueError("memory was written during practice without cheats")
    else:
        engine.verify_off(proof)
    return updates


def _check(  # noqa: PLR0913 - practise's arguments, checked in one place
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    *,
    frames: int,
    stretch: int | None,
    progress: Tell | None,
    look: Callable[[GameEnvironment], bool] | None,
    store: GameStore | None,
    network: Network | None,
    seed: int,
    cheat: Cheat | None,
) -> int:
    if not isinstance(engine, CheatEngine):
        raise InvalidValueError(f"expected a CheatEngine, got {engine!r}")
    total = _whole(frames, "frames")
    if stretch is not None and _whole(stretch, "stretch") > total:
        raise InvalidValueError("a stretch can't be longer than the practice")
    for told, what in ((progress, "progress"), (look, "look")):
        if told is not None and not callable(told):
            raise InvalidValueError(f"{what} must be a function")
    if store is not None and not isinstance(store, GameStore):
        raise InvalidValueError(f"expected a GameStore, got {store!r}")
    if network is not None and not isinstance(network, Network):
        raise InvalidValueError(f"expected a Network, got {network!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise InvalidValueError(f"seed must be a whole number, got {seed!r}")
    if engine.any_on:
        raise InvalidValueError("switch every cheat off first")
    if cheat is not None:
        adapter.capabilities.require(Capability.WRITE_MEMORY)
    return total


def practice_claim(count: int, game: tuple[float, float, float], score: tuple[float, float]) -> str:
    """What practice found (T-743): the game part's first and last ``AVERAGE_OF`` averages and
    its best, then the attempt score's first and last averages."""
    (first, last, best), (score_first, score_last) = game, score
    return (
        f"the network's game part went from {first:.2f} to {last:.2f} on average (first and "
        f"last {AVERAGE_OF} of {count} attempts), best {best:.2f}; with the bonus for new "
        "places, which shrinks as fewer places are new, its attempt score went from "
        f"{score_first:.2f} to {score_last:.2f}"
    )


def _finding(env: GameEnvironment, cheat: Cheat | None) -> Finding:
    scores = env.attempts
    first, last = _average(scores[:AVERAGE_OF]) or 0.0, _average(scores[-AVERAGE_OF:]) or 0.0
    best = max(scores) if scores else 0.0
    games = env.game_attempts
    game_first = _average(games[:AVERAGE_OF]) or 0.0
    game_last = _average(games[-AVERAGE_OF:]) or 0.0
    game_best = max(games) if games else 0.0
    count = len(scores)
    summary = (
        f"practised {count} attempt{'s' * (count != 1)} over {env.played} frames"
        + (f" with {cheat.id} on" if cheat is not None else "")
        + f": attempt score {first:.2f} on average over the first {AVERAGE_OF}, "
        f"{last:.2f} over the last {AVERAGE_OF}, best {best:.2f}"
    )
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        summary,
        trials=max(count, 1),
        with_cheats=cheat is not None,
        details={
            "frames": env.played,
            "attempts": count,
            "first_average": first,
            "last_average": last,
            "best": best,
            "cheat": cheat.id if cheat is not None else None,
            "game_first": game_first,
            "game_last": game_last,
            "game_best": game_best,
        },
    )
    claim = practice_claim(count, (game_first, game_last, game_best), (first, last))
    return Finding(
        PRACTICE_WITH_CHEATS if cheat is not None else PRACTICE,
        claim,
        Confidence.MEDIUM,
        (evidence,),
    )
