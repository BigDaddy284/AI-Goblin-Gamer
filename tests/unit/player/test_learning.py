"""T-734 Part D: practice, the network learning by PPO on the lab's attempt score (AC D1 to
D4), and Part F's keeping of the network (AC F1). Every game here is scripted in the tests;
nothing in it is any real game's."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from charger_game import Charger, connected, lab_notebook

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatEngine, infinite_lives, try_cheat
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
    StorageError,
)
from ai_goblin_gamer.player import learning as learning_module
from ai_goblin_gamer.player.learning import (
    LIVES_PENALTY,
    NEW_PLACE_REWARD,
    PRACTICE,
    PRACTICE_WITH_CHEATS,
    GameEnvironment,
    attempt_text,
    practise,
)
from ai_goblin_gamer.player.network import Network
from ai_goblin_gamer.player.observing import OBS_MOST, ObservationSpec, observation_spec
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    GAME_SCORE,
    STOP_BUTTONS,
    Confidence,
    Control,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
)
from ai_goblin_gamer.understanding import control as understanding_control

PUPPET = GameId("TEST", "crc32", "00007341")
LIVES, HEALTH, PROGRESS, SCORE, MOVED = 0, 1, 2, 3, 5
LEFT, RIGHT, STOP = Button("Left"), Button("Right"), Button("Stop")


class Puppet(EmulatorAdapter):
    """Memory changes when the test's script says, at the end of the frame it names; Right
    adds one to RAM[5] every frame. Four writable areas of different sizes, and one that
    can't be written."""

    AREAS = (("RAM", 16), ("BIG", OBS_MOST), ("WORK", 8), ("TINY", 4), ("ROM", 2))

    def __init__(self, script: Mapping[int, Mapping[int, int]] | None = None) -> None:
        super().__init__()
        self.memory = {name: bytearray(size) for name, size in self.AREAS}
        ram = self.memory["RAM"]
        ram[LIVES], ram[HEALTH], ram[PROGRESS], ram[SCORE] = 3, 3, 1, 10
        self.memory["TINY"][:] = bytes((255, 0, 51, 102))
        self.memory["WORK"][0] = 255
        self.script = dict(script or {})
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[dict[str, bytes], int]] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        regions = tuple(MemoryRegion(n, s, writable=n != "ROM") for n, s in self.AREAS)
        return Capabilities(frozenset(Capability), regions, (LEFT, RIGHT, STOP))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return PUPPET

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            if RIGHT in self.held:
                self.memory["RAM"][MOVED] += 1
            for address, value in self.script.get(self.frame, {}).items():
                self.memory["RAM"][address] = value

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.memory[region][address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.memory[region][address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"p{self.made}")
        self.states[handle.id] = ({k: bytes(v) for k, v in self.memory.items()}, self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        memory, self.frame = self.states[handle.id]
        for name, data in memory.items():
            self.memory[name][:] = data

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def seen_twice(subject: str, claim: str, details: Mapping[str, object]) -> Finding:
    evidence = tuple(
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(k),), details=details)
        for k in (1, 2)
    )
    return Finding(subject, claim, Confidence.HIGH, evidence)


def at(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def puppet_notebook() -> Notebook:
    """Lives, health, a progress value seen from 1 to 3, the game score, a control test that
    moved RAM 0x0005 with Right, and Stop found to stop the game."""
    book = Notebook(PUPPET)
    for address, low in ((LIVES, 1), (HEALTH, 0)):
        seen = at(address, kind="bounded value", min=low, max=3)
        book.record(seen_twice(f"RAM 0x{address:04X}", f"from {low} to 3", seen))
    for role, address in ((Role.LIVES, LIVES), (Role.HEALTH, HEALTH)):
        details = at(address, named=f"RAM 0x{address:04X}", role=role.value)
        evidence = (Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, details=details),)
        book.record(Finding(role.subject, f"it is {role.value}", Confidence.CONFIRMED, evidence))
    book.record(
        seen_twice(
            "RAM 0x0002", "it takes 3 values", at(PROGRESS, kind="bounded value", min=1, max=3)
        )
    )
    book.record(
        seen_twice("progress: RAM 0x0002", "looks like progress", at(PROGRESS, kind="progress"))
    )
    book.record(
        seen_twice(
            GAME_SCORE,
            "RAM 0x0003: never went down",
            at(SCORE, kind="game score", value_subject="RAM 0x0003"),
        )
    )
    control: dict[str, object] = {"button": "Right", "touched": [["RAM", MOVED]]}
    book.record(seen_twice("control: Right", "Right moves RAM 0x0005", control))
    stops = Evidence(EvidenceKind.EXPERIMENT, "tried", trials=2, details={"stops": ("Stop",)})
    book.record(Finding(STOP_BUTTONS, "Stop stops the game", Confidence.CONFIRMED, (stops,)))
    return book


def puppet(script: Mapping[int, Mapping[int, int]] | None = None) -> tuple[Puppet, Notebook]:
    game = Puppet(script)
    game.connect()
    return game, puppet_notebook()


# --- D1: the environment ----------------------------------------------------------------------


def test_d1_actions_never_hold_a_stop_button() -> None:
    game, book = puppet()
    env = GameEnvironment(game, book, start=game.save_state(), action_frames=2)
    names = [o.name for o in env.options]
    assert names == ["nothing", "hold Left", "hold Right", "hold Left+Right"]
    assert not any("Stop" in n for n in names)
    assert all(len(o.steps) == 2 for o in env.options)


def test_d1_the_observation_is_the_areas_then_the_values_then_the_last_action() -> None:
    game, book = puppet()
    env = GameEnvironment(game, book, start=game.save_state(), action_frames=2)
    # RAM holds the named values (first); then the other writable areas smallest first while
    # they fit: TINY (4) and WORK (8); BIG (4096) doesn't fit any more; ROM isn't writable.
    assert env.spec.areas == (("RAM", 16), ("TINY", 4), ("WORK", 8))
    assert [v.label for v in env.spec.values] == [
        "lives",
        "health",
        "progress: RAM 0x0002",
        "game score",
    ]
    names = env.spec.names()
    assert len(names) == 16 + 4 + 8 + 4 + 4 == env.spec.size
    assert names[:2] == ("RAM 0x0000", "RAM 0x0001")
    assert names[16:18] == ("TINY 0x0000", "TINY 0x0001")
    assert names[28:] == (
        "value lives (RAM 0x0000)",
        "value health (RAM 0x0001)",
        "value progress: RAM 0x0002 (RAM 0x0002)",
        "value game score (RAM 0x0003)",
        "last action: nothing",
        "last action: hold Left",
        "last action: hold Right",
        "last action: hold Left+Right",
    )
    first = env.reset()
    expected = np.zeros(36)
    expected[:4] = np.array([3, 3, 1, 10]) / 255
    expected[16:20] = np.array([255, 0, 51, 102]) / 255
    expected[20] = 1.0
    # lives seen from 1 to 3, health from 0 to 3, progress from 1 to 3; the score's range isn't
    # recorded: 0 to 255
    expected[28:32] = [1.0, 1.0, 0.0, 10 / 255]
    assert np.array_equal(first, expected)
    after, _, _ = env.step(2)  # hold Right: RAM 0x0005 goes to 2
    expected[5] = 2 / 255
    expected[32:] = [0, 0, 1, 0]
    assert np.array_equal(after, expected)


def test_d1_each_part_of_the_attempt_score_by_hand() -> None:
    game, book = puppet(
        {
            2: {PROGRESS: 2},  # step 1: progress goes up
            4: {SCORE: 15},  # step 2: the score goes up
            6: {HEALTH: 2},  # step 3: health goes down
            # step 4: Right is held: RAM 0x0005 goes from 0 to 2, a new place
            10: {SCORE: 16, HEALTH: 1},  # step 5: both at once
            11: {PROGRESS: 1},  # step 6: progress drops back (a new game): nothing
            14: {LIVES: 2},  # step 7: lives go down: the attempt ends
        }
    )
    env = GameEnvironment(game, book, start=game.save_state(), action_frames=2)
    told: list[tuple[int, float]] = []
    env.on_attempt = lambda k, s: told.append((k, s))
    env.reset()
    rewards, dones = [], []
    for action in (0, 0, 0, 2, 0, 0, 0):
        _, reward, done = env.step(action)
        rewards.append(reward)
        dones.append(done)
    assert rewards == [1.0, 1.0, -1.0, 0.01, 0.0, 0.0, -5.0]
    assert dones == [False] * 6 + [True]
    assert NEW_PLACE_REWARD == 0.01
    assert LIVES_PENALTY == -5.0
    assert len(told) == 1
    assert told[0][0] == 1
    assert told[0][1] == pytest.approx(-3.99)
    assert env.attempts == [pytest.approx(-3.99)]
    # a new attempt from the start (the script played out): the place seen before earns
    # nothing now
    game.script = {}
    env.reset()
    _, reward, _ = env.step(2)
    assert reward == 0.0
    _, reward, _ = env.step(2)  # RAM 0x0005 goes to 4: new over the whole practice
    assert reward == 0.01


def test_t743_the_game_part_is_each_attempts_rewards_without_the_new_place_bonus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC 6: the same script as the attempt score's parts by hand; the game part leaves out
    only the bonus for new places, and keeps the game's end."""
    game, book = puppet(
        {
            2: {PROGRESS: 2},  # +1
            4: {SCORE: 15},  # +1
            6: {HEALTH: 2},  # -1
            # step 4: Right is held: a new place (+0.01, the bonus)
            10: {SCORE: 16, HEALTH: 1},  # +1 -1
            14: {LIVES: 2},  # -5: the attempt ends
        }
    )
    env = GameEnvironment(game, book, start=game.save_state(), action_frames=2)
    env.reset()
    rewards = [env.step(action)[1] for action in (0, 0, 0, 2, 0, 0, 0)]
    assert rewards == [1.0, 1.0, -1.0, 0.01, 0.0, 0.0, -5.0]
    assert env.attempts == [pytest.approx(-3.99)]
    assert env.game_attempts == [pytest.approx(-4.0)]
    # A second attempt: one new place (+0.01) and the game ends at its fourth in-play check
    # without control (-5).
    # Updated on purpose by T-748b (the game is lost only when control stays away at four
    # checks in a row). The old lines were:
    #     monkeypatch.setattr(learning_module, "in_play", lambda *_: False)
    #     env.reset()
    #     _, first, _ = env.step(2)  # RAM 0x0005 goes to 2: seen before, nothing
    #     _, second, done = env.step(2)  # to 4, new; the check finds the game ended
    #     assert (first, second, done) == (0.0, 0.01 + LIVES_PENALTY, True)
    game.script = {}
    monkeypatch.setattr(learning_module, "PLAY_CHECK", 4)
    env.sign = (("RAM", MOVED, "Right", "Left"),)
    # Updated on purpose by T-748b2 (``Control`` has ``alive``; practice hands ``control`` the
    # least alive, a keyword, and asks it at the first start with a sign too). The old line was:
    #     monkeypatch.setattr(learning_module, "control", lambda *_: Control(0, 1))
    monkeypatch.setattr(learning_module, "control", lambda *_, **__: Control(0, 1, 0))
    env.reset()
    _, first, _ = env.step(2)  # RAM 0x0005 goes to 2: seen before, nothing
    _, second, done = env.step(2)  # to 4, new; the first check without control
    assert (first, second, done) == (0.0, 0.01, False)
    rest = [env.step(0)[1:] for _ in range(6)]  # nothing held: nothing new; checks 2 to 4
    assert rest == [(0.0, False)] * 5 + [(LIVES_PENALTY, True)]
    assert env.attempts == [pytest.approx(-3.99), pytest.approx(-4.99)]
    assert env.game_attempts == [pytest.approx(-4.0), pytest.approx(-5.0)]
    # Every attempt's score is its game part and its bonus for new places, no more.
    bonus = [0.01, 0.01]
    for score, part, extra in zip(env.attempts, env.game_attempts, bonus, strict=True):
        assert score == pytest.approx(part + extra)


def test_t743_practice_says_both_measures() -> None:
    """AC 6: the progress line, the finding and its evidence say the game part beside the
    attempt score."""
    game = connected()
    book = lab_notebook(game)
    told: list[str] = []
    practice = practise(
        game,
        CheatEngine(game),
        book,
        start=game.save_state(),
        frames=4000,
        episode_frames=800,
        progress=told.append,
    )
    count = len(practice.attempts)
    assert count == len(practice.game_attempts) >= 5
    games = practice.game_attempts
    for k, line in enumerate(told[1:], 1):
        assert line == attempt_text(k, practice.attempts[k - 1], games[k - 1], games[:k])
        assert f", game part {games[k - 1]:.2f} (best game part {max(games[:k]):.2f}" in line
    assert practice.game_best == max(games)
    assert practice.game_first_average == pytest.approx(sum(games[:10]) / len(games[:10]))
    assert practice.game_last_average == pytest.approx(sum(games[-10:]) / len(games[-10:]))
    (evidence,) = practice.finding.evidence
    assert evidence.details["game_first"] == practice.game_first_average
    assert evidence.details["game_last"] == practice.game_last_average
    assert evidence.details["game_best"] == practice.game_best
    assert practice.finding.claim == (
        f"the network's game part went from {practice.game_first_average:.2f} to "
        f"{practice.game_last_average:.2f} on average (first and last 10 of {count} attempts), "
        f"best {practice.game_best:.2f}; with the bonus for new places, which shrinks as fewer "
        f"places are new, its attempt score went from {practice.first_average:.2f} to "
        f"{practice.last_average:.2f}"
    )


def test_d1_with_a_cheat_on_a_fall_of_lives_doesnt_end_the_attempt_but_its_length_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Updated on purpose by T-736 (the planner's word of 7 December, step 3's speed): the
    cheat now stays on between actions. The old last line was ``assert not engine.any_on  # on
    only while the environment steps``; now the cheat is off and verified off at every in-play
    check, on an error and at the end (of the attempt, and of practice), each checked here."""
    game, book = puppet({4: {LIVES: 2}})
    engine = CheatEngine(game)
    cheat = infinite_lives(book)
    assert cheat is not None
    verified: list[bool] = []  # whether a cheat was on as each verification was made
    real_verify = engine.verify_off

    def verify(proof: object) -> None:
        verified.append(engine.any_on)
        real_verify(proof)  # type: ignore[arg-type]

    monkeypatch.setattr(engine, "verify_off", verify)
    env = GameEnvironment(
        game,
        book,
        start=game.save_state(),
        action_frames=2,
        episode_frames=6,
        cheat=cheat,
        engine=engine,
    )
    env.reset()
    results = []
    on_between = []
    for _ in range(3):
        results.append(env.step(0)[1:])
        on_between.append(engine.any_on)
    # the script drops lives at the end of frame 4: the fall is scored, but with the cheat on
    # the attempt goes on (and the cheat puts lives back before the next frame); it ends after
    # its 6 frames
    assert results == [(0.0, False), (-5.0, False), (0.0, True)]
    assert on_between == [True, True, False]  # on between actions; off at the attempt's end
    assert verified == [False]  # and verified off there
    # every in-play check (here every 2 frames): off and verified off before it looks
    monkeypatch.setattr(learning_module, "PLAY_CHECK", 2)
    env.sign = (("RAM", MOVED, "Right", "Left"),)
    checked: list[bool] = []

    # Updated on purpose by T-748b: practice asks ``control`` where it asked ``in_play``; the
    # old line spied on "in_play" the same way.
    # Updated on purpose by T-748b2: ``control`` gets the least alive as a keyword, and is asked
    # once more, at the first start with the sign, for that least (the cheat off there too). The
    # old lines were:
    #     monkeypatch.setattr(learning_module, "control", lambda *_: checked.append(engine.any_on))
    #     ...
    #     assert checked == [False, False]
    def spy(*_: object, **__: object) -> Control:
        checked.append(engine.any_on)
        return Control(0, 1, 0)

    monkeypatch.setattr(learning_module, "control", spy)
    env.reset()
    env.step(0)
    env.step(0)
    assert checked == [False, False, False]
    assert verified == [False] * 3
    # an error while the game plays: off and verified off before it reaches the caller
    env.reset()
    env.sign = ()
    env.step(0)
    assert engine.any_on
    with monkeypatch.context() as broken:  # undone on leaving: the game plays again
        broken.setattr(game, "_do_advance_frames", lambda _count: 1 / 0)
        with pytest.raises(AdapterError):
            env.step(0)
    assert not engine.any_on
    assert verified == [False] * 4
    # the end of practice (``finish``): off and verified off
    env.reset()
    env.step(0)
    assert engine.any_on
    env.finish()
    assert not engine.any_on
    assert verified == [False] * 5


def test_d1_bad_arguments_refused() -> None:
    game, book = puppet()
    start = game.save_state()
    with pytest.raises(InvalidValueError):
        GameEnvironment(game, "book", start=start)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        GameEnvironment(game, book, start="s")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        GameEnvironment(game, book, start=start, action_frames=0)
    cheat = infinite_lives(book)
    with pytest.raises(InvalidValueError, match="cheat engine"):
        GameEnvironment(game, book, start=start, cheat=cheat)
    env = GameEnvironment(game, book, start=start)
    with pytest.raises(InvalidValueError, match="reset"):
        env.step(0)
    env.reset()
    for bad in (-1, 4, True, 1.0):
        with pytest.raises(InvalidValueError):
            env.step(bad)  # type: ignore[arg-type]
    other = ObservationSpec((), (), ("nothing",))
    with pytest.raises(InvalidValueError, match="moves"):
        GameEnvironment(game, book, start=start, spec=other)


def test_the_observation_spec_is_kept_as_plain_data() -> None:
    game, book = puppet()
    spec = observation_spec(game, book, ("nothing", "hold Left"))
    again = ObservationSpec.from_data(spec.to_data())
    assert again == spec
    assert again.names() == spec.names()
    with pytest.raises(InvalidValueError):
        ObservationSpec.from_data({"areas": [["RAM"]]})


# --- D2: practice without a cheat writes nothing and puts the game back -------------------------


def test_d2_practice_without_a_cheat_writes_nothing_and_puts_the_game_back() -> None:
    game = connected()
    book = lab_notebook(game)
    engine = CheatEngine(game)
    start = game.save_state()
    game.set_buttons([Button("Right")])
    game.advance_frames(7)  # somewhere other than the start
    before = (bytes(game.ram), game.frame, len(game.write_log), len(game.states))
    practice = practise(game, engine, book, start=start, frames=4000, seed=0)
    assert (bytes(game.ram), game.frame, len(game.write_log), len(game.states)) == before
    assert len(game.write_log) == 0
    assert game.held == frozenset()
    assert practice.frames == 4000
    assert not engine.any_on


def test_d2_memory_written_during_practice_without_a_cheat_is_refused() -> None:
    game = connected()
    book = lab_notebook(game)
    engine = CheatEngine(game)
    start = game.save_state()
    sneaky = Charger._tick

    def tick(self: Charger) -> None:
        sneaky(self)
        if self.frame == 100:
            self.write_memory("RAM", 9, b"\x01", source="sneaky")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Charger, "_tick", tick)
        with pytest.raises(InvalidValueError, match="written during practice without cheats"):
            practise(game, engine, book, start=start, frames=400, seed=0)


def test_t736_no_save_state_is_taken_or_loaded_with_the_cheat_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-736 (the planner's word of 7 December): with the cheat left on between actions, no
    save state is made, loaded or let go while it is on, the in-play checks included (they
    switch it off first), over a recorded practice in stretches on a game whose play sign is
    known and whose game ends."""
    game = connected(health_costs_lives=True)
    book = lab_notebook(game)
    engine = CheatEngine(game)
    start = game.save_state()
    cheat = infinite_lives(book)
    assert cheat is not None
    seen: list[tuple[str, bool]] = []
    for name in ("save_state", "load_state", "release_state"):
        real = getattr(game, name)

        def spied(*args: object, _name: str = name, _real: object = real) -> object:
            seen.append((_name, engine.any_on))
            return _real(*args)  # type: ignore[operator]

        monkeypatch.setattr(game, name, spied)
    checks: list[bool] = []
    # Updated on purpose by T-748b: practice asks ``control`` where it asked ``in_play``; the
    # old spy wrapped ``in_play`` (imported as understanding_in_play) the same way.
    real_control = understanding_control

    def control(*args: object, **kwargs: object) -> Control | None:
        checks.append(engine.any_on)
        return real_control(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(learning_module, "control", control)
    practice = practise(
        game,
        engine,
        book,
        start=start,
        frames=2_400,
        cheat=cheat,
        seed=0,
        stretch=600,
        look=lambda _env: False,
        record=True,
    )
    assert practice.frames >= 2_400
    assert len(checks) >= 7  # every 300 frames of each attempt
    assert not any(checks)
    assert {name for name, _ in seen} == {"save_state", "load_state", "release_state"}
    assert [entry for entry in seen if entry[1]] == []
    assert not engine.any_on


def test_practice_with_a_cheat_writes_only_through_it_and_verifies_it_off() -> None:
    game = connected()
    book = lab_notebook(game)
    engine = CheatEngine(game)
    start = game.save_state()
    cheat = try_cheat(game, engine, infinite_lives(book), frames=60).cheat  # type: ignore[arg-type]
    writes = len(game.write_log)
    practice = practise(game, engine, book, start=start, frames=800, cheat=cheat, seed=0)
    assert all(r.source == f"cheat:{cheat.id}" for r in game.write_log.records[writes:])
    assert len(game.write_log) > writes
    assert not engine.any_on
    assert practice.finding.subject == PRACTICE_WITH_CHEATS
    assert practice.finding.found_with_cheats
    assert book.get(PRACTICE_WITH_CHEATS) == practice.finding


# --- D3: practice raises the attempt score ----------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_d3_practice_raises_the_last_10_average_above_the_first_10(seed: int) -> None:
    game = connected()
    book = lab_notebook(game)
    engine = CheatEngine(game)
    told: list[str] = []
    practice = practise(
        game,
        engine,
        book,
        start=game.save_state(),
        frames=160_000,
        seed=seed,
        episode_frames=800,
        progress=told.append,
    )
    assert len(practice.attempts) >= 20
    assert practice.first_average is not None
    assert practice.last_average is not None
    assert practice.last_average > practice.first_average + 2.0, practice.finding.claim
    assert practice.best is not None
    assert practice.best >= max(practice.attempts[:10]) + 2.0
    # what it says after each attempt, and the finding
    assert told[0] == "practice: starting a new network (no network is kept for this game yet)"
    # T-743: each line says the attempt's game part too (was ``attempt_text(k, s,
    # practice.attempts[:k])``).
    games = practice.game_attempts
    assert told[1:] == [
        attempt_text(k, s, games[k - 1], games[:k]) for k, s in enumerate(practice.attempts, 1)
    ]
    finding = book.get(PRACTICE)
    assert finding is practice.finding
    assert finding.confidence is Confidence.MEDIUM
    (evidence,) = finding.evidence
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert evidence.trials == len(practice.attempts)
    assert not evidence.with_cheats
    assert evidence.details["frames"] == 160_000
    assert evidence.details["attempts"] == len(practice.attempts)
    assert evidence.details["first_average"] == practice.first_average
    assert evidence.details["last_average"] == practice.last_average
    assert evidence.details["best"] == practice.best


def test_the_attempt_text_and_the_finding_by_hand() -> None:
    """T-743 changed the words (old texts: "practice attempt 3: attempt score 1.50 (best 1.50,
    last 10 average -1.17)" and "practice attempt 12: attempt score 11.00 (best 11.00, last 10
    average 6.50)"; old claim: "the network's attempt score went from S to S on average (first
    and last 10 of 1 attempts), best S"): the best and the average are now the game part's."""
    assert attempt_text(3, 1.51, 1.5, [0.0, -5.0, 1.5]) == (
        "practice attempt 3: attempt score 1.51, game part 1.50 (best game part 1.50, last 10 "
        "average -1.17)"
    )
    games = [float(k) for k in range(12)]
    assert attempt_text(12, 11.2, 11.0, games) == (
        "practice attempt 12: attempt score 11.20, game part 11.00 (best game part 11.00, last "
        "10 average 6.50)"
    )
    game = connected()
    book = lab_notebook(game)
    practice = practise(game, CheatEngine(game), book, start=game.save_state(), frames=400)
    count = len(practice.attempts)
    assert count == 1  # the attempt still under way when practice ended
    score = practice.attempts[0]
    (game_part,) = practice.game_attempts
    assert practice.finding.claim == (
        f"the network's game part went from {game_part:.2f} to {game_part:.2f} on average "
        f"(first and last 10 of 1 attempts), best {game_part:.2f}; with the bonus for new "
        f"places, which shrinks as fewer places are new, its attempt score went from "
        f"{score:.2f} to {score:.2f}"
    )
    assert practice.finding.evidence[0].summary == (
        f"practised 1 attempt over 400 frames: attempt score {score:.2f} on average over the "
        f"first 10, {score:.2f} over the last 10, best {score:.2f}"
    )


# --- D4 and F1: the network kept beside the notebook ------------------------------------------


def test_d4_the_network_is_kept_and_training_carries_on(tmp_path: Path) -> None:
    game = connected()
    book = lab_notebook(game)
    engine = CheatEngine(game)
    start = game.save_state()
    with GameStore(tmp_path, game.game_id()) as store:
        assert store.load_network() is None
        first = practise(game, engine, book, start=start, frames=4400, store=store, seed=0)
        assert first.fresh == "no network is kept for this game yet"
        kept = store.load_network()
        assert kept is not None
        assert kept == first.network.to_bytes()
        steps = first.network.adam.t
        told: list[str] = []
        second = practise(
            game, engine, book, start=start, frames=4400, store=store, seed=1, progress=told.append
        )
        assert second.fresh is None
        assert not any(t.startswith("practice: starting a new network") for t in told)
        # it carried on from the kept network: Adam's steps went on counting from there
        assert second.network.adam.t > steps
        assert second.network.seed == first.network.seed == 0
        assert store.load_network() == second.network.to_bytes()


def test_d4_a_stale_layout_starts_fresh_and_says_so(tmp_path: Path) -> None:
    game = connected()
    book = lab_notebook(game, score=False)  # no game score yet
    engine = CheatEngine(game)
    start = game.save_state()
    with GameStore(tmp_path, game.game_id()) as store:
        practise(game, engine, book, start=start, frames=400, store=store)
        richer = lab_notebook(game)  # now the game score is named: one more input
        told: list[str] = []
        again = practise(
            game, engine, richer, start=start, frames=400, store=store, progress=told.append
        )
        why = (
            "the kept network can't be used: the kept network's inputs don't match: 25 kept, "
            "26 now; 1 not in the kept network (first: 'value game score (RAM 0x0009)')"
        )
        assert again.fresh == why
        assert told[0] == f"practice: starting a new network ({why})"
        assert Network.from_bytes(store.load_network() or b"").inputs == again.network.inputs


def test_f1_the_network_file_is_beside_the_notebook_and_written_whole(tmp_path: Path) -> None:
    game = connected()
    with GameStore(tmp_path, game.game_id()) as store:
        assert store.path == tmp_path / f"{game.game_id().key}.sqlite"
        assert store.network_path == tmp_path / f"{game.game_id().key}.network.npz"
        store.save_network(b"first")
        assert store.network_path.read_bytes() == b"first"
        # was: these two files and nothing else, before the notebook kept its latest findings in
        # a second file while it is open (T-797): SQLite's own two may be there as well.
        its_own = {store.path.name + "-wal", store.path.name + "-shm"}
        assert {p.name for p in tmp_path.iterdir()} - its_own == {
            store.path.name,
            store.network_path.name,
        }

        def broken(_src: object, _dst: object) -> None:
            raise OSError("disk full")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "replace", broken)
            with pytest.raises(StorageError, match="can't keep the network"):
                store.save_network(b"second")
        assert store.load_network() == b"first"  # the old one stands whole
        assert not (tmp_path / f"{store.network_path.name}.part").exists()
        with pytest.raises(InvalidValueError):
            store.save_network(b"")


def test_practise_bad_arguments_refused() -> None:
    game = connected()
    book = lab_notebook(game)
    engine = CheatEngine(game)
    start = game.save_state()
    for kwargs in (
        {"frames": 0},
        {"frames": 100, "stretch": 200},
        {"frames": 100, "progress": "loud"},
        {"frames": 100, "store": "here"},
        {"frames": 100, "network": "net"},
        {"frames": 100, "seed": "0"},
    ):
        with pytest.raises(InvalidValueError):
            practise(game, engine, book, start=start, **kwargs)
    with pytest.raises(InvalidValueError):
        practise(game, "engine", book, start=start, frames=100)  # type: ignore[arg-type]
    cheat = try_cheat(game, engine, infinite_lives(book), frames=60).cheat  # type: ignore[arg-type]
    engine.switch_on(cheat)
    with pytest.raises(InvalidValueError, match="off first"):
        practise(game, engine, book, start=start, frames=100)
    engine.all_off()


def test_practise_in_stretches_asks_after_each_and_stops_when_told() -> None:
    game = connected()
    book = lab_notebook(game)
    engine = CheatEngine(game)
    looked: list[int] = []

    def look(env: GameEnvironment) -> bool:
        looked.append(env.played)
        return len(looked) == 3

    practice = practise(
        game,
        engine,
        book,
        start=game.save_state(),
        frames=1000,
        stretch=100,
        look=look,
        record=True,
        episode_frames=1000,
    )
    assert looked == [100, 200, 300]
    assert practice.frames == 300
    assert [len(r) for r in practice.recordings] == [301]  # one attempt, recorded unbroken
    looked.clear()

    def never(env: GameEnvironment) -> bool:
        looked.append(env.played)
        return False

    practice = practise(
        game,
        engine,
        book,
        start=game.save_state(),
        frames=1000,
        stretch=300,
        look=never,
    )
    assert looked == [300, 600, 900]  # the next stretch would have gone past 1000
    assert practice.frames == 900


def test_a_network_given_carries_on_when_it_sees_the_game_the_same_way() -> None:
    game = connected()
    book = lab_notebook(game)
    engine = CheatEngine(game)
    start = game.save_state()
    first = practise(game, engine, book, start=start, frames=4400)
    again = practise(game, engine, book, start=start, frames=400, network=first.network)
    assert again.fresh is None
    assert again.network is first.network
    other = practise(
        game,
        engine,
        lab_notebook(game, score=False),
        start=start,
        frames=400,
        network=first.network,
    )
    assert other.fresh == "the network from before sees the game another way"
    assert other.network is not first.network
