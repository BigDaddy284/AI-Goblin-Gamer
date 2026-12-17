"""T-751b: the seven steps start where the user handed the game over, and end back there.

Step 2 tells the adapter the game is handed over (``take_over``), checks it can steer the game
there (``hand_over``) and starts from that moment: no power-on, no way-in search. A go's end in
the setback finder puts the game back there with nothing pressed. However the lab's work ends,
the game is put back at the starting point, with a history nothing was written in.

The tests stand in for the user (``bring_to_play``). Every game is scripted in the tests or is
the practice game through its adapter: nothing in it is any real game's.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from hand_over import COUNT, Goes, bring_to_play

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.cheats import Cheat, CheatEngine, CheatKind
from ai_goblin_gamer.core import Button, Frame, InvalidValueError
from ai_goblin_gamer.player import demonstration
from ai_goblin_gamer.player.demonstration import (
    NOW_HAND_OVER,
    DemoSettings,
    StepOutcome,
    demonstrate,
    no_sign_line,
)
from ai_goblin_gamer.understanding import (
    HAND_LOOKS,
    PLAY_START,
    SETBACK,
    Confidence,
    Notebook,
    PlayStart,
    learn_controls,
    measure_escapes,
    starting,
)
from ai_goblin_gamer.understanding import hand_over as hand_over_of_the_lab
from ai_goblin_gamer.understanding.starting import NEAR_STEP
from practice_adapter import PracticeAdapter

SMALL = DemoSettings(
    far=False,  # T-755b: today's steps, as this test pins them
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,
    reach_most=60,
    setback_rounds=(1_000,),
)


class Logged(PracticeAdapter):
    """The practice game, every request to the emulator kept in order by its name."""

    def __init__(self, seed: int = 13) -> None:
        super().__init__(seed)
        self.asked: list[str] = []
        self.fail_loads = False

    def _do_power_on(self) -> None:
        self.asked.append("power_on")
        super()._do_power_on()

    def _do_take_over(self) -> None:
        self.asked.append("take_over")
        super()._do_take_over()

    def _do_advance_frames(self, count: int) -> None:
        self.asked.append("advance_frames")
        super()._do_advance_frames(count)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.asked.append("read_memory")
        return super()._do_read_memory(region, address, length)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.asked.append("set_buttons")
        super()._do_set_buttons(pressed)

    def _do_save_state(self) -> StateHandle:
        self.asked.append("save_state")
        return super()._do_save_state()

    def _do_load_state(self, handle: StateHandle) -> None:
        self.asked.append("load_state")
        if self.fail_loads:
            raise OSError("the emulator would not load")
        super()._do_load_state(handle)

    def _do_current_frame(self) -> Frame:
        self.asked.append("current_frame")
        return super()._do_current_frame()

    def memory(self) -> bytes:
        return bytes(self._game.ram)


def brought(seed: int = 13) -> tuple[Logged, PlayStart]:
    game = Logged(seed)
    way = bring_to_play(game)  # the test stands in for the user
    assert way is not None
    return game, way


# --- AC 7 ---------------------------------------------------------------------------------------


class Seen:
    """What the test sees of step 2 and after: the hand-over, and the start each step is
    handed."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, game: Logged) -> None:
        self.handed: list[PlayStart] = []
        self.handed_at: list[int] = []  # the requests made before the hand-over was checked
        self.starts: dict[str, list[StateHandle]] = {}
        self.said: list[str] = []
        self.said_at: list[int] = []
        self.start: list[StateHandle] = []  # the starting point step 2 saved
        views = demonstration._leave_out_views

        def leave_out(state: Any) -> str:  # the first thing after the start is saved
            self.start.append(state.start)
            return views(state)

        monkeypatch.setattr(demonstration, "_leave_out_views", leave_out)
        real = hand_over_of_the_lab

        def hand_over(adapter: Any, **kwargs: Any) -> PlayStart:
            self.handed_at.append(len(game.asked))
            found: PlayStart = real(adapter, **kwargs)
            self.handed.append(found)
            return found

        monkeypatch.setattr(demonstration, "hand_over", hand_over)
        for name in ("practise", "reach_further", "attempt"):
            self._spy(monkeypatch, name)
        escapes = measure_escapes

        def measured(adapter: Any, book: Any, start: StateHandle, *args: Any) -> Any:
            self.starts.setdefault("measure_escapes", []).append(start)
            return escapes(adapter, book, start, *args)

        monkeypatch.setattr(demonstration, "measure_escapes", measured)

    def _spy(self, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        real = getattr(demonstration, name)

        def spied(*args: Any, **kwargs: Any) -> Any:
            self.starts.setdefault(name, []).append(kwargs["start"])
            return real(*args, **kwargs)

        monkeypatch.setattr(demonstration, name, spied)

    def say(self, game: Logged) -> Any:
        def said(text: str) -> None:
            self.said.append(text)
            self.said_at.append(len(game.asked))

        return said


def test_ac7_the_steps_start_at_the_hand_over_with_no_power_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game, way = brought()
    frame, memory = game.current_frame().number, game.memory()
    game.asked.clear()
    seen = Seen(monkeypatch, game)
    result = demonstrate(game, settings=SMALL, say=seen.say(game))
    # take_over asked once, and before anything else is asked of the game in step 2
    assert game.asked.count("take_over") == 1
    step_1_said = seen.said_at[0]
    assert game.asked[step_1_said] == "take_over"
    assert "power_on" not in game.asked
    # the hand-over checked right after it, at the moment the user brought the game to
    assert seen.handed_at == [step_1_said + 1]
    (found,) = seen.handed
    assert found.handed_over
    assert found.start.number == frame
    assert found.waited == 0  # the practice game shows play where the search ends
    assert found.opposed == way.opposed
    # step 2's first line and the "how play starts" finding are the hand-over's
    mapped = result.steps[1].text().splitlines()
    assert mapped[1] == f"   started where the user handed the game over (frame {frame})"
    book = result.notebook
    assert book is not None
    start = book.get(PLAY_START)
    assert start is not None
    assert start.claim == found.to_finding().claim
    assert start.claim.startswith(f"handed over by the user at frame {frame}")
    assert PlayStart.from_finding(start) == found
    # the starting point: saved at the hand-over moment, its memory the user's
    (handle,) = seen.start
    assert all(starts == [handle] * len(starts) for starts in seen.starts.values())
    assert set(seen.starts) >= {"practise", "reach_further", "measure_escapes"}
    game.load_state(handle)
    assert game.memory() == memory


def test_ac7_a_hand_over_that_waits_starts_where_it_waited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game, _ = brought()
    frame = game.current_frame().number
    real = learn_controls
    calls: list[int] = []

    def blind_first(adapter: Any, **kwargs: Any) -> Any:
        calls.append(1)
        found = real(adapter, **kwargs)
        return () if len(calls) == 1 else found  # nothing steers at the first look

    monkeypatch.setattr(starting, "learn_controls", blind_first)
    seen = Seen(monkeypatch, game)
    result = demonstrate(game, settings=SMALL)
    (found,) = seen.handed
    assert found.waited == NEAR_STEP
    assert found.reached.number == frame + NEAR_STEP
    assert result.steps[1].text().splitlines()[1] == (
        f"   started where the user handed the game over (frame {frame}); waited {NEAR_STEP} "
        "frames of nothing until a held button moved something"
    )
    (handle,) = seen.start
    assert {h for handles in seen.starts.values() for h in handles} == {handle}
    assert game.state_history(handle).clean_start
    game.load_state(handle)
    assert game.current_frame().number == frame + NEAR_STEP


# --- AC 8 ---------------------------------------------------------------------------------------


def test_ac8_no_sign_at_the_hand_over_stops_step_2_with_one_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = Logged(13)
    game.connect()
    game.power_on()  # the user left the game on its title screen
    frame, memory = game.current_frame().number, game.memory()
    looks: list[int] = []
    real = learn_controls

    def counted(adapter: Any, **kwargs: Any) -> Any:
        looks.append(adapter.current_frame().number)
        return real(adapter, **kwargs)

    monkeypatch.setattr(starting, "learn_controls", counted)
    played: list[str] = []
    for name in ("find_setback", "practise", "explore_inputs", "map_game"):
        monkeypatch.setattr(
            demonstration,
            name,
            lambda *a, _n=name, **k: played.append(_n),
        )
    texts: list[str] = []
    result = demonstrate(game, settings=SMALL, now=texts.append)
    outcomes = [s.outcome for s in result.steps]
    assert outcomes == [StepOutcome.DONE, StepOutcome.NOT_DONE] + [StepOutcome.SKIPPED] * 5
    assert result.steps[1].lines == (no_sign_line(frame),)
    assert no_sign_line(frame) == (
        f"the lab can't see that it steers anything where the game was handed over (frame "
        f"{frame}): at 7 moments over 300 frames no held button raises a value another lowers. "
        "Hand the game over at a moment where the player can move, such as the start of a "
        "level or of a life, and press Take over from here again."
    )
    assert (HAND_LOOKS, (HAND_LOOKS - 1) * NEAR_STEP) == (7, 300)
    assert len(looks) == HAND_LOOKS
    assert played == []
    book = result.notebook
    assert book is not None
    start = book.get(PLAY_START)
    assert start is not None
    assert start.confidence is Confidence.UNKNOWN
    assert book.get(SETBACK) is None
    assert len(game.write_log) == 0
    assert game.current_frame().number == frame
    assert game.memory() == memory
    assert game._held == ()
    assert texts == ["step 1 of 7: connecting to the emulator", NOW_HAND_OVER]
    assert "power_on" not in game.asked[1:]


# --- AC 9: the finder goes back to the start ----------------------------------------------------


def test_ac9_step_2_confirms_a_count_that_ends_the_go(monkeypatch: pytest.MonkeyPatch) -> None:
    game = Goes(hazard=64)  # a count of three, lost by walking into a hazard
    game.connect()
    said: list[str] = []

    class EnoughError(Exception):
        pass

    def look(_book: Notebook) -> None:
        if len(said) == 2:
            raise EnoughError

    settings = DemoSettings(
        explore_frames=60,
        limit_frames=20,
        reach_frames=60,
        attempt_frames=60,
        tries=1,
        practise_frames=200,
        reach_most=60,
        setback_rounds=(6_000, 6_000),
    )
    with pytest.raises(EnoughError):
        demonstrate(game, settings=settings, say=said.append, look=look)
    lines = said[1].splitlines()
    setback = next(line for line in lines if "what goes down at a setback" in line)
    assert f"RAM 0x{COUNT:04X} goes down at a setback: " in setback
    assert " and at 3 of the 3 times a go ended, and changed " in setback
    assert setback.endswith("[confirmed, 2 pieces of evidence]")
    assert game.started_by_press == 0
    assert game.a_waiting == 0
    assert game.powered == 0


# --- AC 9a: back at the start -------------------------------------------------------------------


class StopError(Exception):
    """Stop pressed in the window."""


def at_start_after(
    game: Logged, frame: int, memory: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    assert game.current_frame().number == frame
    assert game.memory() == memory
    history = game.history
    assert history.handed_over
    assert history.clean
    assert history.clean_start
    assert game._held == ()
    assert f"The game is back at the starting point (frame {frame})" in caplog.text
    game.take_over()  # allowed again


def wrote(game: Logged) -> bool:
    return len(game.write_log) > 0


@pytest.mark.parametrize("how", ["step 2 not done", "later step not done", "stopped", "error"])
def test_ac9a_the_game_is_put_back_at_the_start_however_the_work_ends(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, how: str
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    game, _ = brought()
    frame, memory = game.current_frame().number, game.memory()
    if how == "step 2 not done":
        monkeypatch.setattr(demonstration, "map_game", lambda *a, **k: None)
        monkeypatch.setattr(demonstration, "find_setback", lambda *a, **k: None)

        def limits(adapter: Any, engine: Any, book: Any, **_: Any) -> None:
            _write_with_a_cheat(adapter, engine)  # as testing limits with cheats would

        monkeypatch.setattr(demonstration, "check_limits", limits)
        result = demonstrate(game, settings=SMALL)
        assert result.steps[1].outcome is StepOutcome.NOT_DONE
    elif how == "later step not done":

        def careless(state: demonstration._Run) -> bool:
            assert wrote(game)  # step 3 wrote with its cheat
            return state.add(StepOutcome.NOT_DONE, "not done here")

        monkeypatch.setattr(demonstration, "_cheats_off", careless)
        monkeypatch.setattr(demonstration, "_reach", _reach_that_writes)
        result = demonstrate(game, settings=SMALL)
        assert [s.outcome for s in result.steps][:4] == [
            StepOutcome.DONE,
            StepOutcome.DONE,
            StepOutcome.DONE,
            StepOutcome.NOT_DONE,
        ]
    elif how == "stopped":
        said: list[str] = []

        def watch(_frame: Frame, _count: int) -> None:
            if len(said) == 2 and wrote(game):
                raise StopError

        game.watch_frames(watch)
        with pytest.raises(StopError):
            demonstrate(game, settings=SMALL, say=said.append)
        game.watch_frames(None)
    else:

        def broken(state: demonstration._Run) -> bool:
            _reach_that_writes(state)
            raise RuntimeError("something broke")

        monkeypatch.setattr(demonstration, "_reach", broken)
        with pytest.raises(RuntimeError, match="something broke"):
            demonstrate(game, settings=SMALL)
    assert wrote(game)  # writes were made during the work
    at_start_after(game, frame, memory, caplog)


def _write_with_a_cheat(adapter: Any, engine: Any) -> None:
    """A byte held by a cheat for two frames, then every cheat off."""
    region = adapter.capabilities.regions[0].name
    cheat = Cheat("t751b-test", CheatKind.HOLD, region, 0, b"\x01", f"{region} 0x0000", "keep it")
    engine.switch_on(cheat)
    adapter.advance_frames(2)
    engine.all_off()


def _reach_that_writes(state: demonstration._Run) -> bool:
    """Step 3 as a cheat would: a value written, then done."""
    assert state.engine is not None
    _write_with_a_cheat(state.adapter, state.engine)
    return state.add(StepOutcome.DONE, "wrote with a cheat")


def test_ac9a_every_step_done_ends_at_the_start(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    game, _ = brought()
    frame, memory = game.current_frame().number, game.memory()
    # T-755b: today's steps, as this test pins them
    result = demonstrate(game, settings=DemoSettings(far=False))
    assert result.complete, result.report()
    assert wrote(game)
    at_start_after(game, frame, memory, caplog)


def test_ac9a_a_load_that_fails_is_logged_and_changes_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    game, _ = brought()

    def careless(state: demonstration._Run) -> bool:
        game.fail_loads = True  # from here on the emulator won't load
        return state.add(StepOutcome.NOT_DONE, "not done here")

    monkeypatch.setattr(demonstration, "_reach", careless)
    result = demonstrate(game, settings=SMALL)
    game.fail_loads = False
    assert [s.outcome for s in result.steps][2] is StepOutcome.NOT_DONE
    assert [s.outcome for s in result.steps][3:] == [StepOutcome.SKIPPED] * 4
    assert "The game could not be put back at the starting point: " in caplog.text
    assert "The game is back at the starting point" not in caplog.text
    # an error raised: the same error, with the load failing too
    game2, _ = brought()

    def broken(_state: demonstration._Run) -> bool:
        game2.fail_loads = True
        raise RuntimeError("something broke")

    monkeypatch.setattr(demonstration, "_reach", broken)
    with pytest.raises(RuntimeError, match="something broke"):
        demonstrate(game2, settings=SMALL)


@pytest.mark.parametrize("how", ["no starting point: step 1", "no starting point: no sign"])
def test_ac9a_without_a_starting_point_nothing_is_loaded(
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    game = Logged(13)
    if how.endswith("step 1"):
        game.inject("connect")  # step 1 fails
        result = demonstrate(game, settings=SMALL)
        assert result.steps[0].outcome is StepOutcome.NOT_DONE
        assert "load_state" not in game.asked
        return
    game.connect()
    game.power_on()  # left on its title: no sign
    real = hand_over_of_the_lab
    after: list[int] = []

    def hand_over(adapter: Any, **kwargs: Any) -> PlayStart:
        found: PlayStart = real(adapter, **kwargs)
        after.append(len(game.asked))
        return found

    monkeypatch.setattr(demonstration, "hand_over", hand_over)
    result = demonstrate(game, settings=SMALL)
    assert result.steps[1].outcome is StepOutcome.NOT_DONE
    assert "load_state" not in game.asked[after[0] :]


def test_ac9a_bad_known_is_still_refused() -> None:
    with pytest.raises(InvalidValueError, match="known must be a Notebook"):
        demonstrate(Logged(13), known={"how play starts": "press Start"})  # type: ignore[arg-type]


def test_ac9a_the_start_is_loaded_after_the_cheats_are_off_and_no_button_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game, _ = brought()
    order: list[str] = []
    real_off = CheatEngine.all_off

    def all_off(engine: CheatEngine) -> Any:
        order.append("cheats off")
        return real_off(engine)

    monkeypatch.setattr(CheatEngine, "all_off", all_off)
    real_load, real_buttons = game.load_state, game.set_buttons

    def load(handle: StateHandle) -> None:
        order.append("load")
        real_load(handle)

    def buttons(pressed: Any) -> None:
        order.append("buttons" if tuple(pressed) else "no button")
        real_buttons(pressed)

    monkeypatch.setattr(game, "load_state", load)
    monkeypatch.setattr(game, "set_buttons", buttons)

    def broken(state: demonstration._Run) -> bool:
        _reach_that_writes(state)
        order.append("ended")
        raise RuntimeError("something broke")

    monkeypatch.setattr(demonstration, "_reach", broken)
    with pytest.raises(RuntimeError):
        demonstrate(game, settings=SMALL)
    after = order[order.index("ended") + 1 :]
    assert after == ["cheats off", "no button", "load"]
