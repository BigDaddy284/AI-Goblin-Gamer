from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capability,
    CapabilityError,
    Frame,
    InvalidValueError,
    NotConnectedError,
)
from ai_goblin_gamer.observation.experiments import (
    Experiment,
    consistent,
    differences,
    same_outcome,
)
from practice_adapter import PracticeAdapter


@pytest.fixture
def adapter() -> PracticeAdapter:
    a = PracticeAdapter(3)
    a.connect()
    a.advance_frames(30)
    return a


def hold(adapter: PracticeAdapter, index: int, frames: int) -> list[list[Button]]:
    return [[adapter.capabilities.buttons[index]]] * frames


def test_trial_records_from_start_state(adapter: PracticeAdapter) -> None:
    start_frame = adapter.current_frame()
    experiment = Experiment(adapter)
    trial = experiment.run(hold(adapter, 0, 20), "first")
    assert trial.start.frame == start_frame
    assert trial.end.frame == start_frame.advance(20)
    assert len(trial.recording) == 21
    assert trial.inputs == tuple(frozenset([adapter.capabilities.buttons[0]]) for _ in range(20))
    assert trial.label == "first"
    assert not trial.written_to
    assert adapter.current_frame() == start_frame.advance(20)  # left at the end
    experiment.restore()
    assert adapter.current_frame() == start_frame


def test_repeat_is_consistent(adapter: PracticeAdapter) -> None:
    experiment = Experiment(adapter)
    steps = hold(adapter, 1, 15) + [[]] * 10
    trials = experiment.repeat(steps, 3)
    assert len(trials) == 3
    assert consistent(trials)
    assert differences(trials[0], trials[2]) == ()
    assert experiment.trials == trials


def test_varying_one_thing_shows_differences(adapter: PracticeAdapter) -> None:
    experiment = Experiment(adapter)
    buttons = adapter.capabilities.buttons
    results = experiment.vary({"idle": [[]] * 30, **{b.name: [[b]] * 30 for b in buttons}})
    assert set(results) == {"idle", *(b.name for b in buttons)}
    # Some button must make the game differ from doing nothing, found by experiment alone.
    assert any(differences(results["idle"], results[b.name]) for b in buttons)
    for b in buttons:
        assert differences(results["idle"], results[b.name], step=0) == ()  # same start
    changes = next(
        differences(results["idle"], results[b.name])
        for b in buttons
        if differences(results["idle"], results[b.name])
    )
    idle_end = results["idle"].end.memory
    for c in changes:
        assert idle_end[c.region][c.address] == c.before


def test_explicit_start_handle(adapter: PracticeAdapter) -> None:
    handle = adapter.save_state()
    frame = adapter.current_frame()
    adapter.advance_frames(50)
    experiment = Experiment(adapter, start=handle)
    assert experiment.start == handle
    assert experiment.run([[]] * 2).start.frame == frame


def test_close_lets_go_of_its_own_start_state_only(adapter: PracticeAdapter) -> None:
    frame = adapter.current_frame()
    experiment = Experiment(adapter, keep=False)
    experiment.run([[]] * 5)
    experiment.close()
    assert adapter.current_frame() == frame  # put back at the start
    with pytest.raises(InvalidValueError):
        adapter.load_state(experiment.start)  # and the state it made is gone
    adapter.advance_frames(3)
    experiment.close()  # closing again does nothing more
    assert adapter.current_frame() == Frame(frame.number + 3)
    given = adapter.save_state()
    borrowed = Experiment(adapter, start=given)
    borrowed.run([[]] * 3)
    borrowed.close()
    adapter.load_state(given)  # the caller's state is still theirs


def test_regions_and_screen_options(adapter: PracticeAdapter) -> None:
    experiment = Experiment(adapter, [], screen=False)
    trial = experiment.run([[]] * 3)
    assert all(r.memory == {} and r.screen is None for r in trial.recording.records)


def test_empty_trial(adapter: PracticeAdapter) -> None:
    trial = Experiment(adapter).run([])
    assert len(trial.recording) == 1
    assert trial.start is trial.end


def test_writes_during_trial_are_kept(adapter: PracticeAdapter) -> None:
    experiment = Experiment(adapter)
    clean = experiment.run([[]] * 3)
    region = adapter.capabilities.regions[0].name

    original = adapter._do_set_buttons

    def meddle(pressed: frozenset[Button]) -> None:
        adapter.write_memory(region, 0, b"\x00", source="test meddler")
        original(pressed)

    adapter._do_set_buttons = meddle  # type: ignore[method-assign]
    dirty = experiment.run([[]] * 3)
    assert not clean.written_to
    assert dirty.written_to
    assert len(dirty.writes) == 3
    assert {w.source for w in dirty.writes} == {"test meddler"}


def test_unfaithful_state_is_refused(adapter: PracticeAdapter) -> None:
    experiment = Experiment(adapter)
    experiment.run([[]] * 5)
    adapter._do_load_state = lambda handle: None  # type: ignore[method-assign]
    with pytest.raises(AdapterError, match="frame"):
        experiment.run([[]] * 5)


def test_state_that_restores_wrong_memory_is_refused(adapter: PracticeAdapter) -> None:
    experiment = Experiment(adapter)
    experiment.run([[]])
    region = adapter.capabilities.regions[0]
    original = adapter._do_load_state

    def corrupt(handle: StateHandle) -> None:
        original(handle)
        current = adapter._do_read_memory(region.name, 0, 1)
        adapter._do_write_memory(region.name, 0, bytes([current[0] ^ 0xFF]))

    adapter._do_load_state = corrupt  # type: ignore[method-assign]
    with pytest.raises(AdapterError, match="memory"):
        experiment.run([[]])


def test_invalid_input(adapter: PracticeAdapter) -> None:
    experiment = Experiment(adapter)
    button = adapter.capabilities.buttons[0]
    for bad in ("AB", [button], [["A"]], [[1]]):
        with pytest.raises(InvalidValueError):
            experiment.run(bad)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        experiment.run([[Button("NOT_A_BUTTON")]])
    for times in (0, -1, True, 1.5):
        with pytest.raises(InvalidValueError):
            experiment.repeat([[]], times)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        experiment.vary({})
    with pytest.raises(InvalidValueError):
        experiment.run([[]], label=3)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        Experiment(adapter, start="state")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        Experiment(adapter, ["no such region"])
    trial = experiment.run([[]])
    with pytest.raises(InvalidValueError):
        consistent([trial])
    with pytest.raises(InvalidValueError):
        differences(trial, trial, step=5)
    with pytest.raises(InvalidValueError):
        differences(trial, trial, step=True)


def test_needs_save_states() -> None:
    adapter = PracticeAdapter(1, frozenset(Capability) - {Capability.SAVE_STATES})
    adapter.connect()
    with pytest.raises(CapabilityError):
        Experiment(adapter)


def test_disconnect_mid_experiment(adapter: PracticeAdapter) -> None:
    experiment = Experiment(adapter)
    adapter.disconnect()
    with pytest.raises(NotConnectedError):
        experiment.run([[]])


def test_load_fault_surfaces(adapter: PracticeAdapter) -> None:
    experiment = Experiment(adapter)
    adapter.inject("load_state")
    with pytest.raises(AdapterError):
        experiment.run([[]])
    assert experiment.run([[]]).start.frame == experiment.trials[0].start.frame


def test_same_outcome_detects_different_lengths(adapter: PracticeAdapter) -> None:
    experiment = Experiment(adapter)
    a = experiment.run([[]] * 2)
    b = experiment.run([[]] * 3)
    assert not same_outcome(a, b)
    assert differences(a, b) == differences(a, b, step=2)


def test_screen_every_and_keep(adapter: PracticeAdapter) -> None:
    experiment = Experiment(adapter, [], screen=True, screen_every=5, keep=False)
    trial = experiment.run([[]] * 12)
    with_screen = [i for i, r in enumerate(trial.recording.records) if r.screen is not None]
    assert with_screen == [0, 5, 10]
    assert experiment.trials == ()
    for bad in (0, -1, True):
        with pytest.raises(InvalidValueError):
            Experiment(adapter, screen_every=bad)
    with pytest.raises(InvalidValueError):
        Experiment(adapter, keep=1)  # type: ignore[arg-type]
