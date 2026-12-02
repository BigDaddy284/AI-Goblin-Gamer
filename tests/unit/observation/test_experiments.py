from __future__ import annotations

import itertools
import random
from collections.abc import Iterator

import pytest

from ai_goblin_gamer.adapters import ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capability,
    CapabilityError,
    Frame,
    GameId,
    InvalidValueError,
    NotConnectedError,
)
from ai_goblin_gamer.observation.experiments import (
    NO_NOISE,
    Experiment,
    Noise,
    Trial,
    consistent,
    differences,
    noise,
    same_outcome,
)
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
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


# T-623c: what changes on its own between replays of the same inputs.

UP = Button("Up")


def trial(
    rams: list[bytes], screens: list[int] | None = None, inputs: list[list[Button]] | None = None
) -> Trial:
    """A hand-made trial: one RAM snapshot (and one-pixel picture shade) per record."""
    recording = Recording(GameId("TEST", "crc32", "00000000"), ("RAM",))
    held = [frozenset(step) for step in (inputs or [[]] * (len(rams) - 1))]
    for index, ram in enumerate(rams):
        shade = None if screens is None else screens[index]
        picture = None if shade is None else ScreenImage(1, 1, bytes([shade] * 3))
        pressed = frozenset() if index == 0 else held[index - 1]
        recording._append(FrameRecord(Frame(10 + index), pressed, {"RAM": ram}, picture))
    return Trial("t", tuple(held), recording, ())


def test_identical_replays_have_no_noise() -> None:
    a = trial([b"\x00\x01", b"\x02\x03"], [0, 5])
    found = noise([a, trial([b"\x00\x01", b"\x02\x03"], [0, 5])])
    assert found == NO_NOISE
    assert not found


def test_noise_holds_bytes_that_differed_on_any_frame() -> None:
    a = trial([b"\x00\x01\x00", b"\x02\x03\x00", b"\x00\x00\x00"])
    b = trial([b"\x00\x01\x00", b"\x02\x09\x00", b"\x00\x00\x00"])  # byte 1, frame 1 only
    c = trial([b"\x07\x01\x00", b"\x02\x03\x00", b"\x00\x00\x00"])  # byte 0 at the start
    found = noise([a, b, c])
    assert found == Noise(frozenset({("RAM", 0), ("RAM", 1)}), screen=False)
    assert found
    assert noise([a, b]).addresses == {("RAM", 1)}


def test_the_picture_at_loading_is_not_noise_but_later_ones_are() -> None:
    ram = [b"\x00", b"\x00", b"\x00"]
    assert noise([trial(ram, [1, 5, 5]), trial(ram, [2, 5, 5])]) == NO_NOISE
    assert noise([trial(ram, [1, 5, 5]), trial(ram, [1, 5, 6])]) == Noise(screen=True)
    assert noise([trial(ram, [1, 5, 5]), trial(ram, [1, 6, 5])]).screen


def test_noise_needs_two_replays_of_the_same_inputs() -> None:
    a = trial([b"\x00", b"\x00"])
    with pytest.raises(InvalidValueError):
        noise([a])
    with pytest.raises(InvalidValueError):
        noise([])
    with pytest.raises(InvalidValueError, match="same inputs"):
        noise([a, trial([b"\x00", b"\x00"], inputs=[[UP]])])
    with pytest.raises(InvalidValueError, match="lengths"):
        noise([a, dataclass_replace_inputs(trial([b"\x00", b"\x00", b"\x00"]), a.inputs)])


def dataclass_replace_inputs(t: Trial, inputs: tuple[frozenset[Button], ...]) -> Trial:
    return Trial(t.label, inputs, t.recording, t.writes)


def test_same_outcome_does_not_compare_the_picture_at_loading() -> None:
    ram = [b"\x00", b"\x01"]
    assert same_outcome(trial(ram, [1, 5]), trial(ram, [2, 5]))
    assert not same_outcome(trial(ram, [1, 5]), trial(ram, [1, 6]))
    assert same_outcome(trial(ram, [1, 5]), trial(ram, [1, 6]), Noise(screen=True))
    assert not same_outcome(trial([b"\x00", b"\x01"]), trial([b"\x02", b"\x01"]))  # memory is


def test_same_outcome_sets_aside_only_the_bytes_given() -> None:
    a = trial([b"\x00\x00", b"\x01\x00"])
    b = trial([b"\x00\x00", b"\x07\x00"])
    c = trial([b"\x00\x00", b"\x07\x04"])
    only_0 = Noise(frozenset({("RAM", 0)}))
    assert not same_outcome(a, b)
    assert same_outcome(a, b, only_0)
    assert not same_outcome(a, c, only_0)
    assert same_outcome(a, c, Noise(frozenset({("RAM", 0), ("RAM", 1)})))
    assert not same_outcome(a, b, Noise(frozenset({("RAM", 1), ("VRAM", 0)})))
    assert consistent([a, b], only_0)
    assert not consistent([a, b, c], only_0)
    with pytest.raises(InvalidValueError):
        same_outcome(a, b, frozenset({("RAM", 0)}))  # type: ignore[arg-type]


def test_set_aside_never_hides_a_different_frame_or_size() -> None:
    a = trial([b"\x00", b"\x01"])
    everything = Noise(frozenset({("RAM", 0)}), screen=True)
    later = Recording(GameId("TEST", "crc32", "00000000"), ("RAM",))
    for index, ram in enumerate([b"\x00", b"\x01"]):
        later._append(FrameRecord(Frame(11 + index), frozenset(), {"RAM": ram}))
    assert not same_outcome(a, Trial("t", a.inputs, later, ()), everything)
    longer = trial([b"\x00\x00", b"\x01\x00"])
    assert not same_outcome(a, longer, everything)
    assert not same_outcome(a, trial([b"\x00", b"\x01", b"\x01"]), everything)


class Quirky(PracticeAdapter):
    """The practice game behind an emulator with quirks: some bytes read randomly, some
    aren't put back by loading a state, or loading lands a frame late."""

    def __init__(self) -> None:
        super().__init__(3)
        self.random: set[int] = set()  # addresses of the first region that read randomly
        self.unrestored: set[int] = set()  # read one higher once a state has been loaded
        self.late = False
        self.sequence: dict[int, Iterator[int]] = {}  # successive values read at an address
        self.loads = 0
        self.reads = 0
        self.rng = random.Random(5)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.reads += 1
        data = bytearray(super()._do_read_memory(region, address, length))
        first = region == self.capabilities.regions[0].name
        for spot in range(address, address + length):
            if first and spot in self.random:
                data[spot - address] = self.rng.randrange(256)
            if first and spot in self.sequence:
                data[spot - address] = next(self.sequence[spot])
            if first and spot in self.unrestored and self.loads:
                data[spot - address] = (data[spot - address] + 1) % 256
        return bytes(data)

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.loads += 1
        if self.late:
            self._do_advance_frames(1)


@pytest.fixture
def quirky() -> Quirky:
    q = Quirky()
    q.connect()
    q.advance_frames(30)
    return q


def test_a_byte_not_restored_by_loading_is_refused_and_named(quirky: Quirky) -> None:
    experiment = Experiment(quirky, [quirky.capabilities.regions[0].name])
    experiment.run([[]] * 3)  # the first trial sets the start
    quirky.unrestored = {0x21, 0x40}
    with pytest.raises(AdapterError, match=r"\(2 bytes, first \w+ 0x0021\); trials would not"):
        experiment.run([[]] * 3)


def test_loading_that_lands_on_another_frame_is_refused(quirky: Quirky) -> None:
    experiment = Experiment(quirky)
    experiment.run([[]] * 3)
    quirky.late = True
    with pytest.raises(AdapterError, match="put the game at frame 31, not 30"):
        experiment.run([[]] * 3)


def test_bytes_that_read_randomly_are_not_taken_for_a_bad_load(quirky: Quirky) -> None:
    region = quirky.capabilities.regions[0].name
    quirky.random = {0x08, 0x09}
    experiment = Experiment(quirky, [region])
    trials = experiment.repeat([[]] * 4, 3)
    found = noise(trials)
    assert found.addresses == {(region, 0x08), (region, 0x09)}
    assert not found.screen
    assert consistent(trials, found)
    assert not consistent(trials)


def test_one_byte_not_restored_among_random_ones_is_still_refused(quirky: Quirky) -> None:
    quirky.random = {0x08}
    experiment = Experiment(quirky, [quirky.capabilities.regions[0].name])
    experiment.run([[]] * 2)
    quirky.unrestored = {0x30}
    with pytest.raises(AdapterError, match=r"\(1 byte, first \w+ 0x0030\)"):
        experiment.run([[]] * 2)


def test_memory_is_read_again_only_when_the_start_differs(quirky: Quirky) -> None:
    experiment = Experiment(quirky, [quirky.capabilities.regions[0].name])
    experiment.run([[]] * 2)
    before = quirky.reads
    experiment.run([[]] * 2)
    assert quirky.reads - before == 3  # the start and two frames, nothing more


def test_a_byte_that_reads_steadily_for_a_while_is_still_found_unsteady(quirky: Quirky) -> None:
    # The start reads 1, the next start 2, and rereading gives 2, 2, then 3: it changes on its
    # own, but only the third reread shows it.
    quirky.sequence = {0x50: itertools.chain([1, 2, 2, 2, 3], itertools.repeat(3))}
    experiment = Experiment(quirky, [quirky.capabilities.regions[0].name])
    experiment.run([])
    experiment.run([])  # not refused
    quirky.sequence = {0x50: itertools.chain([4, 4, 4, 4], itertools.repeat(4))}
    with pytest.raises(AdapterError, match="0x0050"):  # steady, and not what the start was
        experiment.run([])
