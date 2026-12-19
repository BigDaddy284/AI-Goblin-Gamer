"""The headless adapter on our own cartridge (T-747): what it reports, determinism and exact
restore (AC 2), writes in the write log and a state's history (AC 3), the lab's own way-in
search (AC 4)."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from cartridge import (
    A_PRESSES,
    FRAMES,
    POSITION,
    cartridge_bytes,
    needs_headless,
    write_cartridge,
)

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capability,
    CapabilityError,
    GameId,
    InvalidValueError,
    MemoryRegion,
)

pytestmark = needs_headless

RIGHT, LEFT, A = Button("P1 Right"), Button("P1 Left"), Button("P1 A")
# A few frames of the lab's kind of play: each entry the buttons held for one frame.
_STRETCHES: list[tuple[tuple[Button, ...], int]] = [
    ((RIGHT,), 12),
    ((LEFT, A), 5),
    ((), 3),
    ((A,), 4),
    ((RIGHT, A), 6),
    ((LEFT,), 9),
]
INPUTS: list[tuple[Button, ...]] = [held for held, frames in _STRETCHES for _ in range(frames)]


def _make(rom: Path) -> EmulatorAdapter:
    from ai_goblin_gamer.adapters.headless import HeadlessAdapter  # noqa: PLC0415

    return HeadlessAdapter(rom)


@pytest.fixture
def rom(tmp_path: Path) -> Path:
    return write_cartridge(tmp_path)


@pytest.fixture
def adapter(rom: Path) -> Iterator[EmulatorAdapter]:
    made = _make(rom)
    made.connect()
    yield made
    made.disconnect()


def ram(adapter: EmulatorAdapter) -> bytes:
    return adapter.read_memory("RAM", 0, 2048)


def play(adapter: EmulatorAdapter, inputs: list[tuple[Button, ...]]) -> list[bytes]:
    """Hold each entry's buttons for a frame; the whole RAM after each frame."""
    seen = []
    for held in inputs:
        adapter.set_buttons(held)
        adapter.advance_frames(1)
        seen.append(ram(adapter))
    adapter.set_buttons(())
    return seen


# --- what it reports ------------------------------------------------------------------------


def test_capabilities_ram_buttons_and_no_speed(adapter: EmulatorAdapter) -> None:
    caps = adapter.capabilities
    assert caps.regions == (MemoryRegion("RAM", 2048, writable=True),)
    assert [b.name for b in caps.buttons] == [
        "P1 Up",
        "P1 Down",
        "P1 Left",
        "P1 Right",
        "P1 Start",
        "P1 Select",
        "P1 B",
        "P1 A",
    ]
    # was: only SPEED left out; a moment kept as a file is EmuHawk's alone (T-761)
    assert caps.supported == frozenset(Capability) - {Capability.SPEED, Capability.STATE_FILES}
    with pytest.raises(CapabilityError):
        adapter.set_speed(100)


def test_the_fingerprint_is_the_sha1_of_the_file(adapter: EmulatorAdapter) -> None:
    digest = hashlib.sha1(cartridge_bytes()).hexdigest()
    assert adapter.game_id() == GameId("NES", "sha1", digest)
    assert adapter.game_id().key == f"NES-sha1-{digest}"


def test_a_path_that_is_not_a_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidValueError, match="not a file"):
        _make(tmp_path / "missing.nes")
    with pytest.raises(InvalidValueError, match="not a file"):
        _make(tmp_path)


def test_a_file_the_emulator_cant_load_fails_to_connect(tmp_path: Path) -> None:
    other = tmp_path / "not-a-game.nes"
    other.write_bytes(b"this is no cartridge")
    made = _make(other)
    with pytest.raises(AdapterError, match="emulator operation failed"):
        made.connect()
    assert not made.is_connected


def test_the_screen_is_256_by_240_and_restored_with_a_state(adapter: EmulatorAdapter) -> None:
    before = adapter.screen()
    assert (before.width, before.height) == (256, 240)
    adapter.advance_frames(3)
    handle = adapter.save_state()
    shown = adapter.screen()
    adapter.advance_frames(5)
    adapter.load_state(handle)
    assert adapter.screen() == shown


def test_the_cartridge_answers_the_pad(adapter: EmulatorAdapter) -> None:
    adapter.power_on()
    adapter.advance_frames(10)  # past the program's start
    start = ram(adapter)
    play(adapter, [(RIGHT,)] * 5)
    after_right = ram(adapter)
    assert after_right[POSITION] == (start[POSITION] + 5) % 256
    assert after_right[FRAMES] == (start[FRAMES] + 5) % 256
    play(adapter, [(LEFT, A)] * 3)
    after_left = ram(adapter)
    assert after_left[POSITION] == (after_right[POSITION] - 3) % 256
    assert after_left[A_PRESSES] == (after_right[A_PRESSES] + 3) % 256


# --- AC 2: determinism and exact restore ----------------------------------------------------


def test_the_same_inputs_from_one_state_give_the_same_ram_twice(adapter: EmulatorAdapter) -> None:
    adapter.advance_frames(10)
    handle = adapter.save_state()
    first = play(adapter, INPUTS)
    adapter.load_state(handle)
    second = play(adapter, INPUTS)
    assert first == second
    assert len(set(first)) > 1  # the play changed RAM: the comparison means something


def test_a_load_puts_ram_frame_and_screen_back_exactly(adapter: EmulatorAdapter) -> None:
    adapter.advance_frames(10)
    handle = adapter.save_state()
    memory, frame, screen = ram(adapter), adapter.current_frame(), adapter.screen()
    seen = play(adapter, INPUTS)
    assert seen[-1] != memory
    adapter.load_state(handle)
    assert ram(adapter) == memory
    assert adapter.current_frame() == frame
    assert adapter.screen() == screen


def test_power_on_gives_the_same_first_frames_twice(adapter: EmulatorAdapter) -> None:
    def first_frames() -> list[tuple[bytes, bytes]]:
        adapter.power_on()
        out = [(ram(adapter), adapter.screen().pixels)]
        for held in INPUTS:
            adapter.set_buttons(held)
            adapter.advance_frames(1)
            out.append((ram(adapter), adapter.screen().pixels))
        adapter.set_buttons(())
        return out

    once = first_frames()
    play(adapter, [(RIGHT,)] * 20)  # somewhere else, then power on again
    assert first_frames() == once
    assert adapter.current_frame().number == len(INPUTS)


def test_power_on_starts_from_frame_0(adapter: EmulatorAdapter) -> None:
    adapter.advance_frames(7)
    adapter.power_on()
    assert adapter.current_frame().number == 0
    assert adapter.history.clean_start


def test_buttons_held_stay_held_across_a_load(adapter: EmulatorAdapter) -> None:
    adapter.advance_frames(10)
    handle = adapter.save_state()
    adapter.set_buttons([RIGHT])
    adapter.load_state(handle)
    before = ram(adapter)[POSITION]
    adapter.advance_frames(4)
    assert ram(adapter)[POSITION] == (before + 4) % 256


# --- AC 3: writes in the write log, a state's history ----------------------------------------


def test_every_write_is_logged_and_lands(adapter: EmulatorAdapter) -> None:
    adapter.advance_frames(10)
    assert adapter.write_log.is_clean
    first = adapter.write_memory("RAM", POSITION, b"\x64", source="test")
    second = adapter.write_memory("RAM", 0x700, b"\x01\x02\x03", source="test")
    assert adapter.write_log.records == (first, second)
    assert ram(adapter)[POSITION] == 0x64
    assert ram(adapter)[0x700:0x703] == b"\x01\x02\x03"
    play(adapter, [(RIGHT,)] * 2)  # the game goes on from the value written
    assert ram(adapter)[POSITION] == 0x66


def test_a_state_saved_after_a_write_has_a_history_that_isnt_clean(
    adapter: EmulatorAdapter,
) -> None:
    adapter.power_on()
    adapter.advance_frames(10)
    clean = adapter.save_state()
    record = adapter.write_memory("RAM", A_PRESSES, b"\x09", source="test")
    dirty = adapter.save_state()
    assert adapter.state_history(clean).clean_start
    assert not adapter.state_history(dirty).clean
    assert adapter.state_history(dirty).writes == (record,)
    adapter.load_state(clean)
    assert adapter.history.clean_start
    assert ram(adapter)[A_PRESSES] != 0x09
    adapter.load_state(dirty)
    assert adapter.history.writes == (record,)
    assert ram(adapter)[A_PRESSES] == 0x09
    assert not adapter.write_log.is_clean


def test_states_go_with_the_connection(rom: Path) -> None:
    made = _make(rom)
    made.connect()
    handle = made.save_state()
    made.disconnect()
    made.connect()
    with pytest.raises(InvalidValueError):
        made.load_state(handle)
    with pytest.raises(InvalidValueError, match="holds no save state"):
        made._do_load_state(handle)
    made.disconnect()


def test_it_makes_no_outside_connection(adapter: EmulatorAdapter) -> None:
    from ai_goblin_gamer.core import offline  # noqa: PLC0415

    assert offline.is_installed()
    before = offline.violations()
    adapter.power_on()
    handle = adapter.save_state()
    play(adapter, INPUTS)
    adapter.load_state(handle)
    adapter.screen()
    assert offline.violations() == before


# --- a game that stops -------------------------------------------------------------------------


def test_a_jammed_processor_is_said_once_and_frames_go_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    made = _make(write_cartridge(tmp_path, jammed=True))
    made.connect()
    handle = made.save_state()
    with caplog.at_level(logging.WARNING, logger="ai_goblin_gamer.adapters.headless"):
        made.advance_frames(3)
        made.advance_frames(2)
    assert made.current_frame().number == 5
    said = [r.getMessage() for r in caplog.records if "processor stopped" in r.getMessage()]
    assert len(said) == 1
    made.load_state(handle)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ai_goblin_gamer.adapters.headless"):
        made.advance_frames(1)
    assert any("processor stopped" in r.getMessage() for r in caplog.records)
    made.disconnect()


# --- AC 4: the lab's own way-in search -------------------------------------------------------


@pytest.mark.slow
def test_reach_play_finds_play_and_the_right_left_sign(adapter: EmulatorAdapter) -> None:
    from ai_goblin_gamer.understanding import reach_play  # noqa: PLC0415

    adapter.power_on()
    found = reach_play(adapter)
    assert found.shows_play
    assert found.opposed == (("RAM", POSITION, "P1 Right", "P1 Left"),)
    # On our cartridge play answers from power-on: the way in takes no press.
    assert found.presses == ()
    assert {"P1 Right", "P1 Left"} <= set(found.responsive)
    assert adapter.write_log.is_clean  # it only pressed buttons


# --- the package's unset frame flag at power-on (seen on Windows CI) -------------------------


class _FakeNES:
    """Stands in for the package's emulator: its state is [frame ready, frames run, cpu ticks],
    and a new one's frame-ready flag is whatever ``flag`` says (the package leaves it unset)."""

    flag = 0

    def __init__(self, _path: str) -> None:
        import numpy as np  # noqa: PLC0415

        self._np = np
        self.state = np.array([type(self).flag, 0, 0], dtype=np.uint8)
        self.controller = 0

    def save(self) -> object:
        return self.state.copy()

    def load(self, dump: object) -> None:
        self.state = self._np.array(dump, dtype=self._np.uint8)

    def step(self, frames: int = 1) -> object:
        for _ in range(frames):
            if self.state[0]:  # as the package does: a frame said ready runs nothing
                self.state[0] = 0
                continue
            self.state[1] += 1
            self.state[2] += 7
        return self._np.zeros((240, 256, 3), dtype=self._np.uint8)

    @property
    def has_crashed(self) -> int:
        return 0


@pytest.mark.parametrize("flag", [0, 1, 0x5A])
def test_power_on_is_the_same_whatever_the_unset_flag_holds(
    flag: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types  # noqa: PLC0415

    from ai_goblin_gamer.adapters import headless  # noqa: PLC0415

    fake = types.SimpleNamespace(NES=_FakeNES)
    monkeypatch.setattr(headless, "_load_package", lambda: fake)
    monkeypatch.setattr(_FakeNES, "flag", flag)
    made = headless.HeadlessAdapter(write_cartridge(tmp_path))
    made.connect()
    nes = made._nes
    assert isinstance(nes, _FakeNES)
    assert nes.state.tolist() == [0, 0, 0]  # no frame ready, none played
    assert made.current_frame().number == 0
    made.advance_frames(1)
    assert nes.state.tolist() == [0, 1, 7]  # the first frame played is a whole frame
    made.power_on()
    assert made._nes is not nes
    assert made._nes.state.tolist() == [0, 0, 0]
    made.disconnect()
