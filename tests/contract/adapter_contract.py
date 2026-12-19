"""The adapter contract: behaviour every emulator adapter must show.

Written only against ``EmulatorAdapter``'s public interface and the capabilities an adapter
reports. To check a new adapter, subclass ``AdapterContract`` and implement ``make_adapter``.
When an adapter lacks a capability, the matching check asserts a ``CapabilityError`` instead.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capability,
    CapabilityError,
    InvalidValueError,
    MemoryRegion,
    NotConnectedError,
)

ADVANCE = 5


def snapshot_memory(adapter: EmulatorAdapter) -> dict[str, bytes]:
    return {r.name: adapter.read_memory(r.name, 0, r.size) for r in adapter.capabilities.regions}


class AdapterContract(ABC):
    """Subclass and implement ``make_adapter`` to run the contract on an adapter."""

    @abstractmethod
    def make_adapter(self) -> EmulatorAdapter:
        """A new, not yet connected adapter attached to a running game."""

    @pytest.fixture
    def adapter(self) -> Iterator[EmulatorAdapter]:
        adapter = self.make_adapter()
        adapter.connect()
        yield adapter
        adapter.disconnect()

    @staticmethod
    def check(
        adapter: EmulatorAdapter, capability: Capability, behaviour: Callable[[], None]
    ) -> None:
        """Run ``behaviour`` if supported; otherwise require a ``CapabilityError``."""
        if adapter.capabilities.supports(capability):
            behaviour()
        else:
            with pytest.raises(CapabilityError):
                behaviour()

    # --- lifecycle ------------------------------------------------------------------------

    def test_connect_lifecycle(self) -> None:
        adapter = self.make_adapter()
        assert not adapter.is_connected
        caps = adapter.connect()
        assert adapter.is_connected
        assert adapter.capabilities == caps
        with pytest.raises(AdapterError):
            adapter.connect()
        adapter.disconnect()
        adapter.disconnect()
        assert not adapter.is_connected
        assert adapter.connect() == caps
        adapter.disconnect()

    def test_operations_need_connection(self) -> None:
        adapter = self.make_adapter()
        operations: list[Callable[[], object]] = [
            lambda: adapter.capabilities,
            adapter.game_id,
            adapter.current_frame,
            adapter.advance_frames,
            adapter.screen,
            adapter.save_state,
            lambda: adapter.set_buttons(()),
            lambda: adapter.set_speed(100),
        ]
        for operation in operations:
            with pytest.raises(NotConnectedError):
                operation()

    # --- identity and frames --------------------------------------------------------------

    def test_game_id_is_stable(self, adapter: EmulatorAdapter) -> None:
        first = adapter.game_id()
        assert adapter.game_id() == first
        adapter.disconnect()
        adapter.connect()
        assert adapter.game_id() == first

    def test_advance_frames_moves_exactly(self, adapter: EmulatorAdapter) -> None:
        def behaviour() -> None:
            start = adapter.current_frame()
            assert adapter.advance_frames(ADVANCE).frames_since(start) == ADVANCE
            assert adapter.current_frame().frames_since(start) == ADVANCE
            assert adapter.advance_frames().frames_since(start) == ADVANCE + 1

        self.check(adapter, Capability.FRAME_ADVANCE, behaviour)

    # --- memory ---------------------------------------------------------------------------

    def test_read_every_region(self, adapter: EmulatorAdapter) -> None:
        def behaviour() -> None:
            regions = adapter.capabilities.regions or (MemoryRegion("none", 1),)
            for region in regions:
                assert len(adapter.read_memory(region.name, 0, 1)) == 1
                assert len(adapter.read_memory(region.name, region.size - 1, 1)) == 1
                whole = adapter.read_memory(region.name, 0, region.size)
                assert len(whole) == region.size
                assert adapter.read_memory(region.name, 0, region.size) == whole
                with pytest.raises(InvalidValueError):
                    adapter.read_memory(region.name, region.size - 1, 2)

        self.check(adapter, Capability.READ_MEMORY, behaviour)

    def test_write_reads_back_and_is_logged(self, adapter: EmulatorAdapter) -> None:
        caps = adapter.capabilities
        writable = [r for r in caps.regions if r.writable]
        read_only = [r for r in caps.regions if not r.writable]
        for region in read_only:
            with pytest.raises((InvalidValueError, CapabilityError)):
                adapter.write_memory(region.name, 0, b"\x00", source="contract")
        if not writable:
            with pytest.raises((InvalidValueError, CapabilityError)):
                adapter.write_memory("any", 0, b"\x00", source="contract")
            assert adapter.write_log.is_clean
            return
        region = writable[0]
        address = region.size - 1
        original = adapter.read_memory(region.name, address, 1)
        flipped = bytes([original[0] ^ 0xFF])
        frame = adapter.current_frame()
        record = adapter.write_memory(region.name, address, flipped, source="contract")
        assert adapter.read_memory(region.name, address, 1) == flipped
        assert (record.frame, record.region, record.address) == (frame, region.name, address)
        assert (record.data, record.source) == (flipped, "contract")
        adapter.write_memory(region.name, address, original, source="contract")
        assert adapter.read_memory(region.name, address, 1) == original
        assert len(adapter.write_log) == 2

    # --- screen and input -----------------------------------------------------------------

    def test_screen(self, adapter: EmulatorAdapter) -> None:
        def behaviour() -> None:
            image = adapter.screen()
            assert image.width > 0
            assert image.height > 0
            assert len(image.pixels) == image.width * image.height * 3
            assert adapter.screen() == image

        self.check(adapter, Capability.SCREEN, behaviour)

    def test_buttons(self, adapter: EmulatorAdapter) -> None:
        def behaviour() -> None:
            buttons = adapter.capabilities.buttons
            for button in buttons:
                adapter.set_buttons([button])
            adapter.set_buttons(buttons)
            adapter.set_buttons(())
            unreported = Button("contract-unreported-" + "x" * 8)
            with pytest.raises(InvalidValueError):
                adapter.set_buttons([unreported])

        self.check(adapter, Capability.INPUT, behaviour)

    def test_a_play_step_is_the_three_calls_in_one(self) -> None:
        """T-760: ``play_step`` holds the buttons, advances, and gives the screen, and leaves
        the game exactly where the three separate calls leave it. (One adapter at a time: some
        emulators run one game in a process.)"""
        needed = (Capability.INPUT, Capability.FRAME_ADVANCE, Capability.SCREEN)
        other = self.make_adapter()
        other.connect()
        try:
            caps = other.capabilities
            able = all(caps.supports(c) for c in needed)
            plan = [(), tuple(caps.buttons)[:1], (), tuple(caps.buttons)[-1:]] if able else []
            began = snapshot_memory(other) if able else {}
            expected = []
            for held in plan:
                other.set_buttons(held)
                frame = other.advance_frames(4)
                expected.append((frame, other.screen()))
            memory = snapshot_memory(other) if able else {}
        finally:
            other.disconnect()
        one = self.make_adapter()
        one.connect()
        try:
            if not able:
                with pytest.raises(CapabilityError):
                    one.play_step((), 4)
                return
            # Memory an emulator leaves unset at the start can differ from one run to the
            # next: only what began the same is compared.
            same = {name for name, data in snapshot_memory(one).items() if data == began[name]}
            assert same
            for held, (frame, screen) in zip(plan, expected, strict=True):
                assert one.play_step(held, 4) == screen
                assert one.current_frame() == frame
            after = snapshot_memory(one)
            assert {name: after[name] for name in same} == {name: memory[name] for name in same}
            for bad in (0, 61, -1, True, 1.5, "4"):
                with pytest.raises(InvalidValueError):
                    one.play_step((), bad)  # type: ignore[arg-type]
            with pytest.raises(InvalidValueError):
                one.play_step([Button("contract-unreported-" + "x" * 8)], 4)
            assert one.current_frame() == frame  # a refused step moved nothing
        finally:
            one.disconnect()

    def test_a_state_file_brings_the_moment_back(
        self, adapter: EmulatorAdapter, tmp_path: Path
    ) -> None:
        """T-761: the emulator saves a moment to a file the lab names and loads it again; the
        lab hands over the path and reads nothing of the file."""
        path = tmp_path / "start.state"

        def behaviour() -> None:
            caps = adapter.capabilities
            if caps.supports(Capability.FRAME_ADVANCE):
                adapter.advance_frames(3)
            frame = adapter.current_frame()
            memory = snapshot_memory(adapter)
            loads = adapter.state_loads
            adapter.save_state_file(path)
            assert path.is_file()
            assert path.stat().st_size > 0
            if caps.supports(Capability.FRAME_ADVANCE):
                adapter.advance_frames(ADVANCE)
            adapter.load_state_file(path)
            assert adapter.current_frame() == frame
            assert snapshot_memory(adapter) == memory
            assert adapter.state_loads == loads + 1
            history = adapter.history
            assert history.clean
            assert history.clean_start
            with pytest.raises(AdapterError):
                adapter.load_state_file(tmp_path / "no-such.state")
            with pytest.raises(AdapterError):
                adapter.save_state_file(tmp_path / "no-such-folder" / "start.state")
            for bad in ("start.state", None, 3):
                with pytest.raises(InvalidValueError):
                    adapter.save_state_file(bad)  # type: ignore[arg-type]
                with pytest.raises(InvalidValueError):
                    adapter.load_state_file(bad)  # type: ignore[arg-type]

        self.check(adapter, Capability.STATE_FILES, behaviour)

    def test_a_moment_with_a_write_behind_it_is_not_saved_to_a_file(
        self, adapter: EmulatorAdapter, tmp_path: Path
    ) -> None:
        caps = adapter.capabilities
        needed = (Capability.STATE_FILES, Capability.WRITE_MEMORY)
        writable = [r for r in caps.regions if r.writable]
        if not all(caps.supports(c) for c in needed) or not writable:
            return
        adapter.write_memory(writable[0].name, 0, b"\x01", source="contract")
        path = tmp_path / "dirty.state"
        with pytest.raises(InvalidValueError, match="written"):
            adapter.save_state_file(path)
        assert not path.exists()

    def test_speed(self, adapter: EmulatorAdapter) -> None:
        self.check(adapter, Capability.SPEED, lambda: adapter.set_speed(100))

    # --- save states ----------------------------------------------------------------------

    def test_save_and_load_restore(self, adapter: EmulatorAdapter) -> None:
        def behaviour() -> None:
            handle = adapter.save_state()
            frame = adapter.current_frame()
            memory = (
                snapshot_memory(adapter)
                if adapter.capabilities.supports(Capability.READ_MEMORY)
                else {}
            )
            if adapter.capabilities.supports(Capability.FRAME_ADVANCE):
                adapter.advance_frames(ADVANCE)
            log_length = len(adapter.write_log)
            for _ in range(2):
                adapter.load_state(handle)
                assert adapter.current_frame() == frame
                if memory:
                    assert snapshot_memory(adapter) == memory
            assert len(adapter.write_log) == log_length

        self.check(adapter, Capability.SAVE_STATES, behaviour)

    def test_release_frees_only_that_state(self, adapter: EmulatorAdapter) -> None:
        def behaviour() -> None:
            first = adapter.save_state()
            if adapter.capabilities.supports(Capability.FRAME_ADVANCE):
                adapter.advance_frames(ADVANCE)
            second = adapter.save_state()
            second_frame = adapter.current_frame()
            reads = adapter.capabilities.supports(Capability.READ_MEMORY)
            memory = snapshot_memory(adapter) if reads else {}
            history, log_length = adapter.history, len(adapter.write_log)
            adapter.release_state(first)
            # Releasing never touches the game, the timeline or the write log.
            assert adapter.current_frame() == second_frame
            assert (snapshot_memory(adapter) if reads else {}) == memory
            assert adapter.history == history
            assert len(adapter.write_log) == log_length
            for again in (adapter.load_state, adapter.release_state, adapter.state_history):
                with pytest.raises(InvalidValueError):
                    again(first)
            # The emulator itself no longer holds it, not just the lab's records.
            try:
                adapter._do_load_state(first)
            except (InvalidValueError, AdapterError):
                pass
            else:
                raise AssertionError("the emulator still holds a released state")
            adapter.load_state(second)
            assert adapter.current_frame() == second_frame
            with pytest.raises(InvalidValueError):
                adapter.release_state(StateHandle("never-made-here"))

        self.check(adapter, Capability.SAVE_STATES, behaviour)

    # --- clean history (T-205) ------------------------------------------------------------

    def test_save_states_keep_clean_history(self, adapter: EmulatorAdapter) -> None:
        def behaviour() -> None:
            assert adapter.history.clean
            assert not adapter.history.clean_start  # unknown past before connecting
            clean = adapter.save_state()
            writable = [r for r in adapter.capabilities.regions if r.writable]
            if not adapter.capabilities.supports(Capability.WRITE_MEMORY) or not writable:
                assert adapter.state_history(clean).clean
                return
            region = writable[0]
            value = adapter.read_memory(region.name, 0, 1)
            record = adapter.write_memory(region.name, 0, value, source="contract")
            dirty = adapter.save_state()
            assert adapter.history.writes == (record,)
            adapter.load_state(clean)
            assert adapter.history.clean
            assert not adapter.write_log.is_clean
            adapter.load_state(dirty)
            assert adapter.history.writes == (record,)
            assert adapter.state_history(clean).clean
            assert adapter.state_history(dirty).writes == (record,)

        self.check(adapter, Capability.SAVE_STATES, behaviour)

    # --- frame hooks (T-402) --------------------------------------------------------------

    def test_frame_hooks_run_before_each_frame(self, adapter: EmulatorAdapter) -> None:
        def behaviour() -> None:
            seen: list[int] = []
            start = adapter.current_frame().number
            adapter.add_frame_hook(lambda: seen.append(adapter.current_frame().number))
            adapter.advance_frames(ADVANCE)
            assert seen == list(range(start, start + ADVANCE))
            assert adapter.current_frame().number == start + ADVANCE

        self.check(adapter, Capability.FRAME_ADVANCE, behaviour)

    # --- the frame watcher (T-607a) -------------------------------------------------------

    def test_the_frame_watcher_is_told_every_advance(self, adapter: EmulatorAdapter) -> None:
        def behaviour() -> None:
            told: list[tuple[int, int]] = []
            start = adapter.current_frame().number
            adapter.watch_frames(lambda frame, count: told.append((frame.number, count)))
            assert adapter.advance_frames(ADVANCE).number == start + ADVANCE
            adapter.advance_frames(1)
            assert told == [(start + ADVANCE, ADVANCE), (start + ADVANCE + 1, 1)]
            assert adapter.frame_hooks == ()  # watching isn't running before frames
            adapter.watch_frames(None)
            adapter.advance_frames(1)
            assert len(told) == 2

        self.check(adapter, Capability.FRAME_ADVANCE, behaviour)

    # --- power-on (T-501) -----------------------------------------------------------------

    def test_power_on_gives_a_clean_start(self, adapter: EmulatorAdapter) -> None:
        caps = adapter.capabilities

        def behaviour() -> None:
            assert not adapter.history.clean_start  # unknown past before connecting
            before = adapter.save_state() if caps.supports(Capability.SAVE_STATES) else None
            writable = [r for r in caps.regions if r.writable]
            if caps.supports(Capability.WRITE_MEMORY) and writable:
                value = adapter.read_memory(writable[0].name, 0, 1)
                adapter.write_memory(writable[0].name, 0, value, source="contract")
                if before is not None:
                    before = adapter.save_state()  # a state with a write in its past
            adapter.power_on()
            assert adapter.history.clean_start
            assert adapter.history.writes == ()
            frame = adapter.current_frame()
            memory = snapshot_memory(adapter) if caps.supports(Capability.READ_MEMORY) else {}
            if caps.supports(Capability.FRAME_ADVANCE):
                adapter.advance_frames(ADVANCE)
            adapter.power_on()  # repeatable: the same start every time
            assert adapter.current_frame() == frame
            if memory:
                assert snapshot_memory(adapter) == memory
            if before is not None:
                after = adapter.save_state()
                assert adapter.state_history(after).clean_start
                adapter.load_state(before)
                assert not adapter.history.clean_start
                adapter.load_state(after)
                assert adapter.history.clean_start

        self.check(adapter, Capability.POWER_ON, behaviour)

    # --- the hand-over (T-751a) -------------------------------------------------------------

    def test_after_the_hand_over_a_state_is_a_clean_start_and_power_on_is_refused(
        self, adapter: EmulatorAdapter
    ) -> None:
        caps = adapter.capabilities
        adapter.take_over()
        assert adapter.handed_over
        assert adapter.history.handed_over
        assert adapter.history.clean_start
        assert adapter.history.origin == "the user's starting point"
        if caps.supports(Capability.SAVE_STATES):
            state = adapter.save_state()
            assert adapter.state_history(state).clean_start
            adapter.load_state(state)
            assert adapter.history.clean_start
        if caps.supports(Capability.POWER_ON):
            frame = adapter.current_frame()
            with pytest.raises(InvalidValueError, match="handed over by the user"):
                adapter.power_on()
            assert adapter.current_frame() == frame
            assert adapter.history.clean_start
        else:
            with pytest.raises(CapabilityError):
                adapter.power_on()
