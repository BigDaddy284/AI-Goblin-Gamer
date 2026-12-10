"""T-751a: the user's hand-over, the adapter's part (CLAUDE.md §6, ARCHITECTURE.md A-035).

``History.handed_over`` (AC 1) and ``EmulatorAdapter.take_over`` (AC 2 to 5), on the practice
game's adapter (it implements no ``_do_take_over``: the base class's default, which does
nothing) and on subclasses of it that count or fail the backend's part.
"""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import History, WriteRecord
from ai_goblin_gamer.challenges.runs import _begin
from ai_goblin_gamer.core import (
    AdapterError,
    Frame,
    GoblinError,
    InvalidValueError,
    NotConnectedError,
)
from practice_adapter import PracticeAdapter


class _Counting(PracticeAdapter):
    """Counts what the emulator is asked to do for a hand-over and a power-on."""

    def __init__(self, seed: int = 4) -> None:
        super().__init__(seed)
        self.take_overs = 0
        self.power_ons = 0

    def _do_take_over(self) -> None:
        self.take_overs += 1

    def _do_power_on(self) -> None:
        self.power_ons += 1
        super()._do_power_on()


class _Failing(PracticeAdapter):
    """An emulator that fails when told the game is handed over."""

    def __init__(self, error: Exception) -> None:
        super().__init__(4)
        self.error = error

    def _do_take_over(self) -> None:
        raise self.error


@pytest.fixture
def adapter() -> _Counting:
    a = _Counting()
    a.connect()
    return a


def poke(adapter: PracticeAdapter, source: str = "cheat-test") -> WriteRecord:
    value = adapter.read_memory("RAM", 0, 1)
    return adapter.write_memory("RAM", 0, value, source=source)


RECORD = WriteRecord(Frame(0), "RAM", 0, b"\x01", "cheat")


# --- AC 1: History ----------------------------------------------------------------------------


def test_handed_over_with_no_write_is_a_clean_start() -> None:
    history = History(False, handed_over=True)
    assert history.clean
    assert history.clean_start


def test_handed_over_with_a_write_is_not_a_clean_start() -> None:
    assert not History(False, (RECORD,), handed_over=True).clean_start


def test_both_flags_true_is_refused() -> None:
    with pytest.raises(InvalidValueError, match="not both"):
        History(True, handed_over=True)


@pytest.mark.parametrize("value", [1, 0, "yes", None, 1.0])
def test_a_handed_over_that_is_not_a_bool_is_refused(value: object) -> None:
    with pytest.raises(InvalidValueError, match="handed_over must be True or False"):
        History(False, handed_over=value)  # type: ignore[arg-type]


def test_with_write_and_with_writes_keep_it() -> None:
    handed = History(False, handed_over=True)
    one = handed.with_write(RECORD)
    assert one.handed_over
    assert one.writes == (RECORD,)
    assert not one.from_power_on
    many = handed.with_writes([RECORD, RECORD])
    assert many.handed_over
    assert many.writes == (RECORD, RECORD)
    assert not many.from_power_on
    assert not History(False).with_write(RECORD).handed_over
    assert not History(True).with_writes([RECORD]).handed_over


def test_origin_in_each_of_the_three_cases() -> None:
    assert History(True).origin == "power-on"
    assert History(False, handed_over=True).origin == "the user's starting point"
    assert History(False).origin == "unknown"
    assert History(False, (RECORD,), handed_over=True).origin == "the user's starting point"


# --- AC 2: take_over() ------------------------------------------------------------------------


def test_the_live_history_is_handed_over_and_clean(adapter: _Counting) -> None:
    adapter.advance_frames(5)
    assert not adapter.handed_over
    adapter.take_over()
    assert adapter.history == History(False, handed_over=True)
    assert adapter.history.clean_start
    assert adapter.handed_over
    assert adapter.take_overs == 1


def test_a_state_saved_after_it_is_a_clean_start_and_a_counted_run_takes_it(
    adapter: _Counting,
) -> None:
    adapter.take_over()
    adapter.advance_frames(7)
    state = adapter.save_state()
    assert adapter.state_history(state).clean_start
    assert adapter.state_history(state).origin == "the user's starting point"
    adapter.advance_frames(3)
    assert _begin(adapter, state) == state.id
    assert adapter.current_frame() == Frame(7)
    assert adapter.history.clean_start


def test_a_write_after_it_makes_the_timeline_and_later_states_not_clean(
    adapter: _Counting,
) -> None:
    adapter.take_over()
    clean = adapter.save_state()
    record = poke(adapter)
    assert adapter.history.handed_over
    assert adapter.history.writes == (record,)
    assert not adapter.history.clean_start
    later = adapter.save_state()
    assert not adapter.state_history(later).clean_start
    with pytest.raises(InvalidValueError, match="isn't a clean start"):
        _begin(adapter, later)
    assert adapter.state_history(clean).clean_start  # the earlier state is still clean


def test_a_state_saved_before_it_is_no_clean_start(adapter: _Counting) -> None:
    before = adapter.save_state()
    adapter.take_over()
    assert not adapter.state_history(before).clean_start
    adapter.load_state(before)
    assert not adapter.history.from_power_on
    assert not adapter.history.handed_over
    assert not adapter.history.clean_start
    assert adapter.history.origin == "unknown"


def test_a_second_take_over_is_allowed(adapter: _Counting) -> None:
    adapter.take_over()
    adapter.advance_frames(4)
    adapter.take_over()
    assert adapter.history.clean_start
    assert adapter.take_overs == 2


# --- AC 3: refused with nothing changed and the backend not asked -----------------------------


def test_refused_after_a_write_on_the_live_history(adapter: _Counting) -> None:
    record = poke(adapter)
    with pytest.raises(InvalidValueError, match="memory was written on this connection"):
        adapter.take_over()
    assert adapter.take_overs == 0
    assert not adapter.handed_over
    assert adapter.history == History(False, (record,))


def test_refused_with_a_frame_hook_installed(adapter: _Counting) -> None:
    def hook() -> None:
        pass

    adapter.add_frame_hook(hook)
    with pytest.raises(InvalidValueError, match="a frame hook is running"):
        adapter.take_over()
    assert adapter.take_overs == 0
    assert not adapter.handed_over
    assert adapter.history == History(False)
    assert adapter.frame_hooks == (hook,)


def test_refused_when_not_connected() -> None:
    adapter = _Counting()
    with pytest.raises(NotConnectedError):
        adapter.take_over()
    assert adapter.take_overs == 0
    assert not adapter.handed_over


# --- AC 4: no power-on after a hand-over ------------------------------------------------------


def test_power_on_is_refused_after_it(adapter: _Counting) -> None:
    adapter.advance_frames(9)
    adapter.take_over()
    with pytest.raises(InvalidValueError, match="handed over by the user"):
        adapter.power_on()
    assert adapter.power_ons == 0
    assert adapter.current_frame() == Frame(9)
    assert adapter.history.clean_start
    assert adapter.history.handed_over


def test_after_disconnect_and_connect_the_flag_is_gone_and_power_on_works(
    adapter: _Counting,
) -> None:
    adapter.take_over()
    adapter.disconnect()
    adapter.connect()
    assert not adapter.handed_over
    assert not adapter.history.handed_over
    adapter.power_on()
    assert adapter.power_ons == 1
    assert adapter.history.from_power_on
    assert adapter.history.clean_start


# --- AC 5: a backend that fails ---------------------------------------------------------------


def test_an_unexpected_failure_is_raised_as_an_adapter_error() -> None:
    adapter = _Failing(OSError("the emulator went away"))
    adapter.connect()
    with pytest.raises(AdapterError, match="the emulator went away"):
        adapter.take_over()
    assert not adapter.history.handed_over
    assert not adapter.handed_over
    adapter.power_on()  # not handed over: the lab may still power on
    assert adapter.history.clean_start


def test_a_lab_error_is_raised_as_it_is() -> None:
    error = AdapterError("lost the bridge")
    adapter = _Failing(error)
    adapter.connect()
    with pytest.raises(GoblinError) as raised:
        adapter.take_over()
    assert raised.value is error
    assert not adapter.history.handed_over


def test_a_failure_takes_away_any_claimed_start() -> None:
    adapter = _Failing(OSError("no"))
    adapter.connect()
    adapter.power_on()
    assert adapter.history.from_power_on
    with pytest.raises(AdapterError):
        adapter.take_over()
    # The writes it had (none: a write refuses the hand-over before the emulator is asked)
    # are kept, and it claims no start.
    assert adapter.history == History(False)
    assert not adapter.history.clean_start
