"""T-853: how busy the graphics card is, as its driver says. The driver here is made up."""

from __future__ import annotations

import ctypes
import time
from collections.abc import Callable
from itertools import chain, cycle, repeat
from typing import Any

import pytest

from ai_goblin_gamer.adapters.card_meter import CardLoad, CardMeter, driver_says, load_driver


def wait_for(what: Callable[[], object], seconds: float = 10.0) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.005)


class Driver:
    """As NVIDIA's: what is asked for is written where it is told to, and 0 means all is well."""

    def __init__(self, cards: list[tuple[int, int, int]], *, wrong: str = "") -> None:
        self.cards, self.wrong = cards, wrong  # busy, degrees, memory

    def __getattr__(self, name: str) -> Callable[..., int]:
        def call(*given: Any) -> int:
            return 9 if name == self.wrong else self._said(name, *given)

        return call

    def _said(self, name: str, *given: Any) -> int:
        if name == "nvmlDeviceGetCount_v2":
            given[0]._obj.value = len(self.cards)
        elif name == "nvmlDeviceGetHandleByIndex_v2":
            given[1]._obj.value = given[0] + 1
        elif name == "nvmlDeviceGetUtilizationRates":
            given[1]._obj.card = self.cards[given[0].value - 1][0]
        elif name == "nvmlDeviceGetTemperature":
            given[2]._obj.value = self.cards[given[0].value - 1][1]
        elif name == "nvmlDeviceGetMemoryInfo":
            given[1]._obj.total = self.cards[given[0].value - 1][2]
        else:
            assert name == "nvmlInit_v2"
        return 0


def test_the_driver_says_how_busy_the_largest_card_is_and_how_hot() -> None:
    asked = driver_says(Driver([(5, 40, 2), (63, 71, 24)]))
    assert asked is not None
    assert asked() == (63, 71)


def test_a_card_that_does_not_say_how_hot_it_is_still_says_how_busy() -> None:
    asked = driver_says(Driver([(63, 71, 24)], wrong="nvmlDeviceGetTemperature"))
    assert asked is not None
    assert asked() == (63, None)


@pytest.mark.parametrize(
    "driver",
    [
        None,
        Driver([]),
        Driver([(1, 1, 1)], wrong="nvmlInit_v2"),
        Driver([(1, 1, 1)], wrong="nvmlDeviceGetCount_v2"),
        Driver([(1, 1, 1)], wrong="nvmlDeviceGetHandleByIndex_v2"),
        Driver([(1, 1, 1)], wrong="nvmlDeviceGetUtilizationRates"),
    ],
)
def test_without_a_card_or_one_that_does_not_say_there_is_no_reading(
    driver: Driver | None,
) -> None:
    assert driver_says(driver) is None


def test_looking_for_the_driver_is_no_error_where_there_is_none() -> None:
    found = load_driver()
    assert found is None or isinstance(found, ctypes.CDLL)


def test_what_is_shown_is_the_mean_of_the_last_while() -> None:
    said = cycle([(0, 70), (100, 70), (50, 70)])
    meter = CardMeter(lambda: lambda: next(said), every=0.001, latest=3)
    wait_for(lambda: meter.read() is not None and len(meter._lately) == 3)
    assert meter.read() == CardLoad(50, 70)
    meter.close()


def test_only_the_latest_count() -> None:
    said = chain([(0, None)] * 50, repeat((80, None)))
    meter = CardMeter(lambda: lambda: next(said), every=0.0, latest=20)
    wait_for(lambda: meter.read() == CardLoad(80, None))
    meter.close()


def test_nothing_is_asked_before_somebody_looks_and_nothing_after_the_end() -> None:
    asked = []

    def find() -> Callable[[], tuple[int, int | None]]:
        asked.append("found")

        def says() -> tuple[int, int | None]:
            asked.append("read")
            return 1, 2

        return says

    meter = CardMeter(find, every=0.001)
    time.sleep(0.05)
    assert asked == []
    meter.read()
    wait_for(lambda: len(asked) > 2)
    meter.close()
    before = len(asked)
    time.sleep(0.05)
    assert len(asked) == before
    meter.close()


def test_a_driver_that_failed_is_asked_again_later() -> None:
    said = chain([10, -1], repeat(90))

    def says() -> tuple[int, int | None]:
        now = next(said)
        if now < 0:
            raise OSError("the PC slept")
        return now, None

    meter = CardMeter(lambda: says, every=0.001, again=0.01)
    wait_for(lambda: meter.read() == CardLoad(90, None))
    meter.close()


def test_a_driver_that_fails_is_no_reading_and_no_error() -> None:
    def fails() -> tuple[int, int | None]:
        raise OSError("the driver is gone")

    meter = CardMeter(lambda: fails, every=0.001)
    meter.read()
    time.sleep(0.05)
    assert meter.read() is None
    meter.close()
    none = CardMeter(lambda: None, every=0.001)
    none.read()
    time.sleep(0.05)
    assert none.read() is None
    none.close()


@pytest.mark.parametrize(
    ("load", "text"),
    [
        (CardLoad(63, 71), "The graphics card is 63% busy, at 71 °C."),
        (CardLoad(0, None), "The graphics card is 0% busy."),
    ],
)
def test_it_can_be_said_in_words(load: CardLoad, text: str) -> None:
    assert str(load) == text
