"""The lab learns the controls through the real Lua script, on emulators with quirks (T-623c).

A real EmuHawk showed every button "gave different results each time": things that change on
their own, or a picture shown right after loading a state that is the last one drawn. The mock
EmuHawk imitates both; the lab must still learn what the buttons do, and say what it set aside.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.understanding import ControlEffect, learn_controls

FRAMES = 12
NOISY = range(0x10, 0x13)  # three bytes that read differently every time


@pytest.fixture
def learned() -> Iterator[Callable[..., tuple[ControlEffect, ...]]]:
    made: list[tuple[BizHawkAdapter, MockEmuHawk]] = []

    def learn(**options: Any) -> tuple[ControlEffect, ...]:
        adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
        emuhawk = MockEmuHawk(adapter.start_listening(), seed=4, **options).start()
        made.append((adapter, emuhawk))
        adapter.connect()
        buttons = adapter.capabilities.buttons
        # Somewhere past the first screen: every button in turn for a while.
        for i in range(90):
            adapter.set_buttons([buttons[(i // 15) % len(buttons)]])
            adapter.advance_frames(1)
        adapter.set_buttons([])
        return learn_controls(adapter, frames=FRAMES)

    yield learn
    for adapter, emuhawk in made:
        adapter.close()
        emuhawk.stop()
        assert emuhawk.errors == []


def without(effect: ControlEffect, aside: set[tuple[str, int]]) -> ControlEffect:
    """The effect as it would be with those bytes set aside, and nothing else changed."""
    return dataclasses.replace(
        effect,
        state="",
        memory=tuple(c for c in effect.memory if (c.region, c.address) not in aside),
        touched=tuple(t for t in effect.touched if t not in aside),
        set_aside=(),
        screen_set_aside=False,
    )


def plain(effects: tuple[ControlEffect, ...]) -> list[ControlEffect]:
    return [dataclasses.replace(e, state="") for e in effects]


def test_on_a_plain_emulator_every_effect_repeats_and_nothing_is_set_aside(
    learned: Callable[..., tuple[ControlEffect, ...]],
) -> None:
    effects = learned()
    assert all(e.repeatable for e in effects)
    assert any(e.did_something for e in effects)
    assert all(e.set_aside == () and not e.screen_set_aside for e in effects)


def test_bytes_that_read_randomly_are_set_aside_and_the_rest_learned(
    learned: Callable[..., tuple[ControlEffect, ...]],
) -> None:
    reference = learned()
    noisy = learned(noisy={"RAM": NOISY})
    aside = {("RAM", a) for a in NOISY}
    assert all(e.repeatable for e in noisy)
    assert all(set(e.set_aside) == aside for e in noisy)
    assert [without(e, aside) for e in noisy] == [without(e, aside) for e in reference]
    for effect in noisy:
        assert "(3 memory bytes that changed on their own with nothing pressed were set aside)" in (
            effect.claim()
        )
        assert effect.to_finding().evidence[0].details["set_aside"] == tuple(sorted(aside))


def test_a_picture_not_redrawn_on_loading_changes_nothing(
    learned: Callable[..., tuple[ControlEffect, ...]],
) -> None:
    assert plain(learned(stale_screen=True)) == plain(learned())


def test_a_picture_that_never_repeats_is_not_used_but_memory_is(
    learned: Callable[..., tuple[ControlEffect, ...]],
) -> None:
    reference = learned()
    noisy = learned(screen_noise=True)
    assert all(e.repeatable and e.screen_set_aside and e.screen_fraction == 0 for e in noisy)
    assert [(e.memory, e.touched, e.first_difference) for e in noisy] == [
        (e.memory, e.touched, e.first_difference) for e in reference
    ]
    assert all("the picture changed on its own" in e.claim() for e in noisy)
