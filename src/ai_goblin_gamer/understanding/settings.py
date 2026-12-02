"""Game setup: the game's own settings, found by experiment (DESIGN.md §3.2, T-508a1).

The lab knows no menu. On each opening screen on its way to play (T-512a), it tries each
button, tapped one to a few times, then carries on to play exactly as before, padded so every
try reaches play on the same frame. A memory value that ends up different at the play moment
and then holds still in play was set by that choice: a setting. Values that move in play (a
clock, a random number) are not settings. A try after which the game no longer moves the way
it does on the plain way in (paused, say) tells nothing and is left out. The same buttons are
then tapped once play has begun: a value they change there too (where the player stands, say)
belongs to play, not to the setup, and is not a setting. It only presses
buttons, and the game is put back where it was.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Button, Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.starting import PlayStart

SETTING = "setting: "
SETTINGS = "settings"
DEFAULT_TAPS = 3
DEFAULT_HOLD = 120
DEFAULT_GAP = 10  # frames from one tap to the next
LOOKS = 5  # times memory is read while the game is left alone in play
ALIVE_SHARE = 0.5  # of what moves on the plain way in, at least this much must still move


@dataclass(frozen=True, slots=True)
class Choice:
    """One try on an opening screen: a button tapped a number of times."""

    screen: int  # 0: the first screen; n: the screen after the path's n-th press
    button: str
    taps: int

    def describe(self) -> str:
        times = "once" if self.taps == 1 else f"{self.taps} times"
        return f"{self.button} tapped {times} on opening screen {self.screen + 1}"


Looks = list[dict[str, bytes]]  # memory at each look, from the play moment on


def tap_steps(button: Button, taps: int, gap: int, length: int) -> list[list[Button]]:
    """A button tapped ``taps`` times, ``gap`` frames apart, padded to ``length`` frames."""
    return [[button] if k % gap == 0 and k < taps * gap else [] for k in range(length)]


def _whole(value: object, name: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise InvalidValueError(f"{name} must be a whole number of at least {least}")
    return value


def _play(adapter: EmulatorAdapter, steps: Sequence[Sequence[Button]]) -> None:
    for held in steps:
        adapter.set_buttons(held)
        adapter.advance_frames(1)
    adapter.set_buttons([])


def _run(
    adapter: EmulatorAdapter,
    path: Sequence[Sequence[Sequence[Button]]],
    insert: Sequence[Sequence[Button]],
    screen: int,
    regions: Sequence[str],
    hold: int,
) -> Looks:
    adapter.power_on()
    before = [step for press in path[:screen] for step in press]
    after = [step for press in path[screen:] for step in press]
    _play(adapter, [*before, *insert, *after])
    looks: Looks = []
    for k in range(LOOKS):
        if k:
            _play(adapter, [[] for _ in range(hold // (LOOKS - 1))])
        looks.append(
            {r: adapter.read_memory(r, 0, adapter.capabilities.region(r).size) for r in regions}
        )
    return looks


def _moving(looks: Looks) -> set[tuple[str, int]]:
    moved: set[tuple[str, int]] = set()
    for region, first in looks[0].items():
        for later in looks[1:]:
            data = later[region]
            moved.update((region, a) for a in range(len(first)) if first[a] != data[a])
    return moved


def find_settings(
    adapter: EmulatorAdapter,
    start: PlayStart,
    *,
    taps: int = DEFAULT_TAPS,
    hold: int = DEFAULT_HOLD,
    gap: int = DEFAULT_GAP,
) -> tuple[Finding, ...]:
    """One finding per setting found, or one "not found"; the game is put back after."""
    if not isinstance(start, PlayStart):
        raise InvalidValueError(f"expected the PlayStart from reach_play, got {start!r}")
    _whole(taps, "taps", 1)
    _whole(hold, "hold", LOOKS - 1)
    _whole(gap, "gap", 1)
    caps = adapter.capabilities
    for needed in (
        Capability.POWER_ON,
        Capability.SAVE_STATES,
        Capability.INPUT,
        Capability.FRAME_ADVANCE,
        Capability.READ_MEMORY,
    ):
        caps.require(needed)
    if not start.found:
        return (_not_found("the lab found no opening screens on its way to play"),)
    regions = [r.name for r in caps.regions if r.writable] or [r.name for r in caps.regions]
    writes = len(adapter.write_log)
    back = adapter.save_state()
    try:
        found = _search(adapter, start, regions, taps, hold, gap)
    finally:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons([])
            adapter.load_state(back)
        with contextlib.suppress(GoblinError):
            adapter.release_state(back)
    if len(adapter.write_log) != writes:
        raise InvalidValueError("memory was written while looking for settings")
    return found


def _search(
    adapter: EmulatorAdapter,
    start: PlayStart,
    regions: Sequence[str],
    taps: int,
    hold: int,
    gap: int,
) -> tuple[Finding, ...]:
    adapter.power_on()
    if adapter.current_frame() != start.start:
        raise InvalidValueError(
            "settings are looked for from power-on, so the way into play must be found from "
            "power-on too (power on, then reach_play)"
        )
    path = start.press_steps()
    pause: list[list[Button]] = [[] for _ in range(taps * gap)]
    base = _run(adapter, path, pause, 0, regions, hold)
    again = _run(adapter, path, pause, 0, regions, hold)
    if base != again:
        return (
            _not_found(
                "the plain way in didn't repeat exactly, so a choice can't be told", 2, sure=False
            ),
        )
    moving = _moving(base)
    settings: dict[tuple[str, int], dict[Choice, int]] = {}
    played: set[tuple[str, int]] = set()  # values the buttons also change once in play
    tried = 0
    for screen in range(len(path) + 1):
        for button in adapter.capabilities.buttons:
            for count in range(1, taps + 1):
                tapping = tap_steps(button, count, gap, taps * gap)
                looks = _run(adapter, path, tapping, screen, regions, hold)
                moved = _moving(looks)
                if screen == len(path):
                    played.update(
                        (region, address)
                        for region in regions
                        for address, (a, b) in enumerate(
                            zip(looks[0][region], base[0][region], strict=True)
                        )
                        if a != b
                    )
                    continue
                tried += 1
                if moving and len(moved & moving) < ALIVE_SHARE * len(moving):
                    continue  # the game isn't moving as it does on the plain way in
                choice = Choice(screen, button.name, count)
                for region in regions:
                    first, plain = looks[0][region], base[0][region]
                    for address in range(len(first)):
                        key = (region, address)
                        if first[address] == plain[address] or key in moving or key in moved:
                            continue
                        settings.setdefault(key, {})[choice] = first[address]
    settings = {key: choices for key, choices in settings.items() if key not in played}
    if not settings:
        return (
            _not_found(
                f"tried {tried} choices on {len(path)} opening screen(s); none set a value that "
                "then held still in play",
                tried,
            ),
        )
    return tuple(
        _finding(region, address, base[0][region][address], choices, (hold, gap, taps * gap))
        for (region, address), choices in sorted(settings.items())
    )


def _order(choice: Choice) -> tuple[int, int, str]:
    return (choice.screen, choice.taps, choice.button)


def _finding(
    region: str,
    address: int,
    plain: int,
    choices: Mapping[Choice, int],
    timing: tuple[int, int, int],  # hold, gap and the length of each try's tapping
) -> Finding:
    hold, gap, length = timing
    subject = f"{region} 0x{address:04X}"
    values = sorted({plain, *choices.values()})
    by_value: dict[int, list[Choice]] = {}
    for choice, value in choices.items():
        by_value.setdefault(value, []).append(choice)
    parts = [f"{plain} with no choice made"] + [
        f"{value} after {min(by_value[value], key=_order).describe()}"
        for value in sorted(by_value)
        if value != plain
    ]
    plain_way = Evidence(
        EvidenceKind.EXPERIMENT,
        f"from power-on, the same way into play with no choice made, played twice: {subject} "
        f"was {plain} both times",
        trials=2,
        details={"kind": "setting unchosen", "region": region, "address": address, "value": plain},
    )
    evidence = [plain_way] + [
        Evidence(
            EvidenceKind.EXPERIMENT,
            f"from power-on, {choice.describe()} and then the same way into play: {subject} was "
            f"{value} (with no choice made, {plain}) and held still for {hold} frames",
            trials=1,
            details={
                "kind": "setting",
                "region": region,
                "address": address,
                "size": 1,
                "order": None,
                "screen": choice.screen,
                "button": choice.button,
                "taps": choice.taps,
                "gap": gap,
                "length": length,
                "value": value,
                "plain": plain,
                "values": tuple(values),
            },
        )
        for choice, value in sorted(
            choices.items(), key=lambda cv: (cv[0].screen, cv[0].button, cv[0].taps)
        )
    ]
    return Finding(
        f"{SETTING}{subject}",
        f"set on the opening screens and then fixed in play: {'; '.join(parts)}",
        Confidence.HIGH,
        tuple(evidence),
    )


def _not_found(why: str, trials: int = 1, *, sure: bool = True) -> Finding:
    search = Evidence(EvidenceKind.EXPERIMENT, why, trials=max(1, trials), supports=False)
    return Finding(
        SETTINGS,
        "not found: no setting was seen on the opening screens"
        if sure
        else "not sure: the game didn't play the same way twice, so a setting can't be told",
        Confidence.UNKNOWN,
        (search,),
    )
