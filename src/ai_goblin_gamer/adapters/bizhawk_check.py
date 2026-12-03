"""The real-emulator check (T-119): every bridge feature tried once against a real EmuHawk.

The user runs it on their own PC with a game they own. It uses only emulator mechanics and
records nothing about the game beyond its fingerprint. Each check says what it settles from
``docs/bizhawk_bridge.md`` ([verify] items). The one memory write puts back the value that
was already there, and is undone by loading the state saved just before it.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass

from ai_goblin_gamer.adapters.base import EmulatorAdapter
from ai_goblin_gamer.core import AdapterError, Capability, GoblinError

LOOK = "LOOK"  # needs the person's eyes, not a pass or fail


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    outcome: str  # "PASS", "FAIL" or LOOK
    detail: str

    def line(self) -> str:
        return f"[{self.outcome}] {self.name}: {self.detail}"


# Domains the whole-domain check couldn't read during this run of the checks; later comparisons
# leave them out so one bad domain doesn't fail every other check. The whole-domain check
# reports them.
_LEFT_OUT: ContextVar[frozenset[str]] = ContextVar("left_out", default=frozenset())


def _memory(adapter: EmulatorAdapter) -> dict[str, bytes]:
    """Every memory the game can change. Read-only domains (the cartridge) can't change, and on
    systems with large cartridges re-reading them for every comparison would take many minutes;
    the whole-domain check still reads them once in full."""
    left_out = _LEFT_OUT.get()
    regions = [r for r in adapter.capabilities.regions if r.writable and r.name not in left_out]
    return {r.name: adapter.read_memory(r.name, 0, r.size) for r in regions}


def _identity(adapter: EmulatorAdapter) -> str:
    game = adapter.game_id()
    caps = adapter.capabilities
    detail = (
        f"system {game.system}, fingerprint {game.algorithm} {game.digest[:16]}...; "
        f"{len(caps.regions)} memory domains, {len(caps.buttons)} buttons"
    )
    unreadable = getattr(adapter, "unreadable", ())
    if unreadable:
        detail += "; EmuHawk lists these but they can't be read, so they're left out: " + (
            ", ".join(unreadable)
        )
    return detail


def _domains(adapter: EmulatorAdapter) -> str:
    caps = adapter.capabilities
    if not caps.regions or not caps.buttons:
        raise AssertionError("no memory domains or no buttons were reported")
    regions = ", ".join(
        f"{r.name} ({r.size} bytes{'' if r.writable else ', read-only'})" for r in caps.regions
    )
    return f"domains: {regions}; buttons: {', '.join(b.name for b in caps.buttons)}"


def _read_all(adapter: EmulatorAdapter) -> str:
    """Read every domain in full; a domain that fails is named, and the rest still checked."""
    sizes = []
    failed: list[str] = []
    for region in adapter.capabilities.regions:
        try:
            data = adapter.read_memory(region.name, 0, region.size)
        except AdapterError as exc:
            try:
                adapter.current_frame()  # is it this domain, or is EmuHawk gone?
            except AdapterError:
                raise exc from None
            failed.append(f"{region.name}: {exc}")
            _LEFT_OUT.set(_LEFT_OUT.get() | {region.name})
            continue
        if len(data) != region.size:
            raise AssertionError(f"{region.name}: read {len(data)} of {region.size} bytes")
        sizes.append(region.size)
    chunk = int(getattr(adapter, "read_chunk", 4096))
    big = sum(1 for s in sizes if s > chunk)
    if failed:
        raise AssertionError(
            f"read {len(sizes)} domains in full, but these failed (left out of later checks): "
            + "; ".join(failed)
        )
    return (
        f"read every domain in full, at most {chunk} bytes a request "
        f"({big} larger than that, read in several)"
    )


def _steady(full: dict[str, bytes], again: dict[str, bytes], other: dict[str, bytes]) -> str:
    """Where ``other`` differs from ``full``, leaving out bytes that differ between two full
    reads of the same moment (they change on their own, whichever way they are read)."""
    names = []
    for name, data in full.items():
        if other[name] == data:
            continue
        steady = [a == b for a, b in zip(data, again[name], strict=True)]
        if len(other[name]) != len(data) or any(
            same and a != b for same, a, b in zip(steady, data, other[name], strict=True)
        ):
            names.append(name)
    return ", ".join(sorted(names))


def _changed_reads(adapter: EmulatorAdapter) -> str:
    """Fetching only what changed (T-624b) must give exactly what reading in full gives."""
    if not hasattr(adapter, "use_hashes"):
        return "this connection reads memory in full every time"
    before = adapter.use_hashes
    start = adapter.save_state()
    wrong: list[str] = []
    moments = 0

    def compare(moment: str) -> None:
        nonlocal moments
        moments += 1
        adapter.use_hashes = True
        quick = _memory(adapter)
        adapter.use_hashes = False
        full, again = _memory(adapter), _memory(adapter)
        names = _steady(full, again, quick)
        if names:
            wrong.append(f"{moment}: {names}")

    try:
        compare("at the start")
        for step in range(1, 4):
            adapter.advance_frames(5)
            compare(f"after {5 * step} frames")
        adapter.load_state(start)
        compare("after loading the state")
    finally:
        adapter.use_hashes = before
        adapter.release_state(start)
    if wrong:
        raise AssertionError(
            "fetching only the memory that changed gave different bytes than reading in "
            "full; turn it off until this is fixed: " + "; ".join(wrong)
        )
    unhashed = sorted(getattr(adapter, "unhashed", ()))
    return (
        f"fetching only what changed gave the same memory as reading in full at {moments} "
        "moments"
        + (
            f"; EmuHawk can't hash these, so they are read in full: {', '.join(unhashed)}"
            if unhashed
            else ""
        )
    )


def _advance(adapter: EmulatorAdapter) -> str:
    for count in (1, 10):
        start = adapter.current_frame().number
        end = adapter.advance_frames(count).number
        if end - start != count:
            raise AssertionError(f"asked for {count} frames, the frame count moved {end - start}")
    return "advancing 1 and 10 frames moved the frame count by exactly 1 and 10"


def _buttons(adapter: EmulatorAdapter) -> str:
    start = adapter.save_state()
    adapter.advance_frames(30)
    idle = _memory(adapter)
    moved = []
    for button in adapter.capabilities.buttons:
        adapter.load_state(start)
        adapter.set_buttons([button])
        adapter.advance_frames(30)
        adapter.set_buttons([])
        if _memory(adapter) != idle:
            moved.append(button.name)
    adapter.load_state(start)
    if not moved:
        return (
            "no button changed memory within 30 frames from this moment (fine on a title "
            "screen or a pause; try again during play)"
        )
    return f"holding these changed memory within 30 frames: {', '.join(moved)}"


NAMED = 8  # addresses named per domain; the rest are counted


def differing(first: dict[str, bytes], second: dict[str, bytes]) -> str:
    """Which bytes differ, by domain: "RAM: 3 bytes (0x0010, 0x0011, 0x0400)"."""
    parts = []
    for name in sorted(set(first) | set(second)):
        a, b = first.get(name, b""), second.get(name, b"")
        places = [i for i in range(max(len(a), len(b))) if a[i : i + 1] != b[i : i + 1]]
        if places:
            shown = ", ".join(f"0x{i:04X}" for i in places[:NAMED])
            more = f", and {len(places) - NAMED} more" if len(places) > NAMED else ""
            parts.append(
                f"{name}: {len(places)} byte{'s' if len(places) > 1 else ''} ({shown}{more})"
            )
    return "; ".join(parts)


def _states(adapter: EmulatorAdapter) -> str:
    handle = adapter.save_state()
    try:
        frame, memory = adapter.current_frame(), _memory(adapter)
        adapter.advance_frames(60)
        for _ in range(2):
            adapter.load_state(handle)
            now, loaded = adapter.current_frame(), _memory(adapter)
            if now != frame:
                raise AssertionError(
                    f"loading the state put the game at frame {now.number}, not {frame.number}"
                )
            if loaded != memory:
                raise AssertionError(
                    "loading the state did not bring back the same memory: "
                    + differing(memory, loaded)
                )
    finally:
        adapter.release_state(handle)
    return (
        "saving, playing 60 frames and loading twice restored the frame and all changeable memory"
    )


REPLAY_FRAMES = 30
REPLAYS = 3


def _replays(adapter: EmulatorAdapter) -> str:
    """Nothing pressed, played again and again from one state: does everything repeat?"""
    screens = adapter.capabilities.supports(Capability.SCREEN)
    first = _memory(adapter)
    again = _memory(adapter)  # no frame between: only reading happened
    start = adapter.save_state()
    loaded_pictures, ends = [], []
    try:
        for _ in range(REPLAYS):
            adapter.load_state(start)
            loaded_pictures.append(adapter.screen() if screens else None)
            adapter.set_buttons([])
            adapter.advance_frames(REPLAY_FRAMES)
            ends.append((_memory(adapter), adapter.screen() if screens else None))
        adapter.load_state(start)  # the game is left where it was
    finally:
        adapter.release_state(start)
    problems = []
    read = differing(first, again)
    if read:
        problems.append("these bytes changed just from being read: " + read)
    replayed = "; ".join(filter(None, (differing(ends[0][0], m) for m, _ in ends[1:])))
    if replayed:
        problems.append(f"after {REPLAY_FRAMES} frames, replays differed in " + replayed)
    same_end = all(picture == ends[0][1] for _, picture in ends)
    if not same_end:
        problems.append(f"the picture after {REPLAY_FRAMES} frames differed between replays")
    note = ""
    if screens:
        same_loaded = all(p == loaded_pictures[0] for p in loaded_pictures)
        note = "; the picture right after loading the state was " + (
            "the same each time"
            if same_loaded
            else "not the same each time (EmuHawk shows the last frame it drew until it draws "
            "another)"
        )
    if problems:
        raise AssertionError("; ".join(problems) + note)
    return (
        f"{REPLAYS} replays of {REPLAY_FRAMES} frames with nothing pressed from one state gave "
        f"the same memory{' and picture' if screens else ''}, and reading changed nothing" + note
    )


def _release(adapter: EmulatorAdapter) -> str:
    kept = adapter.save_state()
    frame, memory = adapter.current_frame(), _memory(adapter)
    for _ in range(200):  # many short-lived states, as thinking ahead makes
        adapter.advance_frames(1)
        adapter.release_state(adapter.save_state())
    adapter.load_state(kept)
    if adapter.current_frame() != frame or _memory(adapter) != memory:
        raise AssertionError("after dropping other states, the kept state didn't load back")
    adapter.release_state(kept)
    return "made and dropped 200 states; the kept state still loaded back exactly"


def _speed(adapter: EmulatorAdapter) -> str:
    for percent in (200, 100):
        adapter.set_speed(percent)
    return "set speed to 200% and back to 100% without error (watch EmuHawk's speed if you like)"


def _screen(adapter: EmulatorAdapter) -> str:
    image = adapter.screen()
    lit = len(set(image.pixels[i : i + 3] for i in range(0, len(image.pixels), 3)))
    return (
        f"captured a {image.width}x{image.height} picture with {lit} different colours; "
        "check the app's Game tab shows the same picture as EmuHawk"
    )


def _write(adapter: EmulatorAdapter) -> str:
    left_out = _LEFT_OUT.get()
    writable = [r for r in adapter.capabilities.regions if r.writable and r.name not in left_out]
    if not writable:
        raise AssertionError("no domain was reported writable")
    region = writable[0]
    before = adapter.save_state()
    value = adapter.read_memory(region.name, 0, 1)
    logged = len(adapter.write_log)
    adapter.write_memory(region.name, 0, value, source="T-119 check (same value written back)")
    if adapter.read_memory(region.name, 0, 1) != value:
        raise AssertionError("the byte did not read back")
    if len(adapter.write_log) != logged + 1:
        raise AssertionError("the write was not logged")
    adapter.load_state(before)
    if not adapter.history.clean:
        raise AssertionError("loading the earlier state did not bring back a clean history")
    return (
        f"wrote {region.name} byte 0 with the value it already had: it read back and was "
        "logged; loading the earlier state brought back a clean history"
    )


def _power_on(adapter: EmulatorAdapter) -> str:
    before = adapter.save_state()
    adapter.power_on()
    if not adapter.history.clean_start:
        raise AssertionError("power-on did not give a clean start")
    frame, memory = adapter.current_frame(), _memory(adapter)
    adapter.advance_frames(30)
    adapter.power_on()
    same_frame = adapter.current_frame() == frame
    same_memory = _memory(adapter) == memory
    adapter.load_state(before)
    detail = (
        f"the game restarted (frame count {frame.number} after power-on); a state from "
        "before power-on still loads"
    )
    if not (same_frame and same_memory):
        raise AssertionError(
            f"two power-ons gave a different {'frame' if not same_frame else 'memory'}; " + detail
        )
    return detail + "; two power-ons gave the same frame and memory"


CHECKS: tuple[tuple[str, Callable[[EmulatorAdapter], str]], ...] = (
    ("memory domains and buttons [T-112, T-117]", _domains),
    ("whole-domain reads [T-113]", _read_all),
    ("changed-memory reads match full reads [T-624b]", _changed_reads),
    ("exact frame advance [T-116]", _advance),
    ("held buttons act [T-112]", _buttons),
    ("save and load restore [T-115]", _states),
    ("replays repeat [T-623b]", _replays),
    ("dropping states [T-510a]", _release),
    ("speed [T-116]", _speed),
    ("screen capture [T-114]", _screen),
    ("memory write is logged [T-117]", _write),
    ("power-on [T-501]", _power_on),
)


def run_checks(adapter: EmulatorAdapter, say: Callable[[str], None]) -> list[CheckResult]:
    """Run every check on a connected adapter, reporting each line as it finishes."""
    _LEFT_OUT.set(frozenset())  # each run finds its own
    results = [CheckResult("connected [T-111]", "PASS", _identity(adapter))]
    say(results[0].line())
    for name, check in CHECKS:
        if name.startswith("power-on") and not adapter.capabilities.supports(Capability.POWER_ON):
            result = CheckResult(name, "FAIL", "the adapter doesn't report power-on")
        else:
            began = time.monotonic()
            try:
                detail = check(adapter)
                outcome = LOOK if name.startswith(("screen", "held buttons")) else "PASS"
            except (AssertionError, GoblinError) as exc:
                detail, outcome = str(exc) or traceback.format_exc(limit=1), "FAIL"
            result = CheckResult(name, outcome, f"{detail} ({time.monotonic() - began:.1f} s)")
        results.append(result)
        say(result.line())
    return results


def wait_for_loss(adapter: EmulatorAdapter, seconds: float, *, every: float = 0.5) -> CheckResult:
    """After the person closes EmuHawk, the next call must fail and later ones fail fast."""
    name = "closing EmuHawk is noticed [T-118, T-119]"
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            adapter.game_id()  # always asks EmuHawk (the frame number may be one it was told)
        except AdapterError:
            began = time.monotonic()
            try:
                adapter.game_id()
            except AdapterError:
                fast = time.monotonic() - began < 1.0
                return CheckResult(
                    name,
                    "PASS" if fast else "FAIL",
                    "the lost connection was noticed"
                    + (" and later calls fail at once" if fast else ", but later calls were slow"),
                )
            return CheckResult(name, "FAIL", "a call worked again after the connection was lost")
        time.sleep(every)
    return CheckResult(name, "FAIL", f"EmuHawk still answered after {seconds:.0f} seconds")
