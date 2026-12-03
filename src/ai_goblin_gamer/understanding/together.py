"""What buttons do together, found by experiment (T-630a, DESIGN.md §3.2).

From one save state the lab plays: nothing, then every set of one, two and three buttons held
for a while, each more than once. A set "adds something" when the game then plays out
differently from nothing pressed and from every smaller part of the set; otherwise it is "the
same as" the smallest part it played out exactly as (two buttons that cancel, a button ignored
while another is held). A set that doesn't repeat, or has a part that doesn't, is "not known":
never guessed at.

Two kinds of byte are set aside before anything is compared: those that differed between the
replays of nothing pressed (they change on their own), and those every single button changed
(copies of the pad, which would make every set look different from every other).

Nothing here knows any game. What a set does is judged at the one moment the experiment
started from: a set that adds nothing there may add something at another moment, and the
finding says where it was tried. Memory only: the picture is not compared.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Button, Capability, Frame, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.experiments import Experiment, Noise, Trial, noise
from ai_goblin_gamer.observation.memory_changes import diff_memory
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

TOGETHER = "buttons held together"  # the finding's subject
DEFAULT_FRAMES = 20
DEFAULT_REPEATS = 2
DEFAULT_MOST = 3
LIMIT = 400  # sets tried at most; with more, the largest size is left out
NAMED = 8  # sets of one size named in the claim when there are more than one more than this

Names = tuple[str, ...]
Place = tuple[str, int]  # (region, address)
SIZES = {2: "pairs", 3: "threes", 4: "fours"}


def _sized(size: int) -> str:
    return SIZES.get(size, f"sets of {size}")


def _named(names: Names) -> str:
    return "+".join(names) if names else "nothing pressed"


@dataclass(frozen=True, slots=True)
class Held:
    """One set of buttons held together, and what it was like.

    ``same_as`` is the smaller part it played out exactly as (``()`` is nothing pressed), or
    None when it is like no smaller part. ``known`` is False when the set, or a part of it,
    gave different results each time: then nothing is said about it.
    """

    buttons: Names
    same_as: Names | None = None
    known: bool = True

    def __post_init__(self) -> None:
        for names, what in ((self.buttons, "buttons"), (self.same_as, "same_as")):
            if names is None and what == "same_as":
                continue
            if (
                not isinstance(names, tuple)
                or not all(isinstance(n, str) and n for n in names)
                or len(set(names)) != len(names)
            ):
                raise InvalidValueError(f"{what} must be a tuple of different button names")
        if not self.buttons:
            raise InvalidValueError("a held set names at least one button")
        if not isinstance(self.known, bool):
            raise InvalidValueError("known must be True or False")
        if self.same_as is not None:
            if not self.known:
                raise InvalidValueError("a set that is not known is the same as nothing known")
            if not set(self.same_as) < set(self.buttons):
                raise InvalidValueError("a set can only be the same as a smaller part of itself")

    @property
    def adds(self) -> bool | None:
        """True: it does something no smaller part of it does. False: it plays out exactly as
        a smaller part. None: not known."""
        return (self.same_as is None) if self.known else None


@dataclass(frozen=True, slots=True)
class Together:
    """What every set of up to ``most`` buttons did when held from one moment."""

    start: Frame
    state: str
    frames: int
    repeats: int
    asked: int  # the largest size asked for
    most: int  # the largest size tried (smaller than asked when there were too many sets)
    held: tuple[Held, ...]
    set_aside: tuple[Place, ...] = ()  # changed on their own with nothing pressed
    copies: tuple[Place, ...] = ()  # every single button changed them: copies of the pad

    def __post_init__(self) -> None:
        if not isinstance(self.start, Frame):
            raise InvalidValueError("start must be a Frame")
        if not isinstance(self.state, str) or not self.state:
            raise InvalidValueError("state must name the save state")
        for value, what, least in (
            (self.frames, "frames", 1),
            (self.repeats, "repeats", 2),
            (self.most, "most", 1),
            (self.asked, "asked", self.most),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise InvalidValueError(f"{what} must be a whole number of at least {least}")
        if not isinstance(self.held, tuple) or not all(isinstance(h, Held) for h in self.held):
            raise InvalidValueError("held must be a tuple of Held")
        seen = [frozenset(h.buttons) for h in self.held]
        if len(set(seen)) != len(seen) or any(len(s) > self.most for s in seen):
            raise InvalidValueError("each set is listed once and holds at most `most` buttons")
        for places, what in ((self.set_aside, "set_aside"), (self.copies, "copies")):
            if not isinstance(places, tuple) or not all(
                isinstance(p, tuple)
                and len(p) == 2
                and isinstance(p[0], str)
                and isinstance(p[1], int)
                and not isinstance(p[1], bool)
                for p in places
            ):
                raise InvalidValueError(f"{what} must be a tuple of (region, address)")

    @property
    def answered(self) -> bool:
        """Some button alone changed something: the moment answers to the pad. When none did,
        nothing can be said about any set."""
        return any(len(h.buttons) == 1 and h.adds is True for h in self.held)

    def of(self, buttons: Iterable[str]) -> Held | None:
        """What is recorded about exactly these buttons held together, if they were tried."""
        wanted = frozenset(buttons)
        return next((h for h in self.held if frozenset(h.buttons) == wanted), None)

    def adding(self, size: int | None = None) -> tuple[Names, ...]:
        """The sets of two or more (or of ``size``) that do something of their own."""
        return self._sets(True, size)

    def same(self, size: int | None = None) -> tuple[Names, ...]:
        """The sets of two or more (or of ``size``) that play out as a smaller part does."""
        return self._sets(False, size)

    def unknown(self, size: int | None = None) -> tuple[Names, ...]:
        return self._sets(None, size)

    def _sets(self, adds: bool | None, size: int | None) -> tuple[Names, ...]:
        if not self.answered:
            return ()
        return tuple(
            h.buttons
            for h in self.held
            if h.adds is adds and (len(h.buttons) == size if size else len(h.buttons) > 1)
        )

    def claim(self) -> str:
        if not self.answered:
            return (
                f"no button alone changed anything within {self.frames} frames from this "
                "moment, so what buttons do together is not known" + self._notes()
            )
        parts = []
        for size in range(2, self.most + 1):
            adding, same, unknown = self.adding(size), self.same(size), self.unknown(size)
            total = len(adding) + len(same) + len(unknown)
            if not total:
                continue
            smaller = "neither button does alone" if size == 2 else "no smaller part of them does"
            text = f"{len(adding)} of the {total} {_sized(size)} do something {smaller}"
            if adding:
                # Every set is in the evidence; the line names them all only while it reads well.
                shown = adding if len(adding) <= NAMED + 1 else adding[:NAMED]
                rest = len(adding) - len(shown)
                text += f" ({', '.join(_named(names) for names in shown)}"
                text += f" and {rest} more)" if rest else ")"
            if same:
                text += f", {len(same)} play out exactly as a smaller part of them does"
            if unknown:
                text += f", {len(unknown)} are not known (different results each time)"
            parts.append(text)
        said = "; ".join(parts) if parts else "only single buttons were tried"
        return f"held for {self.frames} frames: {said}" + self._notes()

    def _notes(self) -> str:
        notes = []
        if self.most < self.asked:
            sizes = [_sized(size) for size in range(max(self.most, 1) + 1, self.asked + 1)]
            notes.append(f"{' and '.join(sizes)} were not tried: too many sets")
        if self.copies:
            count = len(self.copies)
            notes.append(
                f"{count} memory byte{'s' if count != 1 else ''} every button changes "
                f"{'were' if count != 1 else 'was'} not compared"
            )
        if self.set_aside:
            count = len(self.set_aside)
            notes.append(
                f"{count} memory byte{'s' if count != 1 else ''} that changed on "
                f"{'their' if count != 1 else 'its'} own with nothing pressed "
                f"{'were' if count != 1 else 'was'} set aside"
            )
        return "" if not notes else " (" + "; ".join(notes) + ")"

    def to_finding(self) -> Finding:
        evidence = Evidence(
            EvidenceKind.EXPERIMENT,
            f"from frame {self.start.number}, played {self.frames} frames with nothing pressed "
            f"and with each set of up to {self.most} buttons held, {self.repeats} times each, "
            "and compared the memory on every frame",
            frames=(self.start,),
            trials=self.repeats,
            state=self.state,
            supports=self.answered,
            details={
                "frames": self.frames,
                "repeats": self.repeats,
                "asked": self.asked,
                "most": self.most,
                "sets": [
                    {
                        "buttons": list(h.buttons),
                        "known": h.known,
                        "same_as": None if h.same_as is None else list(h.same_as),
                    }
                    for h in self.held
                ],
                "set_aside": [[region, address] for region, address in self.set_aside],
                "copies": [[region, address] for region, address in self.copies],
            },
        )
        confidence = Confidence.CONFIRMED if self.answered else Confidence.UNKNOWN
        return Finding(TOGETHER, self.claim(), confidence, (evidence,))

    @classmethod
    def from_finding(cls, finding: Finding) -> Together:
        """What a "buttons held together" finding records. Any other finding, or one whose
        details are damaged, is refused."""
        if not isinstance(finding, Finding) or finding.subject != TOGETHER:
            raise InvalidValueError(f"expected the '{TOGETHER}' finding, got {finding!r}")
        try:
            evidence = finding.evidence[0]
            details = evidence.details
            (start,) = evidence.frames
            if evidence.state is None:
                raise ValueError("no save state")
            return cls(
                start,
                evidence.state,
                _whole(details["frames"]),
                _whole(details["repeats"]),
                _whole(details["asked"]),
                _whole(details["most"]),
                tuple(
                    Held(
                        _names(item["buttons"]),
                        None if item["same_as"] is None else _names(item["same_as"]),
                        _flag(item["known"]),
                    )
                    for item in details["sets"]
                ),
                _places(details["set_aside"]),
                _places(details["copies"]),
            )
        except (KeyError, TypeError, ValueError, IndexError, InvalidValueError) as exc:
            raise InvalidValueError(f"a damaged '{TOGETHER}' finding: {exc}") from exc


def _whole(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"not a whole number: {value!r}")
    return value


def _flag(value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"not True or False: {value!r}")
    return value


def _names(value: Any) -> Names:
    if isinstance(value, str) or not all(isinstance(n, str) for n in value):
        raise TypeError(f"not a list of button names: {value!r}")
    return tuple(value)


def _places(value: Any) -> tuple[Place, ...]:
    return tuple((str(region), _whole(address)) for region, address in value)


# --- the experiment ---------------------------------------------------------------------------


def _digest(trial: Trial, blank: Mapping[str, tuple[int, ...]]) -> bytes:
    """A trial's memory on every frame, as one digest, with the set-aside bytes blanked."""
    digest = hashlib.sha256()
    for record in trial.recording.records:
        for region in sorted(record.memory):
            data = record.memory[region]
            places = blank.get(region)
            if places:
                masked = bytearray(data)
                for address in places:
                    if address < len(masked):
                        masked[address] = 0
                data = bytes(masked)
            digest.update(region.encode("utf-8") + b"\0" + len(data).to_bytes(8, "big"))
            digest.update(data)
    return digest.digest()


def _touched(idle: Trial, pressed: Trial, ignore: Noise) -> set[Place]:
    found: set[Place] = set()
    for a, b in zip(idle.recording.records, pressed.recording.records, strict=True):
        found.update(
            (c.region, c.address)
            for c in diff_memory(a.memory, b.memory)
            if (c.region, c.address) not in ignore.addresses
        )
    return found


def _by_region(places: Iterable[Place]) -> dict[str, tuple[int, ...]]:
    grouped: dict[str, list[int]] = {}
    for region, address in sorted(places):
        grouped.setdefault(region, []).append(address)
    return {region: tuple(addresses) for region, addresses in grouped.items()}


def sets_up_to(count: int, most: int) -> int:
    """How many sets of 1 to ``most`` there are among ``count`` buttons."""
    return sum(math.comb(count, size) for size in range(1, most + 1))


def learn_together(
    adapter: EmulatorAdapter,
    regions: Iterable[str] | None = None,
    *,
    frames: int = DEFAULT_FRAMES,
    repeats: int = DEFAULT_REPEATS,
    buttons: Iterable[Button] | None = None,
    most: int = DEFAULT_MOST,
) -> Together:
    """Hold every set of up to ``most`` buttons from the current moment and report which do
    something of their own. The game is put back where it started afterwards, with no button
    held."""
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise InvalidValueError(f"frames must be a positive integer, got {frames!r}")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise InvalidValueError(f"repeats must be at least 2, got {repeats!r}")
    if isinstance(most, bool) or not isinstance(most, int) or most < 2:
        raise InvalidValueError(f"most must be at least 2 buttons together, got {most!r}")
    caps = adapter.capabilities
    caps.require(Capability.INPUT)
    chosen = caps.buttons if buttons is None else tuple(buttons)
    for button in chosen:
        if button not in caps.buttons:
            raise InvalidValueError(f"the emulator did not report a button {button!r}")
    if len(set(chosen)) != len(chosen) or len(chosen) < 2:
        raise InvalidValueError("give at least two different buttons to hold together")
    asked = tried = min(most, len(chosen))
    while tried > 1 and sets_up_to(len(chosen), tried) > LIMIT:
        tried -= 1
    experiment = Experiment(adapter, regions, screen=False, keep=False)
    try:
        found = _try_sets(experiment, chosen, frames, repeats, asked, tried)
    except BaseException:
        with contextlib.suppress(GoblinError):
            experiment.close()
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
        raise
    experiment.close()  # its start state is let go: only the game's moment is put back
    adapter.set_buttons(())  # and no button of the last set tried is left held
    return found


def _try_sets(
    experiment: Experiment,
    chosen: tuple[Button, ...],
    frames: int,
    repeats: int,
    asked: int,
    most: int,
) -> Together:
    def play(held: tuple[Button, ...]) -> tuple[Trial, ...]:
        return experiment.repeat([held] * frames, repeats, _named(tuple(b.name for b in held)))

    idle_trials = play(())
    alone = noise(idle_trials)  # what differed with nothing pressed changed on its own
    singles = {button: play((button,)) for button in chosen}
    # A byte every single button changed, compared with nothing pressed, is a copy of the pad
    # (T-304). A button that doesn't repeat is counted too: it can only make the copies fewer.
    touched = [_touched(idle_trials[0], trials[0], alone) for trials in singles.values()]
    copies = set.intersection(*touched)
    blank = _by_region(alone.addresses | copies)

    digests: dict[frozenset[str], bytes | None] = {frozenset(): _digest(idle_trials[0], blank)}
    held: list[Held] = []

    def judge(buttons: tuple[Button, ...], trials: tuple[Trial, ...]) -> None:
        names = tuple(b.name for b in buttons)
        seen = {_digest(trial, blank) for trial in trials}
        parts = [
            tuple(b.name for b in part)
            for size in range(len(buttons))
            for part in itertools.combinations(buttons, size)
        ]
        known = len(seen) == 1 and all(digests[frozenset(part)] is not None for part in parts)
        digest = seen.pop() if known else None
        digests[frozenset(names)] = digest
        same = next((part for part in parts if known and digests[frozenset(part)] == digest), None)
        held.append(Held(names, same, known))

    for button, trials in singles.items():
        judge((button,), trials)
    del singles  # the recordings are no longer needed: only digests are kept
    if any(h.adds for h in held):  # the moment answers to the pad
        for size in range(2, most + 1):
            for buttons in itertools.combinations(chosen, size):
                judge(buttons, play(buttons))
    return Together(
        idle_trials[0].start.frame,
        experiment.start.id,
        frames,
        repeats,
        asked,
        most,
        tuple(held),
        tuple(sorted(alone.addresses)),
        tuple(sorted(copies)),
    )
