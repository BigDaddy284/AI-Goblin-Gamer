"""Show mode's end card (DESIGN.md §6.1; T-616c). No Qt here.

"You have mastered …" with the time and the hits taken, only for a counted run whose pass was
proven by replaying it from the same clean start. Both numbers come from the run's own frames.

Only what the run is judged on is counted (T-755c): for a challenge with a no-damage rule, the
hits taken; for any other, the lives lost, read where the referee reads "no lives lost"
(``lives_place``: the proven setback value, else the lives naming).
"""

from __future__ import annotations

from dataclasses import dataclass

from ai_goblin_gamer.challenges import CountedRun, RuleKind, lives_place
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.understanding import Notebook, Role, Watched, hit_value, watched_at

FRAMES_PER_SECOND = 60
MASTERED = "You have mastered "
NOT_NAMED = "the lab hasn't named the value a hit takes down"
NOT_KEPT = "the run's frames are no longer in memory"


@dataclass(frozen=True, slots=True)
class EndCard:
    challenge: str
    frames: int  # the run's frames: its time in game time
    hits: int | None  # None: the hits can't be counted (``why`` says why)
    hit_value: str | None = None  # "health" or "lives": the value whose falls were counted
    why: str | None = None
    lives_lost: bool = False  # True: the count is of lives lost, not hits taken (T-755c)

    def __post_init__(self) -> None:
        if not isinstance(self.challenge, str) or not self.challenge.strip():
            raise InvalidValueError("an end card names the challenge")
        counts = (self.frames, "frames"), *(() if self.hits is None else ((self.hits, "hits"),))
        for number, what in counts:
            if isinstance(number, bool) or not isinstance(number, int) or number < 0:
                raise InvalidValueError(f"{what} must be a whole number >= 0, got {number!r}")
        if self.hits is None and not self.why:
            raise InvalidValueError("say why the hits can't be counted")

    @property
    def title(self) -> str:
        return f"{MASTERED}{self.challenge}"

    @property
    def hits_text(self) -> str:
        if self.lives_lost:
            return (
                f"lives lost {self.hits}"
                if self.hits is not None
                else f"lives can't be counted ({self.why})"
            )
        return (
            f"hits taken {self.hits}"
            if self.hits is not None
            else f"hits can't be counted ({self.why})"
        )

    @property
    def time(self) -> str:
        """The run's time in game time, to the nearest second, as minutes and seconds."""
        seconds = (self.frames + FRAMES_PER_SECOND // 2) // FRAMES_PER_SECOND
        return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _value(record: FrameRecord, watched: Watched) -> int | None:
    data = record.memory.get(watched.region)
    if data is None or watched.address + watched.size > len(data):
        return None
    raw = data[watched.address : watched.address + watched.size]
    return int.from_bytes(raw, "big" if watched.order == "big" else "little")


def count_hits(records: tuple[FrameRecord, ...], watched: Watched) -> int:
    """How many times the value fell from one frame read to the next (a rise isn't a hit)."""
    hits, last = 0, None
    for record in records:
        value = _value(record, watched)
        if value is None:
            continue
        if last is not None and value < last:
            hits += 1
        last = value
    return hits


def end_card(run: CountedRun, notebook: Notebook) -> EndCard | None:
    """The end card for a proven pass; None for any other run."""
    if not isinstance(run, CountedRun):
        raise InvalidValueError(f"expected a CountedRun, got {run!r}")
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not run.proven:
        return None
    name, frames = run.challenge.name, len(run.inputs)
    if run.challenge.rule(RuleKind.NO_DAMAGE) is None:
        return _lives_card(run, notebook)
    hit = hit_value(notebook)
    if hit is None:
        return EndCard(name, frames, None, why=NOT_NAMED)
    role, watched = hit
    what = "health" if role is Role.HEALTH else "lives"
    if run.record is None:
        return EndCard(name, frames, None, what, NOT_KEPT)
    return EndCard(name, frames, count_hits(run.record.recording.records, watched), what)


def _lives_card(run: CountedRun, notebook: Notebook) -> EndCard:
    """A card counting the falls of the place the referee reads "no lives lost" at."""
    name, frames = run.challenge.name, len(run.inputs)
    place = lives_place(notebook)
    watched: Watched | None = None
    if place is not None:
        try:
            watched = watched_at(place[0], place[1])
        except InvalidValueError:
            watched = None
    if watched is None:
        return EndCard(name, frames, None, why=NOT_NAMED, lives_lost=True)
    if run.record is None:
        return EndCard(name, frames, None, "lives", NOT_KEPT, lives_lost=True)
    lost = count_hits(run.record.recording.records, watched)
    return EndCard(name, frames, lost, "lives", lives_lost=True)


def end_card_text(card: EndCard) -> str:
    """ "You have mastered no damage | time 01:05 | hits taken 0"."""
    if not isinstance(card, EndCard):
        raise InvalidValueError(f"expected an EndCard, got {card!r}")
    return f"{card.title} | time {card.time} | {card.hits_text}"
