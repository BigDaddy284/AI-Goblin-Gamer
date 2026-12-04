"""The finding on memory areas that only show other areas' bytes (T-704, decision A-030)."""

from __future__ import annotations

from collections.abc import Iterable

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.observation.views import DEFAULT_FRAMES, DEFAULT_MOMENTS, MIN_CHANGING, View
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

VIEWS = "memory areas that show others"
NO_VIEWS = "no memory area shows another's bytes"


def _times(count: int) -> str:
    return f"{count} time{'s' * (count != 1)}"


def view_claim(view: View) -> str:
    """One view in plain words: what it shows, that it is left out, and what that costs."""
    if not isinstance(view, View):
        raise InvalidValueError(f"expected a View, got {view!r}")
    shown = " and ".join(f"{name} ({_times(len(offsets))})" for name, offsets in view.shows)
    rest = view.unwatched
    if rest:
        cost = (
            f"{rest} changing byte{'s' * (rest != 1)} of it {'are' if rest != 1 else 'is'} in "
            f"no other area and {'are' if rest != 1 else 'is'} no longer watched"
        )
    else:
        cost = "every byte of it that changed is in an area it shows"
    return f"{view.region} shows {shown}: left out, so each byte is watched once; {cost}"


def views_finding(
    views: Iterable[View], *, moments: int = DEFAULT_MOMENTS, frames: int = DEFAULT_FRAMES
) -> Finding:
    """The finding for what ``find_views`` found with these ``moments`` and ``frames``."""
    found = tuple(views)
    if not all(isinstance(v, View) for v in found):
        raise InvalidValueError("expected Views")
    for value, name, least in ((moments, "moments", 2), (frames, "frames", 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise InvalidValueError(f"{name} must be a whole number of at least {least}")
    claim = "; ".join(view_claim(v) for v in found) if found else NO_VIEWS
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        f"read every memory area whole at {moments} moments, {frames} frames apart, a different "
        "button held between moments, and looked for areas whose bytes appear whole inside a "
        f"larger area at every moment (only areas with at least {MIN_CHANGING} changing bytes "
        "count as proof); the game was put back afterwards",
        trials=moments,
        details={
            "moments": moments,
            "frames": frames,
            "min_changing": MIN_CHANGING,
            "views": [
                {
                    "region": v.region,
                    "shows": [{"region": name, "offsets": list(offs)} for name, offs in v.shows],
                    "changed": v.changed,
                    "covered": v.covered,
                }
                for v in found
            ],
        },
    )
    return Finding(VIEWS, claim, Confidence.CONFIRMED, (evidence,))
