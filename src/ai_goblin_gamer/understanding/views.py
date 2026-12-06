"""The finding on memory areas that only show other areas' bytes (T-704, decision A-030; T-723).

A view or kept area that holds windows onto read-only memory names them after the areas it
shows, with how many blocks (T-729); the details then say the windows and the block's size
and variety. A finding without windows is as before.
"""

from __future__ import annotations

from collections.abc import Iterable

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.observation.views import (
    DEFAULT_FRAMES,
    DEFAULT_MOMENTS,
    MIN_CHANGING,
    MOST_UNWATCHED,
    WINDOW_BLOCK,
    WINDOW_VARIETY,
    View,
    Views,
)
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding

VIEWS = "memory areas that show others"
NO_VIEWS = "no memory area shows another's bytes"


def _times(count: int) -> str:
    return f"{count} time{'s' * (count != 1)}"


def _windows(view: View) -> list[str]:
    """ "windows onto Rom (64 blocks of 256 bytes)", or nothing when it holds none."""
    if not view.windows:
        return []
    onto = " and ".join(
        f"{name} ({blocks} block{'s' * (blocks != 1)} of {WINDOW_BLOCK} bytes)"
        for name, blocks in view.windows
    )
    return [f"windows onto {onto}"]


def view_claim(view: View) -> str:
    """One view in plain words: what it shows, that it is left out, and what that costs."""
    if not isinstance(view, View):
        raise InvalidValueError(f"expected a View, got {view!r}")
    shown = " and ".join(
        [*(f"{name} ({_times(len(offsets))})" for name, offsets in view.shows), *_windows(view)]
    )
    rest = view.unwatched
    if rest:
        cost = (
            f"{rest} changing byte{'s' * (rest != 1)} of it {'are' if rest != 1 else 'is'} in "
            f"no other area and {'are' if rest != 1 else 'is'} no longer watched"
        )
    else:
        cost = "every byte of it that changed is in an area it shows"
    return f"{view.region} shows {shown}: left out, so each byte is watched once; {cost}"


def kept_claim(view: View) -> str:
    """An area found to show others but kept for bytes of its own (T-723), in plain words."""
    if not isinstance(view, View):
        raise InvalidValueError(f"expected a View, got {view!r}")
    shown = " and ".join([*(name for name, _ in view.shows), *_windows(view)])
    own = view.unwatched
    return (
        f"kept {view.region}: it shows {shown} but {own} changing byte{'s' * (own != 1)} of it "
        f"{'are' if own != 1 else 'is'} its own"
    )


def _numbers(view: View) -> dict[str, object]:
    return {
        "region": view.region,
        "shows": [{"region": name, "offsets": list(offs)} for name, offs in view.shows],
        "changed": view.changed,
        "covered": view.covered,
    }


def views_finding(
    views: Iterable[View],
    *,
    kept: Iterable[View] | None = None,
    moments: int = DEFAULT_MOMENTS,
    frames: int = DEFAULT_FRAMES,
) -> Finding:
    """The finding for what ``find_views`` found with these ``moments`` and ``frames``.

    ``kept``: the areas found to show others but kept for bytes of their own; by default those
    ``find_views`` gave with the views (``Views.kept``), none for a plain list of views. Each
    adds a clause "kept <B>: it shows <A> but N changing bytes of it are its own" (T-723).
    """
    if kept is None:
        kept = views.kept if isinstance(views, Views) else ()
    found = tuple(views)
    held = tuple(kept)
    if not all(isinstance(v, View) for v in (*found, *held)):
        raise InvalidValueError("expected Views")
    if any(k.unwatched <= MOST_UNWATCHED for k in held):
        raise InvalidValueError(
            f"an area is kept only for more than {MOST_UNWATCHED} changing bytes of its own"
        )
    for value, name, least in ((moments, "moments", 2), (frames, "frames", 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise InvalidValueError(f"{name} must be a whole number of at least {least}")
    claim = "; ".join(
        [*(view_claim(v) for v in found), *(() if found else (NO_VIEWS,))]
        + [kept_claim(k) for k in held]
    )
    details: dict[str, object] = {
        "moments": moments,
        "frames": frames,
        "min_changing": MIN_CHANGING,
        "views": [_numbers(v) for v in found],
    }
    if held:  # said only when an area was kept for bytes of its own (T-723)
        details["most_unwatched"] = MOST_UNWATCHED
        details["kept"] = [_numbers(k) for k in held]
    windows = [
        {"region": v.region, "onto": name, "blocks": blocks}
        for v in (*found, *held)
        for name, blocks in v.windows
    ]
    window_rule = ""
    if windows:  # said only when some area holds windows onto read-only memory (T-729)
        details["windows"] = windows
        details["window_block"] = WINDOW_BLOCK
        details["window_variety"] = WINDOW_VARIETY
        window_rule = (
            f"; a block of {WINDOW_BLOCK} bytes whose bytes appear whole, at every moment, in "
            "an area that can't be written and never changed, holding at least "
            f"{WINDOW_VARIETY} different values at one moment, is a window onto it"
        )
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        f"read every memory area whole at {moments} moments, {frames} frames apart, a different "
        "button held between moments, and looked for areas whose bytes appear whole inside a "
        f"larger area at every moment (only areas with at least {MIN_CHANGING} changing bytes "
        f"count as proof; a larger area with more than {MOST_UNWATCHED} changing bytes of its "
        f"own is kept){window_rule}; the game was put back afterwards",
        trials=moments,
        details=details,
    )
    return Finding(VIEWS, claim, Confidence.CONFIRMED, (evidence,))
