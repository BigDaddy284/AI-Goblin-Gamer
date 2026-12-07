"""The infinite-lives cheat (DESIGN.md §10 step 3), made from the lab's own lives value.

Its test (T-736) asks the game itself whether it keeps the game going: with health held at its
lowest, the game must end without the cheat and still be in play with it. A lives value whose
cheat fails that test is contradicted, and the next value that goes down when health runs out
is named lives and tested the same way (``search_lives``).
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.cheats.engine import CheatEngine
from ai_goblin_gamer.cheats.model import Cheat, CheatKind, CheatStatus, cheat_id, make_cheat
from ai_goblin_gamer.cheats.proposals import encode
from ai_goblin_gamer.core import Button, Frame, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    role_place,
)
from ai_goblin_gamer.understanding.places import first_details
from ai_goblin_gamer.understanding.playing import in_play, play_sign, usable_sign
from ai_goblin_gamer.understanding.roles import (
    LIVES_TEST,
    lives_candidates,
    name_lives,
    ruled_out_lives,
)
from ai_goblin_gamer.understanding.starting import Opposed

INFINITE_LIVES = "infinite-lives"


def infinite_lives(notebook: Notebook) -> Cheat | None:
    """Keep the named lives value at its highest seen value; untested.

    None when lives isn't named with at least high confidence, or its highest seen value or
    its place isn't known.
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    found = role_place(notebook, Role.LIVES)
    if found is None:
        return None
    value, place, confidence = found
    role = notebook.get(Role.LIVES.subject)
    known = notebook.get(value)
    if confidence < Confidence.HIGH or role is None or known is None:
        return None
    details = first_details(known)
    high = None if details is None else details.get("max")
    region, address, size = place.get("region"), place.get("address"), place.get("size", 1)
    if (
        not isinstance(high, int)
        or not isinstance(region, str)
        or not isinstance(address, int)
        or not isinstance(size, int)
    ):
        return None
    order = place.get("order")
    data = encode(high, size, order if isinstance(order, str) else None)
    if data is None:
        return None
    return make_cheat(
        role,
        id=INFINITE_LIVES,
        kind=CheatKind.HOLD,
        region=region,
        address=address,
        data=data,
        description=f"infinite lives: keep {value} (lives) at {high}, its highest seen value",
    )


# --- does it keep the game going? (T-736) --------------------------------------------------------

LIVES_TEST_FRAMES = 1800  # frames of nothing played with health held at its lowest, each way
LIVES_CHECK_EVERY = 300  # frames between two looks at whether the game is still in play
LIVES_TRIES = 3  # the most lives values whose cheat is tested in one search
LOW_HEALTH = "lowhealth"  # the prefix of the test cheat that holds health at its lowest


@dataclass(frozen=True, slots=True)
class LivesTest:
    """What the infinite-lives cheat's test decided about one lives value (T-736).

    ``status`` is WORKS or FAILED when judged, UNTESTED when it can't be judged (then the cheat
    isn't trusted). ``ended`` is the frame a check found the game no longer in play: without
    the cheat when it works, with it when it failed. ``finding`` is the test's own finding.
    """

    cheat: Cheat
    value: str | None
    status: CheatStatus
    reason: str
    ended: int | None = None
    finding: Finding | None = None

    @property
    def said(self) -> str:
        """The value and what its test decided, for step 3's line."""
        word = {
            CheatStatus.WORKS: "kept the game going",
            CheatStatus.FAILED: "did not keep the game going",
            CheatStatus.UNTESTED: "can't be judged",
        }[self.status]
        return f"{self.value or 'lives'} ({word})"


def _unjudged(cheat: Cheat, value: str | None, why: str) -> LivesTest:
    return LivesTest(cheat, value, CheatStatus.UNTESTED, f"can't be judged: {why}")


def _run_out_value(notebook: Notebook, health: str) -> int | None:
    """The value health was held at when the relationship that named lives was seen: when it
    is at that value, lives goes down ("runs out"; T-736's plan change)."""
    role = notebook.get(Role.LIVES.subject)
    if role is None:
        return None
    for evidence in role.evidence:
        details = evidence.details
        held = details.get("value")
        if (
            evidence.supports
            and details.get("relation") == "at limit"
            and details.get("value_subject") == health
            and isinstance(held, int)
            and not isinstance(held, bool)
        ):
            return held
    return None


def _health_hold(notebook: Notebook) -> tuple[Cheat, str, int] | str:
    """The test cheat that holds the named health at the value it runs out at, the health
    value and that value; else why there is none."""
    found = role_place(notebook, Role.HEALTH)
    role = notebook.get(Role.HEALTH.subject)
    if found is None or role is None:
        return "health isn't named"
    value, place, _ = found
    low = _run_out_value(notebook, value)
    region, address, size = place.get("region"), place.get("address"), place.get("size", 1)
    order = place.get("order")
    unknown = f"the value {value} (health) runs out at isn't known"
    if (
        low is None
        or not isinstance(region, str)
        or not isinstance(address, int)
        or not isinstance(size, int)
    ):
        return unknown
    data = encode(low, size, order if isinstance(order, str) else None)
    if data is None:
        return unknown
    cheat = make_cheat(
        role,
        id=cheat_id(LOW_HEALTH, region, address, low),
        kind=CheatKind.HOLD,
        region=region,
        address=address,
        data=data,
        description=f"keep {value} (health) at {low}, where it runs out, for a test",
    )
    return cheat, value, low


def _held(cheat: Cheat, notebook: Notebook) -> int:
    """The value the cheat holds, read as its value is."""
    found = role_place(notebook, Role.LIVES)
    order = None if found is None else found[1].get("order")
    return int.from_bytes(cheat.data, "big" if order == "big" else "little")


def _checks(frames: int, every: int) -> list[int]:
    marks = list(range(every, frames + 1, every))
    if not marks or marks[-1] != frames:
        marks.append(frames)
    return marks


def _play_on(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    cheats: Sequence[Cheat],
    sign: Opposed,
    steps: Sequence[Sequence[Button]],
    marks: Sequence[int],
) -> tuple[int | None, int, bool]:
    """Play ``steps`` (the buttons held on each frame) with ``cheats`` on, asking at each mark
    whether the game is still in play: (the frame it no longer was, or None; checks made;
    whether a check couldn't tell).

    Each check is made with the cheats off and they go back on after it: the check asks about
    the moment the play reached, and a value held at the point where it runs out would
    otherwise run out again on every frame of the check's holds, so that a character could
    never move there even while the game goes on."""
    played, checks = 0, 0
    for mark in marks:
        for cheat in cheats:
            engine.switch_on(cheat)
        for held in steps[played:mark]:
            adapter.set_buttons(held)
            adapter.advance_frames(1)
        engine.all_off()
        played = mark
        checks += 1
        playing = in_play(adapter, sign)  # puts the game back with no button held
        if playing is None:
            return None, checks, True
        if not playing:
            return adapter.current_frame().number, checks, False
    adapter.set_buttons(())
    return None, checks, False


def _repeated(inputs: Sequence[Sequence[Button]], frames: int) -> list[list[Button]]:
    """The inputs played over and over until ``frames`` frames."""
    steps = [list(held) for held in inputs]
    return [steps[k % len(steps)] for k in range(frames)]


def test_infinite_lives(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Cheat,
    *,
    # The plan's name starts with "test_"; it is the lab's own test of a cheat, not a pytest one.
    inputs: Sequence[Sequence[Button]] | None = None,  # noqa: PT028
    start: StateHandle | None = None,  # noqa: PT028
    frames: int = LIVES_TEST_FRAMES,  # noqa: PT028
    every: int = LIVES_CHECK_EVERY,  # noqa: PT028
) -> LivesTest:
    """Does the infinite-lives cheat keep the game going? (T-736)

    From ``start`` (the clean start's play moment; the current moment when None), with health
    held by a test cheat at the value it runs out at (the value of the relationship that named
    lives), play the lab's own ``inputs`` (step 2's first exploring play), repeated until
    ``frames`` frames, twice: without the lives cheat and with it, asking every ``every``
    frames whether the game is still in play (``in_play``, by the sign of play found on the
    way in, its bytes in memory areas left out as views left aside, T-739). With no inputs, or
    no byte of the sign left, nothing is played and it can't be judged. It works only when
    without the cheat the game stopped being in play at some check and with it every check
    said in play; it failed when with it a check said not in play; otherwise it can't be
    judged and the cheat isn't trusted. The test's finding is recorded; when it failed the
    lives role finding is marked contradicted with the test as evidence. The game is put back
    where it was, every cheat off and verified off.
    """
    _check_test(adapter, engine, notebook, cheat, start, frames, every)
    steps = None if inputs is None else [list(buttons) for buttons in inputs]
    for buttons in steps or ():
        if not all(isinstance(b, Button) for b in buttons):
            raise InvalidValueError("inputs are the buttons held on each frame")
    found = role_place(notebook, Role.LIVES)
    value = None if found is None else found[0]
    if value is None:
        return _unjudged(cheat, None, "lives isn't named")
    hold = _health_hold(notebook)
    if isinstance(hold, str):
        return _record(notebook, _unjudged(cheat, value, hold))
    health, health_name, low = hold
    recorded = play_sign(notebook)
    if not recorded:
        why = "no sign of play is known (a held button that raises a value another lowers)"
        return _record(notebook, _unjudged(cheat, value, why))
    sign = usable_sign(adapter, recorded)  # only its bytes in areas still offered (T-739)
    if not sign:
        why = (
            "the sign of play lies only in memory areas left out as views, so whether the "
            "game is in play can't be read"
        )
        return _record(notebook, _unjudged(cheat, value, why))
    if not steps:
        why = "no inputs of the lab's own were given to play"
        return _record(notebook, _unjudged(cheat, value, why))
    played = _repeated(steps, frames)
    marks = _checks(frames, every)
    back = adapter.save_state()
    try:
        if start is not None:
            adapter.load_state(start)
        moment = adapter.save_state()
        try:
            without = _play_on(adapter, engine, [health], sign, played, marks)
            engine.all_off()
            adapter.load_state(moment)
            with_ = _play_on(adapter, engine, [health, cheat], sign, played, marks)
            engine.all_off()
        finally:
            with contextlib.suppress(GoblinError):
                adapter.release_state(moment)
    except BaseException:
        with contextlib.suppress(GoblinError):
            engine.all_off()
            adapter.set_buttons(())
            adapter.load_state(back)
            adapter.release_state(back)
        raise
    proof = engine.all_off()
    adapter.set_buttons(())
    adapter.load_state(back)
    adapter.release_state(back)
    engine.verify_off(proof)
    held = _held(cheat, notebook)
    test = _judge(cheat, value, held, f"{health_name} (health) at {low}", without, with_, frames)
    return _record(notebook, test)


test_infinite_lives.__test__ = False  # type: ignore[attr-defined]  # a lab function, not a test


def _check_test(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Cheat,
    start: StateHandle | None,
    frames: int,
    every: int,
) -> None:
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not isinstance(engine, CheatEngine) or not engine.serves(adapter):
        raise InvalidValueError("expected the cheat engine of this emulator")
    if not isinstance(cheat, Cheat):
        raise InvalidValueError(f"expected a Cheat, got {cheat!r}")
    if start is not None and not isinstance(start, StateHandle):
        raise InvalidValueError(f"start must be a save state, got {start!r}")
    for number, name in ((frames, "frames"), (every, "every")):
        if isinstance(number, bool) or not isinstance(number, int) or number < 1:
            raise InvalidValueError(f"{name} must be a whole number of at least 1, got {number!r}")
    if every > frames:
        raise InvalidValueError(f"every ({every}) can't be more than frames ({frames})")
    if engine.any_on:
        raise InvalidValueError("switch every other cheat off before testing one")
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")


def _judge(
    cheat: Cheat,
    value: str,
    held: int,
    health: str,
    without: tuple[int | None, int, bool],
    with_: tuple[int | None, int, bool],
    frames: int,
) -> LivesTest:
    (gone, checks_without, unsure_without), (ended, checks_with, unsure_with) = without, with_
    holding = f"holding {value} at {held}"
    if ended is not None:
        reason = f"{holding} did not keep the game going: it ended at frame {ended}"
        status, at = CheatStatus.FAILED, ended
    elif unsure_without or unsure_with:
        return _unjudged(cheat, value, "whether the game was in play couldn't be told")
    elif gone is None:
        return _unjudged(
            cheat,
            value,
            f"with {health} and without the cheat the game was still in play at all "
            f"{checks_without} checks over {frames} frames, so the test can't tell",
        )
    else:
        reason = (
            f"{holding} kept the game going: with {health}, without it the game ended at frame "
            f"{gone}, and with it the game was in play at all {checks_with} checks over "
            f"{frames} frames"
        )
        status, at = CheatStatus.WORKS, gone
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        reason,
        frames=(Frame(at),),
        trials=2,  # the same moment played without the cheat and with it
        supports=True,
        with_cheats=True,
        details={
            "lives_test": status.value,
            "named": value,
            "held": held,
            "ended": at,
            "frames": frames,
            "cheat": cheat.id,
        },
    )
    works = status is CheatStatus.WORKS
    # The cheat's own record: evidence for it when it works, against it when it failed.
    tested = cheat.with_result(works, [replace(evidence, supports=works)])
    return LivesTest(tested, value, status, reason, at)


def _record(notebook: Notebook, test: LivesTest) -> LivesTest:
    """Record the test's finding; when it failed, mark the lives role contradicted by it."""
    value = test.value
    if value is None:
        return test
    subject = f"{LIVES_TEST}{value}"
    if test.status is CheatStatus.UNTESTED:
        evidence = Evidence(
            EvidenceKind.EXPERIMENT,
            test.reason,
            trials=1,
            supports=False,
            with_cheats=True,
            details={"lives_test": "can't be judged", "named": value, "cheat": test.cheat.id},
        )
        finding = Finding(
            subject,
            f"not sure whether holding {value} keeps the game going: "
            + test.reason.removeprefix("can't be judged: "),
            Confidence.UNKNOWN,
            (evidence,),
        )
        return replace(test, finding=notebook.record(finding))
    (tested,) = test.cheat.test_evidence
    evidence = replace(tested, supports=True)  # what the test showed, as its own finding says
    finding = notebook.record(Finding(subject, test.reason, Confidence.CONFIRMED, (evidence,)))
    if test.status is CheatStatus.FAILED:
        role = notebook.get(Role.LIVES.subject)
        if role is not None:
            against = replace(evidence, supports=False)
            notebook.record(role.with_evidence(against))
    return replace(test, finding=finding)


@dataclass(frozen=True, slots=True)
class LivesSearch:
    """Each lives value whose cheat was tested, in order (T-736): the last is the one used."""

    tried: tuple[LivesTest, ...]

    @property
    def last(self) -> LivesTest | None:
        return self.tried[-1] if self.tried else None

    @property
    def line(self) -> str:
        """Step 3's line on each lives value tried."""
        return "lives values tried for the infinite-lives cheat: " + ", ".join(
            t.said for t in self.tried
        )


def search_lives(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    *,
    inputs: Sequence[Sequence[Button]] | None = None,
    start: StateHandle | None = None,
    frames: int = LIVES_TEST_FRAMES,
    every: int = LIVES_CHECK_EVERY,
    tries: int = LIVES_TRIES,
) -> LivesSearch:
    """Make the infinite-lives cheat and test it (``test_infinite_lives``); while it fails, name
    lives from the next value that goes down when health runs out (``lives_candidates``,
    leaving out any shown before not to be lives) and test that, at most ``tries`` values in
    all. Nothing is tried when no infinite-lives cheat can be made."""
    if isinstance(tries, bool) or not isinstance(tries, int) or tries < 1:
        raise InvalidValueError(f"tries must be a whole number of at least 1, got {tries!r}")
    tried: list[LivesTest] = []
    cheat = infinite_lives(notebook)
    while cheat is not None:
        test = test_infinite_lives(
            adapter,
            engine,
            notebook,
            cheat,
            inputs=inputs,
            start=start,
            frames=frames,
            every=every,
        )
        tried.append(test)
        if test.status is not CheatStatus.FAILED or len(tried) >= tries:
            break
        done = {t.value for t in tried} | ruled_out_lives(notebook)
        following = next((v for v in lives_candidates(notebook) if v not in done), None)
        if following is None:
            break
        notebook.record(name_lives(notebook, following))
        cheat = infinite_lives(notebook)
    return LivesSearch(tuple(tried))
