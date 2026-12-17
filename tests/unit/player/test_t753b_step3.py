"""T-753b: with no progress value named and a no-setback cheat that works, step 3 looks for the
level's end in one unbroken play with the cheat on (``find_level_end``) instead of the network's
scouting; every other path of ``reach_further`` is as before.

Every game here is scripted in the tests (T-751d's ``Goes``, and ``Scenes``: ``Goes`` with a
screen whose scene changes every ``EVERY`` frames, when a byte goes up by one), brought to play
by the test standing in for the user: nothing in them is any real game's.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
from typing import Any

import pytest
from hand_over import MOVES, SIGN, Goes, bring_to_play

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.cheats import NO_SETBACK, CheatEngine, CheatStatus
from ai_goblin_gamer.core import AdapterError, InvalidValueError
from ai_goblin_gamer.player import demonstration, reaching
from ai_goblin_gamer.player.demonstration import (
    NOW_RECHECKING,
    NOW_SCOUTING,
    NOW_UNBROKEN,
    DemoSettings,
    StepOutcome,
    demonstrate,
)
from ai_goblin_gamer.player.network import Network
from ai_goblin_gamer.player.reaching import Reach, ReachOutcome, reach_further
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    LEVEL_FRAMES,
    LevelPlay,
    Notebook,
    find_setback,
)

SETTINGS = DemoSettings(
    far=False,  # T-755b: today's steps, as this test pins them
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,
    reach_most=60,
    setback_rounds=(6_000,),
)
SHORT = 16_000  # the unbroken play's frames in most tests here (the lab's is 200,000)
HOLD = (
    "no setback counts: keep RAM 0x0003 (what goes down at a setback) at 3, the highest value it "
    "fell from"
)
REASON = (
    "with RAM 0x0003 held at 3 the game gave control back by itself at frame 900, where without "
    "it the go ended, and no go ended in 6,000 frames (without it: 3)"
)
CHEAT = f"cheat: {HOLD} (works)"
WORKS = f"the cheat's test: {REASON}"

# --- the games (measure.py, outside the repository, runs this block on main) --------------------
from ai_goblin_gamer.adapters import ScreenImage  # noqa: E402
from ai_goblin_gamer.cheats import Cheat, CheatKind, LivesSearch, LivesTest  # noqa: E402
from ai_goblin_gamer.core import Capabilities, Capability  # noqa: E402
from ai_goblin_gamer.understanding import (  # noqa: E402
    Candidate,
    CandidateKind,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
)

LEVEL = 6  # Scenes' byte that goes up by one at each scene change
EVERY = 2_000  # Scenes' frames between two scene changes
SIDE = 10


class Scenes(Goes):
    """``Goes`` with a screen of ``SIDE`` x ``SIDE`` pixels: two of them change every 8 frames,
    and 60 more at every multiple of ``EVERY`` frames, when ``LEVEL`` goes up by one."""

    def _tick(self) -> None:
        super()._tick()
        if (self.frame + 1) % EVERY == 0:
            self.ram[LEVEL] = (self.ram[LEVEL] + 1) % 256

    def _do_screen(self) -> ScreenImage:
        scene = self.frame // EVERY
        pixels = bytearray(SIDE * SIDE * 3)
        pixels[: 60 * 3] = bytes([scene * 40 % 256]) * (60 * 3)
        pixels[-6:] = bytes([255 if (self.frame // 8) % 2 else 0]) * 6
        return ScreenImage(SIDE, SIDE, bytes(pixels))


class Logged(Scenes):
    """``Scenes`` with every request to it kept, in order."""

    def __init__(self, hazard: int = 64) -> None:
        super().__init__(hazard=hazard)
        self.requests: list[tuple[Any, ...]] = []

    def _do_advance_frames(self, count: int) -> None:
        self.requests.append(("advance", count, tuple(sorted(b.name for b in self.held))))
        super()._do_advance_frames(count)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.requests.append(("read", region, address, length))
        return super()._do_read_memory(region, address, length)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.requests.append(("write", region, address, data.hex()))
        super()._do_write_memory(region, address, data)

    def _do_set_buttons(self, pressed: Any) -> None:
        self.requests.append(("buttons", tuple(sorted(b.name for b in pressed))))
        super()._do_set_buttons(pressed)

    def _do_screen(self) -> ScreenImage:
        self.requests.append(("screen",))
        return super()._do_screen()

    def _do_save_state(self) -> StateHandle:
        handle = super()._do_save_state()
        self.requests.append(("save", handle.id))
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.requests.append(("load", handle.id))
        super()._do_load_state(handle)

    def _do_release_state(self, handle: StateHandle) -> None:
        self.requests.append(("release", handle.id))
        super()._do_release_state(handle)


class Blind(Logged):
    """``Logged`` on an emulator that shows no screen."""

    def _do_connect(self) -> Capabilities:
        caps = super()._do_connect()
        return Capabilities(
            frozenset(c for c in Capability if c is not Capability.SCREEN),
            caps.regions,
            caps.buttons,
        )


def setback_book(game: Goes) -> Notebook:
    search = find_setback(game, SIGN, MOVES, rounds=(6_000,), restart=True)
    assert search is not None
    book = Notebook(game.game_id())
    book.record(search.to_finding())
    return book


def with_progress(book: Notebook) -> Notebook:
    """The book with ``LEVEL`` named as a progress value (seen at 0 to 1)."""
    value = Candidate(
        CandidateKind.BOUNDED,
        "RAM",
        LEVEL,
        1,
        None,
        "moves",
        (),
        100,
        {"min": 0, "max": 1, "distinct": 2},
    ).to_finding()
    book.record(value)
    book.record(
        Finding(
            f"progress: {value.subject}",
            "goes up only when the screen changes scene",
            Confidence.MEDIUM,
            (
                Evidence(
                    EvidenceKind.RECORDING,
                    "went up with a scene change",
                    details={
                        "kind": "progress",
                        "region": "RAM",
                        "address": LEVEL,
                        "size": 1,
                        "order": None,
                        "before": 0,
                        "after": 1,
                    },
                ),
            ),
        )
    )
    return book


def lives_works(put: Any) -> None:
    """``put(reaching, "search_lives", ...)``: the lives search finds a cheat that works (with
    no sign, moves or start the no-setback cheat is not tested and the lives search runs)."""
    cheat = Cheat("infinite-lives", CheatKind.HOLD, "RAM", 3, b"\x03", "lives", "keep it")
    works = cheat.with_result(True, [Evidence(EvidenceKind.EXPERIMENT, "held", trials=2)])
    tried = LivesTest(works, "RAM 0x0003", CheatStatus.WORKS, "it kept the game going")
    put(reaching, "search_lives", lambda *_a, **_k: LivesSearch((tried,)))


def scenario(name: str, put: Any) -> tuple[Logged, Reach, Notebook]:
    """Each path ``reach_further`` keeps as it was, on a fresh game; ``put`` sets a module's
    attribute for the rest of the scenario (``monkeypatch.setattr``)."""
    game: Logged = Blind() if name == "blind" else Logged()
    bring_to_play(game)
    start = game.save_state()
    book = setback_book(game)
    if name == "progress":
        book = with_progress(book)
    given: dict[str, Any] = {"opposed": SIGN, "moves": MOVES, "start": start}
    if name in given:
        given.pop(name)
        lives_works(put)
    game.requests.clear()
    reach = reach_further(game, CheatEngine(game), book, frames=60, chunk=60, **given)
    return game, reach, book


# --- end of the games ---------------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def handed(game: Goes) -> StateHandle:
    bring_to_play(game)  # the test stands in for the user
    return game.save_state()


class Played:
    """Every unbroken play ``reach_further`` asks for: the play, and the cheat writes and the
    frames played during it; ``fail_at``: the advance of the play to fail at."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        game: Goes,
        fail_at: int | None = None,
        verified: Verified | None = None,
    ):
        self.plays: list[LevelPlay | None] = []
        self.writes: list[int] = []
        self.frames: list[int] = []
        self.hooked: list[bool] = []
        self.verified_by_then: list[int] = []  # verify_off asked so far, at each play's end
        real = getattr(reaching, "find_level_end")  # noqa: B009 - not exported

        def spied(*args: Any, **kwargs: Any) -> Any:
            writes, frame = len(game.write_log), game.frame
            self.hooked.append(bool(game.frame_hooks))
            if fail_at is not None:
                seen = [0]

                def fail(name: str, _: Any) -> None:
                    if name == "advance":
                        seen[0] += 1
                        if seen[0] == fail_at:
                            raise RuntimeError("the emulator stopped")

                game.fail = fail
            try:
                play = real(*args, **kwargs)
            finally:
                game.fail = None
            self.plays.append(play)
            if verified is not None:
                self.verified_by_then.append(verified.count)
            self.writes.append(len(game.write_log) - writes)
            self.frames.append(game.frame - frame)
            return play

        monkeypatch.setattr(reaching, "find_level_end", spied)


class Never:
    """The network's scouting, the recorded play and the recheck: none may be asked."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.asked: list[str] = []
        for module, name in (
            (reaching, "practise"),
            (reaching, "_learn"),
            (reaching, "_play_with"),
            (reaching, "Recorder"),
            (demonstration, "recheck_further"),
            (demonstration, "rejudge_end_of_level"),
        ):
            monkeypatch.setattr(module, name, self._refuse(name))

    def _refuse(self, name: str) -> Any:
        def refused(*_a: Any, **_k: Any) -> Any:
            self.asked.append(name)
            raise AssertionError(f"{name} was asked")

        return refused


class Verified:
    """Every ``verify_off`` the engine is asked."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        real = CheatEngine.verify_off

        def counted(engine: CheatEngine, proof: Any) -> None:
            self.count += 1
            real(engine, proof)

        monkeypatch.setattr(CheatEngine, "verify_off", counted)


def at_start(game: Goes, start: StateHandle) -> None:
    ram, frame, away = game.states[start.id]
    assert (bytes(game.ram), game.frame, game.away_left) == (ram, frame, away)
    assert game.loads[-1] == start.id


# --- AC 6: reach_further -------------------------------------------------------------------------


def test_ac6_the_unbroken_play_with_the_cheat_on(monkeypatch: pytest.MonkeyPatch) -> None:
    game = Scenes(hazard=64)
    verified = Verified(monkeypatch)
    played, never = Played(monkeypatch, game, verified=verified), Never(monkeypatch)
    start = handed(game)
    book = setback_book(game)
    engine = CheatEngine(game)
    told: list[str] = []
    reach = reach_further(
        game,
        engine,
        book,
        frames=60,
        chunk=60,
        start=start,
        opposed=SIGN,
        moves=MOVES,
        network=Network(3, 2, seed=0),
        unbroken=told.append,
        level_frames=SHORT,
    )
    # the cheat that works is the one played on with
    assert reach.setback is not None
    assert reach.cheat is reach.setback.cheat
    assert (reach.cheat.id, reach.cheat.status) == (NO_SETBACK, CheatStatus.WORKS)
    # one play of SHORT frames, the cheat on (its frame hook in place, one write) at every frame
    (play,) = played.plays
    assert play is not None
    assert played.frames == [SHORT]
    assert played.writes == [SHORT]
    assert played.hooked == [True]
    # afterwards: every cheat off and verified off, no button, the game at the start
    assert not engine.any_on
    assert not game.frame_hooks
    # verify_off asked once after the play's last frame (the cheat's own test asks it before)
    assert verified.count == played.verified_by_then[0] + 1
    assert game.held == frozenset()
    at_start(game, start)
    # the finding, made with cheats
    finding = book.get(END_OF_LEVEL)
    assert finding is not None
    assert finding == play.to_finding(with_cheats=True)
    assert finding.found_with_cheats
    assert finding.claim == (
        "a level ends when RAM 0x0006 goes up with a burst of screen change (seen 8 times in "
        "one unbroken play of 16,000 frames)"
    )
    assert reach.outcome is ReachOutcome.REACHED_NEW
    assert reach.level is play
    assert reach.recorded == (END_OF_LEVEL,)
    assert reach.frames == SHORT
    assert reach.recordings == ()
    assert reach.practice is None
    assert (dict(reach.before), dict(reach.after)) == ({}, {})
    assert reach.setbacks == (reach.setback,)
    assert reach.lives == ()
    # the network, a recorded play and the recheck never asked
    assert never.asked == []
    assert told == ["frame 5,000 of 16,000", "frame 10,000 of 16,000", "frame 15,000 of 16,000"]


def test_ac6_none_found(monkeypatch: pytest.MonkeyPatch) -> None:
    game = Goes(hazard=64)
    verified = Verified(monkeypatch)
    played, never = Played(monkeypatch, game, verified=verified), Never(monkeypatch)
    start = handed(game)
    book = setback_book(game)
    engine = CheatEngine(game)
    reach = reach_further(
        game,
        engine,
        book,
        frames=60,
        chunk=60,
        start=start,
        opposed=SIGN,
        moves=MOVES,
        level_frames=SHORT,
    )
    (play,) = played.plays
    assert play is not None
    assert play.values == ()
    assert reach.outcome is ReachOutcome.NO_LEVEL_END
    assert reach.frames == SHORT
    assert reach.level is play
    assert reach.recorded == ()
    assert reach.recordings == ()
    assert book.get(END_OF_LEVEL) is None
    assert played.writes == [SHORT]
    assert not engine.any_on
    assert not game.frame_hooks
    # verify_off asked once after the play's last frame (the cheat's own test asks it before)
    assert verified.count == played.verified_by_then[0] + 1
    assert game.held == frozenset()
    at_start(game, start)
    assert never.asked == []


@pytest.mark.parametrize("fail_at", [1, 700])
def test_ac6_an_error_in_the_play(monkeypatch: pytest.MonkeyPatch, fail_at: int) -> None:
    game = Scenes(hazard=64)
    Played(monkeypatch, game, fail_at=fail_at)
    start = handed(game)
    book = setback_book(game)
    engine = CheatEngine(game)
    with pytest.raises(AdapterError, match="the emulator stopped"):
        reach_further(
            game,
            engine,
            book,
            frames=60,
            chunk=60,
            start=start,
            opposed=SIGN,
            moves=MOVES,
            level_frames=SHORT,
        )
    assert not engine.any_on
    assert not game.frame_hooks
    assert game.held == frozenset()
    at_start(game, start)
    assert book.get(END_OF_LEVEL) is None


# Measured on main 21f44da with the same games, arguments and digests (the branch gives the same)
# (/mnt/project-files/runs/T-753b/build/measure/measure.py, measure-main.json).
MAIN = {
    "blind": (
        "084ff7a31bcb4a5282528461fccc520c17386acb1a24a5fd57b80359913c1a0f",
        "ea8397252e077ecf169d3a4a062566c7ace4bae6afcc29644e1b268686d476ec",
        "bf28ba88a94e37bd9eebc1c766556eb05620103479b524f8654f9a05ae506271",
    ),
    "moves": (
        "797908f77f0992e4bb3f8218a88ba894c0bebb691db298bc98d1f2874e706bee",
        "211c8be2ddb6c6b7861b5e49d3db16f7ebbe5576e4cbd0e8bbeacec2ccffba2d",
        "00f557f8525d978992d315629c01ac22b2f3bfad23ab4349c8539ccc17091b6c",
    ),
    "opposed": (
        "797908f77f0992e4bb3f8218a88ba894c0bebb691db298bc98d1f2874e706bee",
        "211c8be2ddb6c6b7861b5e49d3db16f7ebbe5576e4cbd0e8bbeacec2ccffba2d",
        "00f557f8525d978992d315629c01ac22b2f3bfad23ab4349c8539ccc17091b6c",
    ),
    "progress": (
        "163644286ad680b15dd7264b940ef529a0efc682c3ea93c4eaddc8a7de1c37b7",
        "5798bd1f35eac07da0469d1eb75fa78da998d58fd8dd5132942f5f4505eaffd2",
        "c2a73e3eec5e55ffefaf170122d056aeb4256c36dbeee25c1ea4b135c29af367",
    ),
    "start": (
        "797908f77f0992e4bb3f8218a88ba894c0bebb691db298bc98d1f2874e706bee",
        "211c8be2ddb6c6b7861b5e49d3db16f7ebbe5576e4cbd0e8bbeacec2ccffba2d",
        "00f557f8525d978992d315629c01ac22b2f3bfad23ab4349c8539ccc17091b6c",
    ),
}


@pytest.mark.parametrize("name", sorted(MAIN))
def test_ac6_every_other_path_as_on_main(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """A progress value named; no sign, no moves or no start; an emulator with no screens: every
    request to the emulator, the reach (but for its new field) and the notebook as on main."""
    played = Played(monkeypatch, Goes())
    game, reach, book = scenario(name, monkeypatch.setattr)
    assert played.plays == []
    assert reach.level is None
    text = repr(reach)
    assert ", level=None)" in text
    digests = (
        _sha(repr(game.requests)),
        _sha(text.replace(", level=None", "")),
        _sha(repr(sorted((f.subject, f.claim) for f in book))),
    )
    assert digests == MAIN[name]


# --- AC 7: the demonstration's step 3 ------------------------------------------------------------


def step3(game: Goes, level_frames: int = LEVEL_FRAMES) -> tuple[list[str], Any, list[str]]:
    bring_to_play(game)
    told: list[str] = []
    settings = dataclasses.replace(SETTINGS, level_frames=level_frames)
    result = demonstrate(game, settings=settings, now=told.append)
    lines = [line.strip() for line in result.steps[2].text().splitlines()[1:]]
    return lines, result, told


def test_ac7_found(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    never = Never(monkeypatch)
    with caplog.at_level(logging.INFO, logger=demonstration.LOG.name):
        lines, result, told = step3(Scenes(hazard=64), SHORT)
    assert lines[0].startswith("practised ")
    assert lines[1:] == [
        CHEAT,
        WORKS,
        "found with the cheat on: a level ends when RAM 0x0006 goes up with a burst of screen "
        "change (seen 8 times in one unbroken play of 16,000 frames)",
    ]
    assert result.steps[2].outcome is StepOutcome.DONE
    assert result.steps[3].outcome is StepOutcome.DONE  # every cheat off and verified off
    assert never.asked == []  # no recheck with a long play and no cheats
    playing = [t for t in told if t.startswith(NOW_UNBROKEN)]
    assert playing == [
        "step 3 of 7: one unbroken play with the cheat on: frame 5,000 of 16,000",
        "step 3 of 7: one unbroken play with the cheat on: frame 10,000 of 16,000",
        "step 3 of 7: one unbroken play with the cheat on: frame 15,000 of 16,000",
    ]
    assert NOW_RECHECKING not in told
    assert told.index(NOW_SCOUTING) < told.index(playing[0])
    finding = result.notebook.get(END_OF_LEVEL)
    assert finding is not None
    # T-753d (plan change 1): was `assert finding.found_with_cheats`; step 5 now adds one piece
    # of evidence seen without cheats (the clean run's line)
    assert all(e.with_cheats for e in finding.evidence[:8])  # step 3's eight rises, with the cheat
    assert [e.with_cheats for e in finding.evidence[8:]] == [False]  # step 5's, without
    assert not finding.found_with_cheats
    logged = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Step 3's")]
    assert logged == [f"Step 3's cheat: {HOLD} (works): {REASON}"]


def test_ac7_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lab's own length: 200,000 frames, no level end on a screen that never changes."""
    never = Never(monkeypatch)
    lines, result, told = step3(Goes(hazard=64))
    assert lines[1:] == [
        CHEAT,
        WORKS,
        "no level end seen in 200,000 frames of one unbroken play, even with the cheat on",
    ]
    assert result.steps[2].outcome is StepOutcome.NOT_DONE
    assert [s.outcome for s in result.steps[3:]] == [StepOutcome.SKIPPED] * 4
    assert never.asked == []
    assert told[-1] == "step 3 of 7: one unbroken play with the cheat on: frame 200,000 of 200,000"
    assert sum(t.startswith(NOW_UNBROKEN) for t in told) == 40
    level = result.notebook.get(END_OF_LEVEL)
    assert level is None or not level.claim.startswith("a level ends when")


# --- Plan change 1: the play's frames, a setting --------------------------------------------------


def test_pc1_the_setting_reaches_the_play_and_the_default_is_level_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DemoSettings().level_frames == LEVEL_FRAMES == 200_000
    defaults = reach_further.__kwdefaults__
    assert defaults is not None
    assert defaults["level_frames"] == LEVEL_FRAMES
    asked: list[int] = []
    real = getattr(reaching, "find_level_end")  # noqa: B009 - not exported

    def spied(*args: Any, **kwargs: Any) -> Any:
        asked.append(kwargs["frames"])
        return real(*args, **kwargs)

    monkeypatch.setattr(reaching, "find_level_end", spied)
    lines, _, _ = step3(Goes(hazard=64), 4_000)
    assert asked == [4_000]
    assert lines[-1] == (
        "no level end seen in 4,000 frames of one unbroken play, even with the cheat on"
    )


@pytest.mark.parametrize("bad", [7, 0, True, 8.0, "8000", None])
def test_pc1_a_bad_setting_refused(bad: Any) -> None:
    with pytest.raises(InvalidValueError, match="level_frames"):
        DemoSettings(level_frames=bad)
    game = Goes()
    start = handed(game)
    before = len(game.advances)
    with pytest.raises(InvalidValueError):
        reach_further(
            game,
            CheatEngine(game),
            Notebook(game.game_id()),
            start=start,
            opposed=SIGN,
            moves=MOVES,
            level_frames=bad,
        )
    assert len(game.write_log) == 0
    assert len(game.advances) == before  # refused before anything is played
