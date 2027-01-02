"""What the learn-then-play window drives (T-767): choose a game, take over, learn, play.

No Qt here, so it is tested without a window. The window asks ``view()`` a few times a second
and shows what it says; every button calls one method. A method never raises for something
the user can put right: it says so in the status line instead.

How emulators are started is given from outside: ``open_game(path)`` gives the emulator the
user watches, connected and running that game file; ``make_copy(path, index)`` gives a hidden
practice copy; ``close_copies()`` closes every copy's program. The learner (and with it
PyTorch) is loaded only when Learn or Play is first pressed.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage
from ai_goblin_gamer.adapters.card_meter import CardLoad, CardMeter
from ai_goblin_gamer.adapters.emuhawk_movie import save_movie
from ai_goblin_gamer.adapters.pc_speed import pc_note
from ai_goblin_gamer.adapters.swift.program import Card
from ai_goblin_gamer.core import AdapterError, GameId, GoblinError, InvalidValueError
from ai_goblin_gamer.player.found import kept_foe, kept_ground
from ai_goblin_gamer.player.practice_env import moves_for
from ai_goblin_gamer.player.ways import HIT
from ai_goblin_gamer.storage.busy import is_there
from ai_goblin_gamer.storage.learning import DISK_CAP, CleanRun, CurvePoint, LearningStore, Run
from ai_goblin_gamer.understanding.foe import FoeHealth
from ai_goblin_gamer.understanding.ground import WAYS, GroundCount
from ai_goblin_gamer.understanding.value_maps import ValueMap, file_keys, find

if TYPE_CHECKING:
    from ai_goblin_gamer.player.farm import Farm

__all__ = [
    "CARD_LEAST",
    "CARD_SHARES",
    "MODES",
    "SOURCE_LAB",
    "SOURCE_MAP",
    "Fact",
    "LearnSession",
    "RunRow",
    "SessionView",
    "level_headline",
]

SOURCE_MAP = "From a value map"
SOURCE_LAB = "Found by the lab"
MODES = ("pc", "away")
# T-853: how much of the graphics card's time the app may use, in percent, in each way of working,
# until the user sets it otherwise; and the least.
CARD_SHARES = {"pc": 50, "away": 100}
CARD_LEAST = 10
NO_GAME = "Choose a game to begin."
TIDIED = "old runs are deleted automatically"
STEADY = 10  # curve points taken together to say which level it is working on
STUCK_AFTER = 3  # checks in a row with nothing gained
STUCK = (
    "No try has got anywhere yet. If the game was paused or on a menu when you took over, "
    "choose the game again and take over where the player can move."
)
NO_MAP = (
    "This game has no value map, so the lab can't learn it yet. "
    "Games without one come in a later version."
)
# A movie that the user plays, or a restart of the game, in the EmuHawk they watch ends the link.
LET_GO = "Choose the game again to open it afresh: nothing that was learnt is lost."
NO_ENGINE = "This copy of the app has no learning engine (PyTorch), so it can't learn or play."


@dataclass(frozen=True)
class Fact:
    title: str
    detail: str
    source: str


@dataclass(frozen=True)
class RunRow:
    run_id: str
    text: str


@dataclass(frozen=True)
class SessionView:
    """Everything the window shows, at one moment."""

    game: str
    status: str
    busy: bool
    can_take_over: bool
    has_start: bool
    can_learn: bool
    learning: bool
    paused: bool
    can_play: bool
    playing: bool
    mode: str
    copies: int
    seconds: float
    frames: int
    headline: tuple[str, str]
    curve: tuple[CurvePoint, ...]
    facts: tuple[Fact, ...]
    runs: tuple[RunRow, ...]
    disk: str
    picture: ScreenImage | None
    best: str = ""
    clean: str = ""  # the cleanest run, in words; nothing if there is none (T-852)
    card: CardLoad | None = None  # how busy the graphics card is, if it says
    card_share: int = 100  # percent of its time that the app may use
    card_used: bool = False  # whether there is one that the app can use


def _together(points: Sequence[CurvePoint]) -> list[float]:
    """The share of tries that cleared each level, over all of ``points``."""
    kept = [point.by_level or (point.cleared,) for point in points]
    return [sum(at) / len(kept) for at in itertools.zip_longest(*kept, fillvalue=0.0)]


def _working_on(shares: Sequence[float]) -> int:
    """The first level not cleared 10 times in 10."""
    for level, share in enumerate(shares, start=1):
        if round(share * 10) < 10:
            return level
    return len(shares) + 1


def level_headline(point: CurvePoint, curve: Sequence[CurvePoint] = ()) -> tuple[str, str]:
    """The level it is working on, counted from the starting point, and how often its latest
    tries clear it (T-776; the user: "once ... completes the first level 10/10, it moves on
    to Clearing level 2"). Once a level is reached the headline stays on it, though the share
    before it wobbles below 10 of 10 (the user: "or all i'll ever see is Level one").

    ``STEADY`` points are taken together (T-801): one may stand on a single whole try, and a
    lucky one must not move the headline on for good."""
    points = curve or (point,)
    shares = _together(points[-STEADY:])
    reached = (
        _working_on(_together(points[end - STEADY : end])) for end in range(STEADY, len(points) + 1)
    )
    level = max([_working_on(shares), *reached])
    share = shares[level - 1] if level <= len(shares) else 0.0
    return (f"Clears level {level} in", f"{round(share * 10)} of 10 tries")


def stuck(curve: Sequence[CurvePoint]) -> bool:
    """The last ``STUCK_AFTER`` checks all gained nothing: the starting point may be a moment
    where nothing the lab presses does anything (a pause, a menu)."""
    last = curve[-STUCK_AFTER:]
    return len(last) == STUCK_AFTER and all(point.progress == 0 for point in last)


def _size(count: int) -> str:
    return f"{count / 2**30:.1f} GB" if count >= 2**30 else f"{count / 2**20:.0f} MB"


def _facts(a_map: ValueMap) -> tuple[Fact, ...]:
    titles = {
        **dict.fromkeys(a_map.score_names, "Score"),
        **dict.fromkeys(a_map.level_names, "Level"),
        **dict.fromkeys(a_map.progress_names, "How far it has got"),
    }
    if a_map.lives_name:
        titles[a_map.lives_name] = "Lives"
    return tuple(
        Fact(
            titles.get(name, name),
            f"{name}, at 0x{spec.address:04X} in the game's memory",
            SOURCE_MAP,
        )
        for name, spec in a_map.values.items()
    )


def _found(ground: Sequence[GroundCount | None], foe: FoeHealth | None = None) -> tuple[Fact, ...]:
    """The ground the lab found by itself (T-802), each way with what was seen, and the health
    of a foe that bars the way (T-833)."""
    foes = () if foe is None else (Fact("A boss's health", foe.evidence, SOURCE_LAB),)
    return foes + tuple(
        Fact(f"How far it has got, {way}", count.evidence, SOURCE_LAB)
        for way, count in zip(WAYS, ground, strict=True)
        if count is not None
    )


def _got(run: Run) -> str:
    text = f"got {run.progress:,.0f}" + (" far" if run.found else "")
    if run.levels:
        text += ", cleared " + ("a level" if run.levels == 1 else f"{run.levels} levels")
    return text


def _clean(clean: CleanRun) -> str:
    count = clean.unhurt if clean.walked is None else clean.walked
    if count == 0:
        return ""  # it only came through scenes that play by themselves
    floors = "floor" if count == 1 else f"{count} floors"
    text = f"Cleanest run: first {floors} with no hits"
    if clean.hurt > HIT:
        return text
    far = f"{clean.run.progress:,.0f}" + (" far" if clean.run.found else "")
    return f"{text}, got {far}"  # a game that begins again has no more floors


def _row(run_id: str, run: Run) -> RunRow:
    text = f"Run {int(run_id)}: {_got(run)}"
    if run.lost_life:
        text += ", lost a life"
    return RunRow(run_id, text)


class LearnSession:
    def __init__(  # noqa: PLR0913
        self,
        folder: Path,
        open_game: Callable[[Path], EmulatorAdapter],
        make_copy: Callable[[Path, int], EmulatorAdapter],
        *,
        close_copies: Callable[[], None] = lambda: None,
        close_copy: Callable[[int], None] | None = None,
        maps_folder: Path | None = None,
        cpus: int | None = None,
        device: str | None = None,
        farm_settings: Mapping[str, Any] | None = None,
        play_settings: Mapping[str, Any] | None = None,
        card: Callable[[], Card] | None = None,
        meter: CardMeter | None = None,
        core: Callable[[str], str] = lambda system: "",
    ) -> None:
        """``core``: the engine that the user's EmuHawk plays a console with, for the movies it
        is to play (T-858). ``card``: what asks the graphics card for the search (T-845);
        without it the search is the copies' alone. ``meter``: how busy that card is (T-853)."""
        self._card, self._meter, self._core = card, meter, core
        self._card_shares = dict(CARD_SHARES)
        self._folder = folder
        self._open_game, self._make_copy, self._close_copies = open_game, make_copy, close_copies
        self._close_copy = close_copy
        self._maps_folder = maps_folder
        self._cpus = cpus or os.cpu_count() or 4
        self._device = device
        self._farm_settings = dict(farm_settings or {})
        self._play_settings = dict(play_settings or {})
        self._mode = "pc"
        self._note = ""
        self._path: Path | None = None
        self._adapter: EmulatorAdapter | None = None
        self._game: GameId | None = None
        self._map: ValueMap | None = None
        self._store: LearningStore | None = None
        self._farm: Farm | None = None
        self._opening: threading.Thread | None = None
        self._playing: threading.Thread | None = None
        self._stop_play = threading.Event()
        self._doing = ""  # what the shown game is busy with: "Playing live in EmuHawk." ...
        self._shown: ScreenImage | None = None

    @property
    def start_path(self) -> Path | None:
        """The chosen game's starting point, a file its EmuHawk made; None with no game."""
        return None if self._store is None else self._store.start_path

    # --- the buttons --------------------------------------------------------------------------

    def choose_game(self, path: Path) -> None:
        """Open ``path`` in the emulator the user watches (on a thread of its own)."""
        if self._busy():
            return
        self.close()
        self._note = ""
        self._opening = threading.Thread(target=self._open, args=(path,), daemon=True)
        self._opening.start()

    def _open(self, path: Path) -> None:
        try:
            adapter = self._open_game(path)
            game = adapter.game_id()
            self._store = LearningStore(self._folder, game)
            self._map = find(file_keys(path), game.system, self._maps_folder)
            self._path, self._adapter, self._game = path, adapter, game
        except GoblinError as exc:
            self._note = f"The game could not be opened: {exc}"

    def take_over(self) -> None:
        adapter, store = self._adapter, self._store
        if adapter is None or store is None or self._is_playing() or self._learning():
            return
        made = {"best": store.best(), "cleanest": self._cleanest_run(store)}
        # Beside the one there is: a save that fails half way, or says nothing, harms neither.
        new = store.start_path.with_name("new start.State")
        try:
            adapter.take_over()
            new.unlink(missing_ok=True)
            adapter.save_state_file(new)
            aside = store.begin_at(new)
        except (GoblinError, OSError) as exc:
            self._note = f"The starting point could not be saved: {exc}{self._let_go()}"
            return
        finally:
            with contextlib.suppress(OSError):
                new.unlink(missing_ok=True)
        self._end_farm()  # all it holds begins at the one before
        self._note = ""
        if aside is not None:
            for which, run in made.items():
                if run is not None:
                    with contextlib.suppress(GoblinError):  # the runs themselves are kept
                        self._write_movie(
                            aside / f"{which} run.bk2", aside / store.start_path.name, run
                        )
            self._note = (
                "New starting point. The one before and its best runs are kept in "
                f"{aside.name}, in this game's learning folder."
            )

    def learn(self) -> None:
        if not self._can_learn() or self._learning():
            return
        try:
            if self._farm is None:
                self._farm = self._new_farm()
            self._farm.start()
            self._note = ""
        except ImportError:
            self._note = NO_ENGINE
        except GoblinError as exc:
            self._note = f"Learning could not start: {exc}"

    def _new_farm(self) -> Farm:
        from ai_goblin_gamer.player.farm import MODES as REST  # noqa: PLC0415
        from ai_goblin_gamer.player.farm import Farm, copies_for  # noqa: PLC0415
        from ai_goblin_gamer.player.scout import Scout  # noqa: PLC0415

        assert self._store is not None
        assert self._map is not None
        assert self._path is not None
        path, card = self._path, self._card
        return Farm(
            lambda index: self._make_copy(path, index),
            copies_for(self._mode, self._cpus),
            self._store,
            self._map,
            device=self._best_device(),
            rest=REST[self._mode],
            card_rest=self._card_rest(),
            close_copy=self._close_copy,
            scout=None if card is None else lambda: Scout(card(), path),
            **{"pc_note": self._pc_note, **self._farm_settings},
        )

    def _pc_note(self) -> str:
        """For the log: how busy the PC was, and its graphics card."""
        load = None if self._meter is None else self._meter.read()
        return " ".join(str(note) for note in (pc_note(), load) if note)

    def _card_rest(self) -> float:
        return 1.0 - self._card_shares[self._mode] / 100

    @property
    def card_shares(self) -> dict[str, int]:
        """What the user set for each way of working, to be kept for the next time."""
        return dict(self._card_shares)

    def set_card_share(self, percent: int, mode: str | None = None) -> None:
        """Use the graphics card for at most this share of its time from now on, in the way of
        working chosen (or in ``mode``)."""
        mode = self._mode if mode is None else mode
        if mode not in MODES:
            raise InvalidValueError(f"the way of working is one of {MODES}")
        if isinstance(percent, bool) or not isinstance(percent, int):
            raise InvalidValueError("the share is a whole number, in percent")
        percent = min(100, max(CARD_LEAST, percent))
        if percent == self._card_shares[mode]:
            return
        self._card_shares[mode] = percent
        if self._farm is not None and mode == self._mode:
            self._farm.set_card_rest(self._card_rest())

    def _best_device(self) -> str:
        if self._device is None:
            from ai_goblin_gamer.player.policy import best_device  # noqa: PLC0415

            self._device = best_device()
        return self._device

    def pause(self) -> None:
        if self._farm is not None and self._learning():
            self._farm.pause()

    def resume(self) -> None:
        if self._farm is not None:
            self._farm.resume()

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise InvalidValueError(f"the way of working is one of {MODES}")
        self._mode = mode
        if self._farm is not None:
            from ai_goblin_gamer.player.farm import MODES as REST  # noqa: PLC0415
            from ai_goblin_gamer.player.farm import copies_for  # noqa: PLC0415

            self._farm.set_copies(copies_for(mode, self._cpus))
            self._farm.set_rest(REST[mode])
            self._farm.set_card_rest(self._card_rest())

    def play(self) -> None:
        """Show the best run so far; with none yet, make a try (T-796)."""
        if not self._can_play():
            return
        assert self._store is not None
        best = self._store.best()
        if best is None:
            self.try_new()
            return
        self._show(f"Showing its best run in EmuHawk: {_got(best)}.", lambda: self._again(best))

    def play_clean(self) -> None:
        """Show the run that cleared the most floors without a hit (T-852)."""
        clean = None if self._store is None else self._store.cleanest()
        if clean is not None and self._can_play():
            text = f"Showing its cleanest run in EmuHawk: {_clean(clean).split(': ')[1]}."
            self._show(text, lambda: self._again(clean.run))

    def try_new(self) -> None:
        """Play fresh tries, one after another, from the latest learning."""
        if not self._can_play():
            return
        self._show("Playing live in EmuHawk.", self._play)

    def _play(self) -> None:
        from ai_goblin_gamer.player.live_play import LivePlayer  # noqa: PLC0415

        assert self._adapter is not None
        assert self._store is not None
        assert self._map is not None
        settings = {"device": self._best_device(), **self._play_settings}
        if self._farm is not None:
            settings["ground"] = self._farm.finder  # what this session's practice found
        LivePlayer(self._adapter, self._store, self._map, **settings).play(self._stop_play.is_set)

    def stop_play(self) -> None:
        self._stop_play.set()

    def watch(self, run_id: str) -> None:
        store = self._store
        if store is None or self._adapter is None or self._is_playing():
            return
        run = dict(store.runs()).get(run_id)
        if run is None:
            self._note = f"There is no run {run_id} any more."
            return

        self._show(f"Watching run {int(run_id)} again in EmuHawk.", lambda: self._again(run))

    def _again(self, run: Run) -> None:
        from ai_goblin_gamer.player.live_play import replay  # noqa: PLC0415

        assert self._adapter is not None
        assert self._store is not None
        pace = self._play_settings.get("pace")
        replay(self._adapter, self._store, run, self._stop_play.is_set, pace=pace)

    def keep(self, run_id: str, to: Path) -> Path | None:
        """Copy a run into the user's folder ``to``; where it went, or None with the reason
        in the status line."""
        if self._store is None:
            return None
        try:
            kept = self._store.keep_run(run_id, to)
        except GoblinError as exc:
            self._note = f"The run could not be kept: {exc}"
            return None
        self._note = f"Kept as {kept.name} in {to}."
        return kept

    def movie_name(self, which: str) -> str:
        """A name for the movie of the "best" or the "cleanest" run: the game file's, and that."""
        return f"{'game' if self._path is None else self._path.stem} - {which} run.bk2"

    def save_movie(self, which: str, to: Path) -> bool:
        """Write the "best" or the "cleanest" run as a movie that EmuHawk plays (T-858); whether
        it was written, or else the reason is in the status line."""
        adapter, store, game = self._adapter, self._store, self._game
        if adapter is None or store is None or game is None:
            return False
        run = store.best() if which == "best" else self._cleanest_run(store)
        if run is None:
            self._note = f"There is no {which} run yet."
            return False
        try:
            self._write_movie(to, store.start_path, run)
        except GoblinError as exc:
            self._note = f"The movie could not be saved: {exc}"
            return False
        self._note = (
            f"Saved as {to.name}. In EmuHawk: load this game, then File > Movie > Play Movie, "
            "click the movie's line, OK."
        )
        return True

    @staticmethod
    def _cleanest_run(store: LearningStore) -> Run | None:
        clean = store.cleanest()
        return None if clean is None else clean.run

    def _write_movie(self, to: Path, start: Path, run: Run) -> None:
        assert self._adapter is not None
        assert self._game is not None
        buttons = self._adapter.capabilities.buttons
        known = moves_for(buttons)
        if any(move >= len(known) for move in run.moves):
            raise AdapterError("the run has a move this pad has not")
        moves = [known[move] for move in run.moves]
        save_movie(to, start, self._game, buttons, moves, run.hold, self._core(self._game.system))

    def _let_go(self) -> str:
        """What to do if the EmuHawk that the user watches has let go of the app."""
        adapter = self._adapter
        lost = adapter is not None and (adapter.link_lost or not adapter.is_connected)
        return f". {LET_GO}" if lost else ""

    def _end_farm(self) -> None:
        if self._farm is not None:
            self._farm.stop()
            self._farm = None
            self._close_copies()

    def close(self) -> None:
        """Stop playing and learning, close the copies and let go of the shown game."""
        self._stop_play.set()
        if self._playing is not None:
            self._playing.join()
        self._end_farm()
        if self._adapter is not None:
            with contextlib.suppress(GoblinError):
                self._adapter.disconnect()
        self._adapter = self._game = self._map = self._store = self._path = None

    # --- the shown game's own thread ----------------------------------------------------------

    def _show(self, doing: str, work: Callable[[], object]) -> None:
        def run() -> None:
            try:
                work()
            except ImportError:
                self._note = NO_ENGINE
            except GoblinError as exc:
                self._note = f"Play stopped: {exc}{self._let_go()}"
            except Exception as exc:  # nothing may end this thread without a word
                self._note = f"Play stopped: {type(exc).__name__}: {exc}"
            finally:
                self._doing = ""

        self._stop_play.clear()
        self._note = ""
        self._doing = doing
        self._playing = threading.Thread(target=run, daemon=True)
        self._playing.start()

    # --- what the window shows ----------------------------------------------------------------

    def _busy(self) -> bool:
        return self._opening is not None and self._opening.is_alive()

    def _is_playing(self) -> bool:
        return self._playing is not None and self._playing.is_alive()

    def _learning(self) -> bool:
        return self._farm is not None and self._farm.status().state in ("learning", "paused")

    def _has_start(self) -> bool:
        return self._store is not None and is_there(self._store.start_path)

    def _can_learn(self) -> bool:
        return self._adapter is not None and self._map is not None and self._has_start()

    def _can_play(self) -> bool:
        store = self._store
        learnt = store is not None and is_there(store.checkpoint_path)
        return self._can_learn() and learnt and not self._is_playing()

    def _status(self, curve: Sequence[CurvePoint] = ()) -> str:  # noqa: PLR0911
        if self._busy():
            return "Starting EmuHawk with the game…"
        if self._note:
            return self._note
        if self._adapter is None:
            return NO_GAME
        if self._map is None:
            return NO_MAP
        if not self._has_start():
            return "Bring the game to where play begins in EmuHawk, then press Take over from here."
        if self._doing:
            return self._doing
        if self._farm is not None and self._learning():
            status = self._farm.status()
            if status.state == "paused":
                return "Paused. Press Learn to carry on."
            helps = ", and your graphics card plays it too" if self._farm.card_plays else ""
            line = f"{status.copies} hidden copies of the game are practising{helps}."
            hint = STUCK if stuck(curve) else ""
            return f"{line} {status.message} {hint}".replace("  ", " ").strip()
        if self._farm is not None and self._farm.status().state == "failed":
            return self._farm.status().message
        if self._can_play():
            return "Ready. Press Learn to learn more, or Play to watch its best run."
        return "Starting point saved. Press Learn."

    def _headline(
        self, point: CurvePoint | None, curve: Sequence[CurvePoint] = ()
    ) -> tuple[str, str]:
        if point is None or self._map is None:
            return ("", "Nothing yet")
        if self._map.level_names:
            return level_headline(point, curve)
        unit = "far" if self._map.progress_names or point.found else "points"
        return ("Gets on average", f"{point.progress:,.0f} {unit}")

    def _ground(self) -> tuple[GroundCount | None, GroundCount | None]:
        """What the lab found: what practice says, or what was kept until it has begun."""
        if self._farm is not None and self._farm.finder is not None:
            return self._farm.ground
        if self._store is None or self._map is None or self._map.progress_names:
            return (None, None)
        return kept_ground(self._store)

    def _foe(self) -> FoeHealth | None:
        """As ``_ground``, for a foe's health."""
        if self._farm is not None and self._farm.foe is not None:
            return self._farm.foe
        return None if self._store is None else kept_foe(self._store)

    def view(self) -> SessionView:
        store, farm, game = self._store, self._farm, self._game
        ready = store is not None and not self._busy()
        curve = tuple(store.curve()) if store is not None and ready else ()
        last = curve[-1] if curve else None
        status = farm.status() if farm is not None else None
        learning = self._learning()
        picture = farm.picture() if farm is not None and learning else None
        size = store.size_bytes() if store is not None and ready else 0
        runs = tuple(_row(*kept) for kept in store.runs()) if store is not None and ready else ()
        best = store.best() if store is not None and ready else None
        clean = store.cleanest() if store is not None and ready else None
        load = self._meter.read() if self._meter is not None else None
        helps = farm is not None and farm.card_plays
        return SessionView(
            game=f"{game.system} game {game.digest[:8]}" if game is not None and ready else "",
            status=self._status(curve),
            busy=self._busy(),
            can_take_over=ready
            and self._adapter is not None
            and not learning
            and not self._is_playing(),
            has_start=ready and self._has_start(),
            can_learn=ready and self._can_learn(),
            learning=learning,
            paused=status is not None and status.state == "paused",
            can_play=ready and self._can_play(),
            playing=self._is_playing(),
            mode=self._mode,
            copies=status.copies if status is not None else 0,
            seconds=max(status.seconds if status else 0.0, last.seconds if last else 0.0),
            frames=max(status.frames if status else 0, last.frames if last else 0),
            headline=self._headline(last, curve),
            # points and ground are never one line (T-810)
            curve=tuple(point for point in curve if last and point.found == last.found),
            facts=(
                _facts(self._map) + _found(self._ground(), self._foe())
                if self._map is not None and ready
                else ()
            ),
            runs=runs,
            disk=f"Disk used: {_size(size)} of {DISK_CAP // 2**30} GB · {TIDIED}",
            picture=picture,
            best=f"Its best run {_got(best)}." if best is not None else "",
            clean=_clean(clean) if clean is not None else "",
            card=load,
            card_share=self._card_shares[self._mode],
            # Only an NES game's program can go to the card so far.
            card_used=self._card is not None
            and (helps or (load is not None and (game is None or game.system == "NES"))),
        )
