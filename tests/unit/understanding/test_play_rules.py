"""The AI's own rules of play, against a scripted game defined here.

The game: a hazard every 20 frames (when the timer reaches 10, 30, 50...). On the ground Down
dodges it; in the air (RAM 1 is 1, frames 100-199 of every 200) only Up does. Pressing A lowers
an enemy value, holding Right raises a score. The timer differs at almost every moment, so a
careless fix could split a rule on it. A hidden switch (not in memory) can also put the
player in the air, for the case where nothing in memory tells the moments apart.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
    StorageError,
)
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    Condition,
    Goal,
    Notebook,
    PlayRule,
    RuleBook,
    RuleCheckOutcome,
    Watched,
    check_rule,
    make_rule,
    run_lab_test,
)

GAME = GameId("TEST", "crc32", "00000509")
HEALTH, AIR, TIMER, SCORE, ENEMY = range(5)
DOWN, UP, RIGHT, A = Button("Down"), Button("Up"), Button("Right"), Button("A")


class Scripted(EmulatorAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.ram = bytearray(8)
        self.frame = 0
        self.hidden_air = False
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, bool]] = {}
        self.noise: random.Random | None = None
        self._reset()

    def _reset(self) -> None:
        self.ram[:] = bytes(8)
        self.ram[HEALTH], self.ram[ENEMY] = 50, 50
        self.frame = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("RAM", 8, writable=True),),
            (DOWN, UP, RIGHT, A),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            self.frame += 1
            ram[TIMER] = self.frame % 240
            ram[AIR] = 1 if self.frame % 200 >= 100 else 0
            in_air = ram[AIR] == 1 or self.hidden_air
            if ram[TIMER] % 20 == 10 and (UP if in_air else DOWN) not in self.held:
                ram[HEALTH] -= 1
            if A in self.held:
                ram[ENEMY] -= 1
            if RIGHT in self.held:
                ram[SCORE] += 1
            if self.noise is not None and self.noise.random() < 0.5:
                ram[HEALTH] -= 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame, self.hidden_air)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame, self.hidden_air = self.states[handle.id]
        self.ram[:] = ram

    def _do_power_on(self) -> None:
        self._reset()


HEALTH_VALUE = Watched("RAM 0x0000", "RAM", HEALTH)
Actions = dict[str, list[tuple[Button, ...]]]
DODGES: Actions = {"nothing": [()] * 20, "hold Down": [(DOWN,)] * 20, "hold Up": [(UP,)] * 20}
GROUND, MORE_GROUND, IN_AIR = [3, 15, 27], [40, 52, 64], [105, 117, 130]


def connected() -> Scripted:
    game = Scripted()
    game.connect()
    game.power_on()
    return game


def moments_at(game: Scripted, frames: list[int]) -> list[StateHandle]:
    """Save a moment at each frame, dodging everything on the way."""
    game.power_on()
    saved = []
    for frame in frames:
        game.set_buttons((DOWN, UP))
        game.advance_frames(frame - game.frame)
        saved.append(game.save_state())
    game.set_buttons(())
    return saved


def first_rule(game: Scripted, notebook: Notebook, book: RuleBook) -> PlayRule:
    test = run_lab_test(game, notebook, HEALTH_VALUE, moments_at(game, GROUND), DODGES)
    rule = make_rule(test, Goal.KEEP, DODGES, book.next_id())
    assert rule is not None
    return book.add(rule, "made from a lab test")


# --- making rules -------------------------------------------------------------------------


def test_a_rule_is_made_from_the_strictly_best_action() -> None:
    game, notebook, book = connected(), Notebook(GAME), RuleBook(GAME)
    rule = first_rule(game, notebook, book)
    assert rule.id == "rule-1"
    assert rule.prefer == "hold Down"
    assert rule.over == ("nothing", "hold Up")
    assert rule.text() == (
        "to keep RAM 0x0000 from going down, prefer hold Down over nothing, hold Up"
    )
    assert rule.support == (
        "measured: nothing on RAM 0x0000",
        "measured: hold Down on RAM 0x0000",
        "measured: hold Up on RAM 0x0000",
    )
    assert all(notebook.get(s) is not None for s in rule.support)
    assert rule.actions["hold Down"] == (("Down",),) * 20
    assert rule.actions["nothing"] == ((),) * 20
    assert book.changes[0].before is None
    assert book.changes[0].after == rule.text()


def test_no_rule_when_nothing_stands_out() -> None:
    game = connected()
    actions: Actions = {"nothing": [()] * 20, "hold Right": [(RIGHT,)] * 20}
    test = run_lab_test(game, Notebook(GAME), HEALTH_VALUE, moments_at(game, GROUND), actions)
    assert make_rule(test, Goal.KEEP, actions, "rule-1") is None


def test_bring_down_and_raise_goals() -> None:
    game = connected()
    here = moments_at(game, GROUND)
    actions: Actions = {"nothing": [()] * 5, "hold A": [(A,)] * 5, "hold Right": [(RIGHT,)] * 5}
    enemy = run_lab_test(game, Notebook(GAME), Watched("enemy", "RAM", ENEMY), here, actions)
    lower = make_rule(enemy, Goal.LOWER, actions, "rule-1")
    assert lower is not None
    assert lower.prefer == "hold A"
    assert lower.text().startswith("to bring enemy down, prefer hold A")
    score = run_lab_test(game, Notebook(GAME), Watched("score", "RAM", SCORE), here, actions)
    raise_ = make_rule(score, Goal.RAISE, actions, "rule-2")
    assert raise_ is not None
    assert raise_.prefer == "hold Right"
    assert raise_.text().startswith("to raise score, prefer hold Right")


def test_make_rule_needs_every_actions_steps() -> None:
    game = connected()
    test = run_lab_test(game, Notebook(GAME), HEALTH_VALUE, moments_at(game, GROUND), DODGES)
    with pytest.raises(InvalidValueError, match="steps of every action"):
        make_rule(test, Goal.KEEP, {"nothing": [()]}, "rule-1")
    with pytest.raises(InvalidValueError):
        make_rule("test", Goal.KEEP, DODGES, "rule-1")  # type: ignore[arg-type]


# --- checking and fixing ------------------------------------------------------------------


def test_a_rule_that_holds_is_not_changed() -> None:
    game, notebook, book = connected(), Notebook(GAME), RuleBook(GAME)
    first_rule(game, notebook, book)
    check = check_rule(game, notebook, book, "rule-1", moments_at(game, MORE_GROUND))
    assert check.outcome is RuleCheckOutcome.HELD
    assert check.reason == "held at all 3 moments"
    assert check.failed == ()
    assert book.get("rule-1").held_at == 3
    assert len(book.changes) == 1  # only its making


def test_a_rule_that_fails_in_the_air_is_split_on_the_air_byte_not_the_timer() -> None:
    game, notebook, book = connected(), Notebook(GAME), RuleBook(GAME)
    first_rule(game, notebook, book)
    mixed = moments_at(game, MORE_GROUND + IN_AIR)
    check = check_rule(game, notebook, book, "rule-1", mixed)
    assert check.outcome is RuleCheckOutcome.FIXED
    assert check.held == tuple(m.id for m in mixed[:3])
    assert check.failed == tuple(m.id for m in mixed[3:])
    narrowed, added = book.get("rule-1"), book.get("rule-2")
    assert narrowed.when == (Condition("RAM", AIR, frozenset({1}), negate=True),)
    assert narrowed.text().endswith("when RAM 0x0001 isn't 1")
    assert added.prefer == "hold Up"
    assert added.when == (Condition("RAM", AIR, frozenset({1})),)
    assert added.text() == (
        "to keep RAM 0x0000 from going down, prefer hold Up over hold Down, nothing "
        "when RAM 0x0001 is 1"
    )
    fix, new = check.changes
    assert fix.rule_id == "rule-1"
    assert (
        fix.before == "to keep RAM 0x0000 from going down, prefer hold Down over nothing, hold Up"
    )
    assert fix.reason == (
        f"it failed at 3 of 6 moments ({', '.join(check.failed)}); "
        "there RAM 0x0001 is 1, and nowhere it held"
    )
    assert new.before is None
    assert new.rule_id == "rule-2"
    assert book.changes[1:] == check.changes
    failing = [e for e in fix.evidence if not e["held"]]
    assert len(failing) == 3
    assert all(e["RAM 0x0001"] == 1 for e in failing)
    assert all(e["hold Down"]["went_down"] for e in failing)
    assert all(not e["hold Up"]["went_down"] for e in failing)
    # The fixed rules now hold where they apply.
    later = moments_at(game, [45, 160, 170])
    assert check_rule(game, notebook, book, "rule-2", later).outcome is RuleCheckOutcome.HELD
    assert check_rule(game, notebook, book, "rule-1", later).outcome is RuleCheckOutcome.HELD
    assert book.get("rule-2").held_at == 2
    assert book.get("rule-1").held_at == 3 + 1


def test_a_rule_wrong_everywhere_it_applies_is_turned_round() -> None:
    game, notebook, book = connected(), Notebook(GAME), RuleBook(GAME)
    first_rule(game, notebook, book)
    check = check_rule(game, notebook, book, "rule-1", moments_at(game, IN_AIR))
    assert check.outcome is RuleCheckOutcome.FIXED
    assert check.held == ()
    rule = book.get("rule-1")
    assert rule.prefer == "hold Up"
    assert rule.over == ("hold Down", "nothing")
    assert rule.held_at == 0
    assert check.changes[0].reason.endswith("hold Up did better at every one")


def test_a_failure_nothing_in_memory_explains_marks_the_rule_unreliable() -> None:
    game, notebook, book = connected(), Notebook(GAME), RuleBook(GAME)
    first_rule(game, notebook, book)
    # The same memory twice (frames 3 and 243 share the timer), once with the hidden switch.
    game.power_on()
    game.set_buttons((DOWN, UP))
    game.advance_frames(3)
    ground = game.save_state()
    game.advance_frames(240)
    game.ram[HEALTH] = 50  # the same memory as at frame 3 (a test-side edit, not the lab's)
    game.hidden_air = True
    hidden = game.save_state()
    game.hidden_air = False
    check = check_rule(game, notebook, book, "rule-1", [ground, hidden])
    assert check.outcome is RuleCheckOutcome.UNRELIABLE
    assert check.failed == (hidden.id,)
    rule = book.get("rule-1")
    assert not rule.reliable
    assert rule.text().endswith("(unreliable: it failed where the lab couldn't tell why)")
    assert check.changes[0].reason.endswith("no memory byte tells those moments apart")


def test_conditions_choose_the_moments_a_check_uses() -> None:
    game, notebook, book = connected(), Notebook(GAME), RuleBook(GAME)
    first_rule(game, notebook, book)
    check_rule(game, notebook, book, "rule-1", moments_at(game, MORE_GROUND + IN_AIR))
    check = check_rule(game, notebook, book, "rule-2", moments_at(game, MORE_GROUND))
    assert check.outcome is RuleCheckOutcome.NOT_CHECKED
    assert check.reason == "none of the moments fit the rule's conditions"


def test_moments_that_play_differently_twice_check_nothing() -> None:
    game, notebook, book = connected(), Notebook(GAME), RuleBook(GAME)
    first_rule(game, notebook, book)
    here = moments_at(game, MORE_GROUND)
    game.noise = random.Random(1)
    check = check_rule(game, notebook, book, "rule-1", here)
    assert check.outcome is RuleCheckOutcome.NOT_CHECKED
    assert check.reason == "no moment played the same way twice"
    assert book.get("rule-1").held_at == 0


def test_a_check_puts_the_game_back() -> None:
    game, notebook, book = connected(), Notebook(GAME), RuleBook(GAME)
    first_rule(game, notebook, book)
    here = moments_at(game, MORE_GROUND + IN_AIR)
    game.set_buttons((RIGHT,))
    game.advance_frames(7)
    frame, ram = game.current_frame(), bytes(game.ram)
    check_rule(game, notebook, book, "rule-1", here)
    assert game.current_frame() == frame
    assert bytes(game.ram) == ram
    assert game.write_log.is_clean


# --- storage ------------------------------------------------------------------------------


def test_the_rule_book_round_trips_with_its_change_log(tmp_path: Path) -> None:
    game, notebook, book = connected(), Notebook(GAME), RuleBook(GAME)
    first_rule(game, notebook, book)
    check_rule(game, notebook, book, "rule-1", moments_at(game, MORE_GROUND + IN_AIR))
    with GameStore(tmp_path, GAME) as store:
        book.save(store)
        loaded = RuleBook.load(store)
        assert list(loaded) == list(book)
        assert loaded.changes == book.changes
        book.save(store)  # saving again replaces, never duplicates
        assert len(RuleBook.load(store).changes) == len(book.changes)


@pytest.mark.parametrize(
    ("kind", "tamper"),
    [
        ("play rule", lambda r: r.update(goal="WIN")),
        ("play rule", lambda r: r.update(id="rule-9")),
        ("play rule", lambda r: r.update(over=[])),
        ("play rule", lambda r: r.update(when=[["RAM", 1, [], False]])),
        ("play rule", lambda r: r.pop("support")),
        ("rule change", lambda r: r.update(after=3)),
        ("rule change", lambda r: r.update(before=["x"])),
        ("rule change", lambda r: r.update(evidence="lots")),
    ],
)
def test_damaged_records_are_refused(tmp_path: Path, kind: str, tamper: object) -> None:
    game, notebook, book = connected(), Notebook(GAME), RuleBook(GAME)
    first_rule(game, notebook, book)
    with GameStore(tmp_path, GAME) as store:
        book.save(store)
        key = next(iter(store.all(kind)))
        record = store.get(kind, key)
        assert record is not None
        tamper(record)  # type: ignore[operator]
        store.put(kind, key, record)
        with pytest.raises(StorageError, match="damaged"):
            RuleBook.load(store)


def test_save_to_another_games_store_is_refused(tmp_path: Path) -> None:
    other = GameId("TEST", "crc32", "99999999")
    with GameStore(tmp_path, other) as store, pytest.raises(InvalidValueError):
        RuleBook(GAME).save(store)


# --- invalid input ------------------------------------------------------------------------


def test_bad_conditions_refused() -> None:
    cases: list[dict[str, object]] = [
        {"region": ""},
        {"address": -1},
        {"values": frozenset()},
        {"values": frozenset({256})},
        {"values": {1}},
        {"negate": "no"},
    ]
    for bad in cases:
        fields: dict[str, object] = {"region": "RAM", "address": 1, "values": frozenset({1})}
        with pytest.raises(InvalidValueError):
            Condition(**{**fields, **bad})  # type: ignore[arg-type]
    condition = Condition("RAM", 1, frozenset({2, 1}))
    assert condition.describe() == "RAM 0x0001 is one of 1, 2"
    with pytest.raises(InvalidValueError, match="wasn't read"):
        condition.holds({"VRAM": b"\x01\x02"})


def test_bad_rules_refused() -> None:
    good: dict[str, object] = {
        "id": "rule-1",
        "watched": HEALTH_VALUE,
        "goal": Goal.KEEP,
        "prefer": "a",
        "over": ("b",),
        "actions": {"a": (("Down",),), "b": ((),)},
        "support": ("measured: a on RAM 0x0000",),
    }
    PlayRule(**good)  # type: ignore[arg-type]
    cases: list[dict[str, object]] = [
        {"id": ""},
        {"goal": "keep"},
        {"over": ()},
        {"over": ("a",)},
        {"actions": {"a": (("Down",),)}},
        {"actions": {"a": (), "b": ((),)}},
        {"actions": {"a": ((Button("Down"),),), "b": ((),)}},
        {"support": ()},
        {"when": ("RAM 1 is 1",)},
        {"reliable": "yes"},
        {"held_at": -1},
    ]
    for bad in cases:
        with pytest.raises(InvalidValueError):
            PlayRule(**{**good, **bad})  # type: ignore[arg-type]


def test_bad_checks_refused() -> None:
    game, notebook, book = connected(), Notebook(GAME), RuleBook(GAME)
    rule = first_rule(game, notebook, book)
    here = moments_at(game, MORE_GROUND)
    with pytest.raises(InvalidValueError, match="no rule"):
        check_rule(game, notebook, book, "rule-7", here)
    with pytest.raises(InvalidValueError):
        check_rule(game, notebook, book, "rule-1", [])
    with pytest.raises(InvalidValueError):
        check_rule(game, notebook, book, "rule-1", ["s0"])  # type: ignore[list-item]
    other = RuleBook(GameId("TEST", "crc32", "99999999"))
    with pytest.raises(InvalidValueError):
        check_rule(game, notebook, other, "rule-1", here)
    with pytest.raises(InvalidValueError, match="already"):
        book.add(rule, "twice")
    with pytest.raises(InvalidValueError):
        book.add("rule", "x")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        RuleBook("game")  # type: ignore[arg-type]
