"""The practice game: a side-scrolling run-and-jump game invented for this project.

All game state lives in ``ram`` (plus the frame count), at addresses chosen from the seed.
Level data (enemy and coin placement) is fixed per seed and plays the part of the ROM.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum

RAM_SIZE = 0x800
SCREEN_WIDTH = 160
SCREEN_HEIGHT = 120
BUTTONS: tuple[str, ...] = ("Left", "Right", "Jump", "Start")
VERSION = "practice-game-1"

LEVEL_COUNT = 3
LEVEL_LENGTH = 600
MAX_ENEMIES = 5
COINS_PER_LEVEL = 5
START_LIVES = 3
MAX_HEALTH = 4
START_TIMER = 200  # seconds
FRAMES_PER_SECOND = 60
PLAYER_SPEED = 2
JUMP_VELOCITY = 7
BOUNCE_VELOCITY = 4
BODY = 8  # width and height of the player and enemies
INVULNERABLE_FRAMES = 60
LEVEL_CLEAR_FRAMES = 90
GAME_OVER_FRAMES = 120
COIN_SCORE = 10
STOMP_SCORE = 100
DIFFICULTIES = 3
ENEMY_SPEED = (1, 1, 2)
ENEMY_DAMAGE = (1, 1, 2)
PATROL_RANGE = 40

_BIT = {name: 1 << i for i, name in enumerate(BUTTONS)}


class Mode(IntEnum):
    TITLE = 0
    PLAYING = 1
    LEVEL_CLEAR = 2
    GAME_OVER = 3
    ENDING = 4


# (name, size in bytes). Multi-byte values are little-endian.
_VARIABLES: tuple[tuple[str, int], ...] = (
    ("mode", 1),
    ("mode_timer", 1),
    ("difficulty", 1),
    ("lives", 1),
    ("health", 1),
    ("score", 2),
    ("level", 1),
    ("player_x", 2),
    ("player_y", 1),
    ("player_vy", 1),
    ("invulnerable", 1),
    ("timer", 2),
    ("subsecond", 1),
    ("prev_buttons", 1),
    ("coins_taken", 1),
    *((f"enemy_x{i}", 2) for i in range(MAX_ENEMIES)),
    *((f"enemy_dir{i}", 1) for i in range(MAX_ENEMIES)),
    *((f"enemy_alive{i}", 1) for i in range(MAX_ENEMIES)),
    # Noise, as in a real game.
    ("tick", 1),
    ("rng", 2),
    ("anim", 1),
)
_SIGNED = {"player_vy"}


@dataclass(frozen=True)
class _Level:
    enemy_home: tuple[int, ...]
    coins: tuple[int, ...]


def _build_layout(rng: random.Random) -> dict[str, tuple[int, int]]:
    order = list(_VARIABLES)
    rng.shuffle(order)
    layout: dict[str, tuple[int, int]] = {}
    address = rng.randrange(0x10, 0x40)
    for name, size in order:
        layout[name] = (address, size)
        address += size + rng.randrange(1, 24)
    if address >= RAM_SIZE:  # pragma: no cover - sizes make this impossible
        raise AssertionError("layout does not fit in RAM")
    return layout


def _build_levels(rng: random.Random) -> tuple[_Level, ...]:
    levels = []
    for index in range(LEVEL_COUNT):
        count = 2 + index
        span = (LEVEL_LENGTH - 200) // count
        homes = tuple(
            120 + i * span + rng.randrange(0, max(1, span - PATROL_RANGE * 2)) for i in range(count)
        )
        coins = tuple(sorted(rng.sample(range(40, LEVEL_LENGTH - 40, 4), COINS_PER_LEVEL)))
        levels.append(_Level(homes, coins))
    return tuple(levels)


class PracticeGame:
    """One running copy of the practice game."""

    def __init__(self, seed: int = 0) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an int, got {seed!r}")
        self.seed = seed
        rng = random.Random(seed)
        self._layout = _build_layout(rng)
        self._levels = _build_levels(rng)
        self._noise = bytes(rng.randrange(256) for _ in range(RAM_SIZE))
        self.ram = bytearray(RAM_SIZE)
        self.frame = 0
        self.power_on()

    # --- console-like surface -------------------------------------------------------------

    def rom(self) -> bytes:
        """Bytes that identify this game build (what a real emulator would hash)."""
        return f"{VERSION}:{self.seed}".encode()

    def rom_sha1(self) -> str:
        return hashlib.sha1(self.rom()).hexdigest()

    def power_on(self) -> None:
        # Unused RAM holds power-on garbage; game variables start at zero.
        self.ram[:] = self._noise
        for address, size in self._layout.values():
            self.ram[address : address + size] = bytes(size)
        self.frame = 0
        self._set("rng", 0xACE1)
        self._set("mode", Mode.TITLE)

    def snapshot(self) -> bytes:
        return self.frame.to_bytes(8, "little") + bytes(self.ram)

    def restore(self, snapshot: bytes) -> None:
        if not isinstance(snapshot, bytes) or len(snapshot) != 8 + RAM_SIZE:
            raise ValueError("not a snapshot of this game")
        self.frame = int.from_bytes(snapshot[:8], "little")
        self.ram[:] = snapshot[8:]

    def step(self, pressed: Iterable[str] = ()) -> None:
        """Run one frame with these buttons held."""
        held = 0
        for name in pressed:
            if not isinstance(name, str) or name not in _BIT:
                raise ValueError(f"unknown button {name!r}")
            held |= _BIT[name]
        new = held & ~self._get("prev_buttons")
        self._noise_tick()
        mode = Mode(self._get("mode"))
        if mode is Mode.TITLE:
            self._title(held, new)
        elif mode is Mode.PLAYING:
            self._play(held, new)
        elif mode is Mode.LEVEL_CLEAR:
            self._level_clear()
        elif mode is Mode.GAME_OVER:
            self._game_over()
        self._set("prev_buttons", held)
        self.frame += 1

    # --- for the practice game's own tests only -------------------------------------------

    def peek(self, name: str) -> int:
        return self._get(name)

    def address_of(self, name: str) -> int:
        return self._layout[name][0]

    def level_data(self, level: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        data = self._levels[level]
        return data.enemy_home, data.coins

    # --- RAM access -----------------------------------------------------------------------

    def _get(self, name: str) -> int:
        address, size = self._layout[name]
        value = int.from_bytes(self.ram[address : address + size], "little")
        if name in _SIGNED and value >= 0x80:
            value -= 0x100
        return value

    def _set(self, name: str, value: int) -> None:
        address, size = self._layout[name]
        self.ram[address : address + size] = (value % (1 << (8 * size))).to_bytes(size, "little")

    # --- game logic -----------------------------------------------------------------------

    def _noise_tick(self) -> None:
        self._set("tick", self._get("tick") + 1)
        rng = self._get("rng")
        self._set("rng", (rng * 75 + 74) % 65537)
        if self.frame % 8 == 0:
            self._set("anim", (self._get("anim") + 1) % 4)

    def _title(self, held: int, new: int) -> None:
        difficulty = self._get("difficulty")
        if new & _BIT["Left"]:
            difficulty = max(0, difficulty - 1)
        if new & _BIT["Right"]:
            difficulty = min(DIFFICULTIES - 1, difficulty + 1)
        self._set("difficulty", difficulty)
        if new & _BIT["Start"]:
            self._set("lives", START_LIVES)
            self._set("score", 0)
            self._set("level", 0)
            self._start_level()

    def _start_level(self) -> None:
        self._set("mode", Mode.PLAYING)
        self._set("health", MAX_HEALTH)
        self._set("player_x", 0)
        self._set("player_y", 0)
        self._set("player_vy", 0)
        self._set("invulnerable", 0)
        self._set("timer", START_TIMER)
        self._set("subsecond", 0)
        self._set("coins_taken", 0)
        homes = self._levels[self._get("level")].enemy_home
        for i in range(MAX_ENEMIES):
            alive = i < len(homes)
            self._set(f"enemy_x{i}", homes[i] if alive else 0)
            self._set(f"enemy_dir{i}", 1)
            self._set(f"enemy_alive{i}", int(alive))

    def _play(self, held: int, new: int) -> None:
        x = self._get("player_x")
        if held & _BIT["Right"]:
            x += PLAYER_SPEED
        if held & _BIT["Left"]:
            x -= PLAYER_SPEED
        x = max(0, min(LEVEL_LENGTH, x))
        self._set("player_x", x)

        y = self._get("player_y")
        vy = self._get("player_vy")
        if y == 0 and vy == 0 and new & _BIT["Jump"]:
            vy = JUMP_VELOCITY
        if y > 0 or vy > 0:
            y += vy
            vy -= 1
            if y <= 0:
                y, vy = 0, 0
        self._set("player_y", y)
        self._set("player_vy", vy)

        if self._get("invulnerable"):
            self._set("invulnerable", self._get("invulnerable") - 1)
        self._move_enemies()
        self._collect_coins(x, y)
        if self._enemy_contact(x, y):
            return

        subsecond = self._get("subsecond") + 1
        if subsecond >= FRAMES_PER_SECOND:
            subsecond = 0
            self._set("timer", max(0, self._get("timer") - 1))
        self._set("subsecond", subsecond)
        if self._get("timer") == 0:
            self._lose_life()
            return

        if x >= LEVEL_LENGTH - BODY:
            self._set("score", min(0xFFFF, self._get("score") + self._get("timer")))
            self._set("mode", Mode.LEVEL_CLEAR)
            self._set("mode_timer", LEVEL_CLEAR_FRAMES)

    def _move_enemies(self) -> None:
        speed = ENEMY_SPEED[self._get("difficulty")]
        homes = self._levels[self._get("level")].enemy_home
        for i, home in enumerate(homes):
            if not self._get(f"enemy_alive{i}"):
                continue
            ex = self._get(f"enemy_x{i}")
            direction = 1 if self._get(f"enemy_dir{i}") else -1
            ex += direction * speed
            if ex >= home + PATROL_RANGE:
                ex, direction = home + PATROL_RANGE, -1
            elif ex <= home - PATROL_RANGE:
                ex, direction = home - PATROL_RANGE, 1
            self._set(f"enemy_x{i}", ex)
            self._set(f"enemy_dir{i}", int(direction > 0))

    def _collect_coins(self, x: int, y: int) -> None:
        taken = self._get("coins_taken")
        for i, cx in enumerate(self._levels[self._get("level")].coins):
            if not taken & (1 << i) and abs(x - cx) < BODY and y < 2 * BODY:
                taken |= 1 << i
                self._set("score", min(0xFFFF, self._get("score") + COIN_SCORE))
        self._set("coins_taken", taken)

    def _enemy_contact(self, x: int, y: int) -> bool:
        """Handle touching enemies. Returns True if the player lost a life."""
        for i in range(MAX_ENEMIES):
            if not self._get(f"enemy_alive{i}"):
                continue
            if abs(x - self._get(f"enemy_x{i}")) >= BODY or y >= BODY:
                continue
            if y > 0 and self._get("player_vy") < 0:
                self._set(f"enemy_alive{i}", 0)
                self._set("score", min(0xFFFF, self._get("score") + STOMP_SCORE))
                self._set("player_vy", BOUNCE_VELOCITY)
                continue
            if self._get("invulnerable"):
                continue
            health = self._get("health") - ENEMY_DAMAGE[self._get("difficulty")]
            if health <= 0:
                self._set("health", 0)
                self._lose_life()
                return True
            self._set("health", health)
            self._set("invulnerable", INVULNERABLE_FRAMES)
        return False

    def _lose_life(self) -> None:
        lives = self._get("lives") - 1
        self._set("lives", max(0, lives))
        if lives <= 0:
            self._set("mode", Mode.GAME_OVER)
            self._set("mode_timer", GAME_OVER_FRAMES)
        else:
            self._start_level()

    def _level_clear(self) -> None:
        remaining = self._get("mode_timer") - 1
        self._set("mode_timer", remaining)
        if remaining > 0:
            return
        level = self._get("level") + 1
        if level >= LEVEL_COUNT:
            self._set("mode", Mode.ENDING)
            return
        self._set("level", level)
        self._start_level()

    def _game_over(self) -> None:
        remaining = self._get("mode_timer") - 1
        self._set("mode_timer", remaining)
        if remaining <= 0:
            self._set("mode", Mode.TITLE)

    # --- screen ---------------------------------------------------------------------------

    def render(self) -> bytes:
        """The current screen as packed RGB rows, SCREEN_WIDTH x SCREEN_HEIGHT."""
        canvas = _Canvas()
        mode = Mode(self._get("mode"))
        if mode is Mode.TITLE:
            canvas.fill((20, 20, 60))
            canvas.rect(40, 30, 80, 20, (230, 200, 40))
            for d in range(DIFFICULTIES):
                colour = (240, 240, 240) if d == self._get("difficulty") else (90, 90, 120)
                canvas.rect(50 + d * 22, 70, 16, 10, colour)
        elif mode is Mode.GAME_OVER:
            canvas.fill((90, 0, 0))
            canvas.rect(50, 50, 60, 20, (20, 20, 20))
        elif mode is Mode.ENDING:
            canvas.fill((240, 200, 60))
            canvas.rect(30, 40, 100, 40, (255, 255, 255))
        else:
            self._render_level(canvas, mode)
        return bytes(canvas.pixels)

    def _render_level(self, canvas: _Canvas, mode: Mode) -> None:
        level = self._get("level")
        skies = ((90, 160, 230), (60, 120, 90), (70, 40, 90))
        canvas.fill(skies[level % len(skies)])
        ground = SCREEN_HEIGHT - 20
        canvas.rect(0, ground, SCREEN_WIDTH, 20, (110, 80, 40))
        camera = self._get("player_x") - SCREEN_WIDTH // 3
        for stripe in range(-(camera % 16), SCREEN_WIDTH, 16):
            canvas.rect(stripe, ground + 4, 6, 3, (80, 55, 25))
        data = self._levels[level]
        taken = self._get("coins_taken")
        for i, cx in enumerate(data.coins):
            if not taken & (1 << i):
                canvas.rect(cx - camera, ground - 12, 4, 4, (250, 220, 0))
        for i in range(len(data.enemy_home)):
            if self._get(f"enemy_alive{i}"):
                canvas.rect(
                    self._get(f"enemy_x{i}") - camera, ground - BODY, BODY, BODY, (200, 30, 30)
                )
        canvas.rect(LEVEL_LENGTH - camera, ground - 30, 4, 30, (255, 255, 255))
        blink = self._get("invulnerable") and self.frame % 4 < 2
        if not blink:
            top = ground - BODY - self._get("player_y")
            canvas.rect(self._get("player_x") - camera, top, BODY, BODY, (250, 250, 250))
        for h in range(self._get("health")):
            canvas.rect(4 + h * 8, 4, 6, 6, (230, 40, 40))
        for life in range(self._get("lives")):
            canvas.rect(SCREEN_WIDTH - 10 - life * 8, 4, 6, 6, (40, 230, 40))
        if mode is Mode.LEVEL_CLEAR:
            canvas.rect(50, 40, 60, 16, (255, 255, 255))


class _Canvas:
    def __init__(self) -> None:
        self.pixels = bytearray(SCREEN_WIDTH * SCREEN_HEIGHT * 3)

    def fill(self, colour: tuple[int, int, int]) -> None:
        self.pixels[:] = bytes(colour) * (SCREEN_WIDTH * SCREEN_HEIGHT)

    def rect(self, x: int, y: int, w: int, h: int, colour: tuple[int, int, int]) -> None:
        x0, x1 = max(0, x), min(SCREEN_WIDTH, x + w)
        y0, y1 = max(0, y), min(SCREEN_HEIGHT, y + h)
        if x0 >= x1 or y0 >= y1:
            return
        row = bytes(colour) * (x1 - x0)
        for yy in range(y0, y1):
            start = (yy * SCREEN_WIDTH + x0) * 3
            self.pixels[start : start + len(row)] = row
