"""Runs the real goblin_bridge.lua in Lua 5.4 with stand-ins for the BizHawk functions it uses.

The stand-ins are backed by the practice game and talk to the lab over a real loopback socket,
the way EmuHawk's built-in Lua socket does (outgoing messages length-prefixed).
"""

from __future__ import annotations

import contextlib
import hashlib
import random
import re
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lupa import lua54
from png_encode import encode_png

from ai_goblin_gamer.adapters.bizhawk import bridge_script
from practice_game import BUTTONS, SCREEN_HEIGHT, SCREEN_WIDTH, PracticeGame

READ_LIMIT = 4096  # bytes memory.read_bytes_as_array gives in one call
GONE = "0 BYE #5"  # what the script is given once the lab has hung up: it stops
LENGTH = re.compile(rb"\s*[+-]?[0-9]+\s*")


class MockEmuHawk:
    """EmuHawk as the bridge sees it, behaving as the real one does where it matters:

    - frames run only while unpaused. A script waiting in ``emu.frameadvance()`` is woken right
      after a frame runs, so calling it while paused would wait for ever; here it fails at once.
      While the script yields (``emu.yield()``) and EmuHawk is unpaused, frames run freely.
    - with ``noisy``, some addresses read differently every time; with ``stale_screen``, the
      picture is redrawn only when a frame runs (not when a state is loaded).
    - some cores list memory domains that can't be read (or only partly): ``broken`` maps such
      an extra domain's name to its size and the addresses that throw when read. They are
      listed first; one with any such address throws when written, too.
    - ``looks`` counts the times the script asked the socket for a message (T-751c). With
      ``by_hand`` (set before ``start``) the script's ``emu.yield()`` returns only when the
      test wakes it (``wake``), so a test counts wakes as EmuHawk would give them: one frame
      runs per wake while unpaused, none while paused.
    """

    def __init__(
        self,
        port: int,
        *,
        seed: int = 0,
        reconnect: bool = True,
        script: str | None = None,
        broken: dict[str, tuple[int, range]] | None = None,
        noisy: dict[str, range] | None = None,
        stale_screen: bool = False,
        screen_noise: bool = False,
    ) -> None:
        self.port = port
        self.script = bridge_script() if script is None else script
        self.broken = dict(broken or {})
        self.broken_memory: dict[str, bytearray] = {}
        # Addresses that read differently every time (hardware registers seen through a bus).
        self.noisy = dict(noisy or {})
        self._noise = random.Random(seed)
        self._noise_reads: dict[tuple[str, int], int] = {}
        # The picture is the last frame drawn: loading a state doesn't redraw it.
        self.stale_screen = stale_screen
        self.screen_noise = screen_noise  # one pixel changes in every picture (an overlay)
        self.read_sizes: list[int] = []  # every memory.read_bytes_as_array call's length
        self.hashing = True  # False: this EmuHawk has no memory.hash_region
        self.no_hash: set[str] = set()  # domains whose hash comes back empty
        self.stuck_hash: set[str] = set()  # domains whose hash never changes (a broken hash)
        self.hashed = 0  # calls to memory.hash_region
        self.free_frames = 0  # frames run while the script yielded, unpaused
        self.fail_frame: int | None = None  # this frame (the game's count) fails when advanced
        self.seed = seed
        self.game = PracticeGame(seed)
        self.shown = self.game.render()
        self.reconnect = reconnect
        self.calls: list[str] = []
        self.pressed: dict[str, bool] = {}
        self.paused = False
        self.speed = 100
        self.sound = True  # EmuHawk's sound, as the user left it
        self.sound_calls: list[bool] = []
        self.states: dict[str, bytes] = {}
        self.saved = 0
        self.system = "PRACTICE"  # "NULL" until a game is open, as in EmuHawk
        self.movie = "INACTIVE"  # "PLAY" while the user plays a movie of theirs, then "FINISHED"
        self.console_controls: tuple[str, ...] = ()  # e.g. Power, Reset, as on a console
        self.axes: dict[str, int] = {}  # analog controls, as on some systems' controllers
        self.errors: list[str] = []
        self.sessions = 0
        self._sock: socket.socket | None = None
        self._buffer = b""
        self._lost = False
        # EmuHawk can lose a byte on the way in (a receive that times out as data arrives,
        # on Windows). ``lose``: positions in the stream from the lab, counted from the
        # start of the session, that never arrive; ``arrived``: bytes sent to it so far.
        self.lose: set[int] = set()
        self.arrived = 0
        self.lost_bytes: list[bytes] = []
        self.messages: list[bytes] = []  # every message handed to the script, whole
        self.frame_delay = 0.0  # seconds each frame takes to run (a slow core)
        self.looks = 0  # comm.socketServerResponse calls: the script looking for a message
        # Wakes given by the test (``by_hand``): the script yields until one is given.
        self.by_hand = False
        self._wakes = threading.Condition()
        self._wakes_given = 0  # wakes the test has given
        self.woken = 0  # wakes the script has taken
        self.yielded = 0  # times the script has called emu.yield()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> MockEmuHawk:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        sock = self._sock  # read once: the script thread may clear it at any moment
        if sock is not None:
            sock.close()
        self._thread.join(5)

    def vanish(self) -> None:
        """EmuHawk is closed: the socket goes away and nothing reconnects."""
        self.reconnect = False
        self._stop.set()
        sock = self._sock  # read once: the script thread may clear it at any moment
        if sock is not None:
            sock.close()

    # --- the socket, as EmuHawk's comm.socketServer* sees it ------------------------------

    def _sendall(self, data: bytes) -> None:
        # The lab may hang up at any moment (a disconnect, a closed window). EmuHawk then just
        # loses the connection; it is not a script error, so the next read sees BYE.
        sock = self._sock
        if sock is None or self._lost:
            return
        try:
            sock.sendall(data)
        except OSError:
            self._lost = True

    def _send(self, text: str) -> None:
        data = text.encode()
        self._sendall(str(len(data)).encode() + b" " + data)

    def _take(self, count: int) -> bytes:
        """Up to ``count`` bytes from the lab, as a socket receive gives them. TimeoutError when
        none come within the wait; the bytes chosen in ``lose`` never arrive."""
        sock = self._sock
        assert sock is not None
        while not self._buffer:
            chunk = sock.recv(65536)
            if not chunk:
                raise ConnectionResetError("the lab hung up")
            kept = bytearray()
            for byte in chunk:
                if self.arrived in self.lose:
                    self.lost_bytes.append(bytes([byte]))
                else:
                    kept.append(byte)
                self.arrived += 1
            self._buffer = bytes(kept)
        taken, self._buffer = self._buffer[:count], self._buffer[count:]
        return taken

    def _response(self) -> str:
        """EmuHawk's ``SocketServer.ReceiveString`` (the same in 2.9.1 and 2.11.1): the length
        in digits up to a space, then exactly that many bytes. Whatever goes wrong on the way
        (a wait that runs out part-way, a length that isn't a number) gives "" and what was
        read so far is gone: the next call starts wherever the stream has got to."""
        self.looks += 1
        if self._sock is None or self._lost or self._stop.is_set():
            return GONE
        try:
            digits = b""
            while (byte := self._take(1)) != b" ":
                digits += byte
            if not LENGTH.fullmatch(digits):  # as int.Parse: spaces round it, a sign
                return ""
            length = int(digits)
            if length <= 0:
                return ""
            body = b""
            while len(body) < length:
                body += self._take(length - len(body))
            self.messages.append(body)
            return body.decode()
        except (TimeoutError, UnicodeDecodeError):
            return ""
        except OSError:
            return GONE

    def wake(self, count: int = 1, timeout: float = 5.0) -> None:
        """``by_hand``: wake the yielding script ``count`` times, one wake at a time, each
        waiting until the script has yielded again (it is waiting at its next wake)."""
        assert self.by_hand, "wake() is for an EmuHawk woken by hand (by_hand = True)"
        for _ in range(count):
            with self._wakes:
                if not self._wakes.wait_for(lambda: self.yielded > self.woken, timeout):
                    raise TimeoutError("the script is not waiting in emu.yield()")
                self._wakes_given += 1
                self._wakes.notify_all()
                target = self.woken + 1

                def again(target: int = target) -> bool:  # taken, and yielding again
                    return self.woken >= target and self.yielded > self.woken

                if not self._wakes.wait_for(again, timeout):
                    raise TimeoutError("the script did not yield again after the wake")

    def _wait_for_wake(self) -> None:
        """A yield: a moment's pause, or with ``by_hand`` until the test wakes the script."""
        if not self.by_hand:
            time.sleep(0.001)
            return
        with self._wakes:
            self.yielded += 1
            self._wakes.notify_all()
            while self._wakes_given <= self.woken and not self._stop.is_set():
                self._wakes.wait(0.05)
            if self._stop.is_set():
                raise RuntimeError("EmuHawk closed")
            self.woken += 1
            self._wakes.notify_all()

    def _drawn(self) -> None:
        self.shown = self.game.render()

    def _screenshot(self) -> None:
        pixels = self.shown if self.stale_screen else self.game.render()
        if self.screen_noise:
            spot = self._noise.randrange(len(pixels))
            pixels = pixels[:spot] + bytes([pixels[spot] ^ 0xFF]) + pixels[spot + 1 :]
        png = encode_png(SCREEN_WIDTH, SCREEN_HEIGHT, pixels, alpha=True)
        self._sendall(str(len(png)).encode() + b" " + png)

    # --- BizHawk API stand-ins ------------------------------------------------------------

    def _domain(self, name: str) -> bytearray | bytes:
        if name in self.broken:
            size = self.broken[name][0]
            stored = self.broken_memory.setdefault(name, bytearray(size))
            if len(stored) != size:  # the test changed the domain
                stored = self.broken_memory[name] = bytearray(size)
            return stored
        return self.game.ram if name == "RAM" else self.game.rom()

    def _read(self, address: int, length: int, name: str) -> list[int]:
        if name in self.broken and set(range(address, address + length)) & set(
            self.broken[name][1]
        ):
            raise RuntimeError(f"System.AccessViolationException reading {name}")
        data = list(self._domain(name)[address : address + length])
        for noisy in self.noisy.get(name, ()):
            if address <= noisy < address + length:
                # A different value on every read, the same only 256 reads apart: no test
                # depends on luck, however the lab's reads are arranged.
                count = self._noise_reads.get((name, noisy), 0) + 1
                self._noise_reads[(name, noisy)] = count
                data[noisy - address] = (count * 7 + noisy) % 256
        return data

    def _hash(self, address: int, count: int, name: str) -> str:
        self.hashed += 1
        if address < 0 or count < 0 or address + count > len(self._domain(name)):
            # As EmuHawk's memory.hash_region: a range that leaves the domain is refused.
            raise RuntimeError(f"System.ArgumentOutOfRangeException hashing {name}")
        if name in self.no_hash:
            return ""  # as EmuHawk answers a range it won't hash
        if name in self.stuck_hash:
            return "00" * 32
        return hashlib.sha256(bytes(self._read(address, count, name))).hexdigest().upper()

    def _before_frame(self) -> None:
        if self.paused:
            # EmuHawk would wait for ever: frames don't run while paused.
            raise RuntimeError("emu.frameadvance() while paused never returns")
        if self.frame_delay:
            time.sleep(self.frame_delay)

    def _save_file(self, path: str, quiet: bool = False) -> None:
        with contextlib.suppress(OSError):  # EmuHawk says so on its screen and carries on
            Path(path).write_bytes(self.game.snapshot())

    def _load_file(self, path: str, quiet: bool = False) -> bool:
        try:
            self.game.restore(Path(path).read_bytes())
        except (OSError, ValueError):
            return False
        self._drawn()
        return True

    def _set_sound(self, on: bool) -> None:
        self.sound = bool(on)
        self.sound_calls.append(bool(on))

    def _api(self, lua: Any) -> dict[str, dict[str, Callable[..., Any]]]:
        def logged(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
            def wrapper(*args: Any) -> Any:
                self.calls.append(name)
                return fn(*args)

            return wrapper

        def read(address: int, length: int, name: str) -> Any:
            if length > READ_LIMIT:  # the per-call limit community bridges report
                raise RuntimeError(f"reading {length} bytes at once is more than {READ_LIMIT}")
            self.read_sizes.append(length)
            return lua.table_from(self._read(address, length, name))

        def write(address: int, values: Any, name: str) -> None:
            data = bytes(values[i] for i in range(1, len(values) + 1))
            if name in self.broken:
                if len(self.broken[name][1]):  # a domain that throws when read, throws here too
                    raise RuntimeError(f"System.AccessViolationException writing {name}")
                self._domain(name)  # made on first use
                self.broken_memory[name][address : address + len(data)] = data
                return
            if name != "RAM":
                raise ValueError("read-only domain")
            self.game.ram[address : address + len(data)] = data

        def joypad_get() -> Any:
            if self.system == "NULL":
                return lua.table_from({})  # no game open: no controller yet
            names = (*BUTTONS, *self.console_controls)
            return lua.table_from({**dict.fromkeys(names, False), **self.axes})

        def joypad_set(state: Any) -> None:
            self.pressed = {k: bool(v) for k, v in state.items()}

        def step() -> None:
            if self.fail_frame is not None and self.game.frame == self.fail_frame:
                raise RuntimeError("the core failed on this frame")
            self.game.step(tuple(name for name, down in self.pressed.items() if down))
            self._drawn()

        def frameadvance() -> None:
            self._before_frame()
            step()

        def idle() -> None:
            self._wait_for_wake()
            if not self.paused and self.system != "NULL":  # unpaused, EmuHawk runs freely
                self.free_frames += 1
                self.game.step(tuple(name for name, down in self.pressed.items() if down))
                self._drawn()

        def save() -> str:
            self.saved += 1
            state_id = f"{{core-{self.saved}-{self.sessions}}}"
            self.states[state_id] = self.game.snapshot()
            return state_id

        def set_paused(value: bool) -> Callable[[], None]:
            def apply() -> None:
                self.paused = value

            return apply

        def set_speed(percent: int) -> None:
            self.speed = int(percent)

        def reboot_core() -> None:
            self.game = PracticeGame(self.seed)
            self._drawn()

        api: dict[str, dict[str, Callable[..., Any]]] = {
            "comm": {
                "socketServerSend": self._send,
                "socketServerResponse": self._response,
                "socketServerSetTimeout": lambda ms: None,
                "socketServerScreenShot": self._screenshot,
            },
            "emu": {
                "getsystemid": lambda: self.system,
                "framecount": lambda: self.game.frame,
                "frameadvance": frameadvance,
                "yield": idle,
            },
            "gameinfo": {"getromhash": lambda: self.game.rom_sha1().upper()},
            "memory": {
                "getmemorydomainlist": lambda: lua.table_from(
                    [*self.broken, "RAM", "Cartridge ROM"]  # listed first, as some cores do
                ),
                "getmemorydomainsize": lambda n: len(self._domain(n)),
                "read_bytes_as_array": read,
                "write_bytes_as_array": write,
                **({"hash_region": self._hash} if self.hashing else {}),
            },
            "joypad": {
                "get": joypad_get,
                "set": joypad_set,
            },
            "client": {
                "pause": set_paused(True),
                "unpause": set_paused(False),
                "ispaused": lambda: self.paused,
                "speedmode": set_speed,
                "SetSoundOn": self._set_sound,
                "GetSoundOn": lambda: self.sound,
                "reboot_core": reboot_core,
            },
            "memorysavestate": {
                "savecorestate": save,
                "loadcorestate": lambda i: self.game.restore(self.states[i]),
                "removestate": self.states.pop,
            },
            "movie": {"mode": lambda: self.movie},
            "savestate": {"save": self._save_file, "load": self._load_file},
            "event": {"onexit": lambda fn, name=None: None},
        }
        return {
            table: {name: logged(f"{table}.{name}", fn) for name, fn in fns.items()}
            for table, fns in api.items()
        }

    # --- running the script ---------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sock = socket.create_connection(("127.0.0.1", self.port), timeout=0.2)
            except OSError:
                time.sleep(0.01)
                continue
            sock.settimeout(0.02)
            self._sock = sock
            self._buffer = b""
            self._lost = False
            self.arrived = 0
            self.sessions += 1
            lua = lua54.LuaRuntime(unpack_returned_tuples=True)
            for table, fns in self._api(lua).items():
                lua.globals()[table] = lua.table_from(fns)
            try:
                lua.execute(self.script)
            except Exception as exc:
                if not self._stop.is_set():
                    self.errors.append(repr(exc))
            finally:
                sock.close()
                self._sock = None
            if not self.reconnect:
                return
