"""Runs the real goblin_bridge.lua in Lua 5.4 with stand-ins for the BizHawk functions it uses.

The stand-ins are backed by the practice game and talk to the lab over a real loopback socket,
the way EmuHawk's built-in Lua socket does (outgoing messages length-prefixed).
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable
from typing import Any

from lupa import lua54
from png_encode import encode_png

from ai_goblin_gamer.adapters.bizhawk import bridge_script
from practice_game import BUTTONS, RAM_SIZE, SCREEN_HEIGHT, SCREEN_WIDTH, PracticeGame


class MockEmuHawk:
    def __init__(self, port: int, *, seed: int = 0, reconnect: bool = True) -> None:
        self.port = port
        self.seed = seed
        self.game = PracticeGame(seed)
        self.reconnect = reconnect
        self.calls: list[str] = []
        self.pressed: dict[str, bool] = {}
        self.paused = False
        self.speed = 100
        self.states: dict[str, bytes] = {}
        self.saved = 0
        self.system = "PRACTICE"  # "NULL" until a game is open, as in EmuHawk
        self.axes: dict[str, int] = {}  # analog controls, as on some systems' controllers
        self.errors: list[str] = []
        self.sessions = 0
        self._sock: socket.socket | None = None
        self._buffer = b""
        self._lost = False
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

    def _response(self) -> str:
        sock = self._sock
        if sock is None or self._lost or self._stop.is_set():
            return "0 BYE"
        while True:
            space = self._buffer.find(b" ")
            if space > 0:
                length = int(self._buffer[:space])
                if len(self._buffer) >= space + 1 + length:
                    message = self._buffer[space + 1 : space + 1 + length].decode()
                    self._buffer = self._buffer[space + 1 + length :]
                    return message
            try:
                chunk = sock.recv(65536)
            except TimeoutError:
                return ""
            except OSError:
                return "0 BYE"
            if not chunk:
                return "0 BYE"
            self._buffer += chunk

    def _screenshot(self) -> None:
        png = encode_png(SCREEN_WIDTH, SCREEN_HEIGHT, self.game.render(), alpha=True)
        self._sendall(str(len(png)).encode() + b" " + png)

    # --- BizHawk API stand-ins ------------------------------------------------------------

    def _api(self, lua: Any) -> dict[str, dict[str, Callable[..., Any]]]:
        def logged(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
            def wrapper(*args: Any) -> Any:
                self.calls.append(name)
                return fn(*args)

            return wrapper

        def domain(name: str) -> bytearray | bytes:
            return self.game.ram if name == "RAM" else self.game.rom()

        def read(address: int, length: int, name: str) -> Any:
            data = domain(name)
            return lua.table_from(list(data[address : address + length]))

        def write(address: int, values: Any, name: str) -> None:
            if name != "RAM":
                raise ValueError("read-only domain")
            data = bytes(values[i] for i in range(1, len(values) + 1))
            self.game.ram[address : address + len(data)] = data

        def joypad_get() -> Any:
            if self.system == "NULL":
                return lua.table_from({})  # no game open: no controller yet
            return lua.table_from({**dict.fromkeys(BUTTONS, False), **self.axes})

        def joypad_set(state: Any) -> None:
            self.pressed = {k: bool(v) for k, v in state.items()}

        def frameadvance() -> None:
            self.game.step(tuple(name for name, down in self.pressed.items() if down))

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
                "yield": lambda: time.sleep(0.001),
            },
            "gameinfo": {"getromhash": lambda: self.game.rom_sha1().upper()},
            "memory": {
                "getmemorydomainlist": lambda: lua.table_from(["RAM", "Cartridge ROM"]),
                "getmemorydomainsize": lambda n: RAM_SIZE if n == "RAM" else len(self.game.rom()),
                "read_bytes_as_array": read,
                "write_bytes_as_array": write,
            },
            "joypad": {
                "get": joypad_get,
                "set": joypad_set,
            },
            "client": {
                "pause": set_paused(True),
                "unpause": set_paused(False),
                "speedmode": set_speed,
                "reboot_core": reboot_core,
            },
            "memorysavestate": {
                "savecorestate": save,
                "loadcorestate": lambda i: self.game.restore(self.states[i]),
                "removestate": self.states.pop,
            },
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
            self.sessions += 1
            lua = lua54.LuaRuntime(unpack_returned_tuples=True)
            for table, fns in self._api(lua).items():
                lua.globals()[table] = lua.table_from(fns)
            try:
                lua.execute(bridge_script())
            except Exception as exc:
                if not self._stop.is_set():
                    self.errors.append(repr(exc))
            finally:
                sock.close()
                self._sock = None
            if not self.reconnect:
                return
