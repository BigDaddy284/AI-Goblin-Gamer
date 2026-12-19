"""A stand-in for goblin_bridge.lua running inside EmuHawk, backed by the practice game.

It speaks the real protocol over a real loopback socket, so the real BizHawkAdapter code runs.
"""

from __future__ import annotations

import contextlib
import hashlib
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from png_encode import encode_png

from practice_game import BUTTONS, RAM_SIZE, SCREEN_HEIGHT, SCREEN_WIDTH, PracticeGame

# was: GREETING = "HELLO goblin-bridge 6" (protocol 7, T-751a: PAUSE)
# was: GREETING = "HELLO goblin-bridge 7" (protocol 8, T-760: PRACTICE)
GREETING = "HELLO goblin-bridge 8"


@dataclass
class Behaviour:
    """How the fake misbehaves. Keys are command names."""

    greeting: str | None = GREETING
    prefixed: bool = True  # wrap outgoing messages in BizHawk's "{len} " prefix
    dribble: bool = False  # send one byte at a time
    silent: set[str] = field(default_factory=set)
    hang_up: set[str] = field(default_factory=set)
    wrong_id: set[str] = field(default_factory=set)
    malformed: set[str] = field(default_factory=set)
    error: set[str] = field(default_factory=set)
    game_hash: str | None = None
    raw_greeting: bytes | None = None
    caps: str | None = None
    read_reply: str | None = None  # replace every READ reply with this text
    hash_reply: str | None = None  # replace every HASH reply with this text
    unhashable: set[str] = field(default_factory=set)  # domains whose HASH is an error
    binary_prefixed: bool = True  # length-prefix the screenshot bytes
    screenshot: bytes | None = None  # send these bytes instead of the real screenshot
    hang_up_mid_screenshot: bool = False
    greeting_delay: float = 0.0  # seconds before greeting (the script starts after a game opens)
    # Seconds a command's next reply is held back, once (EmuHawk held up by an open menu).
    held_up: dict[str, float] = field(default_factory=dict)
    hang_up_after: dict[str, float] = field(default_factory=dict)  # seconds, then hangs up
    # Commands not answered until asked this many times (the first copies got lost on the way).
    deaf_until: dict[str, int] = field(default_factory=dict)
    # Before the reply to these, one more reply to the request before (a late repeat).
    stale_first: set[str] = field(default_factory=set)
    extra_changes: str = ""  # added to every reply that carries changes (a bridge gone wrong)
    changes_reply: str | None = None  # sent in place of every such reply
    more_memory: dict[str, bytearray] = field(default_factory=dict)  # further domains


class FakeBridge:
    def __init__(
        self,
        port: int,
        behaviour: Behaviour | None = None,
        *,
        seed: int = 0,
        reconnect: bool = True,
    ) -> None:
        self.port = port
        self.behaviour = behaviour or Behaviour()
        self.seed = seed
        self.game = PracticeGame(seed)
        self.reconnect = reconnect
        self.received: list[str] = []  # every request that arrived whole, without its check
        self.received_at: list[float] = []  # when each arrived (time.monotonic)
        self.damaged: list[str] = []  # messages whose check was wrong or missing: dropped
        self.answered: tuple[str, list[bytes]] | None = None  # the last id answered, its reply
        self.reported: dict[str, tuple[int, list[str]]] = {}  # domain: piece size, hashes told
        self._sending: list[bytes] | None = None
        self.held: tuple[str, ...] = ()
        self.speed = 100
        self.states: dict[str, bytes] = {}
        self.saved = 0
        self.sessions = 0
        self.paused = True  # the bridge pauses EmuHawk when it starts
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> FakeBridge:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(5)

    # --- connection loop ------------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sock = socket.create_connection(("127.0.0.1", self.port), timeout=0.2)
            except OSError:
                time.sleep(0.01)
                continue
            self.sessions += 1
            with sock:
                sock.settimeout(0.1)
                # The adapter may close its end at any time; a real bridge would stop too.
                with contextlib.suppress(OSError):
                    self._session(sock)
            if not self.reconnect:
                return

    def _framed(self, text: str) -> bytes:
        message = (text + "\n").encode()
        if self.behaviour.prefixed:
            message = str(len(message)).encode() + b" " + message
        return message

    def _send(self, sock: socket.socket, text: str) -> None:
        self._put(sock, self._framed(text))

    def _put(self, sock: socket.socket, message: bytes) -> None:
        if self._sending is not None:
            self._sending.append(message)  # kept, to answer the same request again
        if self.behaviour.dribble:
            for i in range(len(message)):
                sock.sendall(message[i : i + 1])
        else:
            sock.sendall(message)

    def _session(self, sock: socket.socket) -> None:
        b = self.behaviour
        if b.greeting_delay:
            time.sleep(b.greeting_delay)
        if b.raw_greeting is not None:
            sock.sendall(b.raw_greeting)
        elif b.greeting is not None:
            self._send(sock, b.greeting)
        else:
            return  # hang up without greeting
        buffer = b""
        while not self._stop.is_set():
            try:
                chunk = sock.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                return
            if not chunk:
                return
            buffer += chunk
            while True:
                space = buffer.find(b" ")
                if space < 0:
                    break
                length = int(buffer[:space])
                if len(buffer) < space + 1 + length:
                    break
                message = buffer[space + 1 : space + 1 + length].decode()
                buffer = buffer[space + 1 + length :]
                if not self._handle(sock, message):
                    return

    def _handle(self, sock: socket.socket, message: str) -> bool:
        """As the bridge does (protocol 5): a message whose check is wrong is dropped without
        a word, and the id answered last gets the same reply again, not done again."""
        body, _, count = message.rpartition(" #")
        if not count.isdigit() or int(count) != len(body):
            self.damaged.append(message)
            return True
        self.received.append(body)
        self.received_at.append(time.monotonic())
        request_id, command = body.split(" ")[:2]
        asked = sum(1 for seen in self.received if seen == body)
        if asked < self.behaviour.deaf_until.get(command, 0):
            return True
        if self.answered is not None and self.answered[0] == request_id:
            for sent in self.answered[1]:
                sock.sendall(sent)
            return True
        self._sending = []
        try:
            return self._act(sock, body)
        finally:
            if self._sending:
                self.answered = (request_id, self._sending[:1])  # the reply line, as the bridge
            self._sending = None

    def _act(self, sock: socket.socket, message: str) -> bool:  # noqa: PLR0911
        parts = message.split(" ")
        request_id, command, args = parts[0], parts[1], parts[2:]
        b = self.behaviour
        if command == "BYE":
            return False
        if command in b.hang_up:
            return False
        if command in b.hang_up_after:
            time.sleep(b.hang_up_after.pop(command))
            return False
        if command in b.silent:
            return True
        if command in b.held_up:
            time.sleep(b.held_up.pop(command))
        if command == "SCREEN" and command not in b.silent | b.hang_up | b.error | b.malformed:
            return self._screen(sock, request_id)
        if command == "PRACTICE" and command not in b.malformed | b.error:
            return self._practice(sock, request_id, args)
        if command in b.malformed:
            self._send(sock, "what?")
            return True
        if command in b.error:
            self._send(sock, f"R{request_id} ERR " + b"core is busy".hex())
            return True
        reply_id = int(request_id) + 100 if command in b.wrong_id else int(request_id)
        if command in b.stale_first:
            sock.sendall(self._framed(f"R{int(request_id) - 1} OK 999"))
        handler = getattr(self, f"_cmd_{command.lower()}", None)
        if handler is None:
            self._send(sock, f"R{reply_id} ERR " + f"unknown command {command}".encode().hex())
            return True
        try:
            payload = handler(args)
        except (ValueError, KeyError) as exc:
            self._send(sock, f"R{reply_id} ERR " + str(exc).encode().hex())
            return True
        self._send(sock, f"R{reply_id} OK" + (f" {payload}" if payload else ""))
        return True

    def _practice(self, sock: socket.socket, request_id: str, args: list[str]) -> bool:
        """Protocol 8 (T-760): hold, advance, then the changes and the picture."""
        names = [] if args[0] == "-" else [bytes.fromhex(h).decode() for h in args[0].split(",")]
        unknown = [n for n in names if n not in BUTTONS]
        if unknown:
            self._send(sock, f"R{request_id} ERR " + f"unknown button {unknown[0]}".encode().hex())
            return True
        self.held = tuple(names)
        for _ in range(int(args[1])):
            self.game.step(self.held)
        self._send(sock, f"R{request_id} OK PNG {self._with_changes()}")
        image = encode_png(SCREEN_WIDTH, SCREEN_HEIGHT, self.game.render(), alpha=True)
        if self.behaviour.binary_prefixed:
            image = str(len(image)).encode() + b" " + image
        sock.sendall(image)
        return True

    def _screen(self, sock: socket.socket, request_id: str) -> bool:
        b = self.behaviour
        self._send(sock, f"R{request_id} OK PNG")
        image = b.screenshot
        if image is None:
            image = encode_png(SCREEN_WIDTH, SCREEN_HEIGHT, self.game.render(), alpha=True)
        if b.hang_up_mid_screenshot:
            sock.sendall(image[: len(image) // 2])
            return False
        if b.binary_prefixed:
            image = str(len(image)).encode() + b" " + image
        sock.sendall(image)
        return True

    # --- commands -------------------------------------------------------------------------

    def _cmd_game(self, args: list[str]) -> str:
        digest = self.behaviour.game_hash or self.game.rom_sha1().upper()
        return f"PRACTICE {digest.lower()}"

    def _cmd_caps(self, args: list[str]) -> str:
        if self.behaviour.caps is not None:
            return self.behaviour.caps
        domains = [("RAM", RAM_SIZE), ("Cartridge ROM", len(self.game.rom()))]
        domains += [(name, len(data)) for name, data in self.behaviour.more_memory.items()]
        domain_text = ",".join(f"{name.encode().hex()}:{size}" for name, size in domains)
        button_text = ",".join(name.encode().hex() for name in BUTTONS)
        return f"{domain_text};{button_text}"

    def _domain(self, name: str) -> bytes:
        if name == "RAM":
            return bytes(self.game.ram)
        if name == "Cartridge ROM":
            return self.game.rom()
        return bytes(self.behaviour.more_memory[name])

    def _cmd_read(self, args: list[str]) -> str:
        if self.behaviour.read_reply is not None:
            return self.behaviour.read_reply
        data = self._domain(bytes.fromhex(args[0]).decode())
        address, length = int(args[1]), int(args[2])
        return data[address : address + length].hex()

    def _cmd_hash(self, args: list[str]) -> str:
        if self.behaviour.hash_reply is not None:
            return self.behaviour.hash_reply
        name = bytes.fromhex(args[0]).decode()
        data = self._domain(name)
        address, length, piece = int(args[1]), int(args[2]), int(args[3])
        whole = address == 0 and length == len(data)
        if whole:  # reported from now on if this works, not at all if it doesn't
            self.reported.pop(name, None)
        if name in self.behaviour.unhashable:
            raise ValueError(f"no hash for {name}")
        hashes = [
            hashlib.sha256(data[start : min(start + piece, address + length)]).hexdigest().upper()
            for start in range(address, address + length, piece)
        ]
        if whole:
            self.reported[name] = (piece, list(hashes))
        return ",".join(hashes)

    def _with_changes(self) -> str:
        """As the bridge (protocol 6): the frame, then each piece of a reported domain whose
        hash is different now, as ``hex(domain):number:hash:hex bytes``."""
        if self.behaviour.changes_reply is not None:
            return self.behaviour.changes_reply
        out = [str(self.game.frame)]
        for name, (piece, hashes) in self.reported.items():
            data = self._domain(name)
            for index, start in enumerate(range(0, len(data), piece)):
                part = bytes(data[start : start + piece])
                digest = hashlib.sha256(part).hexdigest().upper()
                if digest != hashes[index]:
                    hashes[index] = digest
                    out.append(f"{name.encode().hex()}:{index}:{digest}:{part.hex()}")
        return " ".join(out) + self.behaviour.extra_changes

    def _cmd_forget(self, args: list[str]) -> str:
        for name in args[0].split(",") if args else []:
            self.reported.pop(bytes.fromhex(name).decode(), None)
        return ""

    def _cmd_buttons(self, args: list[str]) -> str:
        names = [bytes.fromhex(h).decode() for h in args[0].split(",")] if args else []
        unknown = [n for n in names if n not in BUTTONS]
        if unknown:
            raise ValueError(f"unknown button {unknown[0]}")
        self.held = tuple(names)
        return ""

    def _cmd_advance(self, args: list[str]) -> str:
        for _ in range(int(args[0])):
            self.game.step(self.held)
        return self._with_changes()

    def _cmd_speed(self, args: list[str]) -> str:
        self.speed = int(args[0])
        return ""

    def _cmd_save(self, args: list[str]) -> str:
        self.saved += 1
        state_id = f"{{guid-{self.saved}}}"
        self.states[state_id] = self.game.snapshot()
        return state_id.encode().hex()

    def _cmd_load(self, args: list[str]) -> str:
        self.game.restore(self.states[bytes.fromhex(args[0]).decode()])
        return self._with_changes()

    def _cmd_savefile(self, args: list[str]) -> str:
        path = Path(bytes.fromhex(args[0]).decode())
        if not path.parent.is_dir():
            raise ValueError("the state file was not written")
        path.write_bytes(self.game.snapshot())
        return ""

    def _cmd_loadfile(self, args: list[str]) -> str:
        path = Path(bytes.fromhex(args[0]).decode())
        if not path.is_file():
            raise ValueError("no such state file")
        self.game.restore(path.read_bytes())
        return self._with_changes()

    def _cmd_drop(self, args: list[str]) -> str:
        del self.states[bytes.fromhex(args[0]).decode()]
        return ""

    def _cmd_write(self, args: list[str]) -> str:
        if bytes.fromhex(args[0]).decode() != "RAM":
            raise ValueError("domain is read-only")
        address, data = int(args[1]), bytes.fromhex(args[2])
        self.game.ram[address : address + len(data)] = data
        return self._with_changes()

    def _cmd_poweron(self, args: list[str]) -> str:
        self.game = PracticeGame(self.seed)
        return self._with_changes()

    def play(self, frames: int, buttons: tuple[str, ...] = ()) -> None:
        """The user plays ``frames`` frames in EmuHawk, which the lab did not ask for
        (T-751a): EmuHawk unpaused, the game runs, and the bridge is not told."""
        self.paused = False
        for _ in range(frames):
            self.game.step(buttons)

    def _cmd_pause(self, args: list[str]) -> str:
        self.paused = True
        return self._with_changes()

    def _cmd_frame(self, args: list[str]) -> str:
        return str(self.game.frame)
