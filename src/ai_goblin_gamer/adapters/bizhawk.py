"""The BizHawk / EmuHawk adapter (protocol: docs/bizhawk_bridge.md).

The lab listens on a loopback address; ``goblin_bridge.lua`` running in EmuHawk's Lua Console
dials in. Commands go one at a time, length-prefixed as BizHawk requires; replies are lines
starting with ``R<id>``, with or without BizHawk's own length prefix.
"""

from __future__ import annotations

import contextlib
import logging
import re
import select
import socket
import time
from importlib import resources
from pathlib import Path

from ai_goblin_gamer.adapters.base import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.adapters.png import decode_png, png_end
from ai_goblin_gamer.adapters.request_log import RequestStats
from ai_goblin_gamer.core import (
    HASH_HEX_LENGTHS,
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.core.offline import is_local_address

LOG = logging.getLogger(__name__)

PROTOCOL_VERSION = 8
GREETING = f"HELLO goblin-bridge {PROTOCOL_VERSION}"
DEFAULT_PORT = 47811
MAX_MESSAGE = 1 << 24
FORGET_AFTER = 3  # advances in a row whose report of a domain went unread: it is forgotten
WRITE_CHUNK = 4096
# Bytes asked for in one READ (protocol 3); the script reads them from EmuHawk 4096 at a time.
READ_CHUNK = 65536
# A whole-domain read asks EmuHawk for the hash of each piece and reads only those that changed.
HASH_PIECE = 4096

_PREFIXED = re.compile(r"(\d+) (.*)", re.DOTALL)
_REPLY = re.compile(r"R(\d+) (OK|ERR)(?: (.*))?", re.DOTALL)
_ALGORITHM_BY_LENGTH = {length: name for name, length in HASH_HEX_LENGTHS.items()}


def bridge_script() -> str:
    """The Lua script the user loads in EmuHawk's Lua Console."""
    return resources.files("ai_goblin_gamer.adapters").joinpath("goblin_bridge.lua").read_text()


class FrameReader:
    """Splits a byte stream into bridge messages: newline-terminated, maybe length-prefixed."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes) -> None:
        self._buffer += data
        if len(self._buffer) > MAX_MESSAGE:
            raise AdapterError("bridge message too long")

    def next_message(self) -> str | None:
        end = self._buffer.find(b"\n")
        if end < 0:
            return None
        raw = bytes(self._buffer[:end])
        del self._buffer[: end + 1]
        try:
            line = raw.decode("ascii").rstrip("\r")
        except UnicodeDecodeError:
            raise AdapterError("bridge sent non-text data") from None
        match = _PREFIXED.fullmatch(line)
        if match and int(match.group(1)) in (len(match.group(2)), len(match.group(2)) + 1):
            line = match.group(2)
        return line

    def next_binary(self) -> bytes | None:
        """The next binary payload (a screenshot), with or without a length prefix."""
        buffer = self._buffer
        if not buffer:
            return None
        if buffer[:1].isdigit():
            space = buffer.find(b" ")
            if space < 0:
                if not bytes(buffer).isdigit() or len(buffer) > 12:
                    raise AdapterError("protocol error: bad binary length prefix")
                return None
            length = int(buffer[:space])
            end = space + 1 + length
            if len(buffer) < end:
                return None
            payload = bytes(buffer[space + 1 : end])
            del buffer[:end]
            return payload
        end_of_png = png_end(buffer)
        if end_of_png is None:
            return None
        payload = bytes(buffer[:end_of_png])
        del buffer[:end_of_png]
        return payload


def _runs(indexes: list[int]) -> list[tuple[int, int]]:
    """Ascending indexes as (first, last) runs of neighbours."""
    runs: list[tuple[int, int]] = []
    for index in indexes:
        if runs and index == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], index)
        else:
            runs.append((index, index))
    return runs


def frame_command(text: str) -> bytes:
    """Encode a command the way BizHawk requires, ``"{len} {msg}"``, the message ending with
    the bridge's check: `` #<n>``, n the number of bytes before it. EmuHawk can lose a byte on
    the way in; the bridge then finds the check wrong and drops the message (protocol 5)."""
    data = text.encode("ascii")
    data += b" #" + str(len(data)).encode()
    return str(len(data)).encode() + b" " + data


def _unhex(text: str) -> str:
    try:
        return bytes.fromhex(text).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        raise AdapterError(f"protocol error: bad hex name {text[:40]!r}") from None


def _caps_parts(payload: str) -> list[str]:
    parts = payload.split(";")
    if len(parts) not in (2, 3):
        raise AdapterError(f"protocol error: bad CAPS reply {payload[:80]!r}")
    return parts


def unreadable_domains(payload: str) -> tuple[str, ...]:
    """The domains a CAPS reply says EmuHawk lists but can't read (its optional third part)."""
    parts = _caps_parts(payload)
    names = tuple(_unhex(name) for name in parts[2].split(",") if name) if len(parts) == 3 else ()
    if len(set(names)) != len(names) or not all(name.strip() for name in names):
        raise AdapterError(f"protocol error: bad unreadable domain list {parts[2][:80]!r}")
    return names


# What EmuHawk calls the console's own power and reset controls. They restart the game, so
# they are never offered as buttons (power-on is its own command). A rule about the emulator's
# naming, not about any game.
CONSOLE_CONTROLS = frozenset({"power", "reset"})


def _button_names(payload: str) -> list[str]:
    return [_unhex(b) for b in filter(None, _caps_parts(payload)[1].split(","))]


def console_controls(payload: str) -> tuple[str, ...]:
    """The console's own controls among the buttons a CAPS reply lists; they are not offered."""
    return tuple(n for n in _button_names(payload) if n.strip().casefold() in CONSOLE_CONTROLS)


def parse_caps(payload: str, supported: frozenset[Capability] = frozenset()) -> Capabilities:
    """Parse a CAPS reply: ``hex(domain):size,...;hex(button),...[;hex(unreadable domain),...]``.

    The third part (domains EmuHawk lists but can't read) is optional; see
    ``unreadable_domains``. Those domains are not offered.
    """
    unreadable = unreadable_domains(payload)
    domain_part = _caps_parts(payload)[0]
    regions = []
    for item in filter(None, domain_part.split(",")):
        name_hex, _, size_text = item.partition(":")
        if not size_text.isdigit():
            raise AdapterError(f"protocol error: bad domain entry {item[:60]!r}")
        writable = Capability.WRITE_MEMORY in supported and "rom" not in _unhex(name_hex).lower()
        try:
            regions.append(MemoryRegion(_unhex(name_hex), int(size_text), writable))
        except InvalidValueError as exc:
            raise AdapterError(f"EmuHawk reported an invalid memory domain: {exc}") from None
    if any(region.name in unreadable for region in regions):
        raise AdapterError("protocol error: a domain was reported both readable and unreadable")
    try:
        left_out = set(console_controls(payload))
        buttons = tuple(Button(n) for n in _button_names(payload) if n not in left_out)
        return Capabilities(supported, tuple(regions), buttons)
    except InvalidValueError as exc:
        raise AdapterError(f"EmuHawk reported invalid capabilities: {exc}") from None


class BizHawkAdapter(EmulatorAdapter):
    """Talks to EmuHawk through goblin_bridge.lua over a loopback TCP connection."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        *,
        accept_timeout: float = 30.0,
        reply_timeout: float = 5.0,
    ) -> None:
        super().__init__()
        if not is_local_address(host):
            raise InvalidValueError(f"the emulator must be on this computer; {host!r} is not")
        if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
            raise InvalidValueError(f"port must be 0-65535, got {port!r}")
        for name, value in (("accept_timeout", accept_timeout), ("reply_timeout", reply_timeout)):
            if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
                raise InvalidValueError(f"{name} must be a positive number, got {value!r}")
        self._host = host
        self._port = port
        self._accept_timeout = float(accept_timeout)
        self._reply_timeout = float(reply_timeout)
        self._server: socket.socket | None = None
        self._bridge: socket.socket | None = None
        self._reader = FrameReader()
        self._next_id = 0
        self._sent_early = 0  # copies of this request sent within the usual wait (T-791)
        self._states: set[str] = set()
        # Domains EmuHawk listed on the last connect but couldn't read; they are not offered.
        self.unreadable: tuple[str, ...] = ()
        self.console_controls: tuple[str, ...] = ()  # e.g. Power, Reset: never pressed
        self._pending: socket.socket | None = None  # EmuHawk dialled in, not greeted yet
        self._lost: str | None = None  # why a link was last lost
        # Whole-domain reads fetch only the pieces whose hash changed (T-624b).
        self.use_hashes = True
        self._kept: dict[str, tuple[tuple[str, ...], bytes]] = {}  # domain: hashes, bytes
        self._unhashed: set[str] = set()  # domains EmuHawk couldn't hash: read in full
        # What came with the reply to the last request that changed the game (protocol 6).
        self._frame: int | None = None  # the frame the game is at, if such a reply said so
        self._reported: set[str] = set()  # domains the bridge reports the changes of
        self._fresh: set[str] = set()  # of those, the ones not read since that reply
        self._unread: dict[str, int] = {}  # advances since a domain was last read whole
        self._held: frozenset[Button] | None = frozenset()  # the buttons the bridge holds
        # How fast EmuHawk answers, logged now and then (T-623a).
        self.stats = RequestStats(LOG.info)

    # Capabilities implemented so far; each BizHawk task adds its own.
    SUPPORTED: frozenset[Capability] = frozenset(
        {
            Capability.READ_MEMORY,
            Capability.SCREEN,
            Capability.INPUT,
            Capability.FRAME_ADVANCE,
            Capability.SPEED,
            Capability.SAVE_STATES,
            Capability.WRITE_MEMORY,
            Capability.POWER_ON,
            Capability.STATE_FILES,
        }
    )
    write_chunk = WRITE_CHUNK
    # Extra reply time per advanced frame, on top of the normal reply timeout.
    seconds_per_frame = 0.05
    # Seconds without a reply (on top of any for its frames) after which a request is sent
    # again (T-791). EmuHawk loses about one in 30,000, and answers it at once when asked
    # again; one that was only slow is still done once. The usual wait stays as long as it is.
    ask_sooner = 1.0
    read_chunk = READ_CHUNK

    # --- listening ------------------------------------------------------------------------

    @property
    def port(self) -> int:
        return self._port

    def start_listening(self) -> int:
        """Open the loopback listening socket (if not open) and return its port."""
        if self._server is None:
            family = socket.AF_INET6 if ":" in self._host else socket.AF_INET
            host = "127.0.0.1" if self._host.lower() == "localhost" else self._host
            server = socket.socket(family, socket.SOCK_STREAM)
            try:
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                server.bind((host, self._port))
                server.listen(1)
            except OSError:
                server.close()
                raise
            self._server = server
            self._port = server.getsockname()[1]
        return self._port

    @property
    def dialled_in(self) -> bool:
        """EmuHawk has dialled in, but its script hasn't greeted yet (no game is open)."""
        return self._pending is not None

    def poll_bridge(self) -> bool:
        """True if EmuHawk has dialled in and ``connect`` will not wait. Never blocks.

        EmuHawk dials in as soon as it starts; its script greets only once a game is open.
        The connection is taken when it arrives, and this is true once something has come
        over it: the greeting, or the news that EmuHawk went away (``connect`` then says so).
        """
        server = self._server
        if server is None:
            return False
        if self._pending is None:
            readable, _, _ = select.select([server], [], [], 0)
            if not readable:
                return False
            server.settimeout(0)
            try:
                self._pending, _address = server.accept()
            except OSError:
                return False  # it went away again before it could be taken
        readable, _, _ = select.select([self._pending], [], [], 0)
        return bool(readable)

    def close(self) -> None:
        """Stop listening (and drop any link) without the goodbye a disconnect sends."""
        if self.is_connected:
            self.disconnect()
        self._close_sockets()

    def _close_sockets(self) -> None:
        for sock in (self._bridge, self._pending, self._server):
            if sock is not None:
                sock.close()
        self._bridge = None
        self._pending = None
        self._server = None
        self._reader = FrameReader()
        self._forget_link()

    def _forget_link(self) -> None:
        """What was known belongs to the connection it came over."""
        self._states = set()
        self._kept = {}
        self._unhashed = set()
        self._frame = None
        self._reported = set()
        self._fresh = set()
        self._unread = {}
        self._held = frozenset()  # a bridge that has just started holds nothing

    # --- messaging ------------------------------------------------------------------------

    def _lose_bridge(self, reason: str) -> AdapterError:
        """The link to EmuHawk is unusable: close it so every later call fails fast."""
        if self._bridge is not None:
            LOG.warning("Lost the link to EmuHawk: %s", reason)
            self._bridge.close()
            self._bridge = None
            self._lost = reason  # what every later failure says
        self._reader = FrameReader()
        self._forget_link()
        return AdapterError(reason)

    @property
    def link_lost(self) -> bool:
        return self.is_connected and self._bridge is None

    def _no_bridge(self) -> AdapterError:
        if self._lost is None:
            return AdapterError("no bridge connected (the link to EmuHawk was lost)")
        return AdapterError(f"the link to EmuHawk was lost: {self._lost}")

    def _send(self, bridge: socket.socket, data: bytes) -> None:
        try:
            bridge.sendall(data)
        except ConnectionError:  # reset: the other end has gone
            raise self._lose_bridge("EmuHawk closed the connection") from None
        except OSError as exc:
            raise self._lose_bridge(f"the link to EmuHawk failed: {exc}") from None

    def _listen(self, bridge: socket.socket, again: tuple[str, bytes] | None) -> bytes:
        """What EmuHawk sends within the usual wait (else ``TimeoutError``). ``again`` is sent
        again well before that wait is over: after ``ask_sooner``, twice as long, and so on."""
        usual = bridge.gettimeout() or 0.0
        ask_at = self.ask_sooner + max(0.0, usual - self._reply_timeout)
        if again is None or not 0 < ask_at < usual:
            return bridge.recv(65536)
        began = time.monotonic()
        waited, asked = 0.0, 1
        try:
            while True:
                bridge.settimeout(min(ask_at, usual) - waited)
                try:
                    chunk = bridge.recv(65536)
                    break
                except TimeoutError:
                    if ask_at >= usual:
                        raise
                self._send(bridge, again[1])
                asked += 1
                self._sent_early += 1
                waited, ask_at = ask_at, ask_at * 2
        finally:
            with contextlib.suppress(OSError):  # the link may have been lost and closed
                bridge.settimeout(usual)
        if asked > 1 and chunk:
            took = time.monotonic() - began
            LOG.info("EmuHawk answered %s after %.1f s, asked %d times", again[0], took, asked)
        return chunk

    def _fill(self, again: tuple[str, bytes] | None = None) -> None:
        """Read more from EmuHawk. ``again``: the command being waited on and its request as
        sent; when a wait runs out it is sent again (the bridge answers a request once)."""
        bridge = self._bridge
        if bridge is None:
            raise self._no_bridge()
        began = time.monotonic()
        waiting = False
        waited = 0.0  # the waits that have run out, added up (a clock can read a little less)
        ask_at, gap = 0.0, 0.0  # the request is sent again once ``waited`` reaches ``ask_at``
        asked = self._sent_early = 0
        while True:
            try:
                chunk = self._listen(bridge, None if waiting else again)
                break
            except TimeoutError:
                # Nothing within the usual wait, the connection still open. EmuHawk may have
                # lost a byte of the request on the way in (its bridge then drops the request
                # and waits for it again), or it may be held up (its script can't run while a
                # menu is open or its window is being moved). So ask again, and with patience
                # go on waiting; a closed connection still ends it.
                usual = bridge.gettimeout() or 0.0
                waited += usual
                # One more usual wait at least, so that a request sent again can be answered.
                if waited >= usual + max(self.patience, usual if again else 0.0):
                    quiet = time.monotonic() - began
                    how = f"nothing for {quiet:.1f} s" if self.patience else "timed out"
                    raise self._lose_bridge(f"EmuHawk stopped answering ({how})") from None
                if again is not None and waited >= ask_at:
                    gap = gap * 2 or usual
                    ask_at = waited + gap  # then when it has waited twice as long, and so on
                    asked += 1
                    self._send(bridge, again[1])
                    if waiting:
                        LOG.info(
                            "EmuHawk still has not answered %s after %.3g s; sent it again",
                            again[0],
                            waited,
                        )
                if not waiting:
                    waiting = True
                    LOG.warning(
                        "EmuHawk has not answered for %.3g s; waiting up to %.3g s more (a menu "
                        "left open in EmuHawk, or its window being moved, holds the game up "
                        "until it is let go)%s",
                        usual,
                        max(self.patience, usual if again else 0.0),
                        f". The request ({again[0]}) has been sent again, in case it was lost "
                        "on the way"
                        if again
                        else "",
                    )
            except ConnectionError:  # reset: the other end has gone
                raise self._lose_bridge("EmuHawk closed the connection") from None
            except OSError as exc:
                raise self._lose_bridge(f"the link to EmuHawk failed: {exc}") from None
        if not chunk:
            raise self._lose_bridge("EmuHawk closed the connection")
        if waiting:
            LOG.info(
                "EmuHawk answered again after %.1f s%s",
                time.monotonic() - began,
                f" (asked {self._sent_early + asked + 1} times)" if asked else "",
            )
        self._reader.feed(chunk)

    def _receive_line(self, again: tuple[str, bytes] | None = None) -> str:
        while True:
            message = self._reader.next_message()
            if message is not None:
                return message
            self._fill(again)

    def _receive_binary(self) -> bytes:
        while True:
            payload = self._reader.next_binary()
            if payload is not None:
                return payload
            self._fill()

    def _receive_picture(self) -> bytes:
        began = time.monotonic()
        payload = self._receive_binary()
        self.stats.picture(time.monotonic() - began, len(payload))
        return payload

    def advance_timeout(self, count: int) -> float:
        return self._reply_timeout + count * self.seconds_per_frame

    def _request(self, command: str, *args: str, timeout: float | None = None) -> str:
        bridge = self._bridge
        if bridge is None:
            raise self._no_bridge()
        began = time.monotonic()
        received = 0
        ok = False
        try:
            payload = self._exchange(bridge, command, args, timeout)
            received = len(payload)
            ok = True
            return payload
        finally:
            frames = int(args[0]) if ok and command == "ADVANCE" else 0
            self.stats.record(command, time.monotonic() - began, received, ok=ok, frames=frames)

    def _exchange(
        self, bridge: socket.socket, command: str, args: tuple[str, ...], timeout: float | None
    ) -> str:
        bridge.settimeout(self._reply_timeout if timeout is None else timeout)
        self._next_id += 1
        request_id = self._next_id
        request = frame_command(" ".join((str(request_id), command, *args)))
        self._send(bridge, request)
        while True:
            line = self._receive_line((command, request))
            match = _REPLY.fullmatch(line)
            if match is None:
                raise self._lose_bridge(f"protocol error: unexpected reply {line[:80]!r}")
            if int(match.group(1)) > request_id:
                raise self._lose_bridge(
                    f"protocol error: reply to request {match.group(1)}, expected {request_id}"
                )
            if int(match.group(1)) == request_id:
                break
            # An earlier request's reply once more: it was sent again while EmuHawk was held
            # up, and the bridge answered each copy. That request has had its answer.
        payload = match.group(3) or ""
        if match.group(2) == "ERR":
            try:
                reason = bytes.fromhex(payload).decode("utf-8", "replace")
            except ValueError:
                reason = payload
            raise AdapterError(f"EmuHawk reported an error in {command}: {reason}")
        return payload

    # --- backend --------------------------------------------------------------------------

    def _do_connect(self) -> Capabilities:
        self.start_listening()
        server = self._server
        assert server is not None
        server.settimeout(self._accept_timeout)
        try:
            if self._pending is not None:  # taken by poll_bridge
                bridge, self._pending = self._pending, None
            else:
                bridge, _address = server.accept()
        except TimeoutError:
            # Keep listening: EmuHawk may still dial in, and the port must not change.
            raise AdapterError(
                "EmuHawk did not connect. Start EmuHawk with "
                f"--socket_ip={self._host} --socket_port={self._port} "
                "and load goblin_bridge.lua in its Lua Console."
            ) from None
        # EmuHawk dials in as soon as it starts; the script greets only once it runs, which
        # may be after the person has loaded a game. So the greeting gets the long wait.
        bridge.settimeout(self._accept_timeout)
        self._bridge = bridge
        try:
            try:
                greeting = self._receive_line()
            except AdapterError as exc:
                raise AdapterError(
                    f"EmuHawk connected, but goblin_bridge.lua didn't start ({exc}). Load a "
                    "game in EmuHawk and the script in its Lua Console."
                ) from None
            if greeting != GREETING:
                raise AdapterError(
                    f"unexpected greeting {greeting[:60]!r}; expected {GREETING!r} "
                    "(is goblin_bridge.lua the version that came with this app?)"
                )
            reply = self._request("CAPS")
            caps = parse_caps(reply, self.SUPPORTED)
            self.unreadable = unreadable_domains(reply)
            self.console_controls = console_controls(reply)
            LOG.info(
                "Connected to EmuHawk: domains %s; %d buttons (%s)%s%s",
                ", ".join(
                    f"{r.name} {r.size} bytes{'' if r.writable else ' read-only'}"
                    for r in caps.regions
                ),
                len(caps.buttons),
                ", ".join(b.name for b in caps.buttons),
                f"; listed but unreadable: {', '.join(self.unreadable)}" if self.unreadable else "",
                f"; console controls left alone: {', '.join(self.console_controls)}"
                if self.console_controls
                else "",
            )
            return caps
        except Exception:
            self._close_sockets()
            raise

    def _do_disconnect(self) -> None:
        self.stats.flush()
        try:
            if self._bridge is not None:
                self._bridge.sendall(frame_command(f"{self._next_id + 1} BYE"))
        except OSError:
            pass  # the bridge is already gone
        finally:
            self._close_sockets()

    def _do_game_id(self) -> GameId:
        parts = self._request("GAME").split(" ")
        if len(parts) != 2:
            raise AdapterError(f"protocol error: bad GAME reply {parts!r}")
        system, digest = parts
        algorithm = _ALGORITHM_BY_LENGTH.get(len(digest))
        if algorithm is None:
            raise AdapterError(f"EmuHawk reported a game hash of unknown kind: {digest!r}")
        return GameId(system, algorithm, digest)

    def _do_current_frame(self) -> Frame:
        if self._frame is not None:  # said by the reply to what last changed the game
            return Frame(self._frame)
        reply = self._request("FRAME")
        if not reply.isdigit():
            raise AdapterError(f"protocol error: bad FRAME reply {reply!r}")
        return Frame(int(reply))

    # Operations below arrive in T-112 to T-117; until then the adapter does not report the
    # matching capability, so the base class refuses them before they get here.

    def _not_yet(self, what: str) -> AdapterError:
        return AdapterError(f"{what} is not available in this version of the BizHawk adapter")

    def _do_advance_frames(self, count: int) -> None:
        self._changing("ADVANCE", str(count), timeout=self.advance_timeout(count))

    def _changing(self, command: str, *args: str, timeout: float | None = None) -> None:
        """A request that changes the game. Its reply says the frame the game is at and, for
        the domains the bridge reports, every piece that is different now: the next whole
        read of each is answered from that, with no request of its own (protocol 6)."""
        self._frame = None  # nothing is known until the reply is in
        self._fresh = set()
        stale = sorted(r for r in self._reported if self._unread.get(r, 0) >= FORGET_AFTER)
        if stale:  # reported frame after frame and never read: the bridge can stop
            self._reported.difference_update(stale)
            self._request("FORGET", ",".join(r.encode("utf-8").hex() for r in stale))
        reply = self._request(command, *args, timeout=timeout)
        if command == "ADVANCE":  # play; a write in pieces or a load is not time going by
            for region in self._reported:
                self._unread[region] = self._unread.get(region, 0) + 1
        try:
            self._take_changes(reply)
        except ValueError:
            raise self._lose_bridge(f"protocol error: bad {command} reply {reply[:60]!r}") from None

    def _take_changes(self, reply: str) -> None:
        """Bring what is kept up to date from ``<frame> <domain>:<piece>:<hash>:<bytes> ...``.
        ValueError if the reply isn't that."""
        frame, *pieces = reply.split(" ")
        if not frame.isdigit():
            raise ValueError("no frame number")
        changed: dict[str, list[tuple[int, str, bytes]]] = {}
        for piece in pieces:
            name, _, rest = piece.partition(":")
            region = bytes.fromhex(name).decode("utf-8")
            if region not in self._reported:
                raise ValueError("a domain that isn't reported")
            if rest == "!":  # the bridge can't go through it any more: read the old way
                self._reported.discard(region)  # what is kept is as it last told it: still true
                continue
            number, digest, sent = rest.split(":")
            if not number.isdigit() or not digest:
                raise ValueError("a bad piece")
            changed.setdefault(region, []).append((int(number), digest, bytes.fromhex(sent)))
        fresh = set()
        for region in self._reported:
            kept = self._kept.get(region)
            if kept is None:  # a read of it failed part-way: the next read starts afresh
                continue
            if region in changed:
                hashes, data = list(kept[0]), bytearray(kept[1])
                for index, digest, part in changed[region]:
                    start = index * HASH_PIECE
                    if index >= len(hashes) or len(part) != min(HASH_PIECE, len(data) - start):
                        raise ValueError("a piece of the wrong size")
                    hashes[index] = digest
                    data[start : start + len(part)] = part
                self._kept[region] = (tuple(hashes), bytes(data))
            fresh.add(region)
        self._fresh = fresh
        self._frame = int(frame)

    def _do_set_speed(self, percent: int) -> None:
        self._request("SPEED", str(percent))

    @property
    def unhashed(self) -> frozenset[str]:
        """Domains EmuHawk couldn't hash on this connection; they are read in full."""
        return frozenset(self._unhashed)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        whole = address == 0 and length == self.capabilities.region(region).size
        if whole and length and self.use_hashes and region not in self._unhashed:
            if region in self._fresh:  # it came with the reply to what last changed the game
                self._fresh.discard(region)
                self._unread[region] = 0
                return self._kept[region][1]
            data = self._read_changed(region, length)
            if data is not None:
                return data
        return self._read_in_full(region, address, length)

    def _read_changed(self, region: str, length: int) -> bytes | None:
        """The whole domain, fetching only the pieces whose hash differs from the last read.

        None if EmuHawk can't hash this domain; it is then read in full from now on.
        """
        domain = region.encode("utf-8").hex()
        try:
            reply = self._request("HASH", domain, "0", str(length), str(HASH_PIECE))
        except AdapterError as exc:
            if self._bridge is None:
                raise
            self._unhashed.add(region)
            self._kept.pop(region, None)
            self._reported.discard(region)
            LOG.warning("EmuHawk can't hash %s (%s); it is read in full every time", region, exc)
            return None
        hashes = tuple(reply.split(","))
        count = -(-length // HASH_PIECE)
        if len(hashes) != count or not all(h.strip() for h in hashes):
            raise AdapterError(f"protocol error: bad HASH reply for {region}: {reply[:60]!r}")
        # Hashed whole, the bridge reports this domain's changes from now on (protocol 6).
        self._reported.add(region)
        self._unread[region] = 0
        kept = self._kept.pop(region, None)  # put back only once the read has worked
        if kept is None:  # a domain's size doesn't change while connected
            changed = list(range(count))
            data = bytearray(length)
        else:
            changed = [i for i in range(count) if hashes[i] != kept[0][i]]
            data = bytearray(kept[1])
        for first, last in _runs(changed):
            start, end = first * HASH_PIECE, min(length, (last + 1) * HASH_PIECE)
            data[start:end] = self._read_in_full(region, start, end - start)
        result = bytes(data)
        self._kept[region] = (hashes, result)
        return result

    def _read_in_full(self, region: str, address: int, length: int) -> bytes:
        domain = region.encode("utf-8").hex()
        parts = []
        for offset in range(0, length, self.read_chunk):
            size = min(self.read_chunk, length - offset)
            try:
                reply = self._request("READ", domain, str(address + offset), str(size))
            except AdapterError as exc:
                if self._bridge is None:
                    raise  # the link is gone; nothing more to say about this read
                raise AdapterError(
                    f"reading {region} at 0x{address + offset:X} ({size} bytes): {exc}"
                ) from None
            try:
                chunk = bytes.fromhex(reply)
            except ValueError:
                raise AdapterError(
                    f"protocol error: READ reply is not hex: {reply[:40]!r}"
                ) from None
            if len(chunk) != size:
                raise AdapterError(f"EmuHawk returned {len(chunk)} bytes for a {size}-byte read")
            parts.append(chunk)
        return b"".join(parts)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        domain = region.encode("utf-8").hex()
        for offset in range(0, len(data), self.write_chunk):
            chunk = data[offset : offset + self.write_chunk]
            self._changing("WRITE", domain, str(address + offset), chunk.hex())

    def _do_screen(self) -> ScreenImage:
        kind = self._request("SCREEN")
        if kind != "PNG":
            raise AdapterError(f"protocol error: unexpected screenshot kind {kind!r}")
        width, height, pixels = decode_png(self._receive_picture())
        return ScreenImage(width, height, pixels)

    def _do_play_step(self, pressed: frozenset[Button], frames: int) -> ScreenImage:
        """One request (protocol 8, T-760): ``PRACTICE <buttons or -> <frames>``, answered
        ``PNG <frame and what changed>`` and then the picture."""
        names = sorted(b.name.encode("utf-8").hex() for b in pressed)
        self._held = None  # not known until the bridge has answered
        self._frame = None
        self._fresh = set()
        reply = self._request(
            "PRACTICE", ",".join(names) or "-", str(frames), timeout=self.advance_timeout(frames)
        )
        kind, _, changes = reply.partition(" ")
        if kind != "PNG":
            raise self._lose_bridge(f"protocol error: bad PRACTICE reply {reply[:60]!r}")
        for region in self._reported:
            self._unread[region] = self._unread.get(region, 0) + 1
        try:
            self._take_changes(changes)
        except ValueError:
            raise self._lose_bridge(f"protocol error: bad PRACTICE reply {reply[:60]!r}") from None
        width, height, pixels = decode_png(self._receive_picture())
        self._held = pressed
        return ScreenImage(width, height, pixels)

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        names = sorted(b.name.encode("utf-8").hex() for b in pressed)
        args = (",".join(names),) if names else ()
        if pressed == self._held:  # the bridge holds them already
            return
        self._held = None  # not known until the bridge has answered
        self._request("BUTTONS", *args)
        self._held = pressed

    def _do_save_state(self) -> StateHandle:
        reply = self._request("SAVE")
        try:
            state_id = bytes.fromhex(reply).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            raise AdapterError(f"protocol error: bad SAVE reply {reply[:40]!r}") from None
        if not state_id.strip():
            raise AdapterError("protocol error: empty save state id")
        self._states.add(state_id)
        return StateHandle(state_id)

    def _do_load_state(self, handle: StateHandle) -> None:
        if self._bridge is None:
            raise self._no_bridge()  # its states went with the link: say that, not "no state"
        if handle.id not in self._states:
            raise InvalidValueError(f"no save state {handle.id!r} in this EmuHawk session")
        self._changing("LOAD", handle.id.encode("utf-8").hex())

    def _do_save_state_file(self, path: Path) -> None:
        if not path.parent.is_dir():
            raise AdapterError(f"no folder for the state file: {path.parent}")
        self._request("SAVEFILE", str(path).encode("utf-8").hex())
        if not path.is_file():  # EmuHawk says nothing when it can't write: look, don't read
            raise AdapterError(f"EmuHawk did not write the state file: {path}")

    def _do_load_state_file(self, path: Path) -> None:
        if not path.is_file():
            raise AdapterError(f"no such state file: {path}")
        self._changing("LOADFILE", str(path).encode("utf-8").hex())

    def _do_release_state(self, handle: StateHandle) -> None:
        if self._bridge is None:
            raise self._no_bridge()
        if handle.id not in self._states:
            raise InvalidValueError(f"no save state {handle.id!r} in this EmuHawk session")
        try:
            self._request("DROP", handle.id.encode("utf-8").hex())
        finally:
            self._states.discard(handle.id)

    def _do_power_on(self) -> None:
        self._changing("POWERON")

    def _do_take_over(self) -> None:
        """EmuHawk is paused where the user left the game (protocol 7, T-751a). The user played
        frames the lab did not ask for, so the reply tells the frame and every piece that
        differs from what the lab was last told, as after a power-on."""
        self._changing("PAUSE")
