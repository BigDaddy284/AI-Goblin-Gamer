# BizHawk bridge: route and message format (spike T-110)

How the lab talks to BizHawk / EmuHawk on Windows. This covers emulator mechanics only. Nothing in it is about any game (CLAUDE.md §3).

**Status:** design from BizHawk's published Lua API and community bridges. Items marked **[verify]** must be confirmed against a real EmuHawk in the task named, and this file updated with the result.

## 1. Route

```
 AI Goblin Gamer (Python)                       EmuHawk (Windows)
 ┌───────────────────────────┐   TCP 127.0.0.1   ┌──────────────────────────┐
 │ BizHawkAdapter            │ <───────────────  │ goblin_bridge.lua        │
 │  - listens on loopback    │   one connection  │  - dials the lab         │
 │  - sends one command,     │                   │  - runs each command,    │
 │    waits for its reply    │                   │    replies, never acts   │
 └───────────────────────────┘                   │    on its own            │
                                                 └──────────────────────────┘
```

- **Who listens.** EmuHawk's built-in Lua socket (`comm.socketServer*`) is an *outbound client*. So the lab opens the TCP server, bound to `127.0.0.1` only, and EmuHawk dials in. The user starts EmuHawk with `--socket_ip=127.0.0.1 --socket_port=<port>` (or sets the same under Config → Customize → External Tools) and loads `goblin_bridge.lua` in the Lua Console. **[verify T-111]** that both ways of setting the address work on the user's BizHawk version.
- **Offline guard.** Only loopback is used, so the T-007 guard allows it. The adapter refuses any configured address that isn't loopback, even before the guard would.
- **Why not LuaSocket inside BizHawk.** It needs extra native DLLs dropped into BizHawk, and DESIGN.md §8 rules out running unrestricted third-party scripts. The built-in socket needs nothing installed.
- **Lockstep.** The bridge only moves the game when it's told to. It pauses the emulator (`client.pause()`) on start. While it waits for a command it calls `emu.yield()`, so the emulator window stays responsive without advancing. `ADVANCE n` unpauses (`client.unpause()`), lets exactly n frames run with the held buttons set before each (`joypad.set`, then `emu.frameadvance()`), and pauses again straight after the last one, also when a frame fails. This gives exact frame control for experiments, and it's what makes replays reproducible. **[settled T-622a]** EmuHawk runs frames only while unpaused, and wakes a script waiting in `emu.frameadvance()` right after each frame (BizHawk 2.11.1: `LuaConsole.UpdateAfter` resumes the scripts after a frame). So `emu.frameadvance()` while paused waits for ever, which is what the user's NES run showed (test-build-3: the first frame advance timed out). Pausing from the post-frame wake-up, before control goes back to EmuHawk, stops it before the next frame. The mock EmuHawk in the tests behaves the same way: a frame advance while paused fails, and frames run freely while the script yields unpaused.
- **One command in flight.** The lab sends a command and waits for its reply, which keeps both sides simple and ordered. A reply that doesn't arrive within the timeout counts as a lost connection (`AdapterError`), and that's handled in T-118.

## 2. Framing

BizHawk requires every message it *receives* to be prefixed with its length in decimal and a space: `"{len} {msg}"`, where len is the length of `msg` in bytes. The lab sends every command that way.

Messages *from* BizHawk can arrive with or without that prefix, depending on the version. **[verify T-111]** which form the user's version uses. The lab's reader accepts both: if the bytes before the first space are all digits and the length matches, it strips the prefix. Separately, every bridge message ends with `\n`, so a message is complete either way.

**The check (protocol 5, T-631).** Every command the lab sends ends with ` #<n>`, where n is the number of bytes of the message before that: `7 FRAME #7`, framed for BizHawk as `10 7 FRAME #7`. The bridge acts only on a message whose check is right, whose id is a number and that names a command; to anything else it says nothing at all. It must not answer a damaged message with an error, because the lab would take that for the answer to its request.

Why: EmuHawk can lose a byte on the way in. Its `SocketServer.ReceiveString` (the same in 2.9.1 and 2.11.1) reads the length digit by digit up to a space, then exactly that many bytes, and returns `""` on any failure, giving up whatever it had read. The bridge polls it with a 10 ms receive timeout so EmuHawk's window stays alive, and on Windows a receive that times out as data arrives can lose data. On the user's run of 0.1.0rc5, after about three million requests, the first digit of one length was lost: of `39 <id> BUTTONS <two buttons>` EmuHawk handed the script the first 9 bytes, the script answered "unknown command B", every later message was read from the wrong place, and EmuHawk sat paused until the lab gave up. One lost byte always ends in one of two ways: a message cut short (the length read was too small), which fails the check, or a wait for bytes that never come (the length read was too large, or a byte of the body was lost), which runs out after the receive timeout and gives everything up. Either way, a moment after the lab stops sending, EmuHawk is waiting for the start of a message again.

**Asking again.** So when the usual wait for a reply runs out, the lab sends the same request again, with the same id, and again each time its wait so far has doubled (at 1, 2, 4, 8 … times the usual wait), until its patience runs out; with no patience it asks again once and waits the usual time once more. The bridge keeps the id and the reply line of the last request it answered: the same id again gets the same reply line again and is not carried out again (a screenshot is not sent twice). A request is therefore carried out exactly once whether its first copy was lost or EmuHawk was only held up. The lab passes over replies to requests it has already had answered; a reply to an id it hasn't sent yet is a protocol error. Copies of a request are all sent before the next request, so the bridge never sees an older id after a newer one and only needs to remember the last.

All text is ASCII. Names that may contain spaces or other characters (memory domains, buttons) are sent as hex of their UTF-8 bytes. Byte data is lowercase hex.

## 3. Messages

The lab sends commands: `<id> <COMMAND> [args...] #<n>` (the check, above), where `id` is a counter. The bridge replies `<id> OK [payload]` or `<id> ERR <hex(message)>`. A reply with a different id is a protocol error.

| Command | Args | OK payload | Lua used |
|---|---|---|---|
| (bridge, on connect) | – | `HELLO goblin-bridge <protocol>` (protocol `5` since T-631, `4` since T-624b, `3` since T-623d, `2` since T-622a; the lab refuses any other) | `comm.socketServerSend` |
| `CAPS` | – | domains `hex(name):size` comma list; `;`; buttons `hex(name)` comma list; optionally `;` and the domains EmuHawk lists but can't read, `hex(name)` comma list (a domain is offered only if its first and last bytes can be read; some cores list domains that throw when read) | `memory.getmemorydomainlist`, `memory.getmemorydomainsize`, `memory.read_bytes_as_array`, `joypad.get` |
| `GAME` | – | `<system> <hash>` | `emu.getsystemid`, `gameinfo.getromhash` |
| `FRAME` | – | frame number | `emu.framecount` |
| `ADVANCE` | `n` | new frame number (EmuHawk is paused again afterwards) | `joypad.set`, `client.unpause`, `emu.frameadvance`, `client.pause` |
| `BUTTONS` | `hex(name)` comma list (may be empty) | – | stored; applied each frame by `joypad.set` |
| `SPEED` | percent | – | `client.speedmode` |
| `READ` | `hex(domain) addr len` (len up to 65536 since protocol 3) | hex bytes | `memory.read_bytes_as_array`, at most 4096 bytes a call |
| `HASH` | `hex(domain) addr len piece` (protocol 4) | EmuHawk's hash of each `piece`-sized part, comma list | `memory.hash_region` |
| `WRITE` | `hex(domain) addr hexbytes` | – | `memory.write_bytes_as_array` |
| `SCREEN` | – | `<w> <h>` then a screenshot message | `comm.socketServerScreenShot` |
| `SAVE` | – | state id | `memorysavestate.savecorestate` |
| `LOAD` | id | – | `memorysavestate.loadcorestate` |
| `DROP` | id | – | `memorysavestate.removestate` (added in T-510a: frees a state the lab no longer needs) |
| `BYE` | – | – | bridge stops and unpauses |

Notes:

- **Reads** ask for up to 65536 bytes in one `READ` (protocol 3, T-623d); the script reads them from EmuHawk in pieces of at most 4096 bytes, because community bridges report that as a per-call limit, and replies with them joined. A piece that fails is named inside the request. Before T-623d every 4096 bytes was its own round trip, and an NES with tens of kilobytes watched cost dozens per recorded frame. Requests are still sent one at a time: whether `comm.socketServerResponse` keeps a second message that arrived with the first is not known. **[verify T-113]** the per-call limit, and that a reply of 128 KB of hex goes through `comm.socketServerSend` in one piece.
- **Only what changed is fetched** (T-624b). A whole-domain read first asks `HASH` for the hash of each 4096-byte piece (`memory.hash_region`, EmuHawk's own, SHA-256 in the versions looked at), reads only the pieces whose hash differs from the last whole read of that domain (neighbours in one `READ`), and puts the rest together from what it kept. On the first real NES run every recorded frame transferred all 466 KB as about 1 MB of hex (12 frames a second); a frame now costs one small `HASH` per domain and the pieces that moved. If `memory.hash_region` is missing, throws, or gives an empty hash for a domain, the adapter says so once in the log and reads that domain in full from then on. What it kept is forgotten when the connection ends, and `use_hashes = False` turns it off. A byte that reads differently every time makes its piece read every time. The BizHawk check compares both ways of reading at five moments. **[verify]** on the user's EmuHawk that `memory.hash_region(addr, count, domain)` exists and follows the memory (the check says).
- **Hash.** `GAME` returns whatever hash BizHawk reports. The adapter picks the algorithm from the digest length (8 hex: crc32, 32: md5, 40: sha1, 64: sha256) and refuses anything else rather than guessing.
- **Writable domains.** BizHawk's Lua API has no way to ask whether a domain can be written. The adapter treats a domain as writable unless its name contains `ROM` (case-insensitive). That's a rule about emulator domain naming, not about any game, and testing writability by writing would dirty the clean history. **[verify T-117]** on the user's cores. A write to a domain that turns out read-only fails, and it's already logged before the attempt (T-003).
- **Buttons.** `joypad.get()` is expected to return every button of the attached controllers with its state. The names are taken from its keys. **[verify T-112]** If it returns only pressed buttons, the fallback is `joypad.getimmediate()`.
- **Screen.** `comm.socketServerScreenShot()` sends the current frame as an image over the socket. **[verify T-114]** its format (expected PNG) and framing. The lab decodes PNG itself (zlib from the standard library, no new dependency) into the `ScreenImage` RGB format. Fallback if it isn't usable: `client.screenshot(path)` into a temporary folder the lab owns and deletes. That's a picture file, never a ROM or save file.
- **Save states** are in-memory core states (`memorysavestate`). Nothing is written to disk, which matches CLAUDE.md §5.
- **The lab hangs up.** The lab may close the connection at any moment (Disconnect, closing the window). EmuHawk should then just lose the connection: a send on the dead socket fails without a script error, and the bridge's next read sees the connection gone and ends the session as if it had received `BYE`. The mock EmuHawk models exactly that. **[verify T-119]** that a send after the lab hangs up doesn't stop the Lua script with an error on the user's BizHawk.
- **Starting EmuHawk** (test build): `2 - Start EmuHawk.bat` finds `EmuHawk.exe` (a remembered path, the usual folders, or the person drags it into the window) and starts it with `--socket_ip=127.0.0.1 --socket_port=47811 --lua=<goblin_bridge.lua>`, plus a game path if one was dropped onto the batch file (EmuHawk opens the game; the lab never does). Both spellings `--socket_ip=` and `--lua=` are accepted by BizHawk 2.9's parser and by the newer one. EmuHawk dials in as soon as it starts, but the script may only run once a game is open, so the bridge waits while `emu.getsystemid()` is `"NULL"` and the adapter waits for the greeting as long as it waits for the connection. **[verify T-119]** that `--lua=` loads and runs the script on the user's BizHawk, and that opening a game afterwards (BizHawk restarts running scripts when a game is loaded) still ends with one connected bridge.
- **BizHawk 2.11.1** (T-119b, from its source, before the first real run): the `comm.socketServer*` calls the bridge uses are unchanged. EmuHawk opens its socket connection once, while it starts (`SocketServer`'s constructor connects), so the lab must already be listening when EmuHawk starts; HOW_TO_TEST.txt says so. The first real run (N64 core) stopped with "EmuHawk stopped answering (timed out)" before any check ran: EmuHawk had connected at startup and the adapter of that build waited only 5 seconds for the script's greeting. The adapter now waits for the greeting as long as for the connection, and says so plainly if the script never starts. **[verify T-119]** on the next run.
- **Console controls** (T-624a). On some cores `joypad.get()` also lists the console's own `Power` and `Reset`. The adapter leaves any button with exactly one of those names (any case) out of the buttons it offers, keeps them in `console_controls` and names them in the connection log line; the lab can't press them. Power-on is `POWERON`.
- **Analog controls.** On some systems `joypad.get()` also returns analog controls with numbers as values (for example stick axes). Those are not on/off buttons, so the bridge reports only the entries whose value is a boolean; `joypad.set` in 2.11.1 ignores names that aren't buttons anyway. The bridge learns the buttons once a game is open, because with `--lua=` it can start before there is a controller. Analog input is not supported yet.
- **Dropping states** (T-510a): thinking ahead makes a save state for every imagined future, so the lab drops each one when it's done with it. `DROP` calls `memorysavestate.removestate`. **[verify T-119]** that memory use stays flat over a long thinking-ahead session and that other states still load after one is dropped.
- **Power-on** (needed for clean-start challenge runs) is `POWERON`, which calls `client.reboot_core()` and replies with `emu.framecount()` (added in T-501). **[verify T-119]** that it restarts the game as a power-on would, what the frame count is afterwards, that the Lua script keeps running across it, and that save states made before it can still be loaded.

## 4. Failure handling (T-118)

- EmuHawk closed or the script stopped: the socket closes, and the next command fails with `AdapterError`. The Game tab already turns that into "Lost connection" (T-009).
- No reply within the timeout (default 5 s, longer for `ADVANCE n` with a large n): the request is sent again (T-631, above) and the lab goes on waiting for as long as its patience allows (T-628b); then `AdapterError`, and disconnect.
- `ERR` replies become `AdapterError` carrying the bridge's message. A malformed reply, or a reply to an id not yet sent, becomes `AdapterError("protocol error")` and disconnects; a reply to an earlier id is passed over (T-631).
- A `READ` that fails says which domain, address and length it was reading (T-622a), and the connection stays up: a domain that fails part-way doesn't end the session.
- Only one EmuHawk may connect. A second connection attempt is closed straight away.

## 5. Testing without BizHawk

The bridge protocol is tested in CI against a **fake bridge**: a Python thread that speaks the protocol above, backed by the practice game. That way the real `BizHawkAdapter` code (framing, chunking, hex, timeouts, errors) runs under the T-006 adapter contract on every commit. The Lua script itself can only run inside EmuHawk, so it gets a written manual check on the user's PC (T-118). Every **[verify]** item above is part of that check.
