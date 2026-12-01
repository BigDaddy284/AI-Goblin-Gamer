# Task Tracker

Single source of progress for AI Goblin Gamer. Phases refer to DESIGN.md §9. Phases 1 and 2 are split into small tasks now; later phases are epics, split into tasks before work on them starts. Each task's full acceptance criteria and test plan are written here before it begins (CLAUDE.md §7).

## Status

- **Current task:** T-502 (In progress). Phases 2, 3 and 4 complete. T-119 is waiting on the user (BizHawk on their PC and a game they own, D-1); Phase 4 does not depend on it.
- **Last approved checkpoint:** `main` after T-501
- **Merge policy (user decision, 2026-12-01):** a task branch is merged to `main` without asking once every gate passes (100% tests, lint, format, mypy strict, CI green on Windows and Linux).
- **Open blockers:** none
- **Decisions waiting on the user:** D-1 first real test game (the user picks one they own; needed for T-119).

## Summary

| ID | Title | Phase | Status | Tests (pass/total) | Commit |
|---|---|---|---|---|---|
| T-000 | Governing documents: DESIGN, CLAUDE, TASK_TRACKER, TESTING_STRATEGY, ARCHITECTURE | 0 | Done | n/a (docs only; manual review passed) | 9748467 |
| T-001 | Python project scaffold, tooling and CI (Windows + Linux) | 1 | Done (merged) | 10/10 + gates; CI 4/4 | 83015c0 |
| T-002 | Core types and errors (Button, Frame, MemoryRegion, GameId, Capabilities) | 1 | Done (merged) | 118/118 new, 128/128 total + gates; CI 4/4 | 4c95cc4 |
| T-003 | Emulator adapter interface with capability checks, including memory write and a write log | 1 | Done (merged) | 96/96 new, 224/224 total + gates; CI 4/4 | c305565 |
| T-004 | Practice game: small deterministic game with lives, health, score, levels and an ending, values hidden from lab code | 1 | Done (merged) | 37/37 new, 261/261 total + gates; CI 4/4 | 10734ce |
| T-005 | Practice-game adapter implementing the full interface, with fault injection | 1 | Done (merged) | 31/31 new, 292/292 total + gates; CI 4/4 | ecde84d |
| T-006 | Adapter contract test suite, reused by every real adapter | 1 | Done (merged) | 34/34 new, 326/326 total + gates; CI 4/4 (run 46695129747) | b650995 |
| T-007 | Offline guard: the lab connects only to the local emulator, proven by a test | 1 | Done (merged) | 31/31 new, 357/357 total + gates; CI 4/4 (run 46695855785) | dcef7ae |
| T-008 | Main window shell: Game, Map, Cheats, Challenges, Notebook placeholders | 1 | Done (merged) | 11/11 new, 368/368 total + gates; CI 4/4 (run 46696650485) | b7e7eda |
| T-009 | Live game screen and connect / disconnect in the window | 1 | Done (merged) | 11/11 new, 379/379 total + gates; CI 4/4 (run 46697464786) | 0353d93 |
| T-110 | Spike: BizHawk Lua bridge route and message format | 1 | Done (merged) | n/a (docs only; manual review passed) | see git log |
| T-111 | BizHawk adapter: connect, handshake, game id and frame count | 1 | Done (merged) | 65/65 new, 444/444 total + gates; CI 4/4 (run 46699015678) | 0eb9818 |
| T-112 | BizHawk adapter: capabilities (memory domains, buttons) | 1 | Done (merged) | 22/22 new, 466/466 total + gates; CI 4/4 (run 46699750072) | b970029 |
| T-113 | BizHawk adapter: memory reads | 1 | Done (merged) | 11/11 new, 477/477 total + gates; CI 4/4 (run 46700442107) | cfa4d47 |
| T-114 | BizHawk adapter: screen capture | 1 | Done (merged) | 55/55 new, 532/532 total + gates; CI 4/4 (run 46701401963) | 5444403 |
| T-115 | BizHawk adapter: button input | 1 | Done (merged) | 7/7 new, 539/539 total + gates; CI 4/4 (run 46702146541) | 6f23421 |
| T-116 | BizHawk adapter: frame advance, speed, save states | 1 | Done (merged) | 16/16 new, 555/555 total + gates; CI 4/4 (run 46702947753) | 1cc0a5d |
| T-117 | BizHawk adapter: memory writes | 1 | Done (merged) | 8/8 new, 563/563 total + gates; CI 4/4 (run 46704271586) | 163ba3c |
| T-118 | BizHawk adapter: disconnect handling, window hookup, bridge script tested under a mock EmuHawk | 1 | Done (merged) | 32/32 new, 595/595 total + gates; CI 4/4 (run 46706365193) | 1e9d364 |
| T-119 | BizHawk real-emulator check on the user's PC (manual; all [verify] items) | 1 | – | manual | – |
| T-201 | Per-frame recording of memory, screen and inputs | 2 | Done (merged) | 18/18 new, 613/613 total + gates; CI 4/4 (run 46707251160) | ba7198f |
| T-202 | Memory change detection | 2 | Done (merged) | 18/18 new, 631/631 total + gates; CI 4/4 (run 46709487600) | c74b7ee |
| T-203 | Screen change detection | 2 | Done (merged) | 11/11 new, 642/642 total + gates; CI 4/4 (run 46710580416) | a2c0494 |
| T-204 | Save-state experiment harness (repeatable trials) | 2 | Done (merged) | 15/15 new, 657/657 total + gates; CI 4/4 (run 46711539031) | 89c8938 |
| T-205 | Clean-history tracking: the session and every save state record whether anything was ever written | 2 | Done (merged) | 17/17 new (11 unit, 6 contract runs), 674/674 total + gates; CI 4/4 (run 46712192006) | 364dba5 |
| T-300 | Layer import check and write chokepoint check (promised in ARCHITECTURE.md §1, missing) | 3 | Done (merged) | 23/23 new, 697/697 total + gates; CI 4/4 (run 46712831068) | bc5ab98 |
| T-301 | Findings, confidence levels and evidence trails (a finding can't exist without evidence) | 3 | Done (merged) | 58/58 new, 755/755 total + gates; CI 4/4 (run 46713294912) | c06f37b |
| T-302 | The notebook: one per game, saved locally by game hash, export and import (imported findings marked) | 3 | Done (merged) | 56/56 new, 811/811 total + gates; CI 4/4 (run 46714055682) | 73d593b |
| T-303 | Candidate values: counters, bounded values and multi-byte numbers found in recordings | 3 | Done (merged) | 14/14 new, 825/825 total + gates; CI 4/4 (run 46716033303) | 4b23409 |
| T-304 | Controls: link each button to its effects by experiment from save states | 3 | Done (merged) | 19/19 new, 844/844 total + gates; CI 4/4 (run 46716735647) | 8f1440b |
| T-305 | Events: sudden changes in candidate values and on screen, found and repeated | 3 | Done (merged) | 16/16 new, 860/860 total + gates; CI 4/4 (run 46717368436) | 6c6d136 |
| T-306 | Relationships: which events follow which, and which happen when a value is at its limit, checked across recordings (checks that change a value come with cheats, E-4) | 3 | Done (merged) | 9/9 new, 869/869 total + gates; CI 4/4 (run 46718328531) | a5093c9 |
| T-307 | Mapping session: drives T-303 to T-306 on a connected game and fills the notebook | 3 | Done (merged) | 22/22 new, 891/891 total + gates; CI 4/4 (run 46719092561) | 91a9a7b |
| E-3 | Map and confidence: values, game setup, controls and special moves, measurements, events, relationships, evidence trails, the notebook | 3 | Epic | – | – |
| T-401 | Cheat model: hold a value, set once, lock a switch; made from a finding; untested until tested | 4 | Done (merged) | 36/36 new, 927/927 total + gates; CI 4/4 (run 46719916973) | 7aca492 |
| T-402 | Cheat engine: the only caller of memory writes; applies active cheats each frame; all off and verified off | 4 | Done (merged) | 27/27 new (6 hooks, 6 contract runs, 15 engine), 954/954 total + gates; CI 4/4 (run 46720770102) | 09d3bb2 |
| T-403 | Cheat proposals from the notebook's own findings | 4 | Done (merged) | 10/10 new, 964/964 total + gates; CI 4/4 (run 46721614162) | 831a5c7 |
| T-404 | Cheat testing: same moment with and without, from a save state | 4 | Done (merged) | 10/10 new, 974/974 total + gates; CI 4/4 (run 46722418670) | 58adcd9 |
| T-405 | Exploring with cheats; found-with-cheats rechecked without cheats | 4 | Done (merged) | 4/4 new, 978/978 total + gates; CI 4/4 (run 46723214317) | 59efff3 |
| T-406 | Checking relationships by setting values (from T-306) | 4 | Done (merged) | 11/11 new, 989/989 total + gates; CI 4/4 (run 46725011770) | ea92bc7 |
| T-407 | Finish signals, part 1: progress values and the end-of-level signal | 4 | Done (merged) | 13/13 new (+1 mapping check), 1002/1002 total + gates; CI 4/4 (run 46726261966) | 7f3cac2 |
| T-408 | Finish signals, part 2: the end-of-game signal (only by getting there) | 4 | Done (merged) | 9/9 new (+1 mapping check), 1011/1011 total + gates; CI 4/4 (run 46727349804) | d9d61b1 |
| T-409 | The scouting run (labelled, never counts) | 4 | Done (merged) | 8/8 new, 1019/1019 total + gates; CI 4/4 (run 46728648626) | c9bf51b |
| E-4 | Cheats: model, engine, proposals, testing, exploring with cheats, checking relationships by setting values (from T-306), the scouting run, finish signals | 4 | Done (split into T-401 to T-409) | – | – |
| E-5 | Challenges: model and rules, referee, lab tests and the AI's own rules, thinking ahead, replay proof, player AI | 5 | Split into T-501 to T-512 | – | – |
| T-501 | Power-on: a clean start from the game's own reset, for every adapter | 5 | Done (merged) | 13/13 new (incl. 6 contract runs), 1032/1032 total + gates; CI 4/4 (run 46729687122) | adaba44 |
| T-502 | Naming values: health, lives and continues, from the lab's own relationships | 5 | – | – | – |
| T-503 | Challenge model: finish conditions and rules, and which rules the lab can offer | 5 | – | – | – |
| T-504 | The referee: frame-by-frame checking and verdicts (passed / failed at a frame / can't be judged) | 5 | – | – | – |
| T-505 | Counted runs: cheats verified off, clean start, every input recorded, zero writes | 5 | – | – | – |
| T-506 | Replay proof: a pass stands only after the inputs replay to the same verdict | 5 | – | – | – |
| T-507 | Measurements and lab tests from save states | 5 | – | – | – |
| T-508 | Rules that need measurements or setup: only certain hits, a particular way (score), bonus stages played for real, game setup | 5 | – | – | – |
| T-509 | The AI's own rules of play, checked against what happens and fixed | 5 | – | – | – |
| T-510 | Thinking ahead with save states (never writes, never part of the run) | 5 | – | – | – |
| T-511 | The player AI: practising and attempting challenges | 5 | – | – | – |
| T-512 | First working demonstration on the practice game (DESIGN.md §10) | 5 | – | – | – |
| E-6 | Interface and polish: Map, Cheats, Challenges, Notebook views; show mode and video recording; packaging; real-game demo (DESIGN.md §10) | 6 | Epic | – | – |

## Task details

### T-000 – Governing documents
- **Objective:** The five governing documents exist and agree with each other.
- **Scope:** DESIGN.md, CLAUDE.md (as approved by the user), TASK_TRACKER.md, TESTING_STRATEGY.md, ARCHITECTURE.md, README.md, .gitignore. **Out of scope:** any code.
- **Acceptance criteria:** documents present and consistent; the golden rule (DESIGN.md §2, CLAUDE.md §3) appears unchanged in both; decisions needing the user are marked *Proposed*.
- **Test plan:** manual review against DESIGN.md and CLAUDE.md.
- **Result (2026-12-01):** all five documents plus README.md and .gitignore present. Golden rule text unchanged in DESIGN.md §2 and CLAUDE.md §3. DESIGN.md §9 aligned with this tracker's phase order (memory writes and the write log in Phase 1, clean history in Phase 2), approved by the user. The only pending decision (BizHawk route, A-005) is marked *Proposed* in ARCHITECTURE.md. The reference video file is not committed (size; .gitignore excludes *.mp4); REFERENCE_VIDEO.md describes it.

### T-001 – Python project scaffold, tooling and CI
- **Objective:** an installable package with tests, lint and type checks running in CI on Windows and Linux.
- **Acceptance criteria:** `pip install -e .[dev]` works on Python 3.11+; pytest, ruff and mypy pass; CI is green on both systems; the package reports a valid version.
- **Scope:** `pyproject.toml` (package `ai_goblin_gamer`, src layout), a minimal CLI (`--version`, `--help`), pytest/ruff/mypy configuration, GitHub Actions CI. **Out of scope:** any lab feature, GUI dependencies (T-008).
- **Expected changes:** `pyproject.toml`, `src/ai_goblin_gamer/{__init__,__main__,cli,py.typed}`, `tests/unit/test_package.py`, `tests/unit/test_cli.py`, `.github/workflows/ci.yml`.
- **Test plan (written before the code):**
  1. `test_package_imports` – the package imports and exposes `__version__`.
  2. `test_version_is_pep440` – `__version__` is a valid PEP 440 release string.
  3. `test_version_matches_metadata` – `__version__` equals the installed distribution's version (catches drift between code and packaging).
  4. `test_cli_version_in_process` – `main(["--version"])` prints the version and returns 0.
  5. `test_cli_module_version_subprocess` – `python -m ai_goblin_gamer --version` exits 0 and prints the version (real entry point, real process).
  6. `test_cli_unknown_argument_fails` – `--bogus` exits non-zero (2) and names the bad argument on stderr; nothing on stdout.
  7. `test_cli_unknown_argument_subprocess` – the same through a real process.
  8. `test_cli_help` – `--help` exits 0 and describes the program.
  9. `test_cli_no_arguments` – no arguments prints the program name and version, a pointer to `--help`, and returns 0.
  10. `test_cli_rejects_positional` – an unexpected positional argument exits 2 with a message.
  11. Gates: `ruff check .`, `ruff format --check .`, `mypy` (strict) clean.
  12. CI matrix (ubuntu-latest, windows-latest × Python 3.11, 3.13) green.
- **Result (2026-12-01):** tests 1–10 pass locally (10/10, Python 3.13, Linux). Gate 11: ruff check, ruff format --check and mypy strict all clean. Gate 12: CI run 46687435846 on 83015c0 green on all four jobs (ubuntu and windows × 3.11 and 3.13). No exclusions.

### T-002 – Core types and errors
- **Objective:** shared, validated value types and the error hierarchy that every layer above uses.
- **Scope:** `ai_goblin_gamer.core`: `Button`, `Frame`, `MemoryRegion`, `GameId`, `Capability`, `Capabilities`, and errors. **Out of scope:** the adapter interface (T-003), anything emulator- or game-specific.
- **Acceptance criteria:**
  1. Every type is immutable, hashable, and rejects invalid values at construction with `InvalidValueError` (also a `ValueError`); no invalid instance can exist.
  2. Buttons are names the emulator reports (no fixed list of buttons, which would be emulator- or game-specific knowledge).
  3. `Frame` is a non-negative frame number with ordering, `advance(n)` and `frames_since(other)`.
  4. `MemoryRegion` knows its size and writability and checks address ranges (`contains`, `check_range`), including overflow at the end of the region.
  5. `GameId` identifies a game by system plus hash; the digest is normalised to lowercase hex; `key` is safe to use as a file name on Windows and Linux.
  6. `Capabilities` answers `supports`, raises `CapabilityError` with a plain-language explanation from `require`, looks up regions by name, lists what is missing, and rejects inconsistent reports (duplicate regions or buttons, writable regions without the write capability).
  7. Errors form one hierarchy under `GoblinError`.
- **Expected changes:** `src/ai_goblin_gamer/core/{__init__,types,errors}.py`, `tests/unit/core/test_types.py`, `tests/unit/core/test_errors.py`.
- **Test plan (written before the code):**
  - Errors: every error subclasses `GoblinError`; `InvalidValueError` is also a `ValueError`; `NotConnectedError` is an `AdapterError`; `CapabilityError` names the missing capability.
  - Button: valid names accepted and case preserved, including inner spaces (emulators report names such as "P1 Up"); empty, whitespace-only, leading or trailing whitespace, control characters, non-string and over-long names rejected; equality and hashing by name; `str()` gives the name.
  - Frame: 0 and large values accepted; negative, bool, float and string rejected; ordering; `advance` with 0, positive, negative-to-below-zero (rejected), non-int (rejected); `frames_since` both directions; immutability.
  - MemoryRegion: valid construction; empty/invalid name, size 0, negative size, bool size rejected; `contains` at 0, last byte, one past the end, negative; `check_range` for in-range, exactly to the end, one byte over, zero length, negative length, start past the end.
  - GameId: valid construction; digest upper/lower normalised and equal; non-hex, odd-length, too-short digests rejected; unknown or empty algorithm rejected; digest length must match the algorithm; system with path separators, spaces or reserved characters rejected; `key` contains only safe characters and round-trips uniqueness (different digests give different keys).
  - Capability / Capabilities: `supports` true and false; `require` passes or raises with an explanation naming the capability; `region()` hit and miss (miss raises `InvalidValueError`); `missing()` lists exactly the unsupported capabilities in a stable order; duplicate region names and duplicate buttons rejected; writable region without `WRITE_MEMORY` rejected; `READ_MEMORY` without any region rejected; `INPUT` without buttons rejected; wrong element types rejected; immutable and hashable.
  - Gates: ruff check, ruff format --check, mypy strict, full regression `pytest`, CI matrix.
- **Result (2026-12-01):** 118 new tests (parametrised cases counted individually) all pass; full suite 128/128 including T-001's 10 (no regressions). ruff, format check and mypy strict clean. CI run 46689295317 on 4c95cc4 green on all four jobs. No exclusions. One tooling change: pytest uses `--import-mode=importlib` so test modules in different folders can share a file name.

### T-003 – Emulator adapter interface, capability checks, memory write and write log
- **Objective:** one abstract adapter interface (DESIGN.md §5) whose public methods enforce, for every adapter, the connection, capability, range and logging rules, so a concrete adapter only supplies the raw emulator operations.
- **Scope:** `ai_goblin_gamer.adapters.base`: `EmulatorAdapter`, `WriteRecord`, `WriteLog`, `ScreenImage`, `StateHandle`. **Out of scope:** any concrete adapter (T-005, T-111+), clean-history per save state (T-205), the cheat system.
- **Design:** template method. Public methods (`connect`, `disconnect`, `capabilities`, `game_id`, `read_memory`, `write_memory`, `screen`, `set_buttons`, `current_frame`, `advance_frames`, `set_speed`, `save_state`, `load_state`) validate and check, then call protected abstract `_do_*` methods. Backend exceptions that are not `GoblinError` are wrapped in `AdapterError`.
- **Acceptance criteria:**
  1. Every operation except `connect`/`disconnect`/`is_connected` raises `NotConnectedError` when not connected.
  2. Every operation needing a capability raises `CapabilityError` with a plain explanation when the emulator lacks it, without calling the backend.
  3. Memory reads and writes check the region exists and the range fits; writes also require a writable region and a non-empty source id.
  4. Every write attempt is recorded in the write log (frame, region, address, bytes, source) **before** the backend is called, so a failed or partial write still marks the session as written to. The log is append-only and cannot be cleared or edited through the interface.
  5. Backend misbehaviour (wrong number of bytes read, wrong screen size, non-`GoblinError` exceptions) surfaces as `AdapterError`.
  6. Inputs must be buttons the emulator reported; speed must be a sane positive percentage; frame advance must be a positive count.
- **Expected changes:** `src/ai_goblin_gamer/adapters/{__init__,base}.py`, `tests/unit/adapters/test_base.py` (with an in-test fake backend over a byte array; no practice game).
- **Test plan (written before the code):**
  - Connection: connect returns capabilities and sets `is_connected`; double connect raises `AdapterError`; disconnect when not connected is a no-op; every guarded operation raises `NotConnectedError` before connect and after disconnect; a failing backend connect leaves the adapter disconnected.
  - Capabilities: for each capability, an adapter lacking it raises `CapabilityError` naming it and the backend is never called.
  - Reads: normal read returns the bytes; unknown region, out-of-range, zero and negative length rejected without calling the backend; backend returning the wrong length raises `AdapterError`.
  - Writes: normal write changes memory and appends one record with the current frame, region, address, data and source; read-only region, empty/blank source, empty data, non-bytes data, out-of-range rejected and **not** logged (nothing was attempted); a backend that raises mid-write still leaves the record in the log and the error surfaces as `AdapterError`; `bytearray` input is stored as immutable `bytes`.
  - Write log: starts empty and clean; records are in order; `records` is an immutable tuple; no public way to remove or alter records; `WriteRecord` validates its fields.
  - Screen: valid image returned; `ScreenImage` rejects bad sizes and mismatched pixel length; backend returning a bad image raises `AdapterError`.
  - Input: reported buttons accepted (including the empty set to release all); an unreported button rejected; non-Button elements rejected.
  - Frames and speed: `advance_frames` default 1 and n>1 return the new frame; 0, negative and non-int rejected; `set_speed` accepts 1–6400 and rejects 0, negatives, too large and non-int.
  - Save states: save returns a `StateHandle`; load accepts it; load rejects a non-handle; `StateHandle` rejects an empty id.
  - Error wrapping: a backend raising a plain exception surfaces as `AdapterError` with the original as `__cause__`; a backend raising a `GoblinError` passes through unchanged.
  - Gates: ruff check, ruff format --check, mypy strict, full regression `pytest`, CI matrix.
- **Result (2026-12-01):** 96 new tests pass; full suite 224/224 (no regressions). ruff, format check, mypy strict clean (one type fix during the loop: `write_memory` accepts `bytes | bytearray`). CI run 46692616767 on c305565 green on all four jobs. No exclusions. Also tested: loading a save state never erases the write log.

### T-004 – Practice game
- **Objective:** a small, deterministic game for automated tests that behaves like a real retro game from the outside: its whole state lives in a RAM byte array, it takes button presses one frame at a time, it draws a screen, and it has lives, health, score, a timer, levels, a difficulty setting and an ending.
- **Scope:** package `practice_game` in `practice/` (outside the lab package and not shipped with it), plus its own tests. **Out of scope:** its adapter (T-005), any lab code.
- **Design:** a side-scrolling run-and-jump game invented for this project (not modelled on any existing game). Title screen with a difficulty choice; three levels of patrolling enemies and coins; a per-level countdown timer; touching an enemy costs health, landing on one defeats it; health at zero costs a life; no lives left is game over; finishing level 3 shows the ending. Every variable lives in RAM at an address chosen from a **seed**, so different seeds give different memory layouts and lab code can never rely on fixed addresses. RAM also holds noise (a free-running counter, a random-number generator, animation state) like a real game.
- **Acceptance criteria:**
  1. Deterministic: same seed and same input sequence give byte-identical RAM and screens.
  2. The complete game state is RAM (plus the frame count): restoring a snapshot fully restores the game, and writing RAM changes the game (so cheats are real).
  3. Different seeds give different memory layouts.
  4. Lives, health, score, timer, levels, difficulty, game over and the ending all work and are reachable by playing with buttons alone.
  5. The screen is a fixed-size RGB image that visibly changes with the game.
  6. Isolation: nothing in `src/ai_goblin_gamer` imports or names `practice_game`, and the practice game does not import the lab.
- **Expected changes:** `practice/practice_game/{__init__,game}.py`, `tests/practice_game/{autopilot,test_game,test_isolation}.py`, `pyproject.toml` (pytest `pythonpath`, mypy and ruff paths).
- **Test plan (written before the code):**
  - Power-on: title mode, RAM size fixed, the frame count starts at 0; unknown button names and non-string buttons rejected.
  - Determinism: two games with the same seed and a long scripted input sequence end with identical RAM, frame and screen; a different seed gives a different layout.
  - Snapshot/restore: round trip restores RAM and frame; play after restore repeats exactly; wrong-length or non-bytes snapshots rejected.
  - Title: Left/Right change difficulty within 0–2 (one step per press, not per held frame); Start begins level 1 with full lives, health and timer.
  - Movement: Right/Left move the player and stop at the level edges; Jump rises and lands back on the ground; no double jump.
  - Coins: touching a coin adds score once.
  - Enemies: contact costs health and grants a short invulnerability; landing on an enemy defeats it and adds score; difficulty changes damage.
  - Lives: health reaching zero costs a life and restarts the level; the last life lost gives game over, which returns to the title.
  - Timer: counts down once a second; reaching zero costs a life.
  - Levels and ending: reaching the level end gives a level-clear bonus and moves to the next level; an autopilot that sees only what is needed to play reaches the ending from power-on with buttons alone; the ending persists.
  - Cheats are real: writing the lives byte to a higher value lets the player survive more deaths.
  - Screen: fixed size and length; title, play and ending screens differ; the player moving changes the screen.
  - Isolation: a source scan of `src/ai_goblin_gamer` finds no `practice_game`; `practice_game` source has no `ai_goblin_gamer` import.
  - Gates: ruff check, ruff format --check, mypy strict, full regression `pytest`, CI matrix.
- **Result (2026-12-01):** 37 new tests pass; full suite 261/261. ruff, format check, mypy strict clean. CI run 46693780305 on 10734ce green on all four jobs. No exclusions. Fixes made in the loop: invulnerability now counts down before contact is checked (so a hit grants the full 60 frames); the ground scrolls so movement shows on screen; two tests corrected to match the rules they test (a jump test was re-jumping after landing; a stomp test was also collecting a coin). The autopilot reaches the ending on every seed tried (0–5) in 1,159 frames, buttons only, no lives lost. The autopilot lives in `practice_game.autopilot` because it reads game internals. Note for T-005: the practice-game adapter must sit in its own package under `practice/` (it imports both sides), not in `src/ai_goblin_gamer`.

### T-005 – Practice-game adapter with fault injection
- **Objective:** an `EmulatorAdapter` over the practice game, so every lab feature can be tested end to end without a real emulator, plus controllable faults so failure handling can be tested.
- **Scope:** package `practice_adapter` in `practice/` (the only code that imports both the lab and the practice game). **Out of scope:** the reusable contract suite (T-006), real-time pacing (speed is recorded, the practice game runs as fast as possible).
- **Acceptance criteria:**
  1. Implements every `_do_*` operation: capabilities (one writable `RAM` region, the game's buttons), game id (system `PRACTICE`, SHA-1 of the game build), frames, speed, memory read/write, screen, buttons, save/load states.
  2. Can pretend to be a weaker emulator: constructed with a subset of capabilities, it reports only those (and the base class then refuses the rest).
  3. Save states are held by the adapter; loading an unknown or foreign handle raises `InvalidValueError`.
  4. Fault injection per operation: raise once, raise N times, or always; return a short read; return a malformed screen; and "crash", after which every operation fails as if the emulator vanished. Unknown operation names are rejected.
  5. Isolation: the lab still never names `practice_game` or `practice_adapter`.
- **Expected changes:** `practice/practice_adapter/__init__.py`, `tests/practice_adapter/test_adapter.py`, `tests/practice_game/test_isolation.py`.
- **Test plan (written before the code):**
  - Connect: full capabilities, `RAM` region of the game's RAM size and writable, buttons as reported by the game; with `WRITE_MEMORY` removed the region is read-only and writes raise `CapabilityError`; with `SCREEN` removed `screen()` raises `CapabilityError`.
  - Identity: game id stable for a seed, differs between seeds, system `PRACTICE`, algorithm `sha1`.
  - Play through the adapter: pressing Start and advancing frames changes memory and the screen; the frame counter matches advances; held buttons persist across frames until changed; releasing all works.
  - Memory: reads return the requested bytes; a write changes the game and is logged with the current frame and source.
  - Save states: save, play, load restores memory and frame exactly; several states coexist; unknown id and another adapter's handle rejected.
  - Speed: recorded value updated.
  - Determinism: two adapters, same seed, same inputs give identical memory.
  - Faults: raise once then recover; raise twice then recover; always; short read gives `AdapterError`; malformed screen gives `AdapterError`; a failing write is still in the write log; crash makes every later operation raise `AdapterError`; disconnect still works after a crash; unknown operation and bad counts rejected.
  - Isolation: scan for `practice_game` and `practice_adapter` in the lab finds nothing.
  - Gates: ruff check, ruff format --check, mypy strict, full regression `pytest`, CI matrix.
- **Result (2026-12-01):** 31 new tests pass; full suite 292/292. ruff, format check, mypy strict clean. CI run 46694493628 on ecde84d green on all four jobs. No exclusions. Fixed in the loop: the "bad screen" fault first returned a smaller but valid image, which the interface cannot tell apart from a real screen; it now returns raw bytes, which the base class rejects. A held-buttons test was rewritten to compare against a frame-by-frame reference run.

### T-006 – Adapter contract test suite
- **Objective:** one suite of behavioural tests that every adapter must pass, written only against the public interface and the capabilities the adapter reports, so each real adapter (BizHawk first) is checked by the same rules as the practice adapter.
- **Scope:** `tests/contract/adapter_contract.py` (the reusable `AdapterContract` base class), `tests/contract/test_practice_contract.py` (runs it on the practice adapter at full and reduced capabilities). **Out of scope:** running it against BizHawk (T-111+).
- **Acceptance criteria:**
  1. The suite uses no knowledge of any game or emulator: no addresses, button names or values; everything comes from `Capabilities`.
  2. Adding a new adapter needs only a subclass that supplies a factory.
  3. Capability-dependent checks never skip: if the adapter lacks a capability, the same test asserts that the operation raises `CapabilityError` instead.
  4. Runs green against the practice adapter with all capabilities, with a read-only emulator, and with a minimal emulator (no capabilities).
- **Expected changes:** `tests/contract/adapter_contract.py`, `tests/contract/test_practice_contract.py`.
- **Test plan (written before the code):** the contract itself, each check one test:
  - Lifecycle: connect returns the capabilities; double connect fails; disconnect is idempotent; reconnect works; guarded operations before connect raise `NotConnectedError`.
  - Identity: game id stable across calls and across a reconnect.
  - Frames: `advance_frames(n)` moves the frame counter by exactly n (or `CapabilityError`).
  - Reads: every reported region can be read at its first byte, last byte and in full; reads past the end are rejected; two reads without advancing agree (or `CapabilityError`).
  - Writes: on a writable region, flipping a byte reads back, is logged with the current frame and source, and writing the original back restores it; read-only regions and missing capability refuse (`InvalidValueError` / `CapabilityError`) without logging.
  - Screen: positive size, consistent pixel length, two captures without advancing are equal (or `CapabilityError`).
  - Input: every reported button and the empty set are accepted; an unreported button is rejected (or `CapabilityError`).
  - Speed: 100% accepted (or `CapabilityError`).
  - Save states: save, advance, load restores the frame and every region's memory; a state can be loaded twice; loading never clears the write log (or `CapabilityError`).
  - Meta-test: the contract module contains no `pytest.skip` and no `practice_` names.
  - Gates: ruff check, ruff format --check, mypy strict, full regression `pytest`, CI matrix.
- **Result (2026-12-01):** contract (10 checks) green on the full, read-only and minimal practice adapters (30 cases) plus the neutrality meta-test. Added during the loop: three broken adapters (skips frames, forgets save states, ignores writes) each fail the matching contract check, proving the contract has teeth. 34 new tests; full suite 326/326. ruff, format check, mypy strict clean. CI: see commit row. No exclusions. `tests/contract` is on the pytest and mypy path so future adapter test modules can import `AdapterContract`.

### T-007 – Offline guard
- **Objective:** the lab can make no network connection except to the local machine, enforced at runtime and proven by tests (DESIGN.md §2, §8; CLAUDE.md §3).
- **Scope:** `ai_goblin_gamer.core.offline` (a Python audit hook that vets every socket connect, send-to and name lookup), installed when the `ai_goblin_gamer` package is imported; `NetworkBlockedError`; a static check that lab code imports no internet client modules. **Out of scope:** the BizHawk bridge itself (T-111).
- **Design:** an audit hook (`sys.addaudithook`) sees `socket.connect`, `socket.sendto`, `socket.getaddrinfo` and `socket.gethostbyname`-family events for every Python socket, whatever library opens it. Loopback addresses (127.0.0.0/8, ::1, IPv4-mapped loopback, the name `localhost`) and Unix-domain sockets are allowed; anything else raises `NetworkBlockedError` before any packet leaves and is recorded. Audit hooks cannot be removed, so the guard cannot be switched off at runtime. Because the package installs it on import, the whole test suite also runs under the guard.
- **Acceptance criteria:**
  1. Importing `ai_goblin_gamer` installs the guard (once, idempotent).
  2. Connections, UDP sends and name lookups to anything but loopback are refused with `NetworkBlockedError` and recorded; loopback works normally.
  3. Higher-level clients (`urllib`) are blocked the same way.
  4. The guard is active in a fresh process started through the real entry point.
  5. Lab source imports no internet client modules (`urllib.request`, `http.client`, `requests`, `ftplib`, `smtplib`, and similar).
- **Expected changes:** `src/ai_goblin_gamer/core/offline.py`, `core/errors.py`, `core/__init__.py`, `__init__.py`, `tests/unit/core/test_offline.py`.
- **Test plan (written before the code):**
  - `is_local_address`: accepts 127.0.0.1, 127.5.6.7, ::1, ::ffff:127.0.0.1, `localhost` (any case); rejects public and private IPs, `0.0.0.0`, empty string, other host names, link-local with scope id, non-strings.
  - Installed on import; installing twice adds no second hook.
  - TCP connect to a local listening socket succeeds and exchanges bytes; TCP connect to a non-local address (documentation range 203.0.113.0/24) raises `NetworkBlockedError` immediately (no timeout) and is recorded; connect by host name other than `localhost` blocked; `localhost` by name allowed.
  - UDP `sendto` to a non-local address blocked; to loopback allowed.
  - `socket.getaddrinfo` and `socket.gethostbyname` for a non-local name blocked; for `localhost` allowed.
  - `urllib.request.urlopen` of an outside URL blocked with `NetworkBlockedError` in the cause chain or directly.
  - Fresh process: `python -c` that imports the package and tries an outside connection exits with the block message, never a network error.
  - Static scan: no forbidden client module imported anywhere under `src/ai_goblin_gamer`.
  - Gates: ruff check, ruff format --check, mypy strict, full regression `pytest`, CI matrix.
- **Result (2026-12-01):** 31 new tests pass; full suite 357/357, which now all run under the guard (any test that reached outside would fail). ruff, format check, mypy strict clean. CI run 46695855785 on dcef7ae green on Windows and Linux. No exclusions. Known limit, recorded honestly: the guard sees sockets opened through Python; native code that opens its own sockets (for example a GUI toolkit's networking classes) is outside Python's audit hooks, so such modules must not be used for networking. The import scan covers Python clients; T-008 adds the Qt network module to the scan when Qt arrives.

### T-008 – Main window shell
- **Objective:** the app's main window (DESIGN.md §6) with its five areas in place, ready for later tasks to fill.
- **Scope:** `ai_goblin_gamer.ui`: `MainWindow` with tabs Game, Map, Cheats, Challenges, Notebook, each a placeholder that says in plain language what will appear there; a status bar showing the connection state; the "CHEATS ARE ON" banner (hidden, with a switch for the cheat system to drive later); `--window` on the command line opens it. PySide6 added as a dependency. **Out of scope:** live screen and connect/disconnect (T-009), every view's content (E-6), manual game controls (never, CLAUDE.md §6).
- **Acceptance criteria:**
  1. The window opens with title "AI Goblin Gamer" and the five tabs in DESIGN.md order, Game first and selected.
  2. Each placeholder explains its future content in plain language, with no addresses or raw values.
  3. The status bar says "Not connected" at start.
  4. The cheats banner is hidden at start, shows "CHEATS ARE ON" when cheats are reported active, hides again when reported off, and is visible whatever tab is selected.
  5. The window has no controls that press game buttons.
  6. `python -m ai_goblin_gamer --window` builds and shows the window (tested headless with an auto-close).
  7. The offline import scan also forbids Qt's network and web modules.
- **Expected changes:** `pyproject.toml`, `src/ai_goblin_gamer/ui/{__init__,main_window,app}.py`, `cli.py`, `tests/gui/{conftest,test_main_window}.py`, `tests/unit/core/test_offline.py`, CI (Linux needs Qt's system libraries).
- **Test plan (written before the code):**
  - Window title; tab names and order; Game selected first.
  - Each tab has non-empty placeholder text; none contains hex-looking addresses.
  - Status bar text "Not connected".
  - Banner hidden at start; `set_cheats_active(True)` shows it with the exact text; `False` hides it; shown on every tab; type check on the argument.
  - No `QPushButton`, `QToolButton` or key shortcuts named after game buttons anywhere in the window (only placeholders exist at this stage).
  - CLI: `--window` with a test-only auto-close timer exits 0 in a fresh offscreen process; `--help` lists `--window`.
  - Offline scan: `PySide6.QtNetwork`, `PySide6.QtWebEngine*`, `PySide6.QtWebSockets` forbidden.
  - Gates: ruff check, ruff format --check, mypy strict, full regression `pytest`, CI matrix.
- **Result (2026-12-01):** 11 new tests pass (the offline scan gained six forbidden modules within an existing test); full suite 368/368. ruff, format check, mypy strict clean. CI run 46696650485 on b7e7eda green on all four jobs; Linux CI now installs Qt's system libraries and all jobs run Qt offscreen. No exclusions. Manual visual check of the real window on Windows is deferred to the T-118 session on the user's PC (recorded there), since this environment has no display.

### T-009 – Live game screen and connect / disconnect in the window
- **Objective:** the Game tab connects to an emulator through an adapter, shows the live game screen, and handles connection failures and a vanished emulator gracefully.
- **Scope:** `ai_goblin_gamer.ui.game_view.GameView` (screen, Connect and Disconnect, plain-language status), `MainWindow(adapter_factory=...)`, `ScreenImage` to `QImage` conversion. **Out of scope:** choosing or launching an emulator (the BizHawk adapter arrives in T-111; until then the real app has no adapter and says so), show-mode overlays (E-6). No game controls (CLAUDE.md §6): Connect and Disconnect are the only buttons.
- **Acceptance criteria:**
  1. Without an adapter, Connect is disabled and the tab says no emulator connection is available yet.
  2. Connect connects, shows the game's identity, lists in plain words what this emulator can't do, and starts refreshing the screen; Disconnect stops refreshing, clears the screen and returns to "Not connected".
  3. The screen shown matches the adapter's screen pixel for pixel (before scaling) and updates as the game moves.
  4. An emulator without screen capture is handled with a plain message instead of a picture.
  5. A failed connect leaves the app disconnected with a plain message; an emulator that stops responding during refresh is disconnected cleanly with "Lost connection" and the reason.
  6. The window still has no game controls.
- **Expected changes:** `src/ai_goblin_gamer/ui/{game_view,main_window,app}.py`, `tests/gui/{conftest,test_main_window,test_game_view}.py`.
- **Test plan (written before the code):**
  - Conversion: a `ScreenImage` with known pixels becomes a `QImage` of the same size whose pixels match at several positions.
  - No adapter: Connect disabled, Disconnect disabled, explanatory text.
  - Connect (practice adapter): status shows connected and the game identity; Connect disabled, Disconnect enabled; refresh timer running; displayed image equals the adapter's screen.
  - Live update: after the game advances, a refresh shows the new screen (differs from before).
  - Missing capabilities: an adapter without write memory shows "can't write memory" in the info text; a full adapter shows none.
  - No screen capability: plain message, no image, no error.
  - Connect failure: status "Couldn't connect" with the reason; still disconnected; Connect still enabled.
  - Emulator crash during refresh: status "Lost connection"; adapter disconnected; timer stopped; buttons reset.
  - Disconnect: image cleared, "Not connected", timer stopped.
  - Window: only the Connect and Disconnect buttons exist.
  - Gates: ruff check, ruff format --check, mypy strict, full regression `pytest`, CI matrix.
- **Result (2026-12-01):** 11 new tests pass (plus closing the window disconnects); two T-008 tests updated for the Game tab now being the live view (Connect/Disconnect are the only buttons allowed). Full suite 379/379. ruff, format check, mypy strict clean. CI run 46697464786 on 0353d93 green on all four jobs. No exclusions. Until the BizHawk adapter exists (T-111), `--window` has no adapter and the Game tab says so.

### T-110 – Spike: BizHawk Lua bridge route and message format
- **Objective:** choose how the lab talks to EmuHawk and define the message format, from BizHawk's published scripting API (general technical research only, no game research).
- **Scope:** `docs/bizhawk_bridge.md`; ARCHITECTURE.md decisions A-005 (accepted) and A-008. **Out of scope:** code.
- **Acceptance criteria:** route, framing, every message needed by the adapter interface, failure handling and a CI test approach are written down; anything not yet confirmed on a real EmuHawk is marked **[verify]** with the task that will confirm it.
- **Test plan:** manual review against DESIGN.md §5 and §8 and CLAUDE.md §3 and §5 (loopback only, no ROM or save files on disk, no third-party script installs, no game facts).
- **Result (2026-12-01):** done. Findings: EmuHawk's built-in Lua socket is a client, so the lab listens on 127.0.0.1 and EmuHawk dials in (`--socket_ip`/`--socket_port`); BizHawk requires length-prefixed messages; save states can stay in memory (`memorysavestate`), so nothing touches disk; reads are chunked at 4096 bytes. Eight **[verify]** items are listed for T-111 to T-118 and E-5. Review against DESIGN.md §5/§8 and CLAUDE.md §3/§5 passed. Sources (technical only): the BizHawk Lua function reference on TASVideos and two community bridge descriptions (bizhook, mcp-bizhawk).

### T-111 – BizHawk adapter: connect, handshake, game id and frame count
- **Objective:** the real `BizHawkAdapter` speaks the T-110 protocol: it listens on loopback, accepts EmuHawk's bridge, checks the handshake, and answers identity and frame-count requests. Scope note: game id and frame count moved here from T-112 because every adapter needs both from the first connection (the write log stamps frames; the contract checks identity); T-112 keeps memory domains and buttons.
- **Scope:** `ai_goblin_gamer.adapters.bizhawk` (`BizHawkAdapter`, framing and request/reply machinery), `ai_goblin_gamer/adapters/goblin_bridge.lua` (HELLO, GAME, FRAME, BYE), a fake bridge for tests (`tests/bizhawk/fake_bridge.py`, backed by the practice game). Capabilities reported: none yet (later tasks add them one by one).
- **Acceptance criteria:**
  1. Listens only on a loopback address; any other host is refused at construction.
  2. Accepts one bridge within a timeout; a missing bridge gives `AdapterError` ("EmuHawk did not connect"), not a hang.
  3. Handshake: `HELLO goblin-bridge 1` required; wrong greeting or protocol version gives `AdapterError` and closes the connection.
  4. Framing: every outgoing message is length-prefixed; incoming messages are accepted with or without BizHawk's length prefix; messages split across TCP reads or several in one read are handled.
  5. Requests carry ids; `ERR` replies, wrong ids, malformed replies, silence past the timeout and a closed socket all become `AdapterError`.
  6. `game_id` maps the reported hash to an algorithm by length and refuses unknown lengths; `current_frame` returns the reported frame.
  7. Disconnect sends `BYE`, closes the sockets, and the adapter can listen and connect again.
  8. Passes the T-006 contract (at its current, minimal capability level) against the fake bridge, in both framing styles.
- **Expected changes:** `src/ai_goblin_gamer/adapters/{bizhawk.py,goblin_bridge.lua}`, `pyproject.toml` (package data), `tests/bizhawk/{fake_bridge,test_bizhawk_connect,test_bizhawk_contract}.py`.
- **Test plan (written before the code):**
  - Construction: loopback hosts accepted (127.0.0.1, ::1, localhost); 0.0.0.0, a LAN address and a name refused; bad port and timeouts refused.
  - Listening: `start_listening()` returns a real port; connect without a bridge times out with `AdapterError` quickly.
  - Handshake: good greeting connects; wrong greeting, wrong version, garbage, and the bridge closing before greeting each fail cleanly and leave the adapter disconnected.
  - Framing (unit level on the frame reader): prefixed, unprefixed, split across reads byte by byte, two messages in one read, a prefix whose length does not match is treated as part of the text.
  - Requests: GAME and FRAME round trip; ERR reply, mismatched id, malformed reply, silent bridge (timeout), bridge hangs up mid-session each give `AdapterError`; after a failure the Game-tab style disconnect still works.
  - Identity: sha1, md5, crc32 digests mapped; an unknown digest length refused; system id carried through.
  - Disconnect: BYE received by the bridge; sockets closed; reconnect to a new bridge works.
  - Contract: `AdapterContract` passes against the fake bridge in prefixed and unprefixed modes.
  - Lua: the script exists as package data and names every command it implements (static check; it runs only inside EmuHawk, checked on the user's PC in T-118).
  - Gates: ruff check, ruff format --check, mypy strict, full regression `pytest`, CI matrix.
- **Result (2026-12-01):** 65 new tests pass, including the full adapter contract against the fake bridge in both framing styles; full suite 444/444, run three times locally with no flakes. ruff, format check, mypy strict clean. CI run 46699015678 on 0eb9818 green on all four jobs. No exclusions. Fixes in the loop: the fake bridge now treats the adapter closing the socket as the end of a session (it was raising in its thread); replies start with `R<id>` so a reply can never be mistaken for BizHawk's length prefix; GUI and BizHawk fixtures merged into one `tests/conftest.py` because mypy needs unique module names. The Lua script also refuses (by static test) file, process and ROM-loading calls.

### T-112 – BizHawk adapter: capabilities (memory domains, buttons)
- **Objective:** on connect, ask the bridge what memory domains and buttons EmuHawk has, and report them as `Capabilities`.
- **Scope:** `CAPS` command in the adapter, the Lua bridge and the fake bridge. Capability flags stay off until the task that implements each operation turns it on (T-113 onward); regions are reported read-only until T-117.
- **Acceptance criteria:**
  1. Domains (hex-encoded names, sizes) and buttons (hex-encoded names) are parsed from `CAPS` exactly, including names with spaces.
  2. A malformed, empty-named, zero-sized, duplicate or otherwise invalid report fails the connect with `AdapterError` and leaves the adapter disconnected.
  3. An emulator reporting no buttons or no domains is accepted (nothing to read or press).
- **Expected changes:** `adapters/bizhawk.py`, `adapters/goblin_bridge.lua`, `tests/bizhawk/{fake_bridge,test_bizhawk_caps}.py`.
- **Test plan (written before the code):**
  - Parser unit tests: normal payload; names with spaces and non-ASCII; empty domain list; empty button list; both empty.
  - Bad payloads: missing `;`, bad hex, missing size, non-numeric size, size 0, negative size, duplicate domain, duplicate button, empty name, name over 64 characters: each `AdapterError`.
  - Through the fake bridge: connect reports the practice game's domains and buttons; a bad report fails connect cleanly; contract still passes.
  - Lua static check: `CAPS` handled, uses `memory.getmemorydomainlist`, `memory.getmemorydomainsize`, `joypad.get`.
  - Gates: ruff check, ruff format --check, mypy strict, full regression `pytest`, CI matrix.
- **Result (2026-12-01):** 22 new tests pass; full suite 466/466. ruff, format check, mypy strict clean. CI run 46699750072 on b970029 green on all four jobs. No exclusions. The writable-domain rule from the spike (writable unless the name contains "ROM", and only once writes are supported) is in `parse_caps` and tested now, ready for T-117.

### T-113 – BizHawk adapter: memory reads
- **Objective:** read any range of any reported memory domain through the bridge.
- **Scope:** `READ` in the adapter, Lua bridge and fake bridge; `READ_MEMORY` turned on.
- **Acceptance criteria:**
  1. Reads return exactly the bytes in the domain, for any valid range, including the whole domain.
  2. Reads larger than the chunk size (4096 bytes, spike T-110) are split into consecutive chunks and joined in order.
  3. A reply of the wrong length or with bad hex is an `AdapterError`; an `ERR` from the bridge is an `AdapterError` with its reason.
  4. Range checks still happen before anything is sent (base class).
- **Expected changes:** `adapters/bizhawk.py`, `adapters/goblin_bridge.lua`, `tests/bizhawk/{fake_bridge,test_bizhawk_read}.py`.
- **Test plan (written before the code):** whole-RAM read equals the practice game's RAM; a range read in the middle; reads of a second domain; a read spanning several chunks (chunk size lowered for the test) sends the right number of `READ` commands with the right offsets and joins the bytes correctly; short reply, long reply, non-hex reply and `ERR` each give `AdapterError`; an out-of-range read sends nothing; the contract (which reads every region) passes; the Lua uses `memory.read_bytes_as_array` with the domain argument. Gates as usual.
- **Result (2026-12-01):** 11 new tests pass; the contract now reads every region through the bridge. Full suite 477/477. ruff, format check, mypy strict clean. CI run 46700442107 on cfa4d47 green on all four jobs. No exclusions. The 4096-byte chunk limit stays **[verify T-118]** on the real EmuHawk.

### T-114 – BizHawk adapter: screen capture
- **Objective:** capture the current EmuHawk frame as a `ScreenImage`.
- **Scope:** `SCREEN` in the adapter, Lua bridge and fake bridge; a small PNG decoder (standard-library zlib only); a binary message reader; `SCREEN` capability turned on.
- **Design:** the bridge replies `R<id> OK PNG`, then calls `comm.socketServerScreenShot()`, which sends the frame as an image. Whether BizHawk length-prefixes that binary is **[verify T-118]**, so the reader handles both: with a `"{len} "` prefix it reads exactly len bytes; without one it reads PNG chunks up to `IEND`. Expected format PNG (**[verify T-118]**); anything else is an `AdapterError` naming what arrived.
- **Acceptance criteria:**
  1. PNG decoder: 8-bit RGB and RGBA, non-interlaced, every filter type (None, Sub, Up, Average, Paeth), multiple IDAT chunks; output is packed RGB (alpha dropped). Unsupported variants (palette, 16-bit, interlaced) and corrupt data (bad signature, bad CRC, truncated, wrong data length) are refused with `AdapterError`.
  2. Through the bridge, the captured screen equals the practice game's screen pixel for pixel, with prefixed and unprefixed binary.
  3. A non-PNG or truncated screenshot is an `AdapterError`; the connection's stream stays usable after a good capture (the next command works).
- **Expected changes:** `adapters/{png,bizhawk}.py`, `adapters/goblin_bridge.lua`, `tests/bizhawk/{fake_bridge,png_encode,test_png,test_bizhawk_screen}.py`.
- **Test plan (written before the code):** decoder round trips for RGB and RGBA at several sizes with each filter type forced and with mixed filters per row, and with the image data split across several IDAT chunks; each refusal case above; reader unit tests for prefixed, unprefixed and byte-by-byte binary; bridge tests for prefixed/unprefixed capture equality, garbage image, truncated image (bridge hangs up mid-image), and a FRAME request after a capture; contract `test_screen` passes; Lua static check (`comm.socketServerScreenShot`). Gates as usual.
- **Result (2026-12-01):** 55 new tests pass (36 decoder round trips across RGB/RGBA, sizes and filters). Full suite 532/532. ruff, format check, mypy strict clean (the decoder was split into chunk reading and row unfiltering during the loop). CI run 46701401963 on 5444403 green on all four jobs. No exclusions. Screenshot format and framing remain **[verify T-118]**.

### T-115 – BizHawk adapter: button input
- **Objective:** tell the bridge which buttons to hold; the bridge applies them on every frame it advances (T-116).
- **Scope:** `BUTTONS` in the adapter, Lua bridge and fake bridge; `INPUT` turned on.
- **Acceptance criteria:** the held set sent is exactly the requested buttons (hex names, sorted for a stable message), the empty set releases everything, unreported buttons are refused before sending (base class), and bridge errors become `AdapterError`. In Lua, held buttons are applied with `joypad.set` before each `emu.frameadvance`, and only reported buttons can be set.
- **Expected changes:** `adapters/bizhawk.py`, `adapters/goblin_bridge.lua`, `tests/bizhawk/{fake_bridge,test_bizhawk_input}.py`.
- **Test plan (written before the code):** setting one, several and no buttons reaches the bridge as the exact set (names with spaces included); repeated sets replace, not add; unreported button sends nothing; `ERR` gives `AdapterError`; contract `test_buttons` passes; Lua static check that `BUTTONS` stores the set and `joypad.set` is used. Gates as usual.
- **Result (2026-12-01):** 7 new tests pass; full suite 539/539. ruff, format check, mypy strict clean. CI run 46702146541 on 6f23421 green on all four jobs. No exclusions. Whether `joypad.get()` lists every button (not only pressed ones) stays **[verify T-118]**; the Lua builds its known-button list from it.

### T-116 – BizHawk adapter: frame advance, speed, save states
- **Objective:** step the game exactly n frames with the held buttons, set the speed, and save and load in-memory states.
- **Scope:** `ADVANCE`, `SPEED`, `SAVE`, `LOAD` in the adapter, Lua bridge and fake bridge; `FRAME_ADVANCE`, `SPEED`, `SAVE_STATES` turned on.
- **Acceptance criteria:**
  1. `advance_frames(n)` moves the frame counter by exactly n and applies the held buttons on every one of those frames; the reply timeout grows with n so long advances are not mistaken for a hang.
  2. `set_speed` reaches the bridge as the percentage.
  3. Save states are in-memory (`memorysavestate`), identified by hex-encoded ids; loading restores memory and frame; a handle not issued by this connection is refused with `InvalidValueError` before anything is sent; states made by the bridge are removed when the lab says goodbye.
  4. Bridge errors become `AdapterError`.
- **Expected changes:** `adapters/bizhawk.py`, `adapters/goblin_bridge.lua`, `tests/bizhawk/{fake_bridge,test_bizhawk_frames}.py`.
- **Test plan (written before the code):** advance by 1 and by 30 returns the right frames; holding Start then advancing changes the game exactly as stepping the practice game directly with the same inputs (byte-identical RAM); a long advance uses a longer timeout (unit check on the computed timeout); speed recorded by the bridge; save, play, load restores RAM and frame read back through the adapter; two states coexist; a foreign handle and an unknown handle are refused before sending; `ERR` on each command gives `AdapterError`; full contract passes now that every capability except writes is on; Lua static checks (`emu.frameadvance` after `apply_held`, `client.speedmode`, `memorysavestate.savecorestate`/`loadcorestate`/`removestate`, no `savestate.save` to disk). Gates as usual.
- **Result (2026-12-01):** 16 new tests pass, including byte-identical RAM against the practice game stepped directly with the same inputs, and the full contract with every capability but writes. Full suite 555/555. ruff, format check, mypy strict clean. CI run 46702947753 on 1cc0a5d green on all four jobs. No exclusions. One T-111 static test was sharpened: it forbade the text `savestate.save`, which also matched the allowed in-memory `memorysavestate.savecorestate`; it now forbids only on-disk saves. Exact one-frame advance while paused stays **[verify T-118]**.

### T-117 – BizHawk adapter: memory writes
- **Objective:** write bytes into a running game's memory through the bridge, for the cheat system only, with every attempt in the write log (T-003).
- **Scope:** `WRITE` in the adapter, Lua bridge and fake bridge; `WRITE_MEMORY` turned on; domains writable unless their name contains "ROM" (spike T-110).
- **Acceptance criteria:**
  1. A write changes the game's memory exactly and is logged with frame, domain, address, bytes and source.
  2. Writes larger than 4096 bytes are split into consecutive chunks.
  3. ROM-named domains are read-only: refused before sending, never logged (nothing attempted).
  4. A bridge error or lost connection during a write is an `AdapterError`, and the attempt is still in the write log.
  5. In the Lua bridge, the only memory write is in the `WRITE` handler.
- **Expected changes:** `adapters/bizhawk.py`, `adapters/goblin_bridge.lua`, `tests/bizhawk/{fake_bridge,test_bizhawk_write}.py`.
- **Test plan (written before the code):** capability on and every capability now reported; RAM writable, ROM read-only; write then read back through the adapter and directly in the practice game; the write log record; a write that really changes play (more lives survive more hits, using the practice game's own test knowledge only inside the fake-bridge test); chunked write (chunk lowered) sends the right offsets; ROM write refused with nothing sent or logged; `ERR` and hang-up mid-write still logged; full contract passes with all capabilities; Lua static check that `memory.write` appears only inside `handlers.WRITE`. Gates as usual.
- **Result (2026-12-01):** 8 new tests pass; the full contract now runs on the BizHawk adapter with every capability. Full suite 563/563. ruff, format check, mypy strict clean. CI run 46704271586 on 163ba3c green on all four jobs. No exclusions. A T-116 test that asserted writes were still missing was updated to assert all capabilities, since this task adds the last one. The writable-domain rule stays **[verify T-118]** on the user's cores.

### T-118 – BizHawk: disconnect handling, window hookup, bridge script under a mock EmuHawk
- **Objective:** make the BizHawk adapter usable from the window and robust when EmuHawk goes away, and test the real Lua script before it ever meets EmuHawk. Scope note: the original T-118 held two independent things; the manual check on the user's PC is now T-119 (CLAUDE.md §7: split independent work).
- **Scope:**
  - Adapter: waiting for EmuHawk without blocking (`poll_bridge`), keeping the port open while waiting, and closing the link on any transport or protocol failure so later calls fail fast.
  - Window: `--window` uses the BizHawk adapter. Connect starts listening and shows plain instructions (port, which script to load); the Game tab waits without freezing and connects when EmuHawk dials in; Disconnect cancels waiting. `--port` chooses the port; `--export-bridge FOLDER` writes `goblin_bridge.lua` there.
  - Mock EmuHawk: the real `goblin_bridge.lua` runs in an embedded Lua 5.4 (BizHawk's Lua version) with Python stand-ins for the BizHawk functions it uses, backed by the practice game, talking to the real adapter over a real loopback socket. New dev dependency: `lupa`.
- **Acceptance criteria:**
  1. The full adapter contract passes with the real Lua script under the mock EmuHawk.
  2. The script answers every protocol command correctly, errors on unknown commands and unknown buttons, writes memory only on `WRITE`, frees its save states on `BYE`, pauses on start and unpauses on exit.
  3. After EmuHawk vanishes (socket closed or silent), the next call raises `AdapterError`, every later call fails fast, and disconnect works.
  4. Waiting: the port stays open across a timed-out accept; `poll_bridge` is false until EmuHawk dials in, then true; the window never blocks while waiting.
  5. `--export-bridge` writes the exact packaged script; `--port` validates its value.
- **Expected changes:** `adapters/bizhawk.py`, `ui/{game_view,app}.py`, `cli.py`, `pyproject.toml`, `tests/bizhawk/{mock_emuhawk,test_lua_bridge,test_bizhawk_disconnect}.py`, `tests/gui/test_game_view.py`, `tests/unit/test_cli.py`.
- **Test plan (written before the code):**
  - Lua under mock: contract (all checks); HELLO first; CAPS lists the mock's domains and every button; READ/WRITE round trip; ADVANCE applies held buttons each frame (RAM identical to stepping the practice game directly); SCREEN pixels equal; SAVE/LOAD; unknown command and unknown button give `ERR`; `BYE` removes every state it created and unpauses; the script calls `client.pause` before greeting.
  - Disconnect: mock closes the socket mid-session gives `AdapterError` then fast failures; a silent bridge times out then fast failures; disconnect afterwards works and the adapter can wait again.
  - Waiting: accept timeout leaves the port listening; `poll_bridge` false then true after a bridge dials in.
  - GUI: with a BizHawk factory, Connect shows the port and script name and starts waiting (no block: returns at once); a bridge dialling in completes the connection and shows the live screen; Disconnect while waiting stops waiting and closes the port; losing EmuHawk shows "Lost connection".
  - CLI: `--export-bridge` writes the script byte-identical to the packaged one and prints the launch flags; bad `--port` exits 2.
  - Gates: ruff check, ruff format --check, mypy strict, full regression `pytest`, CI matrix.
- **Result (2026-12-01):** 32 new tests pass, including the full adapter contract with the real Lua script running under the mock EmuHawk; full suite 595/595. ruff, format check, mypy strict clean. CI run 46706365193 on 1e9d364 green on all four jobs. No exclusions. One intermittent teardown error appeared once in ~45 local runs; cause found (the mock EmuHawk read its socket field twice while its script thread could clear it) and fixed; 25 further runs clean. Existing tests updated for the new behaviour that a timed-out wait keeps the port open (teardowns now call `close()`).

### T-119 – BizHawk real-emulator check on the user's PC
- **Objective:** confirm the whole bridge works with a real EmuHawk and settle every **[verify]** item in `docs/bizhawk_bridge.md`.
- **Needs from the user:** BizHawk installed on the Windows PC, and one game they legally own (decision D-1). No game facts are needed or recorded; the check only uses emulator mechanics.
- **Manual check (to be run and recorded):** start the app, Connect, start EmuHawk with the shown flags, load the exported script; then confirm: connects and shows the game identity; live screen appears and matches EmuHawk; memory domains and buttons listed; reads of a whole domain larger than 4096 bytes succeed; advancing frames moves exactly n; held buttons act; save and load restore; speed changes; a test write to a RAM domain reads back and appears in the write log; closing EmuHawk shows "Lost connection".
- **Test build (2026-12-01, at the user's request):** the check is now automated as far as it can be: `--check-bizhawk REPORT` waits for EmuHawk, runs every bridge check (domains and buttons, whole-domain reads, exact frame advance, held buttons, save and load, speed, screen, a logged write of the value already there that is then undone, power-on), asks the user to close EmuHawk to check the lost connection, and writes a report. Two items need the user's eyes (the screen matches; buttons act) and are marked LOOK. A Windows build (PyInstaller, no Python needed) is made by `.github/workflows/windows-build.yml` on a `test-build-*` tag and published as a pre-release with `HOW_TO_TEST.txt` (tags can't be pushed from here, so a `test-build/*` branch triggers it). 5 new tests run the check against the real Lua script under the mock EmuHawk; full suite 1037/1037 on both Pythons; CI run 46731743378 green on all four jobs; build run 46731747629 published pre-release `test-build-1` (the exe ran `--version` and `--export-bridge` on Windows). Waiting on the user to run it and send `check_report.txt`.

### T-201 – Per-frame recording of memory, screen and inputs
- **Objective:** record, frame by frame, the inputs the lab applied and the memory and screen that followed (DESIGN.md §3.1), as the raw material for everything the lab learns.
- **Scope:** `ai_goblin_gamer.observation.recording`: `FrameRecord`, `Recording`, `Recorder`. In memory only; saving recordings is storage work (E-3 notebook). **Out of scope:** change detection (T-202/T-203), experiments (T-204).
- **Acceptance criteria:**
  1. `Recorder.start()` records the current state as the baseline; each `step(buttons)` holds the buttons for exactly one frame, advances, and records frame number, inputs, memory of the chosen regions and (if wanted and supported) the screen.
  2. Frames in a recording are contiguous; if the emulator's frame counter jumps (for example a state was loaded behind the recorder's back) the recorder refuses with `AdapterError` instead of recording a false timeline.
  3. Recording never writes memory (the write log stays clean).
  4. Capabilities are checked: frame advance and input are required, memory reads are required when regions are recorded, and the screen is recorded only when supported (asking for it explicitly on an emulator without it is a `CapabilityError`). Unknown regions are refused.
  5. Screens can be recorded every n-th frame to bound memory use.
  6. Replaying a recording's inputs from the same start on a fresh copy of the game reproduces every recorded memory snapshot (determinism, the basis of replay proof later).
  7. Records are immutable; the recording exposes them as a tuple.
- **Expected changes:** `src/ai_goblin_gamer/observation/{__init__,recording}.py`, `tests/unit/observation/test_recording.py`.
- **Test plan (written before the code):** baseline then 50 steps gives 51 contiguous records; inputs stored per frame; each memory snapshot equals a direct adapter read at that moment; screen every frame and every 5th frame; subset of regions; unknown region; adapter without frame advance or input refused; without screen: screen omitted by default and refused when asked; write log clean after recording; frame jump after `load_state` refused; step before start refused; replay of inputs on a fresh practice adapter reproduces every memory snapshot; records immutable; 600 frames with screens record in reasonable time (under 10 s on CI). Gates as usual.
- **Result (2026-12-01):** 18 new tests pass; full suite 613/613. ruff, format check, mypy strict clean. CI run 46707251160 on ba7198f green on all four jobs. No exclusions. 600 frames with screens record in about 0.04 s locally on the practice game.

### T-202 – Memory change detection
- **Objective:** generic tools that turn a recording into facts about how each memory byte behaved, as raw evidence for mapping (E-3). No game knowledge: only bytes, frames and inputs.
- **Scope:** `ai_goblin_gamer.observation.memory_changes`: `diff_memory`, `ByteChange`, `MemoryChanges` (per-region analysis over a recording). NumPy added as a dependency (DESIGN.md §7).
- **Acceptance criteria:**
  1. `diff_memory(before, after)` lists every changed byte (region, address, old, new) and refuses snapshots with different regions or sizes.
  2. `MemoryChanges` answers, for one region of a recording: how often each byte changed; which bytes never changed; which changed between any two records; which changed at a given step; which changed at all of a set of steps and nowhere else; which behave like steady counters (same step every frame, wrapping at 256); and each byte's value history, range and distinct values.
  3. Results are exact on hand-built recordings and consistent with a direct byte-by-byte comparison on a real (practice) recording.
  4. Analysing 600 frames of 2 KB is fast (well under a second).
- **Expected changes:** `pyproject.toml`, `src/ai_goblin_gamer/observation/memory_changes.py`, `tests/unit/observation/test_memory_changes.py`.
- **Test plan (written before the code):** hand-built recordings with known bytes (constant, counter, counter with wrap, a byte changing only at chosen steps, a byte changing at those steps and elsewhere, a two-value toggle); every query checked exactly; `diff_memory` normal, no change, region mismatch, size mismatch; index bounds checked; region not in recording refused; recording too short (one record) gives no changes and no counters; practice recording: change counts equal a brute-force comparison and at least one steady counter exists (no address assumed); 600×2 KB analysis under 1 s. Gates as usual.
- **Result (2026-12-01):** 18 new tests pass; full suite 631/631. Two CI failures fixed in the loop: (1) mypy on Python 3.11 runs with older NumPy type stubs and saw `Any` returned from `change_counts`; fixed with an explicit typed variable, checked locally against both NumPy versions. (2) A T-111 reconnect test asserted exactly two bridge sessions, but the fake bridge can land one extra connection on the closing port; the test now checks that a fresh session works (the requirement), not the incidental count. CI run 46709487600 on c74b7ee green on all four jobs. No exclusions.

### T-203 – Screen change detection
- **Objective:** generic tools that turn recorded screens into facts about what changed where: how much of the screen changed each step, the box around the change, which pixels never change, and big scene changes (transitions). No game knowledge.
- **Scope:** `ai_goblin_gamer.observation.screen_changes`: `diff_screens`, `ScreenDiff`, `ScreenChanges` (over the screens of a recording).
- **Acceptance criteria:**
  1. `diff_screens(a, b, tolerance)` gives the changed-pixel count, fraction and bounding box (or none), counting a pixel as changed only if some channel differs by more than the tolerance; screens of different sizes are refused.
  2. `ScreenChanges` (screens present in the recording only, paired by consecutive screens) gives per-pair changed fractions, the never-changing pixel mask, scene cuts above a threshold (and where the size changed), and the box that covers all motion.
  3. Exact on hand-built images; consistent with a brute-force pixel comparison on a practice recording; fast enough for 600 screens.
- **Expected changes:** `src/ai_goblin_gamer/observation/screen_changes.py`, `tests/unit/observation/test_screen_changes.py`.
- **Test plan (written before the code):** identical screens (no change, no box); one pixel; a moving square (box covers old and new position); tolerance hides small colour changes but not big ones; different sizes refused; bad tolerance refused; recording with screens every n-th frame pairs consecutive screens; static mask equals pixels never touched; a full-screen colour flip is a scene cut and a small move is not; size change counted as a cut; fewer than two screens gives no pairs; brute-force agreement and speed on a practice recording. Gates as usual.
- **Result (2026-12-01):** 11 new tests pass; full suite 642/642. Pixel counts agree with a brute-force byte comparison on a 600-frame practice recording, and the analysis runs well inside the 5 s budget. CI run 46710580416 on a2c0494 green on all four jobs. No exclusions.

### T-204 – Save-state experiment harness
- **Objective:** the controlled-experiment loop of DESIGN.md §3.2: save the game's state, play one variation, record what happens, load the state and repeat, so trials from the same moment can be compared and repeated. The harness never writes memory.
- **Scope:** `ai_goblin_gamer.observation.experiments`: `Experiment` (start state, `run`, `repeat`, `vary`, `restore`), `Trial`, `same_outcome`, `consistent`, `differences`. **Out of scope:** clean-history marks on save states (T-205), deciding what a difference means (E-3).
- **Acceptance criteria:**
  1. Each trial starts by loading the experiment's start state and records every frame (memory and screen) with the inputs played; the game is left at the trial's end and `restore()` returns it to the start.
  2. Repeating the same inputs gives identical recordings on a deterministic game, and `consistent` says so; varying the inputs shows which bytes differ, found by experiment alone.
  3. If loading the start state does not give back the same frame and memory as the first trial, the trial is refused (trials would not be comparable).
  4. Any memory write that happens while a trial runs is kept with that trial, so findings can later be marked as found with cheats.
  5. Needs save states (missing capability refused up front); bad inputs, labels, counts, steps and regions refused; adapter failures surface and the experiment still works afterwards.
- **Expected changes:** `src/ai_goblin_gamer/observation/experiments.py`, `tests/unit/observation/test_experiments.py`.
- **Test plan (written before the code):** practice adapter as a black box: trial frames, length, inputs and end position; restore; three repeats consistent with no differences; every button against doing nothing, at least one differs (no address assumed) and none differ at step 0, with `before` taken from the first trial; explicit start handle; no regions and no screen; empty trial; writes made during a trial kept (and none on a clean trial); a backend whose load does nothing refused by frame; a backend whose load restores wrong memory refused by memory; invalid inputs (string, bare button, non-buttons, unknown button, bad times, empty variations, bad label, bad start, unknown region, one-trial consistency, step out of range, bool step); no save-state capability; disconnect mid-experiment; injected load fault surfaces and the next trial works; different-length trials not the same outcome. Gates as usual.
- **Result (2026-12-01):** 14 new harness tests plus 1 regression test pass; full suite 657/657 (three local runs). One CI failure fixed in the loop: run 46711000878 failed on Ubuntu/3.11 because the mock EmuHawk logged a connection reset as a script error when the lab disconnected while it was sending a reply. The mock now treats a send after the lab hangs up as a lost connection (as `_response` already did for reads), with a regression test that fails without the fix, and `docs/bizhawk_bridge.md` gains a **[verify T-119]** item for the real EmuHawk. CI run 46711539031 on 89c8938 green on all four jobs. No exclusions.

### T-205 – Clean-history tracking
- **Objective:** DESIGN.md §3.5 "A clean start": the session and every save state record whether anything was ever written into the game on the way to it, so a later challenge run can only count from a clean start. Tracked in the adapter base class, beside the write log, so every adapter gets it and nothing can bypass it.
- **Scope:** `ai_goblin_gamer.adapters.base`: `History` (writes on the way to a state, `from_power_on`, `clean`, `clean_start`), `EmulatorAdapter.history`, `EmulatorAdapter.state_history(handle)`, history carried through `write_memory`, `save_state` and `load_state`; a contract check for every adapter. **Out of scope:** power-on (E-5; until then no state claims `from_power_on`, so nothing is a clean start yet, which is the honest answer); the referee.
- **Acceptance criteria:**
  1. Session: the write log is the session's history; loading a clean save state never makes the session clean again.
  2. Live timeline: starts with no writes and `from_power_on` False on connect (the past before connecting is unknown); every write attempt (logged, even if the emulator then fails it) taints it.
  3. Save states: each records the timeline's history when saved; a state saved after a write stays tainted forever; loading a state makes the live history that state's history (loading a clean state after cheating gives a clean timeline again, because the game really is back in an unwritten state).
  4. A state not saved during this connection can't be loaded or asked about (its history is unknown), refused before the emulator is asked. Reconnecting forgets all states.
  5. A load that fails part-way leaves a history carrying both timelines' writes and no power-on claim.
  6. `clean_start` is true only for `from_power_on` and no writes; `History` validates its fields.
  7. The contract suite checks the behaviour on every adapter (practice, fake bridge, real Lua under mock EmuHawk).
- **Expected changes:** `src/ai_goblin_gamer/adapters/base.py`, `src/ai_goblin_gamer/adapters/__init__.py`, `tests/unit/adapters/test_history.py`, `tests/contract/adapter_contract.py`, ARCHITECTURE.md decision A-009.
- **Test plan (written before the code):** fake adapter: fresh connection clean and not from power-on; write taints the timeline and the log; save before/after a write records clean/tainted; load clean state after writes gives clean timeline, session still tainted; load tainted state taints the timeline; chains (save A clean, write, save B, load A, save C → C clean); failed write (backend raises) still taints; failed load merges both histories without duplicates; unknown handle and handle from before a reconnect refused without a backend call; history needs a connection; `History` validation and `clean_start` truth table; histories are immutable snapshots (later writes don't change an earlier state's history). Contract: save, write, save, load first → clean; load second → tainted; skipped parts require the capability error as usual. Gates as usual.
- **Result (2026-12-01):** 11 unit tests and the new contract check (run on all 6 contract adapters) pass; full suite 674/674. Decision A-009 recorded. CI run 46712192006 on 364dba5 green on all four jobs. No exclusions. Known limitation, by design: until power-on exists (E-5) no state has `clean_start`, so no challenge run can count yet; that is the honest answer, not a gap in the check.

### T-300 – Layer import check and write chokepoint check
- **Objective:** ARCHITECTURE.md §1 promised an automated import check "added with the first layer that has dependents"; observation and ui already depend on lower layers and the check was never added. Add it now, before the understanding layer exists, together with a check that nothing but the cheat system calls memory writes (CLAUDE.md §2b, §5).
- **Scope:** `tests/unit/test_layers.py` (a static check over `src/ai_goblin_gamer` using `ast`); ARCHITECTURE.md §1 updated with the exact rules (storage may use only core; layers 3–8 may use storage; `cli`/`__main__` sit on top). No product code changes expected.
- **Acceptance criteria:**
  1. The build fails on any import from a lower layer to a higher one, any import of storage from layers 1–2, any storage import above core, any relative import, and any import of a subpackage the layer table doesn't know.
  2. The build fails if anything outside `adapters/` (which defines it) and `cheats/` calls `write_memory`, or anything outside `adapters/` calls `_do_write_memory`.
  3. Imports anywhere in a file count (inside functions, `TYPE_CHECKING` blocks, `import a.b as c`).
  4. The current tree passes.
- **Expected changes:** `tests/unit/test_layers.py`, `ARCHITECTURE.md`.
- **Test plan (written before the code):** the checker is tested on synthetic sources: allowed downward and same-layer imports pass; an upward import, a function-level upward import, `import ai_goblin_gamer.ui as x` from observation, a relative import, an unknown subpackage, storage importing observation, adapters importing storage, a `write_memory` call in observation, `_do_write_memory` in cheats all fail with a message naming file and import; a `write_memory` call in cheats passes. Then the real tree is checked. Gates as usual.
- **Result (2026-12-01):** 23 new tests pass (22 on the checker with synthetic sources, 1 on the real tree); full suite 697/697. A planted upward import in `observation/` was caught with a message naming the file and line, then removed. The current tree has no violations. CI run 46712831068 on bc5ab98 green on all four jobs. No exclusions.

### T-301 – Findings, confidence levels and evidence trails
- **Objective:** the types every later finding is built from (DESIGN.md §2, §3.3; CLAUDE.md §4): a finding can't exist without an evidence trail, its confidence can't exceed what the evidence allows, a person's judgement is kept beside the evidence and never counts as evidence, and anything found only with cheats is marked.
- **Scope:** new layer package `ai_goblin_gamer.understanding`, module `findings`: `Confidence` (ordered enum: confirmed, high, medium, guess, unknown), `EvidenceKind`, `Evidence`, `allowed_confidence`, `Verdict`, `Judgement`, `Finding`. **Out of scope:** saving and loading (T-302), producing findings from the game (T-303+).
- **Acceptance criteria:**
  1. A finding with no evidence is refused, whatever its confidence (an "unknown" finding's evidence describes the search).
  2. Confidence rules, enforced on construction: confirmed needs at least two supporting experiment trials and no contradiction; high needs at least two pieces of supporting evidence and no contradiction; any contradiction caps at medium; only contradicting evidence caps at guess. Asking for more is refused with a plain message.
  3. Evidence is validated: kind, non-empty summary, frames, trial count (experiments need ≥1), save-state evidence names its state, flags are booleans, details are plain data (copied and frozen, finite numbers only).
  4. Judgements (agree, correct with a note, reject) never change confidence or evidence. Adding evidence never raises confidence by itself; a contradiction lowers it to what the evidence still allows.
  5. `found_with_cheats` is true while all supporting evidence was gathered with cheats, and clears once evidence without cheats is added.
  6. All types are immutable; the new package respects the layer check.
- **Expected changes:** `src/ai_goblin_gamer/understanding/__init__.py`, `src/ai_goblin_gamer/understanding/findings.py`, `tests/unit/understanding/test_findings.py`.
- **Test plan (written before the code):** confidence ordering and ranks; `allowed_confidence` table (one observation, two observations, one experiment with one trial, one with two trials, two experiments with one trial each, contradictions, only contradictions, contradicting experiments not counted); finding refused without evidence (every level) and above its allowed level; unknown always allowed with evidence; evidence validation for each field including nested and non-finite details; details frozen (mutating the source dict doesn't change it; result is read-only); judgement rules and that judging keeps confidence; `with_evidence` keeps confidence, can be raised explicitly within limits, is lowered by a contradiction, refused above limits; found-with-cheats set and cleared; immutability. Gates as usual.
- **Result (2026-12-01):** 58 new tests pass; full suite 755/755; the new `understanding` package passes the T-300 layer check. CI run 46713294912 on c06f37b green on all four jobs. No exclusions.

### T-302 – The notebook
- **Objective:** DESIGN.md §4: one notebook per game, stored locally and identified by the game's hash, so the next session starts where the last one stopped; export and import, where an import is accepted only if every finding carries a valid evidence trail, and imported findings stay marked until the lab sees the same thing itself.
- **Scope:** new `ai_goblin_gamer.storage` package: `GameStore` (one SQLite file per game in a folder, plain JSON records by kind and key, format and game checks), `default_folder()`; `StorageError` in core; `ai_goblin_gamer.understanding.notebook`: `Notebook` (record, get, iterate, save, load, export, import) and finding/evidence record conversion. Findings only; cheats, finish signals and runs join the notebook in their own epics.
- **Acceptance criteria:**
  1. Save then load gives back equal findings (evidence, details, judgements, flags), in a file named by the game key; a second game gets its own file; reopening works across processes (a new store object on the same folder).
  2. Loading rebuilds every finding through its constructor: a record without evidence, with confidence above its evidence, or otherwise damaged is refused with `StorageError` naming the finding. A file for another game or another format is refused.
  3. Saving replaces the stored findings in one transaction (a failure keeps the old ones).
  4. Export writes one JSON file; import accepts it only for the same game and only if every finding is valid (all or nothing), marks them imported, and never replaces a finding the lab already holds. When the lab later records its own finding with the same claim, the evidence is merged and the imported mark is dropped.
  5. Storage only uses core (layer check); records must be plain JSON (non-finite numbers and other objects refused); kind and key must be non-empty text.
  6. The default folder is the user's local application data folder (LOCALAPPDATA on Windows, XDG data home elsewhere), never the emulator's or the game's folders.
- **Expected changes:** `src/ai_goblin_gamer/core/errors.py`, `src/ai_goblin_gamer/core/__init__.py`, `src/ai_goblin_gamer/storage/__init__.py`, `src/ai_goblin_gamer/storage/store.py`, `src/ai_goblin_gamer/understanding/notebook.py`, `src/ai_goblin_gamer/understanding/__init__.py`, `tests/unit/storage/test_store.py`, `tests/unit/understanding/test_notebook.py`.
- **Test plan (written before the code):** store: put/get/all/delete, replace, missing key, put_all replaces kind and leaves other kinds, unicode keys, invalid kind/key/record (NaN, object, non-mapping), reopen from a new object, another game's file refused, unknown format refused, damaged JSON body and non-object body refused, failed `put_all` (invalid record part-way) keeps the old records, unwritable folder raises `StorageError`, default folder per platform via environment. Notebook: record/get/iterate sorted; replace by subject; save/load round trip with full evidence detail; tampered records (no evidence, confidence raised, unknown enum value, missing field, wrong subject key) refused; store of another game refused; export/import round trip into a fresh notebook (marked imported); import all-or-nothing with one bad finding; import of another game, bad format, unreadable file, not JSON, wrong shape; import skips subjects already held; recording the lab's own matching finding merges evidence and clears the mark, a different claim replaces it. Gates as usual.
- **Result (2026-12-01):** 56 new tests pass (27 storage, 29 notebook); full suite 811/811; storage passes the layer check (core only). Found in the loop: a failed open leaked the SQLite connection (caught by pytest's unraisable-exception check); the store now closes it on every failure path. CI run 46714055682 on 73d593b green on all four jobs. No exclusions.

### T-303 – Candidate values
- **Objective:** DESIGN.md §3.2 and §9 Phase 3, "find candidate values (counters, bounded values, multi-byte numbers)": turn a recording into a short list of memory values worth testing, each as a finding with its evidence. No game knowledge: only how bytes behaved.
- **Scope:** `ai_goblin_gamer.understanding.candidates`: `CandidateKind` (counter, number, bounded), `Candidate` (region, address, size, byte order, behaviour, change frames) with `to_finding()`, and `find_candidates(recording, region)`. Naming what a value *means* (lives, health) needs experiments and events, so it is out of scope here (T-304 to T-307).
- **Acceptance criteria:**
  1. **Counters:** a byte whose every change is the same step (wrap-aware, so 255 to 0 counts as +1) over at least three changes; the claim says up or down, the step, and how often (every frame, every N frames, or irregularly).
  2. **Multi-byte numbers:** adjacent bytes that move as one number: the lower byte visibly carries into the higher one at least once, and the higher byte never makes the number jump further than the lower byte alone does (or, if the higher byte moves on every change, the number moves at a steady rate). Links chain into 3- and 4-byte numbers (longer runs are cut without sharing bytes); both byte orders; reported once as one number (its bytes aren't also listed alone), with the combined range. *(Revised during implementation, see Result.)*
  3. **Bounded values:** any other byte that changed, with its range and, for up to eight values, the values themselves.
  4. Constant bytes are not candidates. Every candidate becomes a finding at medium confidence (one recording, not yet tested directly) whose recording evidence carries the frames of its first changes and the raw details (region, address, size, byte order, values).
  5. Exact on hand-built recordings; on the practice game (as a black box) every result is a valid finding and the same recording gives the same results; 600 frames of 2 KB analysed in well under a second.
- **Expected changes:** `src/ai_goblin_gamer/understanding/candidates.py`, `src/ai_goblin_gamer/understanding/__init__.py`, `tests/unit/understanding/test_candidates.py`.
- **Test plan (written before the code):** hand-built region with: a constant; a frame counter that wraps; a down-counter every 4 frames; an irregular up-counter; a step-2 counter; a byte with only two changes (not a counter, a bounded value); a two-value toggle; a ranged value with many values; a little-endian 16-bit number climbing past a carry; a big-endian 16-bit number falling past a borrow; a 3-byte little-endian number; a high byte that jumps without carries (not linked); each checked exactly (kind, size, order, step, interval, range, values, claim text, evidence frames and details). Edge cases: one-record recording (no candidates), region not recorded, unknown region. Practice game: deterministic, all valid findings at medium, nothing reported for constant bytes (checked against the recording itself). Performance 600×2 KB under 1 s. Gates as usual.
- **Result (2026-12-01):** 14 new tests pass; full suite 825/825. Two things changed in the loop. (1) The first multi-byte rule (the high byte moves by exactly ±1 when the low byte wraps) missed numbers that grow by more than 128 per change, such as a score jumping by hundreds, which the 3-byte test exposed. It was replaced by a rule on the pair read as one number (a visible carry, and the high byte never makes the number jump further than the low byte alone does, or a steady rate when both always move), which also rejects neighbours that reset each other; two tests were added for that and for numbers with varying speed and pauses. Criterion 2 was revised to match (stronger, not weaker). (2) CI run 46715190011 failed mypy on Windows/Python 3.11 (older NumPy stubs); fixed with an explicit array type, and from now on mypy and the suite are also run locally under Python 3.11 before pushing. CI run 46716033303 on 4b23409 green on all four jobs. No exclusions.

### T-304 – Controls by experiment
- **Objective:** DESIGN.md §3.2 "Controls: what each button does in each situation" and §9 "link buttons to effects by experiment": from one moment (a save state), play nothing, a tap of each button and each button held, repeat each, and compare with doing nothing. Only effects that repeat exactly are kept.
- **Scope:** `ai_goblin_gamer.understanding.controls`: `Press` (tap, hold), `ControlEffect` (end-of-trial byte differences, every byte that differed at any frame, share of the final screen that differs, frames until the first difference, repeatable or not; `affected(candidates)`, `to_finding()`), `learn_controls(adapter, regions, frames, repeats, buttons)`. Small additions to the T-204 harness so this scales to real games: `Experiment(screen_every=..., keep=...)` (capture the screen only every n frames; don't keep finished trials). **Out of scope:** button combinations and sequences (special moves) and what a change *means* (T-305 to T-307).
- **Acceptance criteria:**
  1. For every reported button and both presses, the effect compared with doing nothing from the same save state: bytes different at the end, bytes different at any frame, final-screen share, and frames to first difference.
  2. Every variation, including doing nothing, is played at least twice; if any of them don't repeat exactly, the effect is reported as not known (unknown confidence, contradicting evidence) rather than guessed.
  3. A repeatable effect becomes a confirmed finding (repeated experiment) with the save state, trial count and raw differences as evidence; "made no difference within N frames" is also a confirmed finding.
  4. `affected(candidates)` names the candidate values (T-303) a button moved.
  5. The game is put back at the starting moment afterwards, also when something fails (the original error is kept). Invalid frames, repeats and buttons are refused before anything is played; needs input and save states.
  6. `Experiment(screen_every=n)` records screens only every n-th frame (and the start); `keep=False` keeps no finished trials.
- **Expected changes:** `src/ai_goblin_gamer/observation/experiments.py`, `src/ai_goblin_gamer/understanding/controls.py`, `src/ai_goblin_gamer/understanding/__init__.py`, `tests/unit/observation/test_experiments.py`, `tests/unit/understanding/test_controls.py`.
- **Test plan (written before the code):** a scripted test adapter (a tiny deterministic game defined in the test, so exact effects are known): one button that moves a byte while held, one that sets a byte for a few frames then it returns (differs mid-trial, not at the end), one that changes the screen only, one that does nothing, one whose effect varies between repeats (made non-deterministic on purpose) and a game that varies even with nothing pressed; each effect and finding checked exactly (claims, confidence, evidence state and trials, details). `affected` with candidates over the moved bytes and not others. Restored afterwards (frame and memory), also after an injected failure mid-way (original error raised). Invalid frames/repeats/buttons refused with no trial played; missing save-state capability. Practice game black box: some button does something from a playing moment, all findings valid, results repeat. Experiment additions: screen_every pattern, keep=False. Gates as usual (both Python versions locally).
- **Result (2026-12-01):** 18 controls tests and 1 harness test pass; full suite 844/844 on Python 3.11 and 3.13 locally. Tested against a tiny scripted game defined in the test (so exact effects are known) and the practice game as a black box; the practice run left the write log clean. CI run 46716735647 on 8f1440b green on all four jobs. No exclusions.

### T-305 – Events
- **Objective:** DESIGN.md §3.2 "Events" (getting hit, losing a life, collecting something, finishing a level, game over, the ending), found without knowing the game: moments when values that usually hold still change, or the screen cuts to a new scene, grouped into kinds of event by what changed and which way, and kept when they repeat.
- **Scope:** `ai_goblin_gamer.understanding.events`: `candidate_series` (a candidate's value at every record, any size and byte order), `Change`, `Occurrence`, `EventKind` (signature, occurrences, `to_finding()`), `find_events(recording, candidates, screen_threshold, window, rare)`. Naming events ("lost a life") needs relationships and experiments (T-306, T-307), so it is out of scope.
- **Acceptance criteria:**
  1. Event sources are candidates that change rarely (in at most `rare` of steps, default 10%) and aren't clock-like (regular counters are excluded), plus screen scene cuts when the recording has screens.
  2. Changes within `window` frames of each other (default 2) form one occurrence; an occurrence's signature is which values went up or down (and whether the screen cut). Occurrences with the same signature form one event kind.
  3. Each event kind becomes a finding with one recording evidence per occurrence (frames, before and after values): seen once is medium, seen at least twice is high. Claims are plain language ("RAM 0x0030 goes down and RAM 0x0031 goes up at the same moment, seen 3 times").
  4. Exact on hand-built recordings; deterministic; the practice game (black box) gives valid findings.
- **Expected changes:** `src/ai_goblin_gamer/understanding/events.py`, `src/ai_goblin_gamer/understanding/__init__.py`, `tests/unit/understanding/test_events.py`.
- **Test plan (written before the code):** `candidate_series` for 1-byte, 2-byte little/big, 3-byte numbers equals the values built in; hand-built recording with: a value that drops at frames 50, 120, 200 together with another that jumps back up at the same moments (one kind seen 3 times); a value that rises once alone (one kind, once); changes 1 frame apart merged and 5 frames apart not; a frame counter and a regular timer ignored; a frequently changing value ignored; screen scene cut at one moment joined with a simultaneous value change; findings' confidence, evidence count, frames and details, claim text; invalid window, rare, threshold and foreign candidates refused; empty recording. Practice game black box: deterministic, all findings valid. Gates as usual (both Pythons).
- **Result (2026-12-01):** 16 new tests pass; full suite 860/860 on Python 3.11 and 3.13 locally. One test-data mistake fixed in the loop (a toggle in the hand-built recording changed more often than intended, so it, not the drop, was the most frequent kind; the data was corrected and the toggle's own occurrences are now asserted too). CI run 46717368436 on 6c6d136 green on all four jobs. No exclusions.

### T-306 – Relationships
- **Objective:** DESIGN.md §3.2 "Relationships: which events cause which changes (hit by an enemy, then health goes down; health reaches zero, then a life is lost)". From the events of T-305: which kinds of event reliably follow which, and which happen exactly when some value is at its limit.
- **Decision (recorded here and in ARCHITECTURE.md A-010):** the row said "checked by experiment". Without writing memory, the only intervention is changing inputs, which can't target a value; setting a value and watching what follows is what cheats are for (DESIGN.md §3.4). So here a relationship is kept only if it holds in every recording given, with no contradiction, and its confidence is capped at high (observation, not intervention). Checking relationships by setting values is added to E-4 (cheats) as its own task. Nothing is weakened: no relationship is ever marked confirmed without an experiment.
- **Scope:** `ai_goblin_gamer.understanding.relationships`: `RelationKind` (follows, at limit), `Relationship` (`to_finding()`), `find_relationships(observations, candidates, within)` over one or more (recording, event kinds) pairs.
- **Acceptance criteria:**
  1. **Follows:** kind B follows kind A when every occurrence of A (that has room before the recording ends) is followed by B within `within` frames (default 60), A happened at least twice across the recordings, and at least half of B's occurrences come right after an A (so a B that happens all the time isn't credited to A). Delays are reported.
  2. **At a limit:** kind B happens when value X is at its lowest (or highest) value when, at the frame before every occurrence of B (at least two), X held that same value, X took at least two values, and X is at that value in at most a quarter of all frames.
  3. One contradiction anywhere (an A not followed by B with room to see it) means the relationship isn't reported.
  4. Each relationship becomes a finding with one recording evidence per supporting pair (frames and values), high confidence (two or more) and plain-language claims.
  5. Exact on hand-built recordings; works across several recordings; deterministic on the practice game (black box) with valid findings.
- **Expected changes:** `src/ai_goblin_gamer/understanding/relationships.py`, `src/ai_goblin_gamer/understanding/__init__.py`, `tests/unit/understanding/test_relationships.py`, `ARCHITECTURE.md`, this tracker (new E-4 task line).
- **Test plan (written before the code):** hand-built "health/lives" recording: health drops at hits; when it reaches 0, a frame later lives drop and health refills: expects "lives drop follows health drop" not reported (not every health drop is followed), "lives drop happens when health is at its lowest (0)" reported, and "health refill follows" pattern checked; a follows pair with delays 10, 12, 11; a B that happens every 20 frames not credited; contradiction in a second recording removes the relationship; an A too close to the end isn't a contradiction; values at the limit too often (a flag that is mostly at its minimum) not credited; claims, evidence and confidence exact; invalid within and inputs refused. Practice game: two recordings with different inputs, deterministic, valid findings. Gates as usual (both Pythons).
- **Result (2026-12-01):** 9 new tests pass; full suite 869/869 on Python 3.11 and 3.13 locally. Found in the loop: test values that stepped at a steady interval were (correctly) treated as clocks and not events; the test data now uses irregular moments, with a comment saying why. Decision A-010 recorded; E-4 gains "checking relationships by setting values". CI run 46718328531 on a5093c9 green on all four jobs. No exclusions.

### T-307 – Mapping session
- **Objective:** put Phase 3 together: on a connected game, from the current moment, the lab plays (with its own inputs only), finds candidate values, events and relationships, tries every button, and records everything in the game's notebook with its evidence, saying plainly what it did not find.
- **Scope:** `ai_goblin_gamer.understanding.mapping`: `MappingSettings`, `MappingReport`, `map_game(adapter, notebook, settings)`; `Finding.marked_with_cheats()` in findings. **Out of scope:** the Map view (E-6), naming values from relationships (needs cheats, E-4), saving the notebook to disk (the caller does it with T-302).
- **Acceptance criteria:**
  1. Refuses a notebook for another game. Needs input, frame advance, memory reading and save states.
  2. Which regions to watch is decided by observation: a short probe from the start state; regions that didn't change at all are skipped and listed in the report (so a large read-only region isn't recorded every frame).
  3. Plays `plays` independent explorations from the same start state with lab-chosen inputs (seeded, so a session is repeatable), then finds candidates (from the first play), events (each play) and relationships (across all plays), and runs the controls experiment.
  4. Every result is recorded in the notebook as a finding with evidence; for candidates, events and relationships, finding none is recorded as an "unknown" finding describing the search. If the timeline had memory writes before or during the session, every piece of evidence is marked as gathered with cheats.
  5. The game is put back at the start afterwards, also on failure (original error kept); no memory is written by the session.
  6. Deterministic: the same game, moment and settings give the same findings.
- **Expected changes:** `src/ai_goblin_gamer/understanding/mapping.py`, `src/ai_goblin_gamer/understanding/findings.py`, `src/ai_goblin_gamer/understanding/__init__.py`, `tests/unit/understanding/test_mapping.py`, `tests/unit/understanding/test_findings.py`.
- **Test plan (written before the code):** practice game (black box): findings of every kind recorded, controls confirmed, all evidence valid, game restored (frame and memory), write log unchanged, deterministic across two sessions, notebook saves and loads; another game's notebook refused; missing capabilities refused; invalid settings refused; a scripted game where nothing ever changes: unknown findings for candidates, events and relationships and "made no difference" controls; probe skips a region that never changes and lists it; a timeline with an earlier write marks all evidence with cheats (and `found_with_cheats`); failure mid-session restores and re-raises. `marked_with_cheats` unit tests. Gates as usual (both Pythons).
- **Result (2026-12-01):** 21 mapping tests and 1 findings test pass; full suite 891/891 on Python 3.11 and 3.13 locally. A full default session on the practice game (black box) recorded 24 candidate values, 12 kinds of event, 18 relationships and 8 confirmed control findings, left the game where it was and wrote nothing. Changed in the loop: the probe first recorded every region every frame, which on a real emulator would re-read a large ROM region 120 times; it now reads each region three times, and exploration captures the screen every 4 frames. Known limit: event findings come from the first exploration only (relationships use all of them). CI run 46719092561 on 91a9a7b green on all four jobs. No exclusions.

### T-401 – Cheat model
- **Objective:** DESIGN.md §3.4 kinds and rules of cheats as types: hold a value, set a value once, lock a switch; every cheat made from one of the lab's own findings (never an imported one) and records which; untested until a test says it works or fails, and the result carries the test's evidence. Saved with the game's notebook file.
- **Scope:** new layer package `ai_goblin_gamer.cheats`, module `model`: `CheatKind`, `CheatStatus`, `Cheat` (`make_cheat(finding, ...)`, `tested(...)`), record conversion and `save_cheats`/`load_cheats` through `GameStore` (kind `cheat`). **Out of scope:** writing anything (T-402), choosing cheats (T-403), running tests (T-404).
- **Acceptance criteria:**
  1. A cheat names its kind, region, address, the bytes it writes, a plain description, and the finding it was made from; ids are short safe names and unique per game.
  2. `make_cheat` refuses anything but a finding, an imported finding (the lab only uses cheats it made itself), a finding at "unknown" confidence, empty or oversized data (more than 8 bytes), negative addresses and bad ids.
  3. A new cheat is untested. `tested(works, evidence)` needs experiment evidence (at least one trial); "works" needs all of it supporting, "failed" needs some contradicting. Status can't be set any other way.
  4. Cheats save to and load from the game's store; damaged records are refused with `StorageError`; a loaded cheat keeps its status and test evidence.
  5. The package passes the layer check (cheats may use understanding, observation, adapters, core and storage).
- **Expected changes:** `src/ai_goblin_gamer/cheats/__init__.py`, `src/ai_goblin_gamer/cheats/model.py`, `src/ai_goblin_gamer/understanding/notebook.py` (evidence record helpers made public for reuse), `tests/unit/cheats/test_model.py`.
- **Test plan (written before the code):** make each kind from a finding; description, subject and defaults; each refusal in criterion 2; tested works/failed with matching evidence; mismatches refused (works with a contradiction, failed with only support, non-experiment evidence, no evidence); immutability; save/load round trip including status and evidence; damaged records (bad kind, bad hex data, missing finding, status without evidence); duplicate ids on save refused. Gates as usual (both Pythons).
- **Result (2026-12-01):** 36 new tests pass; full suite 927/927 on Python 3.11 and 3.13 locally; the new `cheats` package passes the layer check. Ruff's argument limit now counts only positional arguments strictly (5); keyword-only options may go to 8, recorded in `pyproject.toml`, and two `noqa` comments it made unnecessary were removed. CI run 46719916973 on 7aca492 green on all four jobs. No exclusions.

### T-402 – Cheat engine
- **Objective:** DESIGN.md §3.4 and CLAUDE.md §5/§6: the one place that writes game memory. It switches cheats on and off, writes set-once cheats once and hold/lock cheats before every frame whoever advances the game, logs every write under the cheat's name, and can turn everything off and *verify* it is off before a counted run.
- **Scope:** `EmulatorAdapter` gains per-frame hooks (`add_frame_hook`, `remove_frame_hook`, `frame_hooks`; with hooks, `advance_frames(n)` runs n single frames with the hooks before each; hooks are cleared on connect). `ai_goblin_gamer.cheats.engine`: `CheatEngine` (`switch_on`, `switch_off`, `all_off`, `verify_off`, `active`, `any_on`, listeners for the "CHEATS ARE ON" banner), `CheatsOff` proof, `CheatsOnError`. Contract suite: hooks behave the same on every adapter.
- **Acceptance criteria:**
  1. Needs memory writing; without it, a plain `CapabilityError` ("no cheats on an emulator that can't write memory").
  2. Switching on checks the region is writable and the bytes fit before anything is written; a failed cheat is refused; untested cheats are allowed (they must be, to be tested).
  3. Set-once: written once, at once; never active afterwards. Hold and lock: written at once and then before every frame, however frames are advanced (including by the recorder and experiments). Every write carries `cheat:<id>` as its source.
  4. `all_off()` stops all writing and returns a proof (frame and write count). `verify_off(proof)` passes only if nothing is active, no frame hook of any kind is registered on the adapter, and not a single write happened since the proof; otherwise `CheatsOnError` saying what is wrong.
  5. Listeners hear every change of "any cheat on" (for the banner). Reconnecting the adapter drops all hooks, and the engine then reports nothing active.
  6. Writes taint the clean history exactly as T-205 says (the engine uses the logged write path only).
- **Expected changes:** `src/ai_goblin_gamer/adapters/base.py`, `src/ai_goblin_gamer/cheats/engine.py`, `src/ai_goblin_gamer/cheats/__init__.py`, `tests/unit/adapters/test_frame_hooks.py`, `tests/contract/adapter_contract.py`, `tests/unit/cheats/test_engine.py`.
- **Test plan (written before the code):** hooks: order, every frame for n frames, no hooks gives one bulk call, duplicate refused, non-callable refused, remove, cleared on connect, hook error propagates, contract check on all adapters. Engine (scripted game whose byte drops every frame): hold keeps it at the value at the start of every frame over 50 frames advanced in several ways (advance_frames(n), recorder steps, experiment trials); set-once written once; lock; sources; write log length exact; refusals (read-only region, out of range, too long for region end, failed cheat, non-cheat, not connected); switch_off one of two; all_off stops writes; verify_off passes, and fails for: an active cheat, a foreign frame hook, a write after the proof; listeners get on/off transitions only; reconnect drops cheats; history tainted. Gates as usual (both Pythons).
- **Result (2026-12-01):** 27 new tests pass (6 frame-hook unit tests, the new contract check on all 6 contract adapters, 15 engine tests); full suite 954/954 on Python 3.11 and 3.13 locally. Hold cheats were shown to apply at the start of every frame whether the game is advanced directly, by the recorder or by an experiment. CI run 46720770102 on 09d3bb2 green on all four jobs. No exclusions.

### T-403 – Cheat proposals
- **Objective:** DESIGN.md §3.4: the lab builds cheats from its own findings: hold a value (keep it at its highest or lowest seen value, freeze a counter), set a value once, lock a switch; plus, from relationships "B happens when X is at its limit", a set-once cheat that puts X at that limit (used by T-406 to check the relationship by setting the value).
- **Decision (A-011):** DESIGN.md §3.4 opens with "builds cheats from its own confirmed findings", while its rules say "a cheat is made from a finding" and "is tested before it is trusted". A value finding from watching is at most high, and the experiment that confirms what writing it does *is* the cheat test. So proposals come from the lab's own findings at medium or above, start untested, and are never used for exploring until their test (T-404, an experiment from a save state) says they work. Imported findings, "not found" findings and findings found only with cheats are never used.
- **Scope:** `ai_goblin_gamer.cheats.proposals`: `propose_cheats(findings)`; relationship findings gain the value's subject in their evidence details (T-306 module) so the value can be found.
- **Acceptance criteria:**
  1. From a candidate finding: a two-value switch gives a lock at each value; another bounded value or a number gives hold-at-highest and hold-at-lowest (numbers also a set-once to the highest); a counter gives a hold that freezes it at its first seen value. Sizes and byte orders are encoded exactly.
  2. From an "at its limit" relationship: a set-once cheat putting the value at that limit, made from the relationship finding, when the value's own candidate finding is present.
  3. Never from imported, unknown or found-with-cheats findings, or findings below medium; findings without the needed details are skipped, not guessed.
  4. Ids are safe, stable and unique; descriptions are plain ("keep RAM 0x0035 at 3, its highest seen value"); every cheat is untested and names its finding.
- **Expected changes:** `src/ai_goblin_gamer/cheats/proposals.py`, `src/ai_goblin_gamer/cheats/__init__.py`, `src/ai_goblin_gamer/understanding/relationships.py`, `tests/unit/cheats/test_proposals.py`, ARCHITECTURE.md A-011.
- **Test plan (written before the code):** candidate findings built by T-303 from hand-made recordings (switch, bounded, 2-byte little and big numbers, counter) give exactly the expected cheats (kind, address, bytes, description, finding); relationship finding from T-306 gives the set-once at the limit; refusals for imported, unknown, found-with-cheats, guess-level findings and findings lacking details; stable ids across runs and no duplicates; the practice game's mapping notebook gives valid proposals whose bytes fit their regions. Gates as usual (both Pythons).
- **Result (2026-12-01):** 10 new tests pass; full suite 964/964 on Python 3.11 and 3.13 locally. On the practice game, a mapping session's notebook gave proposals that all fit their regions and name findings in the notebook, with nothing written. Decision A-011 recorded. CI run 46721614162 on 831a5c7 green on all four jobs. No exclusions.

### T-404 – Cheat testing
- **Objective:** DESIGN.md §3.4 "a cheat is tested before it is trusted: the lab plays the same moment from a save state with and without it, and checks it does what it claims". The result (works or failed) carries the test as experiment evidence; a test whose plays don't repeat decides nothing.
- **Scope:** `ai_goblin_gamer.cheats.testing`: `CheatTest` and `try_cheat(adapter, engine, cheat, frames, repeats, inputs)` (not named `test_*`, so test runners never mistake it for a test).
- **Acceptance criteria:**
  1. From one save state, the same inputs are played `repeats` times without the cheat and `repeats` times with it (switched on right after the state is loaded). Other cheats must be off first.
  2. Hold and lock work when, after at least 90% of the frames, every byte is at the cheat's value or within the largest change that byte made in one frame without the cheat (the cheat writes before each frame and the game may still move the value during it; a mirror the game overwrites from elsewhere is far off and fails); set-once works when, after the first frame, the value is the one set or differs from the play without the cheat (the game took it, rather than putting the old value straight back).
  3. If the plays without, or the plays with, don't repeat exactly, the result is "can't tell", the cheat stays untested, and the reason says so.
  4. The result is a cheat with status works or failed and one experiment evidence (trials, save state, frames, the share held or the values seen), marked gathered with cheats, plus a plain reason.
  5. Afterwards every cheat is off and the game is back at the starting moment with the starting history (so a clean start stays clean); also on failure, keeping the original error.
- **Expected changes:** `src/ai_goblin_gamer/cheats/testing.py`, `src/ai_goblin_gamer/cheats/__init__.py`, `tests/unit/cheats/test_testing.py`.
- **Test plan (written before the code):** scripted game with: a draining byte (hold works), a mirror byte the game copies from a master byte every frame (hold fails), a byte the game resets to 0 every frame (set-once fails), a counter (set-once works, differs afterwards), a noisy byte making plays differ (can't tell); evidence and reasons exact; history clean after testing from a clean start; engine off and state restored; refusals (other cheat on, bad frames/repeats, non-cheat); error mid-test restores and re-raises; practice game: proposals from a mapping session tested, every result valid and the write log only has `cheat:` sources. Gates as usual (both Pythons).
- **Result (2026-12-01):** 10 new tests pass; full suite 974/974 on Python 3.11 and 3.13 locally. Changed in the loop: the first hold rule (the game shows the exact value after the frame) failed a hold that plainly works, because a hold writes before each frame and the game may move the value during it; the rule now allows each byte the largest change it made in one frame without the cheat, which still fails a mirror the game overwrites from elsewhere. Criterion 2 was updated to say so. On the practice game, proposals from a mapping session were tested, some worked, every write was a `cheat:` write, and the game ended back on its clean timeline. CI run 46722418670 on 58adcd9 green on all four jobs. No exclusions.

### T-405 – Exploring with cheats; rechecking without
- **Objective:** DESIGN.md §3.4: use cheats that tested as working to get further and see more, mark everything learned that way as *found with cheats*, and later check it again without cheats from a clean start, removing the mark where the clean look agrees.
- **Scope:** `ai_goblin_gamer.cheats.exploring`: `explore_with_cheats(adapter, engine, notebook, cheats, settings)` and `recheck_without_cheats(adapter, engine, notebook, clean_start, settings)` returning a `Recheck` (cleared, still marked, reason).
- **Acceptance criteria:**
  1. Exploring uses only cheats whose test says they work (untested or failed refused before anything runs); it switches them on, runs a mapping session (T-307) and always switches everything off afterwards; every finding recorded is marked found with cheats, and a finding the notebook already holds without cheats is never replaced by one seen with them.
  2. Rechecking refuses unless no cheat is on and the given start state has a clean history (T-205); it runs a mapping session from that state into a scratch notebook, and for each finding in the notebook still marked, if the clean session found the same subject with the same claim, the clean evidence is added (which clears the mark); others stay marked and are listed.
  3. Both put the game back where it was; rechecking writes nothing (the write log doesn't grow).
- **Expected changes:** `src/ai_goblin_gamer/cheats/exploring.py`, `src/ai_goblin_gamer/cheats/__init__.py`, `tests/unit/cheats/test_exploring.py`.
- **Test plan (written before the code):** practice game (black box): proposals tested, working ones used to explore; all findings from that session marked; cheats off and game restored; recheck from a clean state clears the marks of findings the clean session also made, keeps the others, adds no writes; refusals (untested cheat, failed cheat, cheat still on, dirty start state, non-cheat). A scripted game where a hold cheat reveals a value change that never happens without it, so its finding stays marked after the recheck. Gates as usual (both Pythons).
- **Result (2026-12-01):** 4 new tests pass; full suite 978/978 on Python 3.11 and 3.13 locally. Changed in the loop: exploring never replaces a finding the notebook already holds cleanly (only new subjects are recorded), and the recheck covers every finding seen only with cheats, including "not found" searches, whose evidence is all contradicting; the tests check each evidence's with-cheats flag instead of assuming supporting evidence. On the practice game, working cheats were used to explore, everything found that way was marked, and a recheck from a clean start cleared the marks the clean session agreed with without adding a single write. CI run 46723214317 on 59efff3 green on all four jobs. No exclusions.

### T-406 – Checking relationships by setting values
- **Objective:** DESIGN.md §3.2 and §3.4 (decision A-010): a relationship "B happens when X is at its limit" found by watching stays at high until an experiment shows it. Here the lab sets X to that limit with its own tested set-once cheat, from a save state, and watches whether B follows, compared with the same moment without the cheat.
- **Scope:** `ai_goblin_gamer.cheats.relationship_checks`: `check_relationship(adapter, engine, notebook, subject, cheat, frames, repeats, inputs)` returning a `RelationshipCheck` (finding after the check, outcome confirmed / contradicted / can't tell, reason). Relationship evidence gains the effect's signature and the limit in its details (T-306 module); `value_places` is shared from the proposals module.
- **Acceptance criteria:**
  1. Only the lab's own "at its limit" relationship findings are checked, only with a set-once cheat made from that finding, whose test says it works, that writes the relationship's value at the value's own place; anything else is refused before anything runs. "Follows" relationships are refused with a plain reason: their cause is an event, not a value the lab can set, so they stay at high (recorded below).
  2. From one save state the same inputs are played `repeats` times without the cheat and `repeats` times with it (other cheats must be off). B is seen in a play when every part of the effect (each value going up or down, or the screen cutting) happens within the event window of the others; changes of X itself are left out, because the cheat writes X, and if the effect is only X the result is "can't tell".
  3. B with the cheat in every play and never without: an experiment evidence (trials, save state, frames, when B was seen) that supports the claim, marked gathered with cheats, is added and the finding becomes confirmed (as far as its whole trail allows). B never with the cheat: a contradicting experiment evidence is added and the confidence drops to what the trail allows. B both with and without, plays that don't repeat exactly, or places of the effect's values unknown: "can't tell", nothing recorded, and the reason says why.
  4. Afterwards every cheat is off and the game is back at the starting moment with its starting history (also on failure, keeping the original error). Only `cheat:` writes are made.
- **Expected changes:** `src/ai_goblin_gamer/cheats/relationship_checks.py`, `src/ai_goblin_gamer/cheats/proposals.py`, `src/ai_goblin_gamer/cheats/__init__.py`, `src/ai_goblin_gamer/understanding/relationships.py`, `tests/unit/cheats/test_relationship_checks.py`, `tests/unit/understanding/test_relationships.py`.
- **Test plan (written before the code):** a scripted game, defined in the test, where an event byte goes up the frame after a value counts down to 0 (the value is reset by it). The lab watches it, finds the candidates, events and the "at its limit" relationship with T-303/T-305/T-306, proposes and tests the set-once cheat (T-403/T-404), then checks it from a moment far from the natural event: confirmed, with the evidence exact. The same game with a decoy rule (the event comes on a hidden schedule that happens to line up with the value reaching 0): contradicted, confidence drops to medium. A moment where the event happens naturally in the window: can't tell. A noisy event: can't tell. Refusals: follows relationships, imported findings, unknown subject, untested / failed / hold / wrong-finding / wrong-value cheats, another cheat on, bad frames/repeats. Afterwards: cheats off, game at the start frame with its memory and history, write log only `cheat:` writes; an error mid-check restores and re-raises. Relationship evidence details carry the effect and limit. Gates as usual (both Pythons).
- **Result (2026-12-01):** 11 new tests pass; full suite 989/989 on Python 3.11 and 3.13 locally. Decision: "follows" relationships are not checked here (their cause is an event, not a value the lab can set) and stay at high; the check refuses them with that reason. Found in the loop: a helper named `tested_*` was collected by pytest (renamed); the test moment must be far from the natural event, and the set-once cheat's own test needs a moment where the event's restart value differs from the current one, so the scripted test picks such a moment. On the practice game, a mapping session gave 15 "at its limit" relationships with working set-once cheats; every check said "contradicted" (setting the value did not bring the event, so those were coincidences seen while watching), and their confidence dropped to medium. Nothing confirmed there in a short session, which is the honest answer. CI run 46725011770 on ea92bc7 green on all four jobs. No exclusions.

### T-407 – Progress values and the end-of-level signal
- **Split (recorded here):** "learning finish signals" holds two independent features, so it is split: T-407 the end of a level (seen whenever the lab gets through one), T-408 the end of the game (seen only by getting there, DESIGN.md §11). The scouting run moves to T-409.
- **Objective:** DESIGN.md §3.2 events ("finishing a level") and §4 (the notebook holds the finish signals learned), for the challenge "finish a level" (§3.5). Without knowing what any value means, the lab looks for **progress values**: values that go up only at a scene change, hold still otherwise, and only ever drop back to their starting value (a new game or a game over). The best one gives the end-of-level signal "a level ends when that value goes up".
- **Scope:** `ai_goblin_gamer.understanding.finish`: `Progress`, `find_progress(recordings, candidates)`, `end_of_level(progress)`, the "not found" finding; `map_game` (T-307) records progress findings and the end-of-level finding, and records "not found" only when the notebook doesn't already hold a found one.
- **Acceptance criteria:**
  1. A candidate is a progress value when, in every recording given: it is not a clock; it changes rarely; every rise comes with a scene cut on screen within the event window (widened by the gap between captured screens); every drop is back to its lowest seen value; it rose at least once and dropped fewer times than it rose. Recordings without any screen can't show this, so nothing is found from them.
  2. Each progress value becomes a finding (subject "progress: <value>") with one recording evidence per rise (frames of the rise and the cut, where it is, before and after); medium with one rise, high with two or more. Progress values come best first (most rises, then fewest drops, then by subject).
  3. The end-of-level finding (subject "finish: end of level") names the best progress value and where it is, with the same evidence; at most high from watching (decision A-012). With no progress value it is an unknown "not found yet" finding with contradicting evidence saying what was looked at.
  4. A mapping session records these; a found end-of-level finding is never replaced by "not found"; findings made with cheats are marked as usual.
- **Expected changes:** `src/ai_goblin_gamer/understanding/finish.py`, `src/ai_goblin_gamer/understanding/__init__.py`, `src/ai_goblin_gamer/understanding/mapping.py`, `tests/unit/understanding/test_finish.py`, `tests/unit/understanding/test_mapping.py`, ARCHITECTURE.md A-012.
- **Test plan (written before the code):** a scripted game defined in the test with: a level byte that goes up at irregular moments with a screen flash and drops back to its start at a "game over"; a flag that goes up and down with a flash each time (as many drops as rises: not progress); a score that goes up without any flash; a clock; a value that drops to a middle value; a two-byte progress number. Checks: exactly the level byte and the two-byte number are progress, best first, evidence exact; screens captured every 4 frames still work; recordings without screens find nothing; bad input refused; end-of-level finding names the best one with where it is; not-found finding is unknown with contradicting evidence; mapping session on the practice game records an end-of-level finding (found or not found) and keeps an earlier found one rather than replacing it with "not found"; findings from a dirty history are marked. Gates as usual (both Pythons).
- **Result (2026-12-01):** 13 new tests pass (plus the end-of-level finding added to the mapping "not found" check); full suite 1002/1002 on Python 3.11 and 3.13 locally. Changed in the loop: the test's scene flash was 2 frames, too short to be seen when screens are captured every 4 frames (a real scene change lasts); it now lasts 8. On the practice game a short mapping session found several progress values that all went up at the same scene changes, and the pick among equals was only by address; progress values that go up one at a time (a count, rather than say where a level's data starts) now come first among equals, with a test. Decision A-012 recorded. CI run 46726261966 on 7f3cac2 green on all four jobs. No exclusions.

### T-408 – The end-of-game signal
- **Objective:** DESIGN.md §3.2 ("the game's ending"), §4 and §11: the lab learns the end of the game only by getting there. Without knowing what anything means, the best sign it can see is that, at the furthest progress it has ever seen, the game **stops answering its buttons** for a long time (an ending sequence), which it checks by experiment from a save state.
- **Scope:** `ai_goblin_gamer.understanding.ending`: `look_for_ending(adapter, notebook, frames, variants, seed)` returning an `EndingLook` (outcome ending / not the ending / can't tell, reason, the finding when recorded); the "not seen yet" finding; `map_game` records "not seen yet" only when the notebook has nothing better.
- **Acceptance criteria:**
  1. It needs the notebook's end-of-level finding (the progress value and where it is); without it the result is "can't tell" and nothing runs. If the progress value now is below the highest value the notebook has seen it reach, it is "not the ending" and nothing runs.
  2. From the current moment (held as a save state) the lab plays `frames` frames with no buttons, twice, then once each with `variants` different sets of its own inputs, recording the game's writable memory and the screen. If the two plays with no buttons differ, "can't tell". If any play with buttons differs from them, "not the ending" (the game still answers). If none differ, the game ignored every button for the whole stretch: "ending".
  3. An ending is recorded as "finish: end of game" with experiment evidence (trials, the save state, frames, the progress value and its value), marked with cheats when the history is dirty or anything was written; confidence medium when seen once and high when seen at two or more different moments, never confirmed from this (what it means is an interpretation, decision A-013).
  4. Afterwards the game is back at the starting moment with its history; the look itself writes nothing (cheats already on keep running and are counted as cheats). A mapping session records "finish: end of game" as "not seen yet" (unknown, contradicting evidence) only when the notebook has no seen ending.
- **Expected changes:** `src/ai_goblin_gamer/understanding/ending.py`, `src/ai_goblin_gamer/understanding/__init__.py`, `src/ai_goblin_gamer/understanding/mapping.py`, `tests/unit/understanding/test_ending.py`, `tests/unit/understanding/test_mapping.py`, ARCHITECTURE.md A-013.
- **Test plan (written before the code):** a scripted game defined in the test: a level byte (with a scene change each time it goes up), a position the buttons move, and, after the last level is finished, a credits mode that animates memory and screen but ignores every button; a "game over" pause that ignores buttons at a lower level. The lab learns the end-of-level signal by watching (T-407), then: in normal play the look says "not the ending"; in the credits at the highest level it says "ending" and records medium; a second look at another moment makes it high; in the game-over pause below the highest level it says "not the ending" without playing; without an end-of-level finding, "can't tell"; a game whose idle plays differ, "can't tell"; afterwards frame, memory and history are as before and no writes were made; with a dirty history the evidence is marked with cheats; bad settings refused; the mapping session's "not seen yet" finding is recorded when absent and never replaces a seen ending. Gates as usual (both Pythons).
- **Result (2026-12-01):** 9 new tests pass; full suite 1011/1011 on Python 3.11 and 3.13 locally. Found in the loop: looking twice at the same frame counted as two moments, because each look makes its own save state; moments are now counted by frame. The mapping test "earlier writes mark everything found with cheats" assumed every finding has supporting evidence, which the new "not seen yet" finding doesn't (nothing was found); the test now checks "found with cheats" for findings that found something and still checks that every piece of evidence of every finding is marked, so nothing is weakened. Decision A-013 recorded. CI run 46727349804 on d9d61b1 green on all four jobs. No exclusions.

### T-409 – The scouting run
- **Objective:** DESIGN.md §3.4 "the scouting run" and §3.2 "the route": early on, the lab plays right through the game with working cheats on, purely to see the whole route and the ending. The run is clearly labelled, says why ("cheated on purpose, only to scout"), never counts for anything, and everything learned from it is marked found with cheats.
- **Scope:** `ai_goblin_gamer.cheats.scouting`: `ScoutSettings`, `ScoutingRun` (label, reason, cheats used, start frame, frames played, the route, whether the ending was seen, findings recorded; `counts` is always false), `scout(adapter, engine, notebook, cheats, settings)`, `save_scouting_run`/`load_scouting_runs` (store kind "scouting run"). A shared `value_series` (understanding) reads a value's series from a recording.
- **Acceptance criteria:**
  1. Only cheats whose test says they work are used (at least one; untested or failed refused before anything runs), and no other cheat may be on. The run plays in chunks with the lab's own inputs, recording writable memory and the screen.
  2. After each chunk it looks for progress values (T-407) and records them and the end-of-level signal, marked found with cheats, never replacing a finding the notebook holds without cheats; then it looks for the ending (T-408) and stops when it is seen. It also stops when the frame budget is spent.
  3. The route is every rise of the progress value seen during the run (frame and value), worked out at the end with the end-of-level signal the notebook then holds; it is recorded as the finding "the route", marked found with cheats (never replacing a clean one).
  4. Afterwards every cheat is off and verified off, and the game is back at the starting moment with its starting history (also on failure, keeping the original error). Every write was a `cheat:` write. The run's `counts` is false whatever is passed in, and it round-trips through the store.
- **Expected changes:** `src/ai_goblin_gamer/cheats/scouting.py`, `src/ai_goblin_gamer/cheats/__init__.py`, `src/ai_goblin_gamer/understanding/events.py`, `src/ai_goblin_gamer/understanding/__init__.py`, `src/ai_goblin_gamer/cheats/relationship_checks.py` (uses `value_series`), `tests/unit/cheats/test_scouting.py`.
- **Test plan (written before the code):** a scripted game defined in the test: three levels each longer than the player's health lasts (a hazard drains it; at zero the game starts over at level 1), a position the buttons move, credits after the last level that ignore every button. A clean mapping session learns no level end; proposals and tests give a working "keep health at its highest" cheat; scouting with it reaches the credits: route of two rises (to 2 and 3), ending seen, end-of-level, end-of-game and route findings all marked found with cheats, run labelled with the reason and not counting; cheats off and verified, game back at the start with a clean history, writes only `cheat:`. A small frame budget stops early without the ending. A clean end-of-level finding already in the notebook is kept. Refusals (no cheats, untested, failed, other cheat on, bad settings, wrong notebook). Failure mid-run restores and re-raises. Store round trip. Practice game: scouting with its working cheats keeps every rule. Gates as usual (both Pythons).
- **Result (2026-12-01):** 8 new tests pass; full suite 1019/1019 on Python 3.11 and 3.13 locally. `value_series` now shared by events, relationship checks and scouting. Found in the loop: `verify_off` needs the proof from `all_off`, so the run verifies after loading the start state that nothing ran or was written since; the refusal test counted the write made by switching a cheat on in the test itself, so it now checks each refused run adds no write. In the scripted game, a clean mapping session learns no level end, and scouting with the lab's own tested "keep health at its highest" cheat sees the route (levels 2 then 3) and the credits, all marked found with cheats, and the game is put back on its clean timeline. CI run 46728648626 on c9bf51b green on all four jobs. No exclusions. Phase 4 complete; E-5 split into T-501 to T-510.

### T-501 – Power-on: a clean start
- **Objective:** DESIGN.md §3.5 "a clean start": a counted run starts from power-on or from a save state with a clean history. Until now no state could claim a power-on start (T-205), so nothing could count. Here every adapter gains power-on: the game is restarted by the emulator's own reset, and the timeline from then on is a clean start.
- **Scope:** `Capability.POWER_ON`; `EmulatorAdapter.power_on()` and `_do_power_on`; the practice adapter (a fresh practice game with the same seed); the BizHawk adapter and its Lua bridge (`POWERON`, `client.reboot_core()`); the fake bridge and the mock EmuHawk; a contract check for every adapter; `docs/bizhawk_bridge.md`.
- **Acceptance criteria:**
  1. `power_on()` needs the capability (otherwise `CapabilityError`), restarts the game through the emulator, and afterwards `history` is from power-on with no writes (`clean_start`). A write after it makes it unclean, a save state made after it keeps the clean start, and loading an earlier state brings that state's own history back.
  2. Power-on is repeatable: two power-ons give the same frame and memory.
  3. If the emulator fails during power-on, the game's state is unknown: the history keeps its writes and claims no power-on, and the error is reported as an adapter error. Frame hooks (cheats) keep running across it, and their writes are logged as always.
  4. BizHawk: `POWERON` calls `client.reboot_core()` and replies with the frame count; marked **[verify T-119]** (the reset itself, the frame count after it, and that the Lua script and in-memory states survive it).
- **Expected changes:** `src/ai_goblin_gamer/core/types.py`, `src/ai_goblin_gamer/adapters/base.py`, `src/ai_goblin_gamer/adapters/bizhawk.py`, `src/ai_goblin_gamer/adapters/goblin_bridge.lua`, `practice/practice_adapter/__init__.py`, `tests/bizhawk/fake_bridge.py`, `tests/bizhawk/mock_emuhawk.py`, `tests/contract/adapter_contract.py`, `tests/contract/test_practice_contract.py`, `tests/unit/adapters/test_power_on.py`, `docs/bizhawk_bridge.md`.
- **Test plan (written before the code):** contract check (run on every contract adapter: full, read-only and minimal practice, fake bridge, Lua bridge under the mock EmuHawk): clean start after power-on even after a write, repeatable frame and memory, state saved after it is a clean start, earlier dirty state loads back dirty, minimal adapter raises `CapabilityError`; the contract catches a broken adapter whose power-on doesn't reset. Unit tests on a scripted adapter: failure during power-on keeps writes and claims no power-on; not connected raises; frame hooks keep running after it and their writes dirty the history. Lua bridge: `POWERON` calls `client.reboot_core`. Gates as usual (both Pythons).
- **Result (2026-12-01):** 13 new tests pass (6 contract runs across the practice, fake-bridge and Lua-bridge adapters, a broken-adapter case, 5 unit tests, 1 Lua bridge test); full suite 1032/1032 on Python 3.11 and 3.13 locally. On the BizHawk side `POWERON` is written and tested against the mock EmuHawk; the reset itself is a **[verify T-119]** item in `docs/bizhawk_bridge.md`. CI run 46729687122 on adaba44 green on all four jobs. No exclusions. Re-split of the rest of E-5 (recorded here): rules like "no damage" need to know which value is health, and nothing names values yet, so naming values from the lab's own relationships comes first (T-502); the rules that need measurements or game setup get their own task (T-508) instead of being folded into the model, so none is dropped.

### T-502 – Naming values: health, lives and continues
- **Objective:** DESIGN.md §3.2 names values such as lives and health, and §3.5 rules need them ("no damage: the health value never goes down"; "can't be judged until health is confirmed"). Without outside knowledge, the lab names values by what running out of them does, from its own "at its limit" relationships: when X at its lowest is followed by Y going down, X is spent to protect Y; when it is followed by the progress value dropping back to its start, the game started over.
- **Scope:** `ai_goblin_gamer.understanding.roles`: `Role` (health, lives, continues), `name_values(notebook)` returning role findings ("role: health" and so on) or "not found" ones, `role_place(notebook, role)`; a shared `value_places` moved to understanding (re-exported where it was); `map_game` names values at the end of a session.
- **Acceptance criteria:**
  1. A link is an "at its limit" relationship at the value's lowest, the lab's own, at medium or above and not contradicted, whose effect has another remembered value going down (Y) or the progress value going down (the game starting over). A value with links to two different values isn't used (not sure which).
  2. Links make chains that end at the game starting over or at a value with no link. A chain of two values is health then lives; of three, health, lives, continues; a single value whose running out starts the game over is lives. Other shapes name nothing.
  3. Each role finding names the value and where it is, carries the evidence of every link it rests on (with which relationship), and is no more certain than its least certain link: confirmed only when every link was confirmed by setting the value (T-406).
  4. Roles not found are recorded as unknown "not found" findings, but never replace a role already named; a mapping session names values at its end, marked with cheats as usual.
- **Expected changes:** `src/ai_goblin_gamer/understanding/roles.py`, `src/ai_goblin_gamer/understanding/places.py`, `src/ai_goblin_gamer/understanding/__init__.py`, `src/ai_goblin_gamer/understanding/mapping.py`, `src/ai_goblin_gamer/cheats/proposals.py`, `tests/unit/understanding/test_roles.py`.
- **Test plan (written before the code):** relationship findings built from T-306 `Relationship` objects: health then lives then game over; health, lives, continues; lives alone with game over; a contradicted link ignored; a value with two targets names nothing; a link at the highest value ignored; confirmed links give confirmed roles and high links high; evidence and places exact; not-found roles unknown and never replacing a named role; a scripted game (health drained by a hazard, a life lost and health refilled when it runs out, the game starting over when lives run out) watched by the lab's own pipeline gives health and lives at the right places; mapping session records role findings. Gates as usual (both Pythons).

## Session log

- **2026-12-01:** T-000 committed to `main` (9748467). T-001 built on `t-001-scaffold` (83015c0), all gates green locally and in CI. Blockers: none.
- **2026-12-01:** T-001 merged to `main` with the user's approval. T-002 built on `t-002-core-types` (4c95cc4), all gates green locally and in CI.
- **2026-12-01:** user approved merging each task once all gates pass. T-002 merged. T-003 built (c305565), all gates green, merged. T-004 built (10734ce), all gates green, merged. T-005 built (ecde84d), all gates green, merged. T-006 built (b650995), all gates green, merged. T-007 built (dcef7ae), all gates green, merged. T-008 built (b7e7eda), all gates green, merged. T-009 built (0353d93), all gates green, merged. T-110 spike written and merged. T-111 built (0eb9818), all gates green, merged. T-112 built (b970029), all gates green, merged. T-113 built (cfa4d47), all gates green, merged. T-114 built (5444403), all gates green, merged. T-115 built (6f23421), all gates green, merged. T-116 built (1cc0a5d), all gates green, merged. T-117 built (163ba3c), all gates green, merged. T-118 built (1e9d364), all gates green, merged. Phase 1 automated work complete; T-119 needs the user's PC (asked). T-201 built (ba7198f), all gates green, merged. T-202 built (c74b7ee), all gates green after two CI fixes, merged. T-203 built (a2c0494), all gates green, merged. T-204 built (89c8938), all gates green after one CI flake fix, merged. T-205 built (364dba5), all gates green, merged. Phase 2 complete; E-3 split into T-301 to T-307. T-300 (the missing layer check) built (bc5ab98), all gates green, merged. T-301 built (c06f37b), all gates green, merged. T-302 built (73d593b), all gates green, merged. T-303 built (4b23409), all gates green after one CI type fix, merged. T-304 built (8f1440b), all gates green, merged. T-305 built (6c6d136), all gates green, merged. T-306 built (a5093c9), all gates green, merged. T-307 built (91a9a7b), all gates green, merged. Phase 3 complete; E-4 split into T-401 to T-408. T-401 built (7aca492), all gates green, merged. T-402 built (09d3bb2), all gates green, merged. T-403 built (831a5c7), all gates green, merged. T-404 built (58adcd9), all gates green, merged. T-405 built (59efff3), all gates green, merged. T-406 built (ea92bc7), all gates green, merged. T-407 built (7f3cac2), all gates green, merged. T-408 built (d9d61b1), all gates green, merged. T-409 built (c9bf51b), all gates green, merged. Phase 4 complete; E-5 split into T-501 to T-510. T-501 built (adaba44), all gates green, merged; rest of E-5 re-split (T-502 to T-512).
