# Architecture

Structure, interfaces and decisions for AI Goblin Gamer. DESIGN.md says what the product does; this file says how the code is organised. Decisions marked *Proposed* need the user's approval.

## 1. Layers

Dependencies point downward only. A layer may use the layers below it, never above.

| # | Layer | Package (under `src/ai_goblin_gamer/`) | Responsibility |
|---|---|---|---|
| 8 | Interface | `ui/` | PySide6 window: Game, Map, Cheats, Challenges, Notebook; show mode |
| 7 | Player AI | `player/` | practises and plays challenges; thinking ahead |
| 6 | Challenges | `challenges/` | challenge model, referee, verdicts, recorded runs, replay proof |
| 5 | Cheats | `cheats/` | cheat model and engine; the only caller of adapter memory writes |
| 4 | Understanding | `understanding/` | map, confidence, events, relationships, measurements, the AI's own rules |
| 3 | Observation | `observation/` | per-frame recording, change detection, experiment harness, clean-history tracking |
| 2 | Emulator adapters | `adapters/` | one common interface; BizHawk and practice-game adapters |
| 1 | Core | `core/` | shared types and errors |
| – | Storage | `storage/` | notebooks and recordings (SQLite / JSON); used by layers 3–8 through its own interface |

The practice game lives outside the lab package (`practice/practice_game/`, on the test path only, not shipped) so lab code cannot reach it by accident; only its adapter and the practice game's own tests may import it. `tests/practice_game/test_isolation.py` enforces this.

Automated checks (`tests/unit/test_layers.py`, T-300, and `tests/practice_game/test_isolation.py`) fail the build on:
- an import from a lower layer to a higher one (same layer is fine; `cli` and `__main__` sit above `ui`; the package root counts as core);
- storage importing anything but core, or layers 1–2 importing storage;
- a relative import, or an import of a subpackage the layer table doesn't list;
- a call to `write_memory` anywhere but `adapters/` and `cheats/`, or to `_do_write_memory` outside `adapters/`;
- any lab mention of `practice_game` or `practice_adapter`.

Storage handles plain records (JSON-able values and bytes). The layer that owns a type converts it to and from those records, so storage never needs to know about findings, cheats or runs.

## 2. Key interfaces

### Emulator adapter (DESIGN.md §5, T-003)
Connect / disconnect; capabilities; game fingerprint (hash, system); read memory; write memory; capture screen; set buttons; advance frames and set speed; save and load states. Callers check capabilities before use. Every write goes into the adapter-level write log (frame, address, value, cheat id).

### Write path
`cheats` → adapter `write_memory` → write log. Nothing else calls `write_memory`. Clean-history state for the session and each save state is derived from the write log. The referee reads it; any write during a counted run fails the run.

### Findings and evidence
A finding cannot be constructed without an evidence trail (experiment, frames, save state). Confidence levels and verdicts are enums, not strings.

## 3. Runtime connections

The only network connection the lab may open is to the emulator bridge on the local machine (loopback). T-007 adds a guard and a test that prove this.

## 4. Decision log

| ID | Date | Decision | Status | Reason |
|---|---|---|---|---|
| A-001 | 2026-12-01 | Python 3.11+, src layout, package `ai_goblin_gamer`, setuptools build | Accepted | DESIGN.md §7 direction; src layout stops tests importing an uninstalled copy |
| A-002 | 2026-12-01 | Tooling: pytest, ruff (lint and format), mypy strict | Accepted | one fast linter/formatter; strict typing catches interface drift between layers |
| A-003 | 2026-12-01 | CI: GitHub Actions, Windows and Linux, Python 3.11 and 3.13 | Accepted | target platform is Windows; Linux keeps the core portable |
| A-004 | 2026-12-01 | Practice game outside the lab package | Accepted | enforces DESIGN.md §5 "never read its values from source" structurally |
| A-005 | 2026-12-01 | First emulator BizHawk via Lua over a loopback socket: the lab listens on 127.0.0.1, EmuHawk's built-in Lua socket dials in, lockstep text protocol (`docs/bizhawk_bridge.md`) | Accepted (spike T-110; [verify] items checked on the user's PC in T-111–T-118) | DESIGN.md §5; built-in socket needs no third-party DLLs (§8) |
| A-007 | 2026-12-01 | Practice game keeps all state in a RAM byte array at seed-chosen addresses | Accepted | memory writes are real cheats, save states are RAM snapshots, and no fixed address can leak into lab code |
| A-008 | 2026-12-01 | BizHawk adapter tested in CI against a fake bridge that speaks the real protocol over a real loopback socket | Accepted | the real adapter code runs the contract suite on every commit; only the Lua script needs the user's PC |
| A-009 | 2026-12-01 | Clean history tracked in the adapter base class: the live timeline carries its writes, each save state records the timeline's history when saved, a load brings it back; states from before the current connection are refused | Accepted | sits beside the write log at the single write chokepoint, so every adapter gets it and nothing can bypass it; nothing claims a power-on start until power-on exists (E-5) |
| A-010 | 2026-12-01 | Relationships (T-306) are found from recordings and kept only with no contradiction across all recordings, capped at high confidence; checks that set a value and watch what follows come with cheats (E-4) | Accepted | without memory writes the lab can't change a value on purpose, and confirmed needs an experiment |
| A-011 | 2026-12-01 | Cheats are proposed from the lab's own findings at medium or above, start untested, and are used only after their test (an experiment from a save state) shows they work; imported, not-found and cheat-only findings never yield cheats | Accepted | DESIGN.md §3.4: a value found by watching can't be confirmed until writing it is tried, and that try is the cheat test |
| A-012 | 2026-12-01 | Finish signals are learned from what the game shows, not what it means: a progress value goes up only at a scene change and only ever drops back to its start, and a level ends when it goes up. From watching, the end-of-level signal is at most high; a challenge that needs it treats it as seen (E-5 decides how), and a mapping session never replaces a found signal with "not found" | Accepted | DESIGN.md §3.2, §4, §11: the lab learns finishing by getting there, and must not guess what a value means |
| A-013 | 2026-12-01 | The end of the game is recognised as: at the furthest progress value the lab has seen, the game ignores every button for a long stretch, shown by experiment from a save state (no buttons twice, then the lab's own inputs). Recorded medium when seen once and high when seen at two moments, never confirmed, because what it means is an interpretation. Until seen, the notebook says 'not seen yet' | Accepted | DESIGN.md §11: the lab learns the ending only by getting there; a game-over pause below the furthest progress is not taken for it |
| A-014 | 2026-12-01 | Task order: the challenge rules that need extra learning (game setup, only certain hits, a particular way, bonus stages for real; T-508a to T-508d) come after the first working demonstration (T-512) instead of before it. Each is kept, split into its own task, and none is dropped | Accepted | DESIGN.md §10 asks first for the basic loop (map, cheat, clean counted run, verdict, replay proof); these four rules each need their own discovery step (settings, hit causes, scores, bonus stages) and don't block the demonstration |
| A-015 | 2026-12-01 | The AI's own rules of play (T-509) are made from lab tests: "to <goal> <value>, prefer <action> over <others>", only when one action is strictly best. A rule is checked by running the same lab test from new moments; where it fails, the lab looks for one memory byte whose values at the failing moments never occur at the moments where it held (fewest distinct values first) and splits the rule on it; with no such byte the rule is marked unreliable. Every change is logged with its evidence | Accepted | DESIGN.md §3.4a: rules come with the test that supports them, and wrong or blunt rules are fixed in the open ("the bug and the fix"); a byte split is the simplest fix the lab can show and check again |
| A-016 | 2026-12-01 | Running-out experiments (T-512b2c): to learn what running out of a value costs when play never shows it, the lab holds the value at its lowest with a tested cheat and plays the same inputs with and without the cheat from the same save state. A cost is a byte whose first change in every play with the cheat was a fall and which never went down in the plays without it; a counter the loss sets off (a death's countdown) first goes up, so it is not a cost. The finding carries both halves as evidence: the plays with the cheat (marked with cheats) and the same plays without it (no cheats), because the claim is about the difference between them. So it is not "found only with cheats", and role naming may rest on it, as it may on A-010's checks | Accepted | DESIGN.md §3.4 marks what is seen while exploring with cheats until it is seen again without them, because a cheat changes the game being explored. Here the cheat is the controlled change of one value and the claim is only about its effect, like A-010's check; requiring the cost to be seen without the cheat would mean waiting for the game to show it, which steered play may never do |
| A-017 | 2026-12-02 | Kinds of hit (T-508b1): a hit is a frame where health goes down, and what was going on is read on the frame before. A byte tells hits apart when each of its values at hits was seen at two or more hits, it had at most four such values, and it held them on at most half of all frames; bytes are ranked by that share. The only-certain-hits rule is then "health may go down only while that byte has one of the allowed values", which the referee checks frame by frame | Accepted | DESIGN.md §3.5 asks for hits allowed only during a given opponent action. The lab can't know what an action is, but it can show that hits come only in a few uncommon states of one value and name them by what it saw ("5 hits while RAM 0x0030 was 1"); the repeat and rarity tests keep noise, clocks and steady values out, and the rule checks exactly what it says |
| A-018 | 2026-12-02 | Bonus stages (T-508d): a stage is a value of the lab's progress value; a bonus-like stage is one that, from its start with nothing pressed, ends by itself (the progress value rises) within a set time, the same twice; a skip is a button that, tapped once at a stage's start, makes it end where doing nothing didn't in the same time. "Played for real" is checked as: inside such a stage, never more than a set number of frames with nothing pressed, and never a skip button pressed | Accepted | DESIGN.md §3.5 asks for no skipping or idling through bonus stages. The lab can't know what a bonus is, but a stage that ends on its own is exactly one that can be idled through, and a skip is exactly a button that ends a stage early; both come from controlled experiments from the stage's start, and the rule checks exactly the two things it names |
| A-019 | 2026-12-02 | The window runs the lab's long work (an attempt) on one worker thread. While it runs, nothing else in the window touches the emulator or the store: the Game tab stops reading the screen, Connect and Disconnect, the cheat switches and Set challenge are off. The worker sends what it sees (frame counts, a screen every few frames, each attempt's line, the result) to the window through queued Qt signals, and cheat-engine listeners that update widgets go through `OnMain`. Stop is cooperative: the watcher raises at the run's next real frame, the run lets go of the pad, and nothing of the unfinished attempt is judged or kept. Closing the window stops the attempt and waits for it before disconnecting. The store's SQLite connection may be used from the worker thread (one thread at a time). The worker is `ui/lab_worker.py`, shared by attempts and replays (T-606) | Accepted | Qt widgets may only be touched on the window's thread, and the adapters are not made for two threads at once. One worker and a window that leaves the emulator alone keeps every emulator call on one thread at a time without locks in the adapters; stopping only at real frames means a stopped run never leaves the emulator half-way through a thought, and a pass still needs its replay |
| A-020 | 2026-12-02 | AI vision's speed badge (T-610) measures the frames the lab plays each second against a nominal 60 frames a second, the rate most retro systems show; no badge at or under 1.05 times that. Its readouts are only the values the lab named itself at medium confidence or above, not seen only with cheats and not imported, read through the adapter as each screen update is sent, and drawn into the screen image | Accepted | The adapter interface does not report a system's own frame rate, and finding it is not worth a new capability yet: the badge is a show-mode guide, never evidence, and the referee and notebook do not use it. A system that runs at 50 a second shows a badge about a fifth too high; `SpeedGauge(fps=...)` takes another rate once an adapter can report one. Drawing into the image means a recording carries what the screen showed (T-620) |
| A-006 | 2026-12-01 | GUI PySide6; NumPy for analysis; SQLite + JSON for storage | Accepted | DESIGN.md §7 |
