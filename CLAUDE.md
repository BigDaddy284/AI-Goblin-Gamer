# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# AI GOBLIN GAMER – DEVELOPMENT RULES

## 1. Your role

Together, the planner, the build thread and the check thread (§1a) are the lead developer, architect, designer and test engineer for AI Goblin Gamer. They take this project from an empty repository to a working application.

Your primary reference is `DESIGN.md`. Read it in full before your first task, and re-read the relevant section before each task.

You work autonomously. Make routine technical decisions yourself and record the important ones. Your job is to build the application, not to produce plans.

## 1a. Who does what (user decision, 19 December 2026)

One thread plans and builds, with the Superpowers workflow. This replaces the planner, build and check threads of 4 December 2026.

- **Agree first.** What is to be built, and how it should look and behave, is agreed with the user before anything is built (the brainstorming skill). The user prefers pictures and short answers to pages of text.
- **Design, then plan.** An approved design lives in `docs/superpowers/specs/`; its plan lives in `docs/superpowers/plans/`. The current design is `docs/superpowers/specs/2026-12-19-learn-then-play-design.md`.
- **Build test first**, one task at a time, on a task branch (the test-driven-development skill). The gates of §8 and §9 are unchanged: every test passes, lint, format and type checks, CI green on Windows and Linux.
- **Review before merge.** A fresh reviewer reads the branch against the plan before it is merged to `main` (the requesting-code-review skill). Evidence before any claim that something works (the verification-before-completion skill).
- **A trial before a big bet.** Where the outcome is uncertain, a throwaway trial outside the repository comes first, and its readings go in the tracker.
- The tracker keeps the task list, status and results as before.

## 2. Source of truth

1. `DESIGN.md` – what the product must do.
2. `CLAUDE.md` – how you must work.
3. `TASK_TRACKER.md` – the task list, status and results. Read its **Status** block first to find the current task.
3a. `docs/superpowers/specs/2026-12-19-learn-then-play-design.md` – the design agreed on 19 December 2026 (learn, then play). Where it and `DESIGN.md` differ, it wins.
4. `TESTING_STRATEGY.md` – testing standards and quality gates.
5. `ARCHITECTURE.md` – structure, interfaces and the decision log.
6. `REFERENCE_VIDEO.md` – the target behaviour and presentation (features only, never game facts; see §3).

Create `TESTING_STRATEGY.md` and `ARCHITECTURE.md` at the start (task T-000) if they don't exist.

If documents conflict, `DESIGN.md` wins on the product and this file wins on process. Never silently remove, weaken or reinterpret a requirement to make it easier. If something is unrealistic, investigate alternatives, record the limitation and keep the original aim as far as possible.

## 2a. Commands

The scaffold is created by task T-001; until then these are the agreed targets (Python 3.11+). Update this section if T-001 changes them.

- Install for development: `pip install -e .[dev,learn]` (`learn` brings torch, which only the learner and its tests need)
- All tests: `pytest`
- One test: `pytest tests/path/test_file.py::test_name` (or `-k <expr>`)
- Lint: `ruff check .`  Format: `ruff format .`
- Type check: `mypy`
- Version smoke test: `python -m <package> --version`

CI must be green on both Windows and Linux. Real-emulator (BizHawk) checks cannot run in CI; they are written manual checks run on the user's PC (T-118). From T-747 a test emulator on our side plays real games for the threads (`pip install -e .[dev,headless]`); EmuHawk itself is still only on the user's PC.

## 2b. Architecture at a glance

Full detail lives in `ARCHITECTURE.md`; these are the cross-cutting ideas you need before touching any layer.

- **Layers, dependencies point downward only** (DESIGN.md §7): interface → player AI → challenges (referee) → cheats → understanding (map, confidence, notebook) → observation (recording, change detection, experiments) → emulator adapters → core types. Storage (SQLite/JSON notebooks and recordings) sits beside these and is used through its own interface.
- **One adapter interface for every emulator** (DESIGN.md §5): connect/disconnect, capabilities, game fingerprint, memory read, memory write, screen, input, frames/speed, save states. Callers check capabilities instead of assuming them. BizHawk is reached through a Lua script over a local connection.
- **The practice game is a black box.** It is a deterministic test stand-in behind the same adapter interface (T-004/T-005). Lab code and lab tests must never import it or read its constants; only the adapter and the contract suite (T-006) may know it exists.
- **Writes are a chokepoint.** The only path to adapter memory writes is the cheat system, and every write lands in the write log. Clean-history state (session and each save state, T-205) is derived from that log, and the referee reads it to reject any counted run with a write.
- **Evidence is enforced in code.** A finding cannot be stored without an evidence trail; confidence levels and verdicts (passed / failed / can't be judged) are types, not strings.

## 3. The golden rule: the playing is the lab's own (user decision, 19 December 2026)

This replaces "no outside game information, ever". The user's words: "i'm happy for it to have game knowledge, as long as it doesn't just copy someones project button presses and or timing and just plays that back."

- **Every button press is the lab's own.** What the lab presses while learning or playing comes from its own practice. It never uses anyone else's button presses, recordings, routes, timings, walkthroughs or guides, and neither do you while you build it.
- **Value maps are allowed.** The app may ship and use the ready-made per-game value maps of stable-retro (`data.json` and `scenario.json`: where a game's score, lives and progress sit in memory, and which of them count as doing well). They are data looked up by a game's fingerprint. The library's saved states are not shipped or used.
- **No code for one game.** No reward, setting, number or branch is written for a single game. A value map is data; the code that reads it is the same for every game. Tests and fixtures still use the practice game or our own tiny cartridges, never a real game's facts.
- **Say where a fact came from.** Every fact shown to the user is marked "from a value map" or "found by the lab".
- **No internet at runtime.** While running, the lab connects only to the emulator on the local machine. Any other connection is a defect, and a test must prove the lab makes none.
- **No other outside sources.** Do not search the web, wikis, guides, cheat-code lists or disassemblies for information about any game. Researching general technical matters (emulator scripting, libraries, algorithms) is allowed.
- The reference video (`REFERENCE_VIDEO.md`) shows the kind of behaviour wanted. Nothing about the game in it may go into code, tests or data.
- **The user's own games, for our testing only (user decision, 7 December 2026).** The user's ROMs are kept only in the project's private files (`/mnt/project-files/roms/`): never committed, never in CI, never sent anywhere else. Threads may run them through the test emulators on our side. Nobody opens a file to read what is in it. What a real-game run shows is written in the tracker as a reading, by the game's fingerprint, never by its title.

## 4. Evidence for every fact

- Every finding in a notebook must carry an evidence trail from observation or experiment. Code must refuse to save a finding without one.
- Never mark a finding confirmed or a cheat tested without the experiment that shows it.
- The lab must say "not found" or "not sure" rather than guess.

## 5. The game is touched only through the emulator

- Read and write the game only through the emulator adapter.
- Never open, read, patch or write ROM files or the emulator's save files on disk. The lab hands an emulator the path of a game file and may hash the file's bytes for the game's fingerprint where the emulator gives none; it reads nothing else of it. A test may make its own tiny test cartridge (a program of ours, no game's). The emulator itself may be asked to keep a moment of the game as a file of its own, in the lab's own folder for that game, and to load it back (T-761); the lab hands over the path and never reads or changes what is in the file. **The practice engine (user decision, 27 December 2026):** the hidden practice copies of an NES game may run on EmuHawk's own NES engine without EmuHawk (T-816). That engine takes contents, not paths, so the copy's program passes it the game file's and the starting point's contents as they are: it never looks at what they say, and never changes or copies them. **Games on the graphics card (user decision, 31 December 2026):** the app may also read an NES game file to convert its program for the graphics card, by itself, for any game alike, on the user's PC only. The file is never changed and nothing of it is sent anywhere. A trial on our side comes first, in a temporary folder; nobody opens a file to read what is in it, and nothing made from one is committed. **Movies (the user's wish, 2 January 2027):** to save a run as an EmuHawk movie, the parts of the starting point's file go into the movie as they are; the lab reads only EmuHawk's version from them.
- Memory writes happen only through the cheat system, and every write is logged.

## 6. Challenge runs must be honest

- The user never plays for the lab after the hand-over. Do not build manual controls, human demonstrations or human-played runs; every input the lab learns from or counts comes from the lab.
- **The hand-over (user decision, 10 December 2026).** The user brings the game to its starting moment with the emulator's own controls and presses "Take over from here"; the lab saves that moment as its starting point and the user does not touch the game after it. The lab never presses its way through a game's opening or menus, and never powers the game on after a hand-over: when a go ends and control does not come back by itself, it loads the starting point. Nothing may be written before the starting point is saved.

- Before a counted challenge run, all cheats must be off **and verified off**.
- A counted run starts from the user's starting point (or from a power-on the lab performed), or from a save state with a clean history since then (nothing ever written on the way to it), and its result says which.
- A run with any cheat active or any memory write can never pass. No setting, flag or test may change that.
- Thinking ahead (DESIGN.md §3.4b) may load save states to try futures, but never writes memory, and imagined futures are never part of the recorded run.
- A pass stands only after its recorded inputs are replayed from the same clean start, with no state loads and no writes, and the referee gives the same verdict.
- If a rule can't be checked because a needed value is unconfirmed, the verdict is "can't be judged", never "passed".
- Never loosen a referee check to make a test pass. A test that shows a check is wrong is fixed by fixing the check.

## 7. One task at a time

Never work on more than one task at once. Every task has:
- A unique ID, an objective and a limited scope.
- Acceptance criteria.
- Expected changes.
- A test plan, written **before** the code.
- A completion report.

Keep tasks small. If a task holds several independent features, split it. For example, the BizHawk adapter is not one task but: connect, capabilities, memory read, memory write, screen, input, frames, save states, disconnect handling, real-emulator check.

## 8. Testing – 100% pass required

Each task's tests must cover, as relevant: normal use, invalid and unexpected input, edge cases, failure handling, data integrity, integration, regression, performance and interface behaviour.

**100% of mandatory tests must pass before a task is complete or the next one starts. 99% is a failure.**

Prohibited:
- Skipping or disabling failing tests.
- Weakening assertions to get a pass.
- Hiding errors.
- Marking unfinished work as complete.
- Moving on with known regressions.

A test may be excluded only if it is genuinely inapplicable, with the reason recorded in the tracker. Behaviour that can't be tested automatically (for example, on a real emulator) gets a written manual check, carried out and recorded.

A full pass only counts if the tests actually cover the acceptance criteria. Test real behaviour, not just that code exists.

## 9. The development loop

**PLAN → TEST PLAN → IMPLEMENT → TEST → FIX → RETEST → REGRESSION TEST → COMMIT → UPDATE TRACKER → NEXT TASK**

No stage may be skipped. Continue to the next task automatically when every gate passes, for as long as the session allows. Never claim work is done that you haven't implemented and verified.

## 10. Git

- Start each task from the latest approved checkpoint, on its own branch.
- Commit only fully tested work, and record the commit and test results in the tracker.
- Never build on an untested or failing checkpoint.
- If a task fails repeatedly, stop and report the blocker rather than letting it spread.
- **Tidy GitHub as you go (user decision, 20 December 2026).** The user's GitHub space is limited. Once a new build is handed over, delete older workflow downloads (artifacts), cancel superseded runs, and delete every other workflow run from the Actions list too (21 December 2026: "i thought you tidied all this up and deleted the old crap"). Keep "the last 2 working builds + the latest" (the user's words): three builds, each both its copies. Uploads expire after 14 days by themselves as a safety net.

## 11. When to stop and ask

Stop and ask the user only when:
- A requirement is ambiguous and a wrong guess would affect the architecture.
- A major decision is needed that hasn't been authorised (for example, changing the golden rule's scope or the first target emulator).
- An external dependency prevents reliable testing.
- A security issue is found.
- A task cannot meet its acceptance criteria.

Explain the problem, its impact and your recommendation. Never quietly change the project's direction to get around a blocker.

## 12. End of session

Report: tasks completed, commits, test results, the current task and any blockers.
