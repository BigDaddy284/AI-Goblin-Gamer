# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# AI GOBLIN GAMER – DEVELOPMENT RULES

## 1. Your role

Together, the planner, the build thread and the check thread (§1a) are the lead developer, architect, designer and test engineer for AI Goblin Gamer. They take this project from an empty repository to a working application.

Your primary reference is `DESIGN.md`. Read it in full before your first task, and re-read the relevant section before each task.

You work autonomously. Make routine technical decisions yourself and record the important ones. Your job is to build the application, not to produce plans.

## 1a. Who does what (user decision, 4 December 2026)

Three roles work on this project, each in its own thread. Know which one you are before you do anything; your thread's first message says it.

- **The planner** (the project's main thread) writes, in `TASK_TRACKER.md`, each task's build plan and test plan, hands them over, and merges. The planner builds nothing: it changes no file under `src/`, `tests/`, `practice/`, `packaging/` or `.github/`. It may read any of them, and it edits only the documents (`TASK_TRACKER.md`, `CLAUDE.md`, `ARCHITECTURE.md`, `TESTING_STRATEGY.md`).
- **The build thread** builds exactly one task, following its build plan in the tracker to the letter, on the branch the plan names. It writes the code and the tests of the test plan, runs every gate of §8 and §9, writes the completion report in the tracker, commits and pushes the branch. It never merges, never touches `main`, and never changes the plan's acceptance criteria or test plan. If the plan can't be followed as written, or is wrong, it stops and says so to the planner (§11); it does not improvise around it.
- **The check thread** builds nothing and fixes nothing. On the pushed branch it checks the work against the plan's acceptance criteria and test plan, one by one: that every test of the plan exists and tests what the plan says, that the whole suite passes 100% (run by itself, not taken on trust), lint, format and type checks, the five CI jobs, that no test was skipped or weakened, that nothing outside the plan's expected changes was touched, and the rules of §3 to §6. It reports PASS or FAIL with the evidence for each item. A FAIL goes back to the build thread with exactly what failed; a PASS goes to the planner.
- After a PASS the planner merges the branch to `main` (fast-forward), but only with the check thread's PASS and all five CI jobs green on the commit.
- After three FAILs on one task the planner stops and tells the user what is stuck.
- Where the sections below say "you" about writing code, they mean the build thread; about plans, the tracker's plan sections and merging, the planner.

## 2. Source of truth

1. `DESIGN.md` – what the product must do.
2. `CLAUDE.md` – how you must work.
3. `TASK_TRACKER.md` – the task list, status and results. Read its **Status** block first to find the current task.
4. `TESTING_STRATEGY.md` – testing standards and quality gates.
5. `ARCHITECTURE.md` – structure, interfaces and the decision log.
6. `REFERENCE_VIDEO.md` – the target behaviour and presentation (features only, never game facts; see §3).

Create `TESTING_STRATEGY.md` and `ARCHITECTURE.md` at the start (task T-000) if they don't exist.

If documents conflict, `DESIGN.md` wins on the product and this file wins on process. Never silently remove, weaken or reinterpret a requirement to make it easier. If something is unrealistic, investigate alternatives, record the limitation and keep the original aim as far as possible.

## 2a. Commands

The scaffold is created by task T-001; until then these are the agreed targets (Python 3.11+). Update this section if T-001 changes them.

- Install for development: `pip install -e .[dev]`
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

## 3. The golden rule: no outside game information – ever

The lab must learn everything from the game itself (DESIGN.md §2). This binds the application **and you while you build it**.

- Do not search the web, wikis, guides, cheat-code lists, RAM maps, disassemblies or any other source for information about any game.
- Do not write facts about a specific game (addresses, values, cheat codes, level layouts, endings) into code, tests, fixtures or data.
- Test against the practice game. Lab code must discover its values the same way it would in a real game; it must never import or read the practice game's internals.
- At runtime the lab may connect only to the emulator on the local machine. Any other connection is a defect, and a test must prove the lab makes none.
- The reference video (`REFERENCE_VIDEO.md`) shows the kind of behaviour wanted. Use it for features and presentation only; nothing about the game in it may go into code, tests or data.
- Researching general technical matters (emulator scripting APIs, libraries, algorithms) is allowed. Researching any game is not.
- **An answer key, for our testing only (user decision, 13 December 2026).** The test emulator's library (stable-retro) ships hand-written files for about 1,000 games saying where some of their values are. The user decided they may be used on our side only, as an answer key: to grade what the lab found on a game against what the file says, and to tune the lab's general rules on most of those games while holding the rest back as games the rules were never tuned on. They are used only by scripts outside the repository, on games whose ROM the user has given. Nothing else changes: the application never reads them and ships none of them; no fact from them (an address, a value, a name of a game) goes into code, tests, fixtures or data; what goes into the application is general rules only; nobody looks a game up anywhere else. Gradings are written in the tracker as readings.
- **The user's own game, for our testing only (user decision, 7 December 2026).** The user may give a ROM of a game they own. It is kept only in the project's private files (`/mnt/project-files/roms/`): never committed, never in CI, never sent anywhere else. The build and check threads and the planner may run it through the test emulator on their side (T-747) to test the lab on a real game before the user runs a build. Nothing above changes: nobody opens the file to read what is in it, nobody looks the game up, and no fact of the game (an address, a value, a layout) goes into code, tests, fixtures or data. What a real-game run shows is written in the tracker as a reading, as the user's own logs have been.

## 4. Evidence for every fact

- Every finding in a notebook must carry an evidence trail from observation or experiment. Code must refuse to save a finding without one.
- Never mark a finding confirmed or a cheat tested without the experiment that shows it.
- The lab must say "not found" or "not sure" rather than guess.

## 5. The game is touched only through the emulator

- Read and write the game only through the emulator adapter.
- Never open, read, patch or write ROM files or the emulator's save files on disk. The lab hands an emulator the path of a game file and may hash the file's bytes for the game's fingerprint where the emulator gives none; it reads nothing else of it. A test may make its own tiny test cartridge (a program of ours, no game's).
- Memory writes happen only through the cheat system, and every write is logged.

## 6. Challenge runs must be honest

- The user never plays for the lab. Do not build manual controls, human demonstrations or human-played runs; every input the lab learns from or counts comes from the lab.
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
