# Learn, then play: stage 1 implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task (native execution, chosen because the user is short of credits and the tasks share interfaces closely). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** the user picks a game, hands it over, presses Learn, and later presses Play to watch a learnt network play live in EmuHawk; version 0.2.0.

**Architecture:** a practice farm of EmuHawk copies, each behind the existing adapter, feeds one PPO learner (PyTorch) through an adapter-agnostic practice environment whose reward comes from a shipped value map. The same network drives Play on the visible EmuHawk. A new single-screen window replaces the tabs.

**Tech Stack:** Python 3.11+, PySide6, NumPy, PyTorch (new, optional extra `learn`; CUDA build in the Windows package), BizHawk 2.11.1 Lua bridge, pytest, ruff, mypy strict.

**Spec:** `docs/superpowers/specs/2026-12-19-learn-then-play-design.md`

## Global Constraints

- The playing is the lab's own; no code, number or branch for one game (CLAUDE.md §3). Tests use the practice game, the mock EmuHawk and made-up value maps only.
- No memory write anywhere in learning or play; nothing in this stage goes through the cheat system.
- The lab connects only to local EmuHawk; the offline guard test stays green.
- Layers point downward only (ARCHITECTURE.md §1): `ui` → `player` → `understanding` → `observation` → `adapters` → `core`; `storage` beside.
- Every task: its own branch from `main`, tests first, `pytest` 100%, `ruff check .`, `ruff format --check .`, `mypy`, five CI jobs green, a tracker row and report, then fast-forward merge.
- Picture fed to the network: grey, 84 by 84, the last 4 stacked. A move is held 4 frames. Start and Select are never pressed.
- Keep the last 5 runs per game; learning data capped at 5 GB per game.
- PyTorch is imported only inside `player/learner.py` and `player/policy.py`; everything else must import without it.

## Review Focus

1. EmuHawk copy dies or stops answering mid-learning: the farm drops that copy, restarts it, and learning carries on; nothing is lost but that copy's unfinished attempt.
2. The app is closed or crashes mid-learning: the next Learn resumes from the last saved network and curve; a half-written checkpoint is never loaded (write to a temp name, then rename).
3. A game with no value map: Learn says plainly that stage 1 needs a map and does not start; Play is unaffected by a missing map.
4. Play pressed before any learning, or with no EmuHawk: a plain line of status, no crash.
5. Disk cap reached: oldest furthest-spot states go first, then the curve is thinned; the network checkpoint is never deleted.

---

### Task 1 (T-760): the practice step

**Files:** modify `src/ai_goblin_gamer/adapters/base.py`, `bizhawk.py`, `goblin_bridge.lua`, `docs/bizhawk_bridge.md`, the mock EmuHawk under `tests/bizhawk/`; tests `tests/unit/adapters/test_practice_step.py`, `tests/bizhawk/test_bridge_practice.py`, one contract test in `tests/contract/`.

**Interfaces — produces:** `EmulatorAdapter.practice_step(pressed: Iterable[Button], frames: int) -> ScreenImage`: hold exactly `pressed` for `frames` frames (1 to 60), then return the screen of the last frame. Base implementation: `set_buttons`, `advance_frames`, `screen`. BizHawk: one `PRACTICE <buttons|-> <frames>` request answered `OK PNG <frame>` followed by the picture; protocol 8. Frame count, held buttons and memory-change bookkeeping end up exactly as after the three separate calls.

- [ ] Tests first: contract test `practice_step_equals_three_calls` (same screen bytes and frame as set_buttons + advance_frames + screen from the same state, on every adapter in the contract suite); `rejects_frames_out_of_range` (0, 61, True, 1.5 raise `ValueError` before anything is sent); `unknown_button_is_refused`; bridge under the mock: one request on the wire, reply carries the frame, a repeated id is answered again without advancing twice; a lost connection mid-step raises `AdapterError` and the adapter is disconnected.
- [ ] Implement; run the EmuHawk stand: `practice_step` at least 60 frames a second there (65 measured in the trial).
- [ ] Gates, tracker, merge.

### Task 2 (T-761): the starting point as a file

**Files:** `adapters/base.py`, `bizhawk.py`, `goblin_bridge.lua`, mock; `tests/unit/adapters/test_state_file.py`, `tests/bizhawk/test_bridge_state_file.py`.

**Interfaces — produces:** `EmulatorAdapter.save_state_file(path: Path) -> None` and `load_state_file(path: Path) -> None` behind a new capability `Capability.STATE_FILES`. The emulator writes and reads the file; the lab passes the path and never opens it. Loading counts as a state load (`state_loads`), keeps the clean history of the moment saved (a file made after any write is refused with `DirtyStateError`), and sets `handed_over`.

- [ ] Tests first: round trip on the practice adapter (save, advance, load: same screen, same frame); a path in a missing folder raises `AdapterError`; saving after a memory write is refused; bridge: `SAVEFILE`/`LOADFILE` carry the hex of the path; adapters without the capability raise `UnsupportedError`.
- [ ] Implement; stand check: a state saved by one EmuHawk loads in a second EmuHawk with the same screen.
- [ ] Gates, tracker, merge. `CLAUDE.md` §5 gains one sentence: the lab may ask the emulator to save and load its own state at a path the lab names, and reads nothing of it.

### Task 3 (T-762): value maps

**Files:** create `src/ai_goblin_gamer/understanding/value_maps.py`, package data `src/ai_goblin_gamer/value_maps/` (the NES `data.json`/`scenario.json` pairs of stable-retro 1.0.2 with its licence file, plus `index.json`), `packaging/make_value_maps.py` (builds the folder from an installed stable-retro; run by hand, output committed); tests `tests/unit/understanding/test_value_maps.py` with made-up maps in `tmp_path`.

**Interfaces — produces:**
- `ValueMap(values: Mapping[str, ValueSpec], reward: Mapping[str, float], done: Mapping[str, DoneRule])`, `ValueSpec(address: int, kind: str)`.
- `find(game: GameId, folder: Path | None = None) -> ValueMap | None` by the game's fingerprint.
- `ValueMap.read(ram: bytes) -> dict[str, int]` for every stable-retro type string (`|u1`, `>u2`, `<i4`, `>n6`, `<d2` and the like).
- `ValueMap.progress_names`, `.score_names`, `.lives_name`: chosen by rule from the scenario's reward and done blocks and the value names (no game named).

- [ ] Tests first: each type string decodes a hand-made RAM; a malformed file gives `None` and a logged line, never an exception; `find` on an unknown fingerprint is `None`; the names rules on six made-up maps; the shipped index loads and every entry parses (a data-integrity test over the package data, asserting counts only).
- [ ] Work out how a stable-retro entry is matched to EmuHawk's fingerprint (the planner's `answer-key-index.json` shows one way); record it in the tracker.
- [ ] Implement, gates, tracker, merge.

### Task 4 (T-763): the practice environment

**Files:** create `src/ai_goblin_gamer/player/practice_env.py`; tests `tests/unit/player/test_practice_env.py` (practice-game adapter, made-up map).

**Interfaces — consumes:** `practice_step`, `load_state_file`/`load_state`, `ValueMap`. **Produces:**
- `MOVES: tuple[frozenset[str], ...]`: nothing; each direction; A; B; each direction with A, with B; Left and Right with A and B. Built from the pad's own button names by role, as `player.moves` does today.
- `PracticeEnv(adapter, value_map, start, *, hold: int = 4, max_steps: int = 6000, idle_steps: int = 450)` with `reset() -> np.ndarray` (4, 84, 84 uint8) and `step(move: int) -> tuple[np.ndarray, float, bool, Attempt | None]`.
- Reward per step: progress value up by d → `min(d, 64) / 8` (a wrap of a one-byte value is undone; a jump over 64 counts 0); score up → `min(1, 0.2 * log1p(d))`; a level or stage value up by 1 to 3 → +5; lives down → −3 and the attempt ends. An attempt also ends after `idle_steps` steps with no reward, or `max_steps`.
- `Attempt(progress: float, steps: int, levels: int, lost_life: bool)`.

- [ ] Tests first: shapes and dtype; the four reward lines with exact numbers; the wrap; the three ways an attempt ends; after an end the next observation is from the start; no memory write is ever logged; the grey shrink of a known picture.
- [ ] Implement, gates, tracker, merge.

### Task 5 (T-764): the learner

**Files:** create `src/ai_goblin_gamer/player/policy.py` (the network, `act`, save and load) and `player/learner.py` (PPO); extra `learn = ["torch>=2.2"]` in `pyproject.toml`; CI installs the CPU build; tests `tests/unit/player/test_policy.py`, `test_learner.py` (marked `slow` where they train).

**Interfaces — produces:**
- `Policy(moves: int, device: str = "cpu")`; `act(observations: np.ndarray, *, greedy: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]` (moves, log-probabilities, values); `save(path)`, `Policy.load(path, device)` (temp name then rename; a file with the wrong move count or a cut-off file raises `PolicyError`).
- `Learner(policy, *, rollout: int = 128, epochs: int = 3, minibatches: int = 4, lr: float = 2.5e-4, gamma: float = 0.99, lam: float = 0.95, clip: float = 0.1, entropy: float = 0.01)`; `update(batch: Rollout) -> LearnStats`; rewards scaled by the running spread of returns, as in the trial script `learn84.py`.

- [ ] Tests first: save/load round trip gives the same moves; a cut-off file is refused; on a 2-move toy environment whose reward is +1 for move 1, 30 updates take the share of move 1 above 0.9; nothing outside these two files imports torch (an import test).
- [ ] Implement, gates, tracker, merge.

### Task 6 (T-765): the farm and a game's learning data

**Files:** create `src/ai_goblin_gamer/player/farm.py`, `src/ai_goblin_gamer/storage/learning.py`; tests `tests/unit/player/test_farm.py`, `tests/unit/storage/test_learning.py`.

**Interfaces — produces:**
- `LearningStore(folder: Path, game: GameId)`: `checkpoint_path`, `start_path`, `append_curve(point: CurvePoint)`, `curve() -> list[CurvePoint]`, `save_run(inputs) -> RunId` (keeps 5), `keep_run(run_id, to: Path)`, `size_bytes()`, `trim(cap: int = 5 * 2**30)`.
- `CurvePoint(frames: int, seconds: float, progress: float, cleared: float)`.
- `Farm(make_adapter: Callable[[int], EmulatorAdapter], copies: int, store, value_map, *, device)`: `start()`, `pause()`, `resume()`, `stop()`, `set_copies(n)`, `status() -> FarmStatus(frames, frames_per_hour, copies_alive, last_point)`, `picture() -> ScreenImage | None` (the copy furthest along). One thread per copy stepping its `PracticeEnv`; the learner updates when every live copy has a full rollout; a checkpoint and a curve point every 5 minutes.
- Mode numbers: "at the PC" 2 copies and a 50% duty cycle for the learner; "away" `max(2, cpu_count - 2)` copies capped at 12.

- [ ] Tests first (practice adapters as copies): frames counted exactly; pause stops stepping within one rollout and resume continues from the same count; a copy whose adapter raises is restarted and the others carry on; stop then a new Farm resumes from the checkpoint with the curve intact; keep-5 and trim order (Review Focus 5); a half-written checkpoint is ignored.
- [ ] Implement; trial on stable-retro outside the repository: game 3 for 2 million frames shows the same early curve as the trial. Gates, tracker, merge.

### Task 7 (T-766): Play

**Files:** create `src/ai_goblin_gamer/player/live_play.py`; tests `tests/unit/player/test_live_play.py`.

**Interfaces — produces:** `LivePlayer(adapter, policy, store, value_map | None)`: `play(should_stop: Callable[[], bool]) -> PlayResult(tries, best_progress, frames)`: steps at normal speed with greedy-off sampling as in learning, records each try's button presses, ends a try on a lost life or 5 seconds without control, then loads the starting point; saves each try through `store.save_run`.

- [ ] Tests first: presses only moves of `MOVES`; never writes memory; a try ends on the map's lives falling and the next starts from the start file; stop is honoured within one step; with no checkpoint it raises `NothingLearntError`.
- [ ] Implement, gates, tracker, merge.

### Task 8 (T-767): the new window

**Files:** create `src/ai_goblin_gamer/ui/learn_window.py`, `ui/learn_worker.py`, `ui/knows_view.py`; modify `ui/app.py` to open it; the old main window stays in the tree, unopened; tests under `tests/gui/`.

**Interfaces — produces:** the window of the approved mock-up (`/mnt/project-files/design/window-mockup.png`): Choose game, Take over from here, Learn/Pause, the two-mode switch, Play/Stop, the picture, "So far" (time, frames, tries that clear level one where the map has a level value, else best progress), the curve, What it knows (stage 1: the map's values, each marked "From a value map"), Last 5 runs with Watch and Keep, the disk line, one status line.

- [ ] Tests first (pytest-qt style already used in `tests/gui`): every control exists with the mock-up's words; buttons are enabled only when they can work (Review Focus 3 and 4 as status lines); Learn calls `Farm.start` once; the mode switch calls `set_copies`; the curve widget draws the store's points; closing the window stops the farm and the player.
- [ ] Implement, look at screenshots of it against the mock-up, gates, tracker, merge.

### Task 9 (T-768): the Windows build, the stand, and the hand-over to the user

**Files:** `packaging/assemble.py`, `.github/workflows/windows-build.yml`, `src/ai_goblin_gamer/__init__.py` (0.2.0), `packaging/README.txt`.

- [ ] The package carries PyTorch with CUDA; a start-up line says which device is used; without a usable graphics card it falls back to the processor and says so.
- [ ] On the EmuHawk stand: 2 copies learn game 3 for 30 minutes without a dropped copy; Play runs in a third EmuHawk; the numbers go in the tracker.
- [ ] Whole-branch review by a fresh reviewer (requesting-code-review), fixes, CI green, the Windows artifact, a short how-to for the user with the expected learning times.
