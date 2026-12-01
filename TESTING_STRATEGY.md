# Testing Strategy

How AI Goblin Gamer is tested. CLAUDE.md §8 sets the rules; this file sets the standards and gates that apply them.

## 1. Quality gates (every task)

A task is complete only when all of these pass, locally and in CI on Windows and Linux:

| Gate | Command | Requirement |
|---|---|---|
| Tests | `pytest` | 100% of mandatory tests pass; no skips except recorded inapplicable ones |
| Lint | `ruff check .` | no findings |
| Format | `ruff format --check .` | no changes needed |
| Types | `mypy` | no errors in strict mode |
| Regression | full `pytest` on the task branch | nothing that passed before now fails |

A test may be excluded only when genuinely inapplicable, with the reason recorded in `TASK_TRACKER.md`. `pytest` runs with `--strict-markers` and treats warnings as errors.

## 2. What each task's tests cover

As relevant to the task: normal use, invalid and unexpected input, edge cases, failure handling, data integrity, integration, regression, performance and interface behaviour. Tests check real behaviour through public interfaces, not merely that code exists. Each acceptance criterion maps to at least one named test, recorded in the task's test plan.

## 3. Test layout

- `tests/unit/` – one module at a time, no emulator, no disk outside `tmp_path`.
- `tests/contract/` – the adapter contract suite (T-006), run against every adapter.
- `tests/integration/` – several layers together, driven by the practice game.
- `tests/gui/` – interface tests (Qt, offscreen platform).
- Markers: `slow` (long-running, still run in CI), `gui` (needs Qt), `real_emulator` (needs BizHawk; never runs in CI, see §5).

## 4. The practice game

Automated tests run the lab against the practice game (T-004) through the practice-game adapter (T-005), never a real emulator.

- Lab code and lab tests must not import the practice game package or read its constants. Only the practice-game adapter and the contract suite may. An automated import check enforces this.
- Tests assert what the lab *discovered* (with evidence), not values copied from the practice game's source.
- The practice game is deterministic: the same inputs from the same state always give the same frames.

## 5. Offline and safety tests

- A test proves the lab opens no network connection other than to the local emulator (T-007).
- Tests prove memory writes happen only through the cheat system and are always logged.
- Referee tests prove a run with any write, or any active cheat, can never pass; and that an unconfirmed value gives "can't be judged".

## 6. Manual checks

Behaviour that can't be tested automatically (BizHawk on the user's PC, visual layout) gets a written manual check in the task's test plan: steps, expected result, actual result, date, who ran it. It is recorded in the tracker before the task is complete.

## 7. Fixtures and data

No fixture, test or data file may contain facts about a real game (CLAUDE.md §3). Real ROMs and save states are never committed.
