# AI Goblin Gamer

A Windows app that hooks into an emulator, learns a retro game purely from the game itself (no wikis, guides or internet), makes its own cheats to scout, then plays and beats challenges you set, such as "no damage, no cheats", and proves every pass.

**Status:** early development. See `TASK_TRACKER.md` for progress.

## Documents

- `DESIGN.md` – what the product does.
- `CLAUDE.md` – development rules.
- `TASK_TRACKER.md` – tasks, status and results.
- `TESTING_STRATEGY.md` – testing standards and quality gates.
- `ARCHITECTURE.md` – structure, interfaces and decisions.
- `REFERENCE_VIDEO.md` – the target behaviour, in words.

## Development

Requires Python 3.11+.

```
pip install -e .[dev]
pytest
ruff check .
mypy
```

## Safety

Works fully offline, never modifies ROM or save files on disk, and ships no ROMs: you supply games you legally own.
