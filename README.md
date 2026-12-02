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

## Windows release

Every push builds the Windows release on GitHub Actions (`.github/workflows/windows-build.yml`):
PyInstaller builds the app, `packaging/assemble.py` puts it in `AI-Goblin-Gamer-<version>.zip`
with its start files, the EmuHawk script and `packaging/README.txt`, and the unzipped copy must
pass `AIGoblinGamer.exe --self-check`. A tag `v<version>` (matching `__version__`)
publishes the zip on the Releases page, as a pre-release while the version is a release
candidate. Either push the tag, or create a release on GitHub's Releases page with a new tag
`v<version>` on `main`: the build that the new tag starts attaches the zip to that release.

To check any copy of the app: `python -m ai_goblin_gamer --self-check`, or "Check this
copy.bat" in the release.

## Safety

Works fully offline, never modifies ROM or save files on disk, and ships no ROMs: you supply games you legally own.
