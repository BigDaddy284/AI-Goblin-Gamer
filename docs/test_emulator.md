# The test emulator on our side (T-747)

A headless NES emulator the threads that build and check the lab use, so a build meets a real game here before the user runs it (A-033). Nothing in this page is about any game (CLAUDE.md §3).

## What it is

- **`ai_goblin_gamer.adapters.headless.HeadlessAdapter(rom_path)`**: the whole `EmulatorAdapter` interface over the emulator package [`cynes`](https://pypi.org/project/cynes/) (MIT licence), without a window. Memory: the console's own RAM, area `RAM`, 2,048 bytes, writable. Buttons: the pad's eight, named as the BizHawk adapter names them (`P1 Up`, `P1 Down`, `P1 Left`, `P1 Right`, `P1 Start`, `P1 Select`, `P1 B`, `P1 A`). Frames, the screen (256 × 240), save states (kept in memory), power-on (a new emulator from the file, frame 0) and memory writes (through the adapter's write method, in the write log like every adapter's). No speed control: it runs as fast as it can. It makes no network connection.
- **The fingerprint** is `GameId("NES", "sha1", <sha1 of the file's bytes>)`: the only reading of the game file by the lab. The package itself loads the file.
- **A game whose processor stops** on an instruction it doesn't know: the log says so once, frames go on and the game doesn't move, as on a console, until a state is loaded or the game is powered on again.
- **The runner**, `python -m ai_goblin_gamer.headless_run`: the seven steps the window runs, on a game file here.

It is an optional extra. The Windows app doesn't carry it, and no lab module imports it (a test checks).

## Install

```
pip install -e .[dev,headless]
```

Without the package, `import ai_goblin_gamer`, `--version` and the app work as before; `HeadlessAdapter(...)` says how to install it, and the headless tests are skipped with the reason "the headless emulator package is not installed".

## Run the seven steps on a game

```
python -m ai_goblin_gamer.headless_run --rom PATH --store FOLDER [--log FILE] [--practise-frames N]
```

- `--rom`: the game file. A file the user gave lives only in the project's private files (`/mnt/project-files/roms/`): copy it to a temporary folder outside the repository for a run, never commit it, never open it to read it.
- `--store`: the folder the game's notebook is kept in, as the app keeps it (`<game key>.sqlite`, the network beside it, the cheats and counted runs). What was kept there before is picked up, as the app does.
- `--log`: the log, in the app's own format (the lab's lines, `Lab: ...` for each step, `Recorded: ...` for findings, a line a minute with the pace). Without it the log goes to the console.
- `--practise-frames`: the frames the network practises without cheats in step 3 (the app's default otherwise).

It prints each step's outcome and ends with exit code 0 when the run finished without an error, whatever the steps' outcomes. A path that isn't a file, the package missing, a file the emulator can't load or an error in the run: one line saying why, and a code that isn't 0.

## Tests

`tests/support/cartridge.py` makes a tiny NES program of our own (mapper 0, hand-assembled): each frame it reads the pad; Right adds 1 to one RAM byte and Left takes 1 from it, another byte counts frames, A adds 1 to a third. The tests in `tests/headless/` run the adapter contract on it, determinism and exact restore, the write log and a state's history, the lab's way-in search, the runner, and the checks that the app works without the package and no lab module imports it.
