From https://github.com/mikolalysenko/ratnes (`tools/route` and `tools/kit/cpu.py`) at 2fda0b7,
MIT licence (`LICENSE`). It turns an NES game's program into C that plays its frames very fast.

Changed here:

- the imports;
- `lift.Game` takes a cartridge that `../cartridge.py` has read in place of a path;
- `translate.py` writes to an open file;
- `machine.h` can note which places ran on a card too;
- `plain.h`: a frame whose work takes longer than a frame ends where the console would interrupt
  it (it was an error); reading the picture's memory gives 0 (it was an error); and the vertical
  blank is over after its time, so that switching the interrupt on again later brings none.

No recorded run, route or fact about a game from that project is used.
