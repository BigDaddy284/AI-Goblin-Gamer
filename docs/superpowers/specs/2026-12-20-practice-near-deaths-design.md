# Practice near the deaths, prove from the start (design, 20 December 2026)

## Why

The user's first night (game NES 33d23c2f): it clears the first level 9 times in 10 and
handles the second well, but dies on the third "with a stupid jump". Every try starts at the
user's starting point, so the third level gets only the few tries that reach it.

The user: "let it pick spots near where it keeps dying", "once at the end of each level it
should replay it's self to prove to it's self it can make it to the end in 1 go", and the
headline should move on: "once ... completes the first level 10/10, it moves on to Clearing
level 2 9/10 then level at 10/10 it goes to level 3 etc".

## What changes

1. **Trouble spots.** While a copy practises, every 40 moves (160 frames, under 3 seconds)
   it asks its EmuHawk to keep the moment, in memory. It keeps the last three of the try.
   When the try ends with a life lost, the oldest of those three (3 to 8 seconds before the
   death) becomes a trouble spot. Each copy keeps its 24 latest trouble spots; older ones
   are let go. A place where it dies often fills the list, so it is picked often; once it
   stops dying there, newer spots push it out.
2. **Half and half.** Each new try starts at the user's starting point half the time, and
   at a trouble spot picked at random the other half (always the starting point while the
   copy has none).
3. **Proof from the start.** Only tries that began at the user's starting point count: for
   the curve, the headline, "How far it gets" and the stuck hint. A try from a trouble spot
   teaches, but proves nothing. Play still starts at the starting point.
4. **The headline moves on.** Each curve point also keeps, for the counted tries, the share
   that cleared at least 1, 2, 3 ... levels. The headline names the first level not yet
   cleared 10 times in 10: "Clears level 2 in 6 of 10 tries". When that reaches 10 of 10 it
   names level 3, and so on. Levels are counted from the user's starting point.

## Rules kept

- Every press is the lab's own. The kept moments are the emulator's own, made during the
  lab's own practice; nothing is written to the game's memory.
- No code for one game: the spot spacing, list size and share are the same for every game.
  A game whose value map has no lives count gets no trouble spots; one with no level count
  keeps the old headline.
- Older curve files still load (the new field is optional).

## Approaches considered

- Spots kept as files shared by all copies: one list for the whole farm, but a file per
  death on disk. In memory per copy was picked: nothing on disk, and twelve copies find the
  same hard places anyway.
- Weighting spots by how far along they are: the plain list already favours where it dies
  most; kept simple.
- A separate "proof run" phase: half the tries always start at the starting point, which is
  the proof the user asked for, without pausing practice.
