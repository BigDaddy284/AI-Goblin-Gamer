# Learn, then play: design

19 December 2026. Agreed with Boss in the thread "Get the lab beating levels". Status: waiting for Boss's approval.

## 1. What this is for

Boss wants an AI that properly learns a retro game and then plays it. Boss leaves the lab running on a game for hours or days. Later Boss loads the same game in EmuHawk, presses Play, and watches the lab play live from what it learnt. It must work across their roughly 500 NES games with no fix for any single game.

The lab up to 0.1.0rc30 does something else. It searches with save states for one run that loses no life and replays that recording. Boss's verdict on it was "far from impressive", and the trial numbers agree: about one game in nine gets through all seven steps, and the furthest run on their third game stalled in level one.

## 2. Decisions Boss made (19 December 2026)

1. **Learn, then play.** Long learning time is fine. A lucky recording is not.
2. **A learnt skill does the playing.** It looks at the screen and reacts moment to moment. It may die sometimes. It is not a replay of a route.
3. **Instinct plays, understanding sits beside it.** The lab also writes down what it can honestly work out about the game and shows it, and says so where it can't.
4. **Several hidden EmuHawks practise at once**, with one learner on their graphics card (RTX 3090, 32 GB memory).
5. **Boss uses the PC about 15 hours a day.** Video and light programs must stay smooth while the lab learns.
6. **The lab may use ready-made value maps.** These are files that say where a game's score, lives and progress sit in its memory. What it may never do is copy someone else's button presses, routes or timings and play them back.
7. **Keep only the last 5 runs per game**, deleted automatically. (Changed to 100 at the user's request, 20 December 2026: "as the files are only small".)
8. **A much simpler window.**

## 3. Goals, non-goals, anti-goals

**Goals**
- Learn any NES game from the hand-over moment, for as long as it is left running, across many sessions.
- Play live in EmuHawk from what it learnt, from whatever moment the game is at.
- Show honest progress while learning: how far it gets, climbing over time.
- Stay out of the way of normal PC use.

**Not in this design**
- Other consoles. Nothing here blocks them, but only NES is tested.
- Getting through a game's menus. The hand-over stays: Boss brings the game to its starting moment.
- Beating whole games on day one. The first target is clearing level one of their third game and visibly improving on others.

**What would make it a failure even if it runs**
- Play that is really a stored list of button presses.
- A fix, a setting or a number that exists for one game.
- A window that needs explaining.
- Learning that makes the PC unpleasant to use.

## 4. The rule change

The old golden rule was "nothing from outside the game, ever". Boss replaced it with this.

**The playing is the lab's own.** Every button press the lab makes while learning or playing comes from its own practice. It never uses anyone else's button presses, recordings, routes, timings, walkthroughs or guides.

What is now allowed: value maps shipped inside the app (see §6.3). Each fact shown to Boss says where it came from: "from a value map" or "found by the lab".

What does not change:
- While running, the lab connects only to EmuHawk on the same PC. No internet.
- The person never plays for the lab after the hand-over.
- The game is touched only through the emulator. No reading or patching of game files beyond the fingerprint.
- Nothing is written into the game's memory while learning or playing. (Cheats are no longer part of the main route.)
- A challenge pass must still be proved by replaying its button presses from a clean start.

`DESIGN.md` §2 and `CLAUDE.md` §3 are rewritten to say this as the first task.

## 5. Approaches considered

**How it practises**
1. One EmuHawk, as now. Simple, but about 10 million frames a day, and a game needs tens of millions. Weeks per game. Rejected.
2. A fast emulator built into the app for practice, EmuHawk for Play. Fastest, but it learns on one emulator and plays on another, save points can't move between them, and it is NES only. Rejected: what it learnt may not carry over.
3. **Several hidden EmuHawks at once, one learner on the graphics card. Chosen by Boss.** Everything is learnt on the emulator it plays in.

**What does the playing** (Boss chose 2)
1. Its best remembered route. Rejected: a recording.
2. **A learnt skill reacting to the screen.**
3. The same plus trying futures before each move. Kept as a possible later switch.

**What it knows** (Boss chose 3)
1. Instinct only.
2. Readable facts only. Rejected as the base: finding one lives number took two weeks and many games don't fit.
3. **Instinct plays; readable understanding is built beside it.**

## 6. How it works

### 6.1 The practice farm

- The app starts N copies of EmuHawk, each with the lab's bridge script on its own local port, sound off, window minimised, running as fast as it can.
- Each copy loads the starting point Boss handed over. The hand-over happens once, in the EmuHawk Boss can see. The lab saves that moment to a state file through the emulator and gives the same file to every copy.
- The bridge gets one new command, a **practice step**: hold these buttons for k frames, then send back a small grey picture and a short list of memory values, all in one message. Today each frame and each screen is its own round trip, which is the main thing limiting speed.
- N comes from the mode (§6.6).
- **Where the copies come from.** The window has one "Choose game" button that opens a file picker. The app remembers the game file's path and where EmuHawk is (the existing launcher already finds EmuHawk). From those it starts the visible EmuHawk for the hand-over and Play, and the hidden copies for practice. The app passes the path to EmuHawk and hashes the file for its fingerprint; it reads nothing else of it.
- The visible EmuHawk does not need to stay open while learning. The picture in the window comes from one of the hidden copies.
- A real EmuHawk stand exists on our side (`/mnt/project-files/tools/emuhawk-stand/`, BizHawk 2.11.1 for Linux). It is where the bridge and the farm are checked before a build goes to Boss.

**Speed gate.** Before anything else is built, the practice step is measured on the EmuHawk stand: frames a second for one copy and for several. The target is about 1,000 game frames a second in total in Away mode. If the farm can't come near that, the design stops and comes back to Boss. See §9.

### 6.2 The learner (the instinct)

- A small picture-reading neural network, trained on the graphics card with PyTorch. Input: the last 4 screens, shrunk to 84 by 84 and grey. Output: which buttons to hold for the next 4 frames. Buttons are the pad's directions and action buttons and their pairs; Start and Select are left out.
- Method: PPO, the standard dependable method for this, fed by all the copies at once.
- **An attempt** starts from the hand-over moment or from one of the lab's own "furthest spots" (below). It ends when a life is lost, when nothing has been gained for a while, or at a time cap.
- **Furthest spots.** While practising, the lab saves states at the furthest points it reaches, a capped number of them. Some attempts start from those, so it works on the hard parts instead of replaying the easy start every time. These are the lab's own states, reached by its own play, with nothing written.
- **How far it gets** is one measure for every game: how far the picture has moved on since the start of the try (the measure the lab already has from T-756b), plus the map's progress value where the map has one. The curve in the window, "the copy that is furthest along" and the furthest spots all use it, from stage 1. On a game whose picture does not move, the curve shows score from the map, or time survived when there is no map.
- The network, its training state and the learning curve are saved every few minutes, so learning survives a crash, a restart or closing the app.

Before this, T-734 (6 December) tried a learning player. It was a small network reading a few named memory values, trained for minutes on one emulator inside the seven steps. This design differs in kind: it reads the screen, trains for millions of frames, and is the product instead of a step.

### 6.3 What counts as doing well

In this order:

1. **The game has a value map.** Reward for the map's progress value going up (how far the picture has scrolled, a level number, a progress counter) and for score going up. An attempt ends with a penalty when the map's lives value drops.
2. **No map.** General signals the lab already has: reward for the picture moving on the way it has been going and for sights never seen before; an attempt ends with a penalty when the lab loses control of what it steers. Where the lab's own setback finder has proved a value, that is used too.

The value maps are the per-game `data.json` and `scenario.json` files of stable-retro (MIT licence, which is shipped with them). They are matched to a game by its fingerprint. Only those two files are used. The library's saved states are not shipped or used: they are someone else's starting moments, and the hand-over is Boss's.

No reward, penalty or setting is written for any one game. A map is data looked up by fingerprint; the code that reads it is the same for every game.

### 6.4 Play

- Boss loads the game in EmuHawk, brings it to any moment in play, and presses Play.
- The lab reads the screen and presses buttons live, at normal speed, through the visible EmuHawk. It carries on until Boss presses Stop.
- **A try** ends when a life is lost or when the lab has had no control of anything for a few seconds (a game over, a screen waiting for Start). The lab then loads the hand-over starting point and begins the next try. This is the hand-over rule of 10 December: the lab never presses its way through menus. A game that needs Start between levels will stop there; that limit is shown as "waiting at a screen it can't pass" and is a known gap.
- Play can run while the farm is learning. It uses the most recently saved network.
- Play is available as soon as learning has started. On day one it will be bad. That is the point of being able to look.
- Each Play run is recorded as its button presses (small). The last 5 per game are kept and older ones are deleted. A "Keep" button copies one to a folder that is never cleaned.
- Total learning data per game has a cap, shown in the window.

### 6.5 Understanding (after the instinct works)

A plain page per game listing what the lab can honestly say, each with where it came from and a short clip or picture as evidence:
- what it controls on screen, and what each button does to it;
- what ends an attempt: pictures of the moments just before it died, grouped by what was on screen;
- where progress comes from, and where a level ends;
- values from the map, labelled as from the map.

Anything it can't work out is listed as "not worked out yet". Where facts are solid they also feed the learner (§6.3). This stage is designed in detail when stage 2 is done; the page above is its target.

### 6.6 Being polite

- **At the PC (default):** 2 practice copies, learner limited to a share of the graphics card (it rests between batches), everything at below-normal priority.
- **Away:** as many copies as the processor comfortably runs (8 or more), learner unrestricted.
- A switch in the window chooses. The exact numbers are set by measuring on Boss's PC in the first build, and shown as "frames learnt per hour" so Boss can see the cost of each mode.

### 6.7 The window

One window, no tabs.

```
+----------------------------------------------------------------+
|  AI Goblin Gamer        [ Choose game ]  Game: 33d23c2f (NES)  |
+--------------------------------------+-------------------------+
|                                      |  [ Take over from here ]|
|                                      |                         |
|           the game picture           |  [  Learn  ] [ Pause ]  |
|      (the copy that is furthest      |  Mode: (o) At the PC    |
|       along, or the Play run)        |        ( ) Away         |
|                                      |                         |
|                                      |  [  Play  ]  [ Stop ]   |
+--------------------------------------+-------------------------+
|  Learnt: 14 h 20 min   31 million frames   6.1 million / hour  |
|  How far it gets:   ___________/‾‾‾‾‾‾\____/‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾   |
|                     start                              now     |
+----------------------------------------------------------------+
|  What it knows  |  Last 5 runs  |  Disk: 1.2 GB of 5 GB        |
+----------------------------------------------------------------+
```

- "What it knows" opens the understanding page (§6.5). "Last 5 runs" lists them with Watch and Keep.
- Everything else in today's window (Map, Cheats, Challenges, Notebook, the memory grid, the seven-step panel, the console) is removed from view. The code stays until a later clean-up, so the proof and referee parts can be reused in stage 4.
- One line of plain status under the buttons says what it is doing or what it needs ("Start EmuHawk and load a game").

## 7. What happens to the old lab

- The seven-step run stops being the route. It is not developed further.
- Kept and reused: the EmuHawk adapter and bridge, the hand-over, the sign of control, the picture-movement measure, storage, the referee and the proof replay.
- Challenges ("no life lost, no cheats", proved by replay) come back in stage 4 as a test of the learnt player: a live run is recorded, judged, and replayed from the clean start.

## 8. Stages

Each stage ends with a Windows build Boss can run.

0. **Speed gate and rule change.** Rewrite the golden rule in the documents. Add the practice step to the bridge and measure the farm on the stand. No build.
1. **Learn and Play on games with a value map, in the new window.** Target: their third game (33d23c2f) clears level one in more than half of 10 Play tries after 12 million frames of learning (§9).
2. **Games without a map.** The general signals of §6.3.
3. **Understanding page.**
4. **Challenges with proof on the learnt player.**

## 9. The trial (throwaway, on our side)

Run overnight on 19 December on the test emulator (stable-retro), not EmuHawk, on a 4-processor machine with no graphics card. A plain version of §6.2 and §6.3: PPO on the grey shrunk screen, reward from each game's value map, an attempt ended when the map's lives value drops. No furthest-spot restarts, no tuning for any game. Scripts and logs: `/mnt/project-files/runs/learn-trial/`.

**Their third game (33d23c2f)**, 12 million frames of practice, 8 copies, 2 h 20 min here:

| Frames practised | Average distance per try | Tries that clear level one |
|---|---|---|
| 0.3 million | 674 | 0 in 100 |
| 4 million | 818 | 0 in 100 |
| 6 million | 1,191 | 1 in 100 |
| 8 million | 2,027 | 14 in 100 |
| 10 million | 2,962 | 55 in 100 |
| 12 million | 3,327 | 71 in 100 |

It was flat for the first 5 million frames, then climbed quickly. For comparison, the rc30 search stalled in level one on EmuHawk and never plays live. No try cleared level two yet; the curve was still rising when the trial stopped.

**Their first game (dcd64d1b)**, 4.6 million frames (stopped early to free the machine): average score per life rose from about 4,200 to 9,000. Its map names only score and lives.

**Their fourth game (b36ece8f)**, 4.6 million frames: average score per try rose from about 950 to 1,800 and tries lasted 65% longer. Its map names only score, lives and health.

**What this says**
- The approach works on a game with a progress value in its map, with nothing written for that game.
- Games whose map has only score improve, but more slowly. They are the first place the general "picture moves on" signal of §6.3 should be added.
- A sharper picture (84 by 84) mattered; a first run at 52 by 56 learnt more slowly.
- Expect a long flat start. The window's curve must make clear that this is normal.

**What it means for learning time on Boss's PC.** 12 million frames is about 55 hours of the game at normal speed. How long that takes depends on the farm's speed, which stage 0 measures. At 1,000 frames a second in total it is about 3.5 hours in Away mode. In At-the-PC mode with 2 copies it would be around four times longer, roughly 13 hours. A realistic pattern is At-the-PC during the day and Away overnight: one night should cover it.

**Stage 1 target, from this:** on their third game, after 12 million frames of learning, Play clears level one in more than half of 10 tries on real EmuHawk.

## 10. How the work is done

Boss asked for this thread to work with the Superpowers workflow. Proposal: this thread plans and builds, one task at a time, test first, with a review before each merge. The standing gates stay: every test passes, lint, format and type checks, CI green on Windows and Linux, the tracker updated. This replaces the separate planner, build and check threads of `CLAUDE.md` §1a, which is rewritten in stage 0.

## 11. Calls made by Claude (check these)

- A "Choose game" file picker, so the app can start the hidden copies itself.
- A try ends by loading the starting point; games that need Start between levels are a known gap.
- One "how far" measure for every game, taken from how far the picture has moved.
- PyTorch with graphics-card support is added to the app. The Windows download grows to roughly 3 GB.
- PPO as the learning method, 4-frame button holds, grey shrunk screens.
- "Furthest spots" restarts.
- Play starts from wherever the game is, not only the hand-over moment.
- Old window parts hidden, not deleted, until stage 4.
- Only the two value-map files per game are shipped; the library's saved states are not.
- The numbers for the two modes are set by measurement on Boss's PC.

## 12. Left to the builder

- The exact network size and PPO settings, tuned in the trial and stage 1.
- The message format of the practice step.
- How EmuHawk copies are started, watched and restarted if one dies.
- File layout of a game's learning data.
- Matching a game's fingerprint to its value map (the library's own hashes are not the fingerprint EmuHawk reports; the index used for grading shows one way).

## 13. Risks

- **Farm speed on real EmuHawk.** Measured first (§6.1). If too slow, back to Boss.
- **Games without a map may learn poorly.** Stage 2 is where that is found out; the lab shows the curve honestly either way.
- **Some games are too hard for this learner in days**, for example ones needing long-term planning or backtracking. The window shows a flat line; the lab does not pretend.
- **The Linux stand is not Windows.** Speeds measured here are evidence, not proof, of speeds on Boss's PC.
