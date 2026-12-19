# AI GOBLIN GAMER
## A lab that teaches itself how a game works, then proves it can beat your challenges

**Application:** Standalone Windows desktop software
**Status:** Design draft for review
**Core principle:** Everything the lab knows, it learned from the game itself.

---

> **Direction change, 19 December 2026.** The product is now "learn, then play": the lab practises a game for hours or days, then plays it live from what it learnt. The design is `docs/superpowers/specs/2026-12-19-learn-then-play-design.md`; where it and this document differ, it wins. §2 below is rewritten to match. The seven-step lab, cheats for scouting and the old window described further down are no longer the main route; the referee and the proof replay stay and return as a test of the learnt player.

# 1. Vision

AI Goblin Gamer opens a retro game in an emulator and sets out to understand it completely: what every important value in memory means, what each button does, how you get hurt, how you lose, how you progress and how the game ends.

To reach parts of the game it can't get to yet, the lab makes its own cheats out of what it has learned, such as infinite health, a frozen timer or a level skip, and uses them to explore further.

Once it understands the game, you set challenges, for example:

- Complete the game without taking damage, no cheats.
- Finish level 3 without losing a life.
- Complete the game in under 30 minutes, no rewinds.

The lab then plays the game itself to meet the challenge, and acts as a strict referee: a challenge only counts as passed if the lab can prove, frame by frame, that every rule was kept.

The person never plays the game for the lab. Every button press the lab learns from or counts comes from the lab.

**The hand-over (user decision, 10 December 2026).** The person brings the game, in the emulator and with the emulator's own controls, to the moment the lab is to start from (a level just begun, say), then presses "Take over from here". The lab saves that moment: it is its starting point for learning, practice, challenge runs and the proof replay, and from then on the person does not touch the game. The lab does not learn a game's opening screens or menus, and never presses its own way into play or back into it: when a go ends and the game does not give control back by itself, the lab puts the game back at the starting point. If the lab can't see that it steers anything at the moment handed over, it says so at once and asks for another moment. Reason: getting through each game's menus is a different problem from playing, it was the part that failed most on games the lab had not seen, and the person has hundreds of games.

**Reference.** The target experience is the video `videoplayback.mp4` that Boss supplied (summarised in `REFERENCE_VIDEO.md`): an AI that has never seen a fighting game reads its memory, works out its controls, scouts the whole game with cheats on, runs its own experiments, and then beats the game on the hardest setting without taking a single hit, while the screen shows what it is thinking. Then it does it again with a different character and stricter style rules. The video shows the *kind* of behaviour wanted; nothing about that particular game may be written into the lab (§2).

**You decide what counts as winning. The lab works out the game and how to win it.**

# 2. The golden rule: the playing is the lab's own

(User decision, 19 December 2026. Before this the rule was "learn only from the game".)

Every button press the lab makes, while learning or playing, comes from its own practice.

It must never use:
- Anyone else's button presses, recordings, routes or timings (a recorded run, a tool-assisted run, a demonstration).
- Game wikis, guides, FAQs, walkthroughs, videos or forums.
- Any internet service at all. While running, the only connection the lab may make is to the emulator on the same computer.
- Code, settings or numbers written for one particular game.

It may use:
- **Value maps shipped inside the app:** ready-made files that say where a game's score, lives and progress sit in its memory. They are looked up by the game's fingerprint and read by the same code for every game.
- Everything it observes and works out for itself.

Every fact the lab shows says where it came from: "from a value map" or "found by the lab". A fact the lab found for itself must still be traceable to something it observed.

The person never plays for the lab after the hand-over, and a challenge verdict never rests on a fact only a person has vouched for.

# 3. How the lab works: five stages

The lab works through the stages in order for a new game, and returns to earlier stages whenever it finds something new.

## 3.1 Stage 1 – Observe

- Connect to the emulator and identify the game by its fingerprint (hash).
- Read all the memory the emulator exposes.
- Capture the screen.
- Find the controller buttons available.
- Record every frame's memory, screen and inputs while the game runs.

## 3.2 Stage 2 – Map

The lab finds and names the game's important values and things:

- **Memory values:** lives, health, score, timer, money, position, level or stage, inventory, switches and flags.
- **Screen:** the player, enemies, hazards, items, ground and walls.
- **Controls:** what each button does in each situation (menu, walking, jumping, attacking).
- **Events:** getting hit, losing a life, collecting something, finishing a level, game over, the game's ending.
- **Relationships:** which events cause which changes (hit by an enemy, then health goes down; health reaches zero, then a life is lost).

- **Game setup:** the game's own settings (difficulty, character picked, game mode) found in memory, so challenge rules about them can be checked.
- **The route:** the order of stages, opponents or areas, learned by scouting (Stage 4).

**Working out the controls.** The lab starts from the buttons the emulator reports, then finds out what the game does with them: how many distinct actions there are, whether a button changes meaning mid-game, and which sequences of presses produce special moves. If the game needs more buttons than the default controller layout gives, the lab notices and asks the emulator for the fuller layout.

**Measuring.** The lab measures what matters for winning, by experiment: how much damage each action does, how far an action reaches, how long it takes, which actions get the player out of danger and how often.

**Setbacks (user decision, 7 December 2026).** The lab doesn't look for lives as such. It watches its own play for the moments it loses control of what it steers (a death, a crash), often with being sent back; when control never comes back, the go has ended. The values that drop at every such moment and at no other time are what a setback takes; the one at its lowest when the go ends is what ends it. It proves each by loading a state from just before a setback and playing so as to avoid it: no setback, no drop.

It does this with **controlled experiments**:
1. Save the game's state.
2. Make one change, such as pressing a button or walking into an enemy.
3. Observe what changes in memory and on screen.
4. Load the state and repeat, varying one thing at a time.
5. Keep only relationships that hold up consistently.

## 3.3 Stage 3 – Confidence

Every finding has a confidence level:

| Level | Meaning |
|---|---|
| Confirmed | Proved by repeated experiments with no contradiction |
| High | Strong, consistent evidence |
| Medium | Some evidence, not yet tested directly |
| Guess | A possibility worth testing |
| Unknown | Not found |

The lab never pretends to understand something it has not verified, and says plainly what it has not found.

## 3.4 Stage 4 – Explore with cheats

The lab builds cheats from its own confirmed findings and uses them to get further into the game than it can yet manage by playing.

**Kinds of cheat:**
- **Hold a value:** write the same value every frame (infinite lives, full health, frozen timer).
- **Set a value once:** jump to a level, move the player, give an item.
- **Lock a switch:** keep a flag on or off.

**Rules for cheats:**
- A cheat is made from a finding, and records which one. The lab only uses cheats it made itself.
- A cheat is tested before it is trusted: the lab plays the same moment from a save state with and without it, and checks it does what it claims. Until then it is marked *untested*.
- Cheats write only to the game's memory while it runs, through the emulator. Never to the game file (ROM) or to save files on disk.
- Every write is logged: which cheat, which address, what value, which frame.
- Anything discovered while a cheat was on is marked *found with cheats*. Where possible the lab checks it again later without cheats and then removes the mark.

The point of cheats is understanding: seeing later levels, bosses and the ending, so the lab knows what it is aiming for when it plays for real.

**The scouting run.** Early on, the lab may play right through the game with cheats on (for example: the player can't be hurt, every opponent at 1 health) purely to see the whole route, every opponent and the ending. A scouting run is clearly labelled, never counts for anything, and the lab says why it chose to do it ("cheated on purpose, only to scout").

## 3.4a Lab tests and the AI's own rules

Between attempts the lab runs focused tests from save states, for example "hold back against this opponent for 10 seconds: how many attacks were blocked?". From the results it writes **its own rules of play** ("never block this kind of attack, dodge it instead"), each with the test that supports it.

The lab also checks its rules against what then happens. When a rule turns out to be wrong or too blunt (for example a rule that treats *any* health loss as losing, when a challenge allows one kind of hit), it says so, shows the evidence, fixes the rule and logs the change ("the bug and the fix").

## 3.4b Thinking ahead

While playing, the lab can **imagine the next few moments before acting**: save the state, try several possible moves from it, look a few steps deeper from each, keep the best few, then load back and play the chosen move for real. Like a chess player, it may picture futures that never happen.

This is allowed during a counted challenge run (unless the challenge turns it off), because the counted result is only the one real timeline. Imagined futures are never part of it, and memory writes are never allowed in them either.

## 3.5 Stage 5 – Challenges

A challenge is a **finish condition plus a set of rules**, each one something the lab can check on every frame.

| Rule | How it is checked |
|---|---|
| No damage | the health value never goes down |
| No lives lost | the lives value never goes down |
| No cheats | not a single memory write during the run |
| No rewinds | the real timeline never goes back (imagined futures from §3.4b don't count as rewinds) |
| No continues | the continue counter never changes |
| Time limit | frames from the start to the finish |
| Finish a level / the game | the finish signal learned in Stage 2 |
| Game setup (character, difficulty, mode) | the setting's value in memory at the start, and that it never changes |
| First time seeing the game | the run uses a fresh, empty notebook made in this session |
| Only certain hits allowed | health only goes down when the opponent is doing the allowed action |
| Do it a particular way | a measured value, e.g. "grab from as far away as possible", tracked and reported as a score |
| Bonus stages played for real | no skipping or idling through bonus stages |

Rules can be specific to the challenge, as in the reference video: "play as this character, hardest difficulty, only this one attack may hurt you, grab from as far away as possible". The lab may only offer a rule it can actually check with what it has learned.

Rules can be combined freely, for example "finish the game, no damage, no cheats".

**Who plays:** only the lab's own player AI, which learns to meet the challenge by practising (with cheats allowed during practice if the person allows it, but never during the run that counts). The person never plays for the lab: the lab has no manual controls, takes no demonstrations and counts no human-played runs. The person brings the game to its starting point (the hand-over, §1), sets challenges and watches.

**Verdicts:**
- **Passed:** every rule held on every frame, and the finish condition was reached.
- **Failed:** shows the first frame where a rule broke, which rule, and why.
- **Can't be judged:** a rule needs a value the lab hasn't confirmed. For example "no damage" can't be judged until health is confirmed, and "finish the game" can't be judged until the lab has seen the ending. The lab never reports a pass it can't prove.

**A clean start.** Cheats can leave their mark in a save state; a level skipped by cheating is still skipped after the cheat is turned off. So every save state records whether anything was ever written into the game on the way to it. A challenge run that counts must start from the starting point the person handed over (or from power-on, where the lab itself powered the game on), or from a save state with a clean history since then, and must show zero memory writes from start to finish. The lab can't see what happened before the hand-over, so every result says it is from the person's starting point. A run with any cheat active, or any write at all, can never pass.

**Proof.** Every counted run is recorded as its starting point and the exact list of inputs on the real timeline. A pass only stands once that input list has been **replayed from the same clean start, with no save states loaded and no memory written, and the referee reaches the same verdict**. That replay is what proves the thinking-ahead never leaked into the result.

**Adapting.** During a run the lab may change its plan for a particular opponent or section ("two fighters, two new rules"), as long as every change is its own and logged.

# 4. The game's notebook

Each game gets one notebook, stored locally and identified by the game's hash. It holds:
- Every finding, with its confidence and its evidence trail (which experiment, which frames, which save state).
- The cheats the lab made and whether each tested out.
- The finish signals it learned (end of level, end of game).
- Every challenge run and its verdict, with the recording.

The next session on the same game starts from its notebook. A notebook can be exported and imported; an imported notebook is accepted only if every finding carries a lab-made evidence trail, and it stays marked *imported* until the lab has seen the same things for itself.

# 5. Emulator integration

The lab must not be tied to one emulator. Each emulator is reached through an **adapter** with one common interface:

- Connect and disconnect.
- Report capabilities (what this emulator can and can't do).
- Identify the game (hash, system).
- Read memory.
- **Write memory** (for cheats only).
- Capture the screen.
- Press buttons.
- Advance frames and control speed.
- Save and load states.

The lab checks capabilities rather than assuming them, and explains what it can't do on a given emulator (for example, no cheats on an emulator that can't write memory).

First target: **BizHawk / EmuHawk** on Windows, through a Lua script that talks to the lab over a local connection. Further emulators later.

A **practice game** (a small, deterministic game built into the lab's test suite) stands in for a real emulator in automated tests. The lab code must discover its values exactly as it would in a real game, never by reading them from the practice game's source.

# 6. Main interface

A clean, modern Windows window with:

- **Game:** the live emulator screen and what the lab is doing right now.
- **Map:** what the lab knows about the game, grouped (player, enemies, items, progress, controls), each with a confidence badge.
- **Cheats:** the cheats it made, with an on/off switch each, and an unmissable "CHEATS ARE ON" banner whenever any are active.
- **Challenges:** create a challenge from the rules, start a run, watch it live, see the verdict and replay any recorded run.
- **Notebook:** every finding and the evidence behind it.

Plain language on the surface. Addresses, raw values and experiment details are available one click deeper.

## 6.1 Show mode

While the lab works, the screen should read like the reference video, so anyone watching can follow what the AI is thinking:

- **AI vision:** the game screen with small live readouts of the values it has learned (health, opponent health, difficulty, timer), and a speed badge when it runs faster than real time.
- **The game's memory:** a grid of memory values with the ones it has named highlighted and labelled.
- **Step label:** which stage it is on ("Step 1: reading the game") and the session minute.
- **The rules:** the challenge's checklist, ticked as each rule is set.
- **Console panels:** short live logs, for example the controller findings or a lab test and its result.
- **Discovery and decision cards:** "AI discovery #3: …", "AI decision #2: cheated on purpose, only to scout".
- **Charts:** measurements such as damage per move, or how often each move escapes a hit.
- **Thinking-ahead tree:** the futures it is trying and which it keeps.
- **Run strip:** the route (opponents, stages) with done, current and still to come, plus counters such as hits taken.
- **End card:** "You have mastered …" with the time and hits taken.

A run in show mode can be recorded as a video file so it can be watched back or shared.

# 7. Technical direction

Suggested, can be changed by an architecture decision:

- Python 3.11+, PySide6 / Qt for the interface.
- NumPy for memory and screen analysis.
- A reinforcement-learning player for challenges, starting simple and growing as needed.
- SQLite and JSON for notebooks and recordings.
- Layered and modular: emulator adapters, observation, understanding, cheats, challenges, player AI, storage, interface. Dependencies point downward only.

# 8. Safety and privacy

- Works fully offline; never contacts the internet.
- No ROMs supplied; the user provides legally obtained games.
- Never modifies ROM files or save files on disk.
- Memory writes only through the cheat system, and all logged.
- No unrestricted running of third-party scripts.
- No personal information collected.

# 9. Development roadmap

Each phase is split into small, independently tested tasks in `TASK_TRACKER.md`.

**Phase 1 – Foundation**
- Project scaffold, tests and CI.
- Adapter interface (including memory write and the write log) and the practice game.
- BizHawk adapter: connect, capabilities, memory read, screen, input, frames, save states, memory write.
- Main window shell.

**Phase 2 – Observe**
- Per-frame recording of memory, screen and inputs.
- Memory change detection; screen change detection.
- Save-state experiment harness.
- Clean-history tracking for the session and every save state.

**Phase 3 – Map and confidence**
- Find candidate values (counters, bounded values, multi-byte numbers).
- Link buttons to effects by experiment.
- Detect events and relationships.
- Confidence levels and evidence trails.
- The notebook, saved per game.

**Phase 4 – Cheats**
- Cheat model, engine, proposals and testing.
- Exploring with cheats; *found with cheats* marking and rechecking.
- Learning finish signals (end of level, end of game).
- The scouting run.

**Phase 5 – Challenges**
- Challenge model (finish condition plus rules).
- The referee: frame-by-frame checking and verdicts.
- Recorded runs and replay.
- Measurements and lab tests; the AI's own rules of play, checked and fixed.
- Thinking ahead with save states.
- Replay proof of every pass.
- The player AI practising and attempting challenges.

**Phase 6 – Interface and polish**
- Map, Cheats, Challenges and Notebook views.
- Show mode (§6.1) and recording a run to video.
- Real-emulator verification on the user's PC.
- Windows packaging.

# 10. First working demonstration

On the practice game, then on a simple real game the user owns:

1. Connect to the emulator.
2. Map what the game gives and takes, with confidence and evidence: what gets better when play goes well (score, progress), what gets worse at a setback (lives, health, time, place in a race: whatever this game has), what ends a go, and position.
3. Make a cheat that holds what a setback takes (infinite lives, where the game has lives), test it, and use it to reach a part of the game not reached before.
4. Turn all cheats off and verify they are off.
5. Run the challenge "finish the first level without a setback, no cheats" ("without losing a life" where the game has lives) from a clean start.
6. Show the verdict, and show the same challenge fail if a cheat is switched on.
7. Replay the passing run's inputs from the clean start and get the same verdict.

Changed on 10 December 2026 by the user's decision: every step starts from the starting point the person hands over (§1), not from power-on; "a clean start" in steps 5 and 7 is that starting point.

Changed on 7 December 2026 with the user's approval: the first demonstration no longer assumes the game has lives. A racing game has none; the lab finds what this game gives, takes and ends a go with, and its challenges come from that.

The long-term demonstration is the reference video: a game the lab has never seen, beaten on its hardest setting with no hits taken and no cheats, explained on screen as it goes.

# 11. Limits, stated honestly

- Some games hide values in ways that are hard to find (packed bits, values computed on the fly). The lab says which values it couldn't find, and which challenges that rules out.
- "Finished the game" is the hardest thing to learn, because the lab only learns it by getting there. Until it has seen the ending, a "finish the game" challenge can't be judged.
- Long games may take a long time for the player AI to complete without cheats. The lab reports honest progress rather than claiming success.

# 12. Definition of success

The user can:
1. Open a game in the emulator and connect the lab.
2. Let the lab learn the game with no outside information.
3. See what it learned and the evidence for each thing.
4. Watch it make and use its own cheats to explore.
5. Set a challenge such as "complete the game, no damage, no cheats".
6. Watch the lab attempt it, and get a verdict it can prove.
