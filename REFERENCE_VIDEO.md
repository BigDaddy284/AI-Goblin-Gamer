# Reference video: what AI Goblin Gamer should do

Boss's reference is `videoplayback.mp4` (about 11.5 minutes). It shows an AI that has never seen a game working it out and then beating it under strict rules, with the screen explaining its thinking throughout.

**This file describes behaviour and presentation only.** The game in the video is an example. Nothing about it (its values, moves, opponents or layout) may be written into the lab's code, tests or data (CLAUDE.md §3).

## The story of the video, step by step

1. **The rules are set.** A checklist appears, one rule at a time: play as a chosen character, hardest difficulty, zero hits taken, first time ever seeing the game, no guides, wikis or videos.
2. **Step 1: reading the game.** A grid of the game's memory appears. The AI picks out and labels the values it needs: the player's health, the opponent's health, the difficulty setting and the round timer. From then on these show live on the game screen ("AI vision").
3. **Step 2: the controller.** A console logs what the AI learns about the controls: the default pad has too few buttons for the game's attacks, a button swaps attack types mid-fight, so it rewires to a fuller pad where every move is one press away.
4. **Step 3: scouting the map, cheat on.** The AI plays through with cheats (player can't be hurt, every opponent at 1 health), labelled "only to see the map" and "doesn't count for anything", with a card saying "AI decision: cheated on purpose, only to scout". It learns the full route of opponents, shown as a strip along the bottom.
5. **Discoveries.** Cards pop up as it learns things, such as how the start timing decides the first opponent, or that the final boss is the one you can't block.
6. **Measurements.** Charts show what it measured: damage per move, and which move gets it out of danger (standing still escapes a hit 0% of the time; one special move escapes it 78%).
7. **Lab tests.** Console panels log focused experiments, such as holding block against a mirror match for 10 seconds and counting blocked projectiles, then a rule it derived: "never block a special, dodge it".
8. **Thinking ahead.** A tree diagram: "step 4/5: try 3 moves from each, keep the best 3". It imagines futures before committing to a move.
9. **The bug and the fix.** It notices one of its own rules is wrong ("health drops = lost") and corrects it.
10. **The run.** The real run plays at 2× speed with a progress strip (fight 6/12, rounds 12/24, hits taken 0), bonus stages played for real, and occasional "did you know" cards ("light special picked 43 times").
11. **The finish.** A final-boss panel, then an "AI vs retro" scoreboard (time 17:48, 24/24 rounds, 0 hits), then an end card: "You have mastered …", time and hits taken.
12. **A second challenge, harder rules.** A different character with style rules: zero hits, only one specific attack may hurt, grab from as far away as possible, bonus stages played for real. It measures its grab distance in pixels and finds it can grab from further than its own lab measured. It hits trouble with two opponents ("every imagined future got hit"), writes new rules for each, and finishes with a new end card.

## What the design takes from it

| In the video | In DESIGN.md |
|---|---|
| Rules checklist | §3.5 challenge rules, shown in show mode |
| Labelled memory grid, live values on screen | §3.2 map, §6.1 AI vision and memory grid |
| Controller rewiring | §3.2 working out the controls |
| Scouting run with cheats, labelled as not counting | §3.4 the scouting run |
| Damage per move, escape chances | §3.2 measuring |
| Lab tests and derived rules | §3.4a lab tests and the AI's own rules |
| "The bug and the fix" | §3.4a rules checked and fixed |
| Try 3 moves, keep the best 3 | §3.4b thinking ahead |
| Character, difficulty, "only this attack may hurt", "grab from far away" | §3.5 setup and style rules |
| Run strip, hits counter, end card | §6.1 show mode |
