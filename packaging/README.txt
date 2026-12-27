AI Goblin Gamer
===============

AI Goblin Gamer learns to play a retro game by playing it, over and over, in
the BizHawk emulator. You show it where the game starts and press "Learn".
It practises for hours on copies of EmuHawk kept out of sight. Whenever you
like, press "Play its best run" and watch it in your EmuHawk.

Every button it presses comes from its own practice: it never plays back
anyone's recording, route or guide. To tell good play from bad it uses a
value map of the game (where the score, lives and progress are kept), which
comes inside the app.

It works offline. It only talks to EmuHawk on your own computer (127.0.0.1).
It never changes your game files or your save files, and no games come with
it: use games you own.

What you need
- Windows 10 or 11.
- BizHawk (EmuHawk) 2.9 or newer.
- A game you own (NES games for now).
- For learning at a good speed, an NVIDIA graphics card and the copy of
  this app whose name ends in "-gpu". The ordinary copy learns on the
  processor, which works but is much slower.

What's in this folder
- Open AI Goblin Gamer.bat   opens the app.
- Check this copy.bat        checks this copy has everything it needs, and
                             says whether it will learn on the graphics
                             card or the processor.
- Run the BizHawk check.bat  checks the app and EmuHawk talk properly, and
                             writes check_report.txt.
- Start EmuHawk.bat          starts EmuHawk for that check only.
- goblin_bridge.lua          the script EmuHawk runs to talk to the app.
- AIGoblinGamer              the app itself. Leave it next to the files above.

Getting started
1. Unzip this folder anywhere, for example your Desktop.
2. Double-click "Check this copy.bat". Every line should say PASS. The
   "Learning engine" line says "on the graphics card" or "on the
   processor". If a line says FAIL, send a screenshot of that window.
3. Double-click "Open AI Goblin Gamer.bat". (If Windows asks whether to
   allow network access, allow it on private networks. The app only
   listens on your own computer.)
4. Press "Choose game" and pick your game file. The first time, the app
   asks where EmuHawk.exe is: pick it in your BizHawk folder. EmuHawk opens
   with the game.
5. EmuHawk is paused while the app is connected. In EmuHawk, unpause (the
   Pause key) and play to the moment the lab should start from: past the
   title and menus, to where you can move the player. Then, in the app,
   press "Take over from here" and leave the game alone: from then on every
   input comes from the lab. The lab keeps that moment as the game's
   starting point, so you only do this once for each game.
6. Press "Learn". The lab practises on its own copies of the game, which
   stay out of sight. The window shows how long it has practised, a chart
   of how far it gets, and what it knows about the game. Most NES games are
   practised on EmuHawk's own NES engine without EmuHawk around it, which
   is faster: Task Manager then shows up to 13 of AIGoblinGamer.exe.
   - "I'm at the PC" uses two copies and rests half the time, so you can
     keep using the computer.
   - "I'm away" uses most of the processor and learns much faster.
   - "Pause" stops the practice; "Learn" carries on from where it was.
   The window can be made as small as you like, and the line between the
   game picture and the controls can be dragged. Both are remembered.
   You can close the app at any time: what it has learnt is kept, and
   "Learn" carries on next time.
7. Press "Play its best run" at any time. Your EmuHawk shows the furthest
   run the lab has made so far from your starting point, in practice or in
   play: its own button presses, made again. Press "Stop" to end it.
   While there is no best run yet, it plays live instead.
   To see it play afresh, press "Last 100 runs" and then "Try a new run":
   it plays live, reacting to what is on the screen, so a try may get
   further than its best run or not so far.

How long learning takes
Expect nothing much for the first few hours, then steady improvement. As a
rough guide, a first level takes a couple of hours in "I'm away" and half a
day or more in "I'm at the PC", with the graphics card. These are estimates:
the chart in the window is the real answer for your game.

Runs it keeps
The app keeps the last 100 runs it played for you and deletes older ones
by itself, but never its best run. "Watch" plays one again; "Keep" copies it
to a folder you choose.
Everything it stores for a game stays under 5 GB.

Where things are kept
- What it has learnt, the kept runs, app.log and where EmuHawk is are in
  %LOCALAPPDATA%\AIGoblinGamer (paste that into File Explorer's address bar
  to open it).

If something looks wrong
- If copies of EmuHawk appear on screen while it learns, tell us: they are
  meant to stay hidden.
- If the app says "No try has got anywhere yet", the game was probably
  paused or on a menu when you took over. Press "Choose game" again, play
  to where the player can move, and press "Take over from here" again.
- If the app is ended by force while it learns (Task Manager, a crash),
  hidden copies of EmuHawk may be left running: end every EmuHawk in Task
  Manager, on its Details tab.
- If EmuHawk shows "Quick save failed" or the game reacts while you type
  in another program, EmuHawk is listening to your keyboard in the
  background. In EmuHawk: Config > Customize, untick "Accept background
  input".
- If the app says there is no value map for your game, that game can't be
  learnt yet. A game kept in a .zip is fine; one kept in a .7z or .rar is
  not recognised: unpack it and choose the game file itself.
- If EmuHawk doesn't open, press "Choose game" again and pick EmuHawk.exe
  when asked.

Checking the app and EmuHawk together
Double-click "Run the BizHawk check.bat", then "Start EmuHawk.bat", and open
a game. The check pauses, steps and restarts the game; it can take 10
minutes or more. When it says "Now close EmuHawk", close EmuHawk. Then send
back check_report.txt from this folder.

If anything goes wrong, send app.log (see "Where things are kept"),
check_report.txt if you ran the check, and a screenshot.
