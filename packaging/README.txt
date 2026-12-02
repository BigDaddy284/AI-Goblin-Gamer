AI Goblin Gamer
===============

AI Goblin Gamer watches a retro game running in the BizHawk emulator, works
out how the game behaves purely from the game itself (no guides, no internet),
then plays and beats challenges you set, such as "no damage, no cheats", and
proves every pass by replaying it.

It works offline. It only talks to EmuHawk on your own computer (127.0.0.1).
It never opens, reads or changes your game files or your save files, and no
games come with it: use games you own.

What you need
- Windows 10 or 11.
- BizHawk (EmuHawk) 2.9 or newer.
- A game you own.

What's in this folder
- Open AI Goblin Gamer.bat   opens the app.
- Start EmuHawk.bat          starts EmuHawk ready to talk to the app.
- Check this copy.bat        checks this copy has everything it needs.
- Run the BizHawk check.bat  checks the app and EmuHawk talk properly, and
                             writes check_report.txt.
- goblin_bridge.lua          the script EmuHawk runs to talk to the app.
- AIGoblinGamer              the app itself. Leave it next to the files above.

Getting started
1. Unzip this folder anywhere, for example your Desktop.
2. Double-click "Check this copy.bat". Every line should say PASS. If one
   says FAIL, send a screenshot of that window.
3. Double-click "Open AI Goblin Gamer.bat". The app opens. On the Game tab,
   press Connect: it waits for EmuHawk. (If Windows asks whether to allow
   network access, allow it on private networks. The app only listens on
   your own computer.)
4. Double-click "Start EmuHawk.bat". It finds EmuHawk.exe and starts it with
   the right settings and goblin_bridge.lua already loaded. The first time,
   if it can't find EmuHawk.exe, it asks: drag EmuHawk.exe from your BizHawk
   folder into its window and press Enter. It remembers it after that.
   Tip: drag your game file onto "Start EmuHawk.bat" and EmuHawk opens the
   game straight away. Otherwise open it in EmuHawk (File > Open ROM).
   Always press Connect before starting EmuHawk: EmuHawk only connects at
   the moment it starts.
5. The app shows the game. Press "Start the lab" and leave it: the lab looks
   at the game, learns how it works and fills in the Map, Cheats and
   Notebook tabs. Every input comes from the lab; you never play.
6. On the Challenges tab, set a challenge and press "Start attempt". A pass
   counts only with every cheat off, and only once its replay is proven.
   "Record a video" (beside "Start the lab") keeps a video of what you see.

Where things are kept
- Notebooks, videos and app.log are in %LOCALAPPDATA%\AIGoblinGamer
  (paste that into File Explorer's address bar to open it).

If EmuHawk doesn't connect
- In EmuHawk's Lua Console, goblin_bridge.lua should be listed with a green
  "running" arrow. If it isn't listed: Script > Open Script and pick
  goblin_bridge.lua from this folder, with the game already open.
- Or start EmuHawk by hand: in EmuHawk, Config > Customize > External Tools,
  set the socket IP to 127.0.0.1 and the port to 47811, restart EmuHawk,
  open your game, then Tools > Lua Console > Script > Open Script and pick
  goblin_bridge.lua.

Checking the app and EmuHawk together
Double-click "Run the BizHawk check.bat", then "Start EmuHawk.bat", and open
a game. The check pauses, steps and restarts the game; on consoles with a lot
of memory it can take 10 minutes or more. When it says "Now close EmuHawk",
close EmuHawk. Then send back check_report.txt from this folder.

If anything goes wrong, send app.log (see "Where things are kept"),
check_report.txt if you ran the check, and a screenshot.
