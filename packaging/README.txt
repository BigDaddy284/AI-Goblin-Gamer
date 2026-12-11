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
- Start EmuHawk.bat          another way to start EmuHawk ready to talk to
                             the app (the app's own button does the same).
- Check this copy.bat        checks this copy has everything it needs.
- Run the BizHawk check.bat  checks the app and EmuHawk talk properly, and
                             writes check_report.txt.
- goblin_bridge.lua          the script EmuHawk runs to talk to the app.
- AIGoblinGamer              the app itself. Leave it next to the files above.

Getting started
1. Unzip this folder anywhere, for example your Desktop.
2. Double-click "Check this copy.bat". Every line should say PASS. If one
   says FAIL, send a screenshot of that window.
3. Double-click "Open AI Goblin Gamer.bat". The app opens and is already
   waiting for EmuHawk: there is nothing to press yet. (If Windows asks
   whether to allow network access, allow it on private networks. The app
   only listens on your own computer.)
4. On the Game tab, press "Start EmuHawk". The first time, if the app can't
   find EmuHawk.exe, it asks where it is: pick EmuHawk.exe in your BizHawk
   folder. It remembers it after that ("Change where EmuHawk is" asks
   again). EmuHawk opens with the right settings and the app's script
   already loaded.
5. In EmuHawk, open your game (File > Open ROM). The app connects by itself
   and shows the game. EmuHawk is paused while the app is connected.
6. In EmuHawk, unpause (the Pause key) and play to the moment the lab should
   start from: past the title and menus, to where you can move the player
   (the start of a level, say). Pause there. Then press "Take over from
   here" and leave the game alone: from then on every input comes from the
   lab, which goes back to your moment whenever a go ends. The lab looks at
   the game, learns how it works and fills in the Map, Cheats and Notebook
   tabs. If the lab says it can't steer the game there, play on to a moment
   where the player can move and press "Take over from here" again.
   To start the game from its beginning, use Emulation > Hard Reset in
   EmuHawk (Reboot Core breaks the connection: then close EmuHawk and press
   "Start EmuHawk" again). Your moment lasts while EmuHawk stays open.
   While the lab works, leave EmuHawk's window and menus alone: a menu left
   open, or the window being moved, holds the game up. The lab waits up to
   5 minutes for it, then stops and says so.
   The lab runs the game as fast as EmuHawk can go while it works (the
   sound may be choppy) and puts it back to normal speed afterwards.
7. On the Challenges tab, set a challenge and press "Start attempt". The
   attempt plays from your starting point (the moment you handed over in
   step 6), so hand the game over first. A pass counts only with every cheat
   off, and only once its replay is proven. A run kept from before can be
   replayed while EmuHawk stays open: your starting point lasts only that
   long.
   "Record a video" (beside "Take over from here") keeps a video of what you
   see.

Arranging the Game tab
Each section of the Game tab (Thinking ahead, The rules, Discoveries and
decisions, The game's memory, Steps, Console, Charts) is a panel of its own.
Drag the line between two panels to resize them. Drag a panel by its title
to put it somewhere else: beside, above or below another, on top of another
(they become tabs), or out of the window altogether as a window of its own
(double-click its title to pull it out or put it back). The x on a panel
hides it; the Sections menu at the top of the window brings it back, and
"Reset the layout" there puts everything back as it was. The app remembers
your arrangement and the window's size. A video shows the main window, so a
panel you have hidden or pulled out isn't in it.

Another way to start EmuHawk
With the app open, double-click "Start EmuHawk.bat". It finds EmuHawk.exe
(or asks: drag EmuHawk.exe into its window and press Enter) and starts it
with the same settings. EmuHawk only connects at the moment it starts, so
open the app first.

Where things are kept
- Notebooks, videos, app.log, the window's layout and where EmuHawk is are in
  %LOCALAPPDATA%\AIGoblinGamer (paste that into File Explorer's address bar
  to open it).

If EmuHawk doesn't connect
- In EmuHawk's Lua Console, goblin_bridge.lua should be listed with a green
  "running" arrow. If it isn't listed: Script > Open Script and pick
  goblin_bridge.lua from this folder, with the game already open.
- EmuHawk only connects at the moment it starts. If it was already open
  before the app, close it and press "Start EmuHawk" in the app.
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
