@echo off
rem Starts EmuHawk ready to talk to AI Goblin Gamer: the socket settings and the
rem bridge script are passed on its command line. Open the app first
rem ("Open AI Goblin Gamer.bat", then Connect) or "Run the BizHawk check.bat", so the app is listening.
rem
rem Optional: drag your game file onto this file to have EmuHawk open it straight
rem away. EmuHawk opens it, exactly as if you opened it yourself; AI Goblin Gamer
rem never opens, reads or changes your game files.
setlocal
cd /d "%~dp0"
set "HERE=%~dp0"
set "EMU="
set "GAME="

rem Something dropped onto this file: EmuHawk.exe itself, or a game for EmuHawk.
if "%~1"=="" goto remembered
if /i "%~nx1"=="EmuHawk.exe" (set "EMU=%~f1") else (set "GAME=%~f1")

:remembered
if defined EMU goto check
if exist "emuhawk_path.txt" set /p EMU=<"emuhawk_path.txt"
if defined EMU goto check

rem Look in the usual places.
for %%D in ("%ProgramFiles%\BizHawk" "%ProgramFiles(x86)%\BizHawk" "C:\BizHawk" "%USERPROFILE%\BizHawk" "%USERPROFILE%\Desktop\BizHawk" "%USERPROFILE%\Downloads\BizHawk") do if exist "%%~D\EmuHawk.exe" set "EMU=%%~D\EmuHawk.exe"
if defined EMU goto check
for /d %%D in ("%USERPROFILE%\Desktop\BizHawk*" "%USERPROFILE%\Downloads\BizHawk*" "%USERPROFILE%\Documents\BizHawk*" "C:\BizHawk*" "%HERE%..\BizHawk*") do if exist "%%~D\EmuHawk.exe" set "EMU=%%~D\EmuHawk.exe"
if defined EMU goto check

:ask
echo.
echo Couldn't find EmuHawk.exe.
echo Open your BizHawk folder, drag EmuHawk.exe into this window, then press Enter.
set "EMU="
set /p "EMU=EmuHawk.exe: "
if not defined EMU goto ask

:check
set "EMU=%EMU:"=%"
if not exist "%EMU%" (
  echo "%EMU%" doesn't exist.
  goto ask
)
> "emuhawk_path.txt" echo %EMU%
for %%F in ("%EMU%") do set "EMUDIR=%%~dpF"

echo Starting EmuHawk: %EMU%
if defined GAME (
  start "" /D "%EMUDIR%" "%EMU%" --socket_ip=127.0.0.1 --socket_port=47811 "--lua=%HERE%goblin_bridge.lua" "%GAME%"
) else (
  start "" /D "%EMUDIR%" "%EMU%" --socket_ip=127.0.0.1 --socket_port=47811 "--lua=%HERE%goblin_bridge.lua"
  echo Now open your game in EmuHawk: File, Open ROM.
)
echo The bridge script starts by itself once the game is running.
echo (If EmuHawk was started somewhere else before, it is remembered in emuhawk_path.txt.)
timeout /t 8 >nul 2>nul
exit /b 0
