@echo off
rem Checks this copy of AI Goblin Gamer has everything it needs and that each part works.
cd /d "%~dp0"
"AIGoblinGamer\AIGoblinGamer.exe" --self-check
echo.
echo Press any key to close.
pause >nul
