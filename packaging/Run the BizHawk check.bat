@echo off
cd /d "%~dp0"
"AIGoblinGamer\AIGoblinGamer.exe" --check-bizhawk "%~dp0check_report.txt"
echo.
echo Send check_report.txt back. Press any key to close.
pause >nul
