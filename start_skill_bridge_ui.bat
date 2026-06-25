@echo off
title SKILL-Bridge UI
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_skill_bridge_ui.ps1" %*
if errorlevel 1 (
    echo.
    echo Launch failed. See errors above.
)
echo.
pause
