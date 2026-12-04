@echo off
setlocal
where pythonw.exe >nul 2>&1
if errorlevel 1 (
    echo CFM64 needs Python with Tkinter. Add Python to PATH and try again.
    pause
    exit /b 1
)
set "PYTHONPATH=%~dp0src"
start "" pythonw.exe -m cfm64.gui
