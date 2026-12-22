@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
    echo Siapkan Python mengikuti README.md terlebih dahulu.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" demo_model_b.py --interaktif
if errorlevel 1 pause
