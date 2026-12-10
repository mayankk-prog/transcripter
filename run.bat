@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist "venv\Scripts\python.exe" (
    echo Could not find the venv folder. Keep run.bat inside F:\transcripter.
    pause
    exit /b
)
"venv\Scripts\python.exe" auto_process.py
echo.
pause
