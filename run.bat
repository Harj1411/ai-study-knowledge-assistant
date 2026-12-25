@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo  AI Study ^& Knowledge Assistant (Easy Launcher)
echo ==================================================

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv...
    where py >nul 2>nul
    if %ERRORLEVEL%==0 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 (
        echo Failed to create virtual environment. Please install Python 3.10+.
        pause
        exit /b 1
    )
)

echo Installing/verifying dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt -q

echo Starting AI Study ^& Knowledge Assistant...
echo Your browser will open automatically at http://127.0.0.1:7860
".venv\Scripts\python.exe" app.py %*
pause
