@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
"%PYTHON%" -c "import json,urllib.request,webbrowser; u='http://127.0.0.1:8765/'; info=json.load(urllib.request.urlopen(u+'api/config',timeout=1)); assert info['model'].startswith('HSGen') and info['ready']; webbrowser.open(u)" 2>nul
if not errorlevel 1 exit /b 0
"%PYTHON%" -m hsgen.app
if errorlevel 1 pause
