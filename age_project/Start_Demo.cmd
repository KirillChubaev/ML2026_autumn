@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" "bc\demo\app.py"
if errorlevel 1 pause
exit /b
:missing
echo Run Setup_Windows.cmd first. See README.md.
pause
exit /b 1
