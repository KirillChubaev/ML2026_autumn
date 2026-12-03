@echo off
setlocal
cd /d "%~dp0"
py -3.12 -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Setup completed. Open Start_Demo.cmd.
pause
exit /b 0
:failed
echo Setup failed. Read the error above. Python 3.12 x64 with Tkinter is required.
pause
exit /b 1
