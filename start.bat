@echo off
rem Start Wasteland Command from its virtual environment (.venv).
rem Runs the standard installation first if the game is not installed yet.
rem Extra arguments are passed to the game, e.g.  start.bat --quickstart raiders
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto run
echo Wasteland Command is not installed yet - running the standard installation first.
set "WASTELAND_NO_PAUSE=1"
call install.bat
if errorlevel 1 goto failed

:run
".venv\Scripts\python.exe" main.py %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Wasteland Command could not be started - see the messages above.
pause
exit /b 1
