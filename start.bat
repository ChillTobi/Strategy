@echo off
rem Start Wasteland Command from its virtual environment (.venv).
rem Runs the standard installation first if the game is not (completely) installed.
rem Extra arguments are passed to the game, e.g.  start.bat --quickstart raiders
setlocal

rem pushd (not cd) also works for folders on a network share
pushd "%~dp0" 2>nul
if "%ERRORLEVEL%"=="0" goto check
echo Cannot open the game folder "%~dp0"
goto failed

:check

if not exist ".venv\Scripts\python.exe" goto install
if not exist ".venv\.wasteland-installed" goto install
goto run

:install
echo Wasteland Command is not installed yet - running the standard installation first.
set "WASTELAND_NO_PAUSE=1"
call install.bat
if not "%ERRORLEVEL%"=="0" goto failed

:run
".venv\Scripts\python.exe" main.py %*
if not "%ERRORLEVEL%"=="0" goto failed
popd
exit /b 0

:failed
echo.
echo Wasteland Command could not be started - see the messages above.
echo If the installation was interrupted, run install.bat again.
pause
popd 2>nul
exit /b 1
