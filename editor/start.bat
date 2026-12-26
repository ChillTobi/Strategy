@echo off
rem Start the unit editor from the game's virtual environment (.venv).
rem Installs the game and the editor's PySide6 first if they are missing.
setlocal

rem pushd (not cd) also works for folders on a network share
pushd "%~dp0.." 2>nul
if "%ERRORLEVEL%"=="0" goto check
echo Cannot open the game folder "%~dp0.."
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
".venv\Scripts\python.exe" -c "import PySide6.QtWidgets" >nul 2>nul
if "%ERRORLEVEL%"=="0" goto start
echo Installing the editor's window library (PySide6).
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r editor\requirements.txt
if not "%ERRORLEVEL%"=="0" goto failed

:start
".venv\Scripts\python.exe" -m editor %*
if not "%ERRORLEVEL%"=="0" goto failed
popd
exit /b 0

:failed
echo.
echo The unit editor could not be started - see the messages above.
echo If the installation was interrupted, run install.bat again.
pause
popd 2>nul
exit /b 1
