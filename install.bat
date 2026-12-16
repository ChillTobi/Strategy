@echo off
rem Standard installation of Wasteland Command on Windows:
rem creates the virtual environment .venv and installs the dependencies into it.
rem Extra arguments are passed to install.py, e.g.  install.bat --exe   (see --help)
setlocal
cd /d "%~dp0"

set "PYTHON="
set "VERSION_CHECK=import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
py -3 -c "%VERSION_CHECK%" >nul 2>nul
if not errorlevel 1 set "PYTHON=py -3"
if defined PYTHON goto install
python -c "%VERSION_CHECK%" >nul 2>nul
if not errorlevel 1 set "PYTHON=python"
if defined PYTHON goto install

echo Python 3.10 or newer was not found.
echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
set "RESULT=1"
goto end

:install
%PYTHON% install.py %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Installation failed - see the messages above.

:end
if not defined WASTELAND_NO_PAUSE pause
exit /b %RESULT%
