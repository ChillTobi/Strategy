@echo off
rem Standard installation of Wasteland Command on Windows:
rem creates the virtual environment .venv and installs the dependencies into it.
rem Extra arguments are passed to install.py, e.g.  install.bat --exe   (see --help)
rem Set WASTELAND_NO_PAUSE=1 to never wait for a key press at the end.
setlocal
if not defined WASTELAND_CALLER_CWD set "WASTELAND_CALLER_CWD=%CD%"

rem wait for a key at the end only when started by double-click from Explorer
set "DOUBLE_CLICKED="
for %%x in (%cmdcmdline%) do if /i "%%~x"=="/c" set "DOUBLE_CLICKED=1"
if defined WASTELAND_NO_PAUSE set "DOUBLE_CLICKED="

rem pushd (not cd) also works for folders on a network share
pushd "%~dp0" 2>nul
if "%ERRORLEVEL%"=="0" goto find_python
echo Cannot open the game folder "%~dp0"
set "RESULT=1"
goto end

:find_python

set "PYTHON="
set "VERSION_CHECK=import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
py -3 -c "%VERSION_CHECK%" >nul 2>nul
if "%ERRORLEVEL%"=="0" set "PYTHON=py -3"
if defined PYTHON goto install
python -c "%VERSION_CHECK%" >nul 2>nul
if "%ERRORLEVEL%"=="0" set "PYTHON=python"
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
popd 2>nul
if not "%RESULT%"=="0" if not defined WASTELAND_NO_PAUSE set "DOUBLE_CLICKED=1"
if defined DOUBLE_CLICKED pause
exit /b %RESULT%
