@echo off
setlocal
set "PYTHONUTF8=1"
set "SCRIPT_DIR=%~dp0"
set "SCRIPT=%SCRIPT_DIR%voltasass_acp.py"

if exist "%SCRIPT%" goto :script_found
echo voltasass-acp: voltasass_acp.py not found: "%SCRIPT%" >&2
exit /b 1

:script_found
if defined VOLTASASS_PYTHON goto :use_env_python

where python >nul 2>&1
if not errorlevel 1 goto :use_python

py -3 --version >nul 2>&1
if not errorlevel 1 goto :use_py3

echo voltasass-acp: no Python 3 interpreter found. Install Python 3, add it to PATH, or set VOLTASASS_PYTHON to a python.exe path. >&2
exit /b 1

:use_env_python
"%VOLTASASS_PYTHON%" -u "%SCRIPT%" %*
set "EXIT_CODE=%ERRORLEVEL%"
exit /b %EXIT_CODE%

:use_python
python -u "%SCRIPT%" %*
set "EXIT_CODE=%ERRORLEVEL%"
exit /b %EXIT_CODE%

:use_py3
py -3 -u "%SCRIPT%" %*
set "EXIT_CODE=%ERRORLEVEL%"
exit /b %EXIT_CODE%
