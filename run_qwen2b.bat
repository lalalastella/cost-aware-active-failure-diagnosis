@echo off
setlocal
cd /d "%~dp0"

if defined PYTHON_BIN goto python_ready

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_BIN=%CD%\.venv\Scripts\python.exe"
    goto python_ready
)

if exist "%USERPROFILE%\miniconda3\envs\dev\python.exe" (
    set "PYTHON_BIN=%USERPROFILE%\miniconda3\envs\dev\python.exe"
    goto python_ready
)

where py >nul 2>nul
if not errorlevel 1 (
    set "PYTHON_BIN=py"
    set "PYTHON_LAUNCHER_ARG=-3"
    goto python_ready
)

where python >nul 2>nul
if not errorlevel 1 (
    set "PYTHON_BIN=python"
    goto python_ready
)

echo Python 3 was not found. Install Python or set PYTHON_BIN to its full path.
exit /b 1

:python_ready
"%PYTHON_BIN%" %PYTHON_LAUNCHER_ARG% scripts\run_qwen2b.py %*
exit /b %ERRORLEVEL%
