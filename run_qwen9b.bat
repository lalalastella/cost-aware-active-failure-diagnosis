@echo off
setlocal
call "%~dp0run_qwen2b.bat" %* --model qwen3.5:9b
exit /b %ERRORLEVEL%
