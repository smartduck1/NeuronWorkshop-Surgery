@echo off
setlocal DisableDelayedExpansion
title Verify Neuron Workshop 210
"%~dp0Runtime\python.exe" -I -B -X utf8 "%~dp0check210.py"
set "CODE=%errorlevel%"
if not "%~1"=="--no-pause" pause
exit /b %CODE%
