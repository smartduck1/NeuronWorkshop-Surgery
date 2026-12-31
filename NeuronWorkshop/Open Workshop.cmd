@echo off
setlocal DisableDelayedExpansion
title Neuron Workshop 208
echo Opening your private Workshop session. Leave this window open until you finish.
echo Choose End session in Workshop or press Ctrl+C here when done.
pushd "%~dp0" || exit /b 1
call ".\workshop.cmd" studio
set "CODE=%errorlevel%"
popd
if not "%CODE%"=="0" pause
exit /b %CODE%
