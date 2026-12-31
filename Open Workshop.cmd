@echo off
setlocal DisableDelayedExpansion
title Neuron Workshop 210.1
echo HOHASHA Studios. Leave this window open while using Workshop.
pushd "%~dp0" || exit /b 1
call ".\workshop.cmd" studio
set "CODE=%errorlevel%"
popd
if not "%CODE%"=="0" pause
exit /b %CODE%
