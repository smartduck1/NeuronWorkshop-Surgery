@echo off
setlocal DisableDelayedExpansion
set "BASE=%~dp0"
if not exist "%BASE%Runtime\python.exe" goto missing
if not defined NEURON_WORKSHOP_WORKSPACE set "NEURON_WORKSHOP_WORKSPACE=%BASE%Workspace"
if not defined KERAS_BACKEND set "KERAS_BACKEND=torch"
set "HF_HUB_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "HF_HUB_DISABLE_IMPLICIT_TOKEN=1"
set "DO_NOT_TRACK=1"
set "TOKENIZERS_PARALLELISM=false"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONDONTWRITEBYTECODE=1"
set "PATH=%BASE%Runtime;%SystemRoot%\System32;%SystemRoot%;%PATH%"
if not exist "%BASE%Workspace\Temp" mkdir "%BASE%Workspace\Temp"
set "TEMP=%BASE%Workspace\Temp"
set "TMP=%TEMP%"
"%BASE%Runtime\python.exe" -I -B -X utf8 "%BASE%NeuronWorkshop\workshop.py" %*
exit /b %errorlevel%
:missing
echo Extract the full NeuronWorkshop-210.2-Surgery-Windows-x64-CPU.zip before running this command. 1>&2
exit /b 2
