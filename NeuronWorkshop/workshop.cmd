@echo off
setlocal DisableDelayedExpansion
set "BASE=%~dp0"
if defined NEURON_WORKSHOP_PYTHON goto custom
if exist "%BASE%workshop.py" goto local
if not exist "%BASE%Runtime\python.exe" goto missing
if not exist "%BASE%NeuronWorkshop\workshop.py" goto missing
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
"%BASE%Runtime\python.exe" -I -B -X utf8 "%BASE%NeuronWorkshop\workshop.py" %*
exit /b %errorlevel%

:custom
if not exist "%NEURON_WORKSHOP_PYTHON%" goto missing
if not exist "%BASE%workshop.py" set "BASE=%BASE%NeuronWorkshop\"
"%NEURON_WORKSHOP_PYTHON%" -B -X utf8 "%BASE%workshop.py" %*
exit /b %errorlevel%

:local
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" goto venv
where.exe python.exe >nul 2>&1
if errorlevel 1 goto launcher
python.exe -B -X utf8 "%BASE%workshop.py" %*
exit /b %errorlevel%

:venv
"%VIRTUAL_ENV%\Scripts\python.exe" -B -X utf8 "%BASE%workshop.py" %*
exit /b %errorlevel%

:launcher
where.exe py.exe >nul 2>&1
if errorlevel 1 goto missing
py.exe -3 -B -X utf8 "%BASE%workshop.py" %*
exit /b %errorlevel%

:missing
echo Workshop could not find its Python runtime or source. Extract the complete archive. 1>&2
echo For the source edition set NEURON_WORKSHOP_PYTHON to your Python 3.10+ executable. 1>&2
exit /b 2
