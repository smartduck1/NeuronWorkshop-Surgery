#!/bin/sh
set -eu
base=$(CDPATH= cd -P -- "$(dirname -- "$0")" && pwd)
if [ -f "$base/workshop.py" ]; then
    exec "${NEURON_WORKSHOP_PYTHON:-python3}" -B -X utf8 "$base/workshop.py" "$@"
fi
app=$base/NeuronWorkshop/workshop.py
if [ -n "${NEURON_WORKSHOP_PYTHON:-}" ]; then
    exec "$NEURON_WORKSHOP_PYTHON" -B -X utf8 "$app" "$@"
fi
runtime=$base/Runtime
if [ ! -x "$runtime/bin/python3" ]; then
    runtime=$base/../NeuronWorkshop-208/Runtime
fi
if [ ! -x "$runtime/bin/python3" ] || [ ! -f "$app" ]; then
    printf '%s\n' "Workshop could not find the bundled runtime and source. Extract the entire archive with tar." >&2
    exit 2
fi
export NEURON_WORKSHOP_WORKSPACE="${NEURON_WORKSHOP_WORKSPACE:-$base/Workspace}"
export KERAS_BACKEND="${KERAS_BACKEND:-torch}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH
export PATH="$runtime/bin:$PATH"
exec "$runtime/bin/python3" -I -B -X utf8 "$app" "$@"
