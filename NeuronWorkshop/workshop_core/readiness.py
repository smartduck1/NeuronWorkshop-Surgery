"""Check local runtimes and the installed Workshop in an isolated child process.

Use inventory() to list available packages without importing them. Use probe()
when preparing a machine or debugging a failed import. It imports only selected
known backends and optionally this trusted installation. A crash in a native
extension leaves a record of the import that was in progress.
"""
from __future__ import annotations

from importlib import metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .common import require

BACKENDS = {
    "numpy": "numpy", "scipy": "scipy", "safetensors": "safetensors.numpy",
    "torch": "torch", "onnx": "onnx", "openvino": "openvino", "onnxruntime": "onnxruntime", "gguf": "gguf", "zstandard": "zstandard",
    "h5py": "h5py", "keras": "keras", "numba": "numba", "msgpack": "msgpack",
    "onnxscript": "onnxscript", "transformers": "transformers", "peft": "peft",
    "Pillow": "PIL.Image", "tflite": "tflite", "ai-edge-litert": "ai_edge_litert.interpreter",
    "ml-dtypes": "ml_dtypes", "jax": "jax", "flax": "flax.linen",
    "soundfile": "soundfile", "opencv-python-headless": "cv2", "scikit-learn": "sklearn",
    "rapidfuzz": "rapidfuzz", "tokenizers": "tokenizers", "psutil": "psutil",
}
PACKAGES = ("neuronkit", "workshop_core", "workshop_lab", "wsp_tools")


def inventory():
    """Distinguish missing optional packages from an untested installation."""
    versions = {}
    for dist in BACKENDS:
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[dist] = None
    return dict(python=sys.version.split()[0], environment=sys.platform, workshop="208",
                distributions=versions, minimum_ready=bool(versions["numpy"]),
                note="Versions show installed packages. Use doctor --probe numpy or doctor --audit for an actual load check.")


def _modules(root):
    for package in PACKAGES:
        base = root / package
        require(base.is_dir() and base.resolve() == base, "Missing or redirected package " + package)
        for path in sorted(base.rglob("*.py")):
            require(path.resolve() == path, "Unexpected link in " + package)
            relative = path.relative_to(root)
            parts = relative.parent.parts if relative.name == "__init__.py" else relative.with_suffix("").parts
            require(all(s.isidentifier() for s in parts), "Invalid module name in " + package)
            yield ".".join(parts)


def _interpret(stdout, requested, code, timeout):
    """Recover the last started import even if the interpreter crashed or timed out."""
    loaded = []
    errors = {}
    current = None
    records = set()
    for line in (stdout or b"").splitlines():
        if not line.startswith(b"NW208 "):
            continue
        try:
            event = json.loads(line[6:])
        except ValueError:
            continue
        if not isinstance(event,list) or len(event)!=3 or not all(type(x) is str for x in event):
            continue
        op, name, detail = event
        if name not in requested or name in records:
            continue
        if op == "begin":
            current = name
        elif current == name and op in ("ok", "error"):
            records.add(name)
            current = None
            if op == "ok":
                loaded.append(name)
            else:
                errors[name] = detail[:480]
    if current:
        errors[current] = ("Probe timed out" if timeout else "Interpreter exited with code " + str(code))
    pending = [name for name in requested if name not in records and name != current]
    return dict(ok=not timeout and code == 0 and not pending and not errors,
                attempted=len(requested)-len(pending), passed=len(loaded), exit_code=code, timed_out=timeout,
                errors=errors, pending=pending)


def probe(backends=(), *, workshop=False, timeout=300):
    """Import named dependencies and optionally all local Workshop modules in a child process.

    This checks imports, public exports and module origins. Run your evaluations separately.
    Do not use on an untrusted installation. A child process is not a sandbox.
    """
    require(type(timeout) in (int,float) and math.isfinite(timeout) and timeout>0,
            "Use a positive finite timeout")
    names = list(backends)
    require(all(type(x) is str and x in BACKENDS for x in names), "Unknown runtime name")
    require(len(set(names)) == len(names), "Select each runtime once")
    root = Path(__file__).resolve().parents[1]
    local = list(_modules(root)) if workshop else []
    requested = [BACKENDS[name] for name in names] + local
    require(bool(requested), "Select one or more runtimes or the Workshop audit")
    env = dict(os.environ, OPENVINO_TELEMETRY_OPTOUT="1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false")
    env.setdefault("KERAS_BACKEND", "torch")
    command = [sys.executable, "-B", "-I", "-X", "utf8", "-u", "-c",
               "import sys;sys.path.insert(0,sys.argv[1]);"
                    "from workshop_core.readiness import _child;_child()", str(root)]
    payload = json.dumps(dict(backends=names, workshop=bool(workshop))).encode()
    try:
        result = subprocess.run(command, cwd=root, env=env, input=payload,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout)
        mapped = _interpret(result.stdout, requested, result.returncode, False)
    except subprocess.TimeoutExpired as e:
        mapped = _interpret(e.stdout, requested, None, True)
    mapped.update(backends=names, workshop_modules=len(local), including_initializers=bool(workshop))
    return mapped


def _child():
    import importlib
    options = json.load(sys.stdin)
    root = Path(__file__).resolve().parents[1]
    names = [BACKENDS[n] for n in options["backends"]]
    if options["workshop"]:
        names.extend(_modules(root))

    def send(event, module, detail=""):
        print("NW208 " + json.dumps([event,module,detail]), flush=True)

    for name in names:
        send("begin",name)
        try:
            module = importlib.import_module(name)
            if name.partition(".")[0] in PACKAGES:
                base = root / name.partition(".")[0]
                require(Path(module.__file__).resolve().is_relative_to(base), "Wrong package origin")
                for attr in getattr(module,"__all__",()):
                    require(hasattr(module,attr), "Missing export "+str(attr))
        except Exception as error:
            send("error",name,type(error).__name__ + " " + str(error)[:400])
        else:
            send("ok",name)
