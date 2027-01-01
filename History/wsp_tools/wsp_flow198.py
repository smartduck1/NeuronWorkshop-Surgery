"""Dory Flow experiments. Audio devices are enabled from the local desktop session."""

import os, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "lab198_flow" if (HERE / "lab198_flow").is_dir() else HERE
TOOLS = (Path(__file__).resolve().parent)
GPU = {
    "demo": "demo198",
    "verify": "finalcheck198",
    "trace": "map198",
    "strings": "repair198",
    "time": "fit_clock198",
    "measure": "evaluate198",
    "dissect": "dissect198",
    "stress": "stress198",
    "feedback": "cross198",
    "speech": "hear198",
    "evidence": "witness198",
    "margins": "contrast198",
    "resolve": "resolve198",
}
CPU = {
    "smoke": "smoke198",
    "viewer": "gallery198",
    "sensitivity": "sweep198",
    "sensor-test": "sensor198",
    "judge": "judge198",
    "app": "desk198",
    "gate": "guard198",
    "math": "test_numbers198",
    "filter": "filter198",
    "noise": "noise198",
    "donate": "donate198",
    "bind": "bind198",
    "pack": "pack198",
    "compile": "compile198",
    "upgrade": "upgrade198",
    "test": "tests198",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Dory Flow   /   WSP 198")
        print("Usage   python wsp_flow198.py COMMAND [arguments]")
        print("Local GPU   " + " ".join(GPU))
        print("Local CPU   " + " ".join(CPU))
        print("Guide   " + str(SRC / "GUIDE.md"))
        return
    key = sys.argv[1]
    if key not in GPU | CPU:
        raise SystemExit("Unknown command")
    exe = Path(sys.executable)
    entry = SRC / ((GPU | CPU)[key] + ".py")
    if not entry.exists() or not exe.exists():
        raise SystemExit("Missing command or Python environment")
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONIOENCODING="utf-8",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="3",
    )
    env.pop("PYTHONPATH", None)
    script = 'import sys,runpy;sys.path.insert(0,sys.argv[1]);sys.argv=sys.argv[2:];runpy.run_path(sys.argv[0],run_name="__main__")'
    raise SystemExit(
        subprocess.call(
            [str(exe), "-u", "-B", "-c", script, str(SRC), str(entry), *sys.argv[2:]],
            env=env,
            shell=False,
        )
    )


if __name__ == "__main__":
    main()
