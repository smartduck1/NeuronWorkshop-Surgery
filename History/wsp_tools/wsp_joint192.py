"""Local launcher for joint Dory voice and weight-surgery experiments. No downloads, remote inference or paid jobs."""

import os, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "lab192_joint" if (HERE / "lab192_joint").is_dir() else HERE
TOOLS = (Path(__file__).resolve().parent)
GPU = {
    "speak": "joint192",
    "sense": "sense192",
    "verify": "testbed192",
    "scan": "scan192",
    "cross": "continuous192",
    "whisper": "second192",
    "states": "states192",
    "learn": "learn192",
    "align": "align192",
    "select": "render192",
    "confirm": "fresh192",
}
CPU = {
    "repair": "repair192",
    "listen": "listen192",
    "compare": "compare192",
    "compile": "compile192",
    "snapshot": "common192",
    "parity": "parity192",
    "pack": "pack192",
    "control": "control192",
    "test": "tests192",
    "report": "report192",
    "examples": "fresh192",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Dory Voice   /   WSP 192")
        print("Usage   python wsp_joint192.py COMMAND [arguments]")
        print("Local GPU   " + " ".join(GPU))
        print("Local CPU   " + " ".join(CPU))
        print("Guide   " + str(SRC / "GUIDE.md"))
        return
    key = sys.argv[1]
    if key not in GPU | CPU:
        raise SystemExit("Unknown command")
    if key == "examples":
        sys.argv.insert(2, "prepare")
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
