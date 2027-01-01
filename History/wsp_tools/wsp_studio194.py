"""Local launcher for DoryStudio, editable links, replay and forecasting. No downloads, remote inference or paid jobs."""

import os, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "lab194_studio" if (HERE / "lab194_studio").is_dir() else HERE
TOOLS = (Path(__file__).resolve().parent)
GPU = {
    "layout-test": "visual194",
    "run": "play194",
    "listen-test": "hear194",
    "scalar": "scalar194",
    "capture": "collect194",
    "check": "check194",
    "validate": "live194",
    "music": "music194",
    "test": "tests194",
}
CPU = {
    "pairs": "pair194",
    "reserve": "reserve194",
    "fit": "repair194",
    "type": "glyph194",
    "pack": "pack194",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("DoryStudio   /   WSP 194")
        print("Usage   python wsp_studio194.py COMMAND [arguments]")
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
