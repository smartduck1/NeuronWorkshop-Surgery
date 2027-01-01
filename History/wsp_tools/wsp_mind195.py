"""DoryMind recurrent imagery, photo surgery, causal checks and diagnostics. No downloads, remote inference or paid jobs."""

import os, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "lab195_mind" if (HERE / "lab195_mind").is_dir() else HERE
TOOLS = (Path(__file__).resolve().parent)
GPU = {
    "imagine": "try195",
    "verify": "verify195",
    "photos": "audit195",
    "trace": "trace195",
    "layout": "test195",
    "challenge": "challenge195",
    "capture": "language195",
    "fit": "fit195",
    "link": "learn_thought195",
    "test": "tests195",
}
CPU = {
    "reserve": "reserve195",
    "repair": "repair195",
    "curriculum": "curriculum195",
    "augment": "augment195",
    "pack": "pack195",
    "measure": "measure195",
    "sensitivity": "sensitivity195",
    "score": "score_challenge195",
    "gallery": "gallery195",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("DoryMind   /   WSP 195")
        print("Usage   python wsp_mind195.py COMMAND [arguments]")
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
