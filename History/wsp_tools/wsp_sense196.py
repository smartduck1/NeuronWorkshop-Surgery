"""DorySense recurrent imagery, photo surgery, causal checks and diagnostics. No downloads, remote inference or paid jobs."""

import os, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "lab196_sense" if (HERE / "lab196_sense").is_dir() else HERE
TOOLS = (Path(__file__).resolve().parent)
GPU = {
    "use": "use196",
    "verify": "verify196",
    "benchmark": "bench196",
    "stage": "stage196",
    "test": "tests196",
    "collect": "capture196",
    "hearing": "fit_ears196",
    "materials": "fit_surface196",
    "eye": "fit_eye196",
    "turn": "fit_turn196",
    "impacts": "fit_sound196",
    "exchange": "fit_exchange196",
    "intervene": "branch196",
    "guard": "repair196",
}
CPU = {"pack": "pack196", "grade": "grade196", "inspect": "inspect196"}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("DorySense   /   WSP 196")
        print("Usage   python wsp_sense196.py COMMAND [arguments]")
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
