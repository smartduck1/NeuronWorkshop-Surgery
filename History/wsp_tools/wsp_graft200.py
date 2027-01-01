"""Local Dory graft experiments. Pass --help for the tools."""

from pathlib import Path
import os, sys, subprocess

HERE = Path(__file__).resolve().parent
KIT = (Path(__file__).resolve().parent)
SRC = HERE / "lab200_graft" if (HERE / "lab200_graft").is_dir() else HERE
CPU = {"panel": "panel200", "gallery": "gallery200", "audit": "audit200"}
GPU = {
    "capture": "capture200",
    "probe": "probe200",
    "fit": "fit200",
    "series": "series200",
    "compare": "compare200",
    "guard": "check200",
    "localize": "rescue200",
    "steady": "steady200",
    "bake": "bake200",
    "try": "try200",
    "trial": "trial200",
    "stimulus": "stimulus200",
}
GPU["chain"] = "chain200"


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("help", "-h", "--help"):
        print("Dory 200   /   Direct neuron transplantation")
        print("python wsp_graft200.py COMMAND [arguments]")
        print("CPU  " + "  ".join(CPU))
        print("GPU  " + "  ".join(GPU))
        print(SRC / "GUIDE.md")
        return
    key = sys.argv[1]
    if key not in CPU | GPU:
        raise SystemExit("Unknown command")
    entry = SRC / ((GPU | CPU)[key] + ".py")
    exe = Path(sys.executable)
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONIOENCODING="utf-8",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="3",
        MKL_NUM_THREADS="4",
    )
    env.pop("PYTHONPATH", None)
    wrapper = "import sys,runpy;sys.path.insert(0,sys.argv[1]);sys.argv=sys.argv[2:];runpy.run_path(sys.argv[0],run_name='__main__')"
    raise SystemExit(
        subprocess.call(
            [str(exe), "-B", "-u", "-c", wrapper, str(SRC), str(entry), *sys.argv[2:]],
            env=env,
        )
    )


if __name__ == "__main__":
    main()
