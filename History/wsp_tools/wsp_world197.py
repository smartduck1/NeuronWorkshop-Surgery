"""DoryWorld experiments. Only traffic and online open the bounded public stream."""

import os, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "lab197_world" if (HERE / "lab197_world").is_dir() else HERE
TOOLS = (Path(__file__).resolve().parent)
GPU = {
    "use": "use197",
    "verify": "verify197",
    "short": "short197",
    "decode": "capture197",
    "sound": "fit_fall197",
    "timing": "fit_echo197",
    "sound-test": "test_fall197",
    "timing-test": "test_echo197",
    "future": "fit_future197",
    "transfer": "fit_transfer197",
    "revision": "fit_revision197",
    "future-test": "test_future197",
    "transfer-test": "test_transfer197",
    "revision-test": "test_revision197",
    "train-games": "plan197",
    "solve": "check_games197",
    "retry": "deeper197",
    "train-live": "live197",
    "online": "online197",
    "rescue": "rescue197",
    "compact": "least197",
    "sparse": "select197",
    "shield": "shield197",
    "trace": "trace197",
}
CPU = {
    "test": "tests197",
    "gate": "gate197",
    "traffic": "base197_live",
    "games": "games197",
    "pack": "pack197",
    "viewer": "report197",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("DoryWorld   /   WSP 197")
        print("Usage   python wsp_world197.py COMMAND [arguments]")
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
