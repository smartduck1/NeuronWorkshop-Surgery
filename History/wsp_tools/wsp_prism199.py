"""Dory Prism experiments. Audio devices are enabled from the local desktop session."""

import os, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "lab199_prism" if (HERE / "lab199_prism").is_dir() else HERE
TOOLS = (Path(__file__).resolve().parent)
GPU = {
    "memo": "memo199",
    "run": "lab199",
    "optic": "fit199",
    "field": "trainfield199",
    "capture": "capture199",
    "attention": "zoom199",
    "check": "confirm199",
    "dream": "dream199",
}
CPU = {
    "conflicts": "conflicts199",
    "app": "desk199",
    "smoke": "smoke199",
    "audit": "audit199",
    "bridge": "bridge199",
    "lexicon": "lex199",
    "pack": "pack199",
    "tests": "tests199",
    "gallery": "gallery199",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Dory Prism   /   WSP 199")
        print("Usage   python wsp_prism199.py COMMAND [arguments]")
        print("Local GPU   " + " ".join(GPU))
        print(
            "Use run NEWDIR plus any stages from replay colors art conversation refine"
        )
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
