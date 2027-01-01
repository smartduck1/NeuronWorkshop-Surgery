"""Local commands for Model Frankenstining. Executables are selected explicitly to isolate ONNX teachers from CUDA inference."""

from pathlib import Path
import os, sys, subprocess, runpy

HERE = Path(__file__).resolve().parent
LAB = HERE / "lab191_franken" if (HERE / "lab191_franken").is_dir() else HERE
TOOLS = (
    LAB.parent
    if (LAB.parent / "wsp_surgery.py").exists()
    else (Path(__file__).resolve().parent)
)
GPU = {
    "abstain",
    "stress",
    "record",
    "negatives",
    "early",
    "probe_depth",
    "pilot",
    "bot",
    "validate",
    "prove",
    "relay_data",
    "through",
    "media",
    "exchange",
    "end_to_end",
    "functional",
    "trial",
    "native",
}
CPU = {
    "read_depth",
    "build",
    "weave",
    "transfer",
    "directions",
    "test_lab",
    "relay",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("--help", "help", "-h"):
        print("Model Frankenstining   |   Local WSP experiment 191")
        print("Use python wsp_frankenstining.py COMMAND [arguments]")
        print("Offline CPU commands  ", " ".join(sorted(CPU)))
        print("Local CUDA commands   ", " ".join(sorted(GPU)))
        print("Read", LAB / "NOTES.md")
        return
    name = sys.argv[1]
    if name not in GPU | CPU:
        raise SystemExit("Unknown command. Use --help.")
    binary = Path(sys.executable)
    if not binary.is_file():
        raise SystemExit("Python environment missing at " + str(binary))
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONIOENCODING="utf-8",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="3",
    )
    env.pop("PYTHONPATH", None)
    boot = 'import sys,runpy;sys.path[:0]=sys.argv[1:5];sys.argv=sys.argv[5:];runpy.run_path(sys.argv[0],run_name="__main__")'
    args = [
        str(p)
        for p in (
            binary,
            "-u",
            "-B",
            "-c",
            boot,
            LAB,
            TOOLS,
            TOOLS / "lab190_live",
            TOOLS / "lab189_chain",
            LAB / (name + ".py"),
        )
    ]
    raise SystemExit(subprocess.call(args + sys.argv[2:], env=env, shell=False))


if __name__ == "__main__":
    main()
