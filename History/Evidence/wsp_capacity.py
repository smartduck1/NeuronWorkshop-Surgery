"""Check available Windows host RAM and NVIDIA VRAM before loading an isolated model."""

import argparse
import ctypes
import datetime
import subprocess
import time


def available():
    class Ram(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32),
            ("load", ctypes.c_uint32),
            ("total", ctypes.c_uint64),
            ("free", ctypes.c_uint64),
            ("tail", 5 * ctypes.c_uint64),
        ]

    r = Ram()
    r.size = ctypes.sizeof(r)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(r)):
        raise OSError("GlobalMemoryStatusEx")
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True,
        check=True,
        text=True,
        timeout=15,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return r.free // 1048576, int(proc.stdout.strip())


def wait_for(ram, vram, delay=10):
    ready = 0
    checks = 0
    while ready < 2:
        host, gpu = available()
        ready = ready + 1 if host >= ram and gpu >= vram else 0
        if checks % 6 == 0 or ready == 2:
            print(
                datetime.datetime.now().strftime("%H:%M:%S"),
                "available MiB",
                host,
                gpu,
                "requested",
                ram,
                vram,
                flush=True,
            )
        if ready < 2:
            time.sleep(delay if not ready else 1)
        checks += 1


def parse(parser):
    parser.add_argument(
        "--min-free",
        type=int,
        nargs=2,
        metavar=("HOST_MIB", "VRAM_MIB"),
        help="Wait for free host and GPU memory before each process (Windows and NVIDIA GPU 0).",
    )
    a = parser.parse_args()
    if a.min_free:
        if min(a.min_free) < 0:
            parser.error("Memory values must be non-negative")
        a.before_gpu = lambda: wait_for(*a.min_free)
    return a


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait", nargs=2, type=int, metavar=("HOST_MIB", "VRAM_MIB"))
    a = p.parse_args()
    if a.wait:
        wait_for(*a.wait)
    else:
        print(available())
