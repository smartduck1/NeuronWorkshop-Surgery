from pathlib import Path
import os, sys, json, time, hashlib

HOME = Path.home()
ROOT = Path(
    os.environ.get("WSP193_HOME", HOME / "NeuronWorkshop/work/paths193")
).resolve()
TOOLS = (Path(__file__).resolve().parent.parent)
VIS = HOME / "NeuronWorkshop/models"
VOICE = ROOT.parent / "joint192/DoryVoice"
sys.path.insert(1, str(TOOLS / "lab192_joint"))
from common192 import read, write, need, sha, clone


def tick():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


LABELS = [
    "plane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def log(*s):
    print(*s, flush=True)
