from pathlib import Path
import sys, os

LAB = Path(
    os.environ.get(
        "WSP194_HOME", Path.home() / "NeuronWorkshop/work/fusion194"
    )
).resolve()
PRE = LAB.parent / "paths193"
sys.path.insert(1, str((Path(__file__).resolve().parent.parent / "lab193_paths")))
from base193 import *

MODEL = PRE / "DorySight"
PLAN = "p17>h33@0.27,h27>h39@-0.1,h39>h47@0.08"
