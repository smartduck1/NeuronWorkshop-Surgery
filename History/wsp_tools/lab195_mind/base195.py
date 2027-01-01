from pathlib import Path
import os, sys

WORK = Path(
    os.environ.get(
        "WSP195_HOME", Path.home() / "NeuronWorkshop/work/loop195"
    )
).resolve()
sys.path.insert(1, str((Path(__file__).resolve().parent.parent / "lab194_studio")))
from base194 import *

PARENT = LAB / "DoryStudio"
