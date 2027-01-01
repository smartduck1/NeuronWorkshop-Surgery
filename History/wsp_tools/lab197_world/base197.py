from pathlib import Path
import sys, os

sys.path.insert(1, str((Path(__file__).resolve().parent.parent / "lab196_sense")))
from base196 import *

WORLD = Path(os.environ.get("WSP197_HOME", SITE.parent / "world197")).resolve()
FINAL = WORLD / "DoryWorld"
RGB = WORLD / "DoryWorldRGB"
REVISED = WORLD / "DoryWorldRevised"
