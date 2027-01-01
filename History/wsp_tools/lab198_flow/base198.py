from pathlib import Path
import sys, os

KIT = (Path(__file__).resolve().parent.parent)
sys.path.insert(1, str(KIT / "lab197_world"))
sys.path.append(str(KIT))
from base197 import *

FLOW = Path(os.environ.get("WSP198_HOME", WORLD.parent / "flow198")).resolve()
DORY = FLOW / "DoryFlow"
VOICE = FLOW / "DoryFlowVoice"
RUN = WORLD / "shield"
