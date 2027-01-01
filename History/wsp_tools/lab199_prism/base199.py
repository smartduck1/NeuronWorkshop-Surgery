from pathlib import Path
import os, sys

LABKIT = (Path(__file__).resolve().parent.parent)
sys.path.insert(1, str(LABKIT / "lab198_flow"))
from base198 import *

STUDY = Path(os.environ.get("WSP199_HOME", FLOW.parent / "prism199")).resolve()
SOURCE = FLOW / "DoryFlowPlus"
ARCHIVE = "5bd3026198d34bb2292748345d3494bc65f4dd3a8b13b7c29965d5a85a11224e"
