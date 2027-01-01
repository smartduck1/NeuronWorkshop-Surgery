"""The archived Dory Prism branch is read-only."""

from pathlib import Path
import os, sys, json

KIT200 = (Path(__file__).resolve().parent.parent)
sys.path.insert(1, str(KIT200 / "lab199_prism"))
from base199 import *

LAB200 = Path(os.environ.get("WSP200_HOME", STUDY.parent / "graft200")).resolve()
PARENT200 = STUDY / "DoryPrism"
HASH200 = "83b9ed8dfb921d64758346b1eae7915623fffdefcf7adcd64be492a9063fa8fd"
PHOTO = STUDY.parent / "paths193"
SOUND = STUDY.parent / "senses196"
