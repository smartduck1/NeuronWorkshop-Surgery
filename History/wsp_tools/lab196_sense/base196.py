from pathlib import Path
import sys, os

sys.path.insert(1, str((Path(__file__).resolve().parent.parent / "lab195_mind")))
from base195 import *

SITE = Path(os.environ.get("WSP196_HOME", WORK.parent / "senses196")).resolve()
MIND = WORK / "DoryMind"
SENSE = SITE / "DorySense"


def whisper_source():
    return (
        Path.home()
        / ".cache/huggingface/hub/models--openai--whisper-tiny/snapshots/169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
    )
