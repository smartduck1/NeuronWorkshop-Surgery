from pathlib import Path
import sys
from reason_import import collect
from reason_grade import summarize
collect(Path(sys.argv[1]),Path(sys.argv[2]))
