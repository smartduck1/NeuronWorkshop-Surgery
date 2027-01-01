from pathlib import Path
import sys
from types import SimpleNamespace
import wsp_scout
if __name__=="__main__":
    root=Path.cwd()
    plan=root/"scans"/(sys.argv[1]+".json")
    wsp_scout.trial(SimpleNamespace(ai=root/"ai",pool=root/"pool",models=root/"models",out=root/sys.argv[1],suite=plan,executable=root/"fenced"),"q3scan")
