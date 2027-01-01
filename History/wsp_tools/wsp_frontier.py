"""Run relay with Workshop or forward arguments to an optional lab207_frontier installation."""
from pathlib import Path
import os
import runpy
import sys

def main():
    local=Path(__file__).resolve().parents[2]/"NeuronWorkshop"
    sys.path.insert(0,str(local))
    path=os.environ.get("WSP_LEGACY_ROOT")
    if path:
        from workshop_core.terms import require_agreement
        require_agreement()
        local=Path(path).expanduser()/"lab207_frontier"/"NeuronWorkshop"
        if not (local/"workshop.py").is_file():
            raise SystemExit("Missing selected installation at "+str(local))
        sys.path.insert(0,str(local))
    elif sys.argv[1:2] not in (["relay"],["weave"]):
        sys.argv.insert(1,"relay")
    runpy.run_path(str(local/"workshop.py"),run_name="__main__")

if __name__=="__main__":
    main()
