"""Re-open the selected combined file. Run the sealed assay, generation, feedback and cross-modal checks."""

from pathlib import Path
import sys, gc
from validate import check
from melded import load, torch
from exchange import cross
from media import generate, demo
import json


def prove(root, folder, out):
    check(root, folder, out)
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = load(folder)
    print(demo(model, tok, "0123456789", 3, out / "sample", 4))
    loops = []
    for tag, arr in enumerate(generate(model, tok, "0123456789", 3)):
        for i, row in enumerate(arr):
            hist, stop = cross(model, tok, tag, row[None])
            loops.append(
                dict(
                    start=tag,
                    digit=i,
                    history=hist,
                    stop=stop,
                    success=stop == "verified echo" and hist[-1]["token"] == i,
                )
            )
    (out / "echo.json").write_text(json.dumps(loops, indent=1))
    print("cross", sum(q["success"] for q in loops), "/", len(loops))


if __name__ == "__main__":
    prove(*(Path(k) for k in sys.argv[1:]))
