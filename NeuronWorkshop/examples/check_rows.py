"""Create temporary old and extended gated blocks. Check for missing edges."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit.checkpoint_density import run


def main():
    generator = torch.Generator().manual_seed(938271)
    old = {}
    new = {}
    for name, axis in [("gate", 0), ("up", 0), ("down", 1)]:
        base = torch.randn(6, 6, generator=generator)
        more = torch.randn(2, 6, generator=generator)
        old[name] = base
        new[name] = torch.cat((base, more if axis == 0 else more.T), dim=axis)
    with TemporaryDirectory() as folder:
        parent = Path(folder) / "old.safetensors"
        child = Path(folder) / "extended.safetensors"
        save_file(old, parent)
        save_file(new, child)
        q = run(child, previous=parent, require_growth=True)
        if not q["sites"]["<root>"]["clean_extension"]:
            raise RuntimeError("prefix was lost")
        print("Real data usage")
        print(
            "python workshop.py density new.safetensors --previous old.safetensors --out measured.json"
        )


if __name__ == "__main__":
    main()
