"""Independently parse every reconstructed adapter and verify selected tensor bytes against both parents."""

import argparse
import tempfile
from pathlib import Path

from wsp_deck import sha, write
from wsp_splice import Parent, cube, digest, qwen
from wsp_verdict import read, require


def check(pool, models, deck, recipes, temp):
    import safetensors

    compiler = qwen(pool, models, deck)
    result = {}
    with tempfile.TemporaryDirectory(dir=temp, prefix="adapter-audit-") as tmp:
        for k, groups in cube().items():
            rec = read(recipes / (k + ".json"))
            require(rec == compiler.recipe(groups), "recipe drift")
            path = Path(tmp) / (k + ".safetensors")
            compiler.restore(rec, path)
            with safetensors.safe_open(str(path), framework="numpy") as file:
                require(set(file.keys()) == set(compiler.a.spec), "tensor set changed")
                for key in file.keys():
                    require(
                        file.get_slice(key).get_shape() == compiler.a.spec[key][1],
                        "shape changed",
                    )
            rebuilt = Parent(path.read_bytes())
            require(rebuilt.spec == compiler.a.spec, "schema changed")
            count = 0
            for name in rebuilt.spec:
                source = compiler.b if name in rec["changes"] else compiler.a
                require(
                    digest(rebuilt.tensor(name)) == digest(source.tensor(name)),
                    "wrong source " + name,
                )
                count += 1
            result[k] = dict(adapter=sha(path), tensors=count, substitutions=len(rec["changes"]))
            del rebuilt
    return dict(
        parser=safetensors.__version__, recipes=result, parents=[compiler.a.sha, compiler.b.sha]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pool", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--deck", type=Path, default=Path("deck"))
    p.add_argument("--recipes", type=Path, default=Path("cube_recipes"))
    p.add_argument("--work", type=Path, default=Path("."))
    a = p.parse_args()
    obj = check(a.pool, a.models, a.deck, a.recipes, a.work)
    write(a.out, obj)
    print(sum(v["tensors"] for v in obj["recipes"].values()), "tensors checked")
